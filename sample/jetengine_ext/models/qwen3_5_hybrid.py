from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from jetengine_ext.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from jetengine_ext.layers.attention import Qwen35PagedAttention
from jetengine_ext.layers.gated_delta import (
    Qwen3_5RMSNormGated,
    SegmentedDepthwiseConv1d,
    SegmentedGatedDeltaLinear,
)
from jetengine_ext.layers.linear import ColumnParallelLinear, RowParallelLinear
from jetengine_ext.engine.sequence import RunType
from jetengine_ext.utils.context import get_context, get_je_tp

from models.qwen3_5_dllm.mixers import gated_delta_reference


LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
SUPPORTED_TP_SIZES = (1, 2, 4)


def _text_config(config: Any) -> Any:
    return getattr(config, "text_config", config)


def _set_source_shape(parameter: nn.Parameter, shape: tuple[int, ...]) -> None:
    parameter.expected_source_shape = torch.Size(shape)


def _configure_linear_source_shape(
    module: nn.Module, shape: tuple[int, ...]
) -> nn.Module:
    _set_source_shape(module.weight, shape)
    if getattr(module, "bias", None) is not None:
        _set_source_shape(module.bias, (shape[0],))
    return module


@dataclass(frozen=True)
class Qwen35AllocationPlan:
    kv_shape: tuple[int, int, int, int, int, int]
    gdn_shape: tuple[int, int, int, int, int]
    shortconv_shape: tuple[int, int, int, int]
    kv_dtype: torch.dtype
    gdn_dtype: torch.dtype
    shortconv_dtype: torch.dtype
    kv_page_bytes: int
    state_slot_bytes: int
    state_capacity: int
    total_bytes: int

    @property
    def num_kv_pages(self) -> int:
        return self.kv_shape[2]


def _validate_qwen35_tp(config: Any, tp_size: int) -> None:
    if tp_size not in SUPPORTED_TP_SIZES:
        raise ValueError("tensor parallel size must be 1, 2, or 4")
    text = _text_config(config)
    layer_types = tuple(text.layer_types)
    expected_pattern = (
        LINEAR_ATTENTION,
        LINEAR_ATTENTION,
        LINEAR_ATTENTION,
        FULL_ATTENTION,
    )
    if len(layer_types) != int(text.num_hidden_layers):
        raise ValueError("num_hidden_layers must match the Qwen3.5 layer_types length")
    if len(layer_types) % 4 or any(
        tuple(layer_types[index : index + 4]) != expected_pattern
        for index in range(0, len(layer_types), 4)
    ):
        raise ValueError(
            "Qwen3.5 requires three linear_attention layers followed by one "
            "full_attention layer in every group of four"
        )
    head_fields = (
        "num_attention_heads",
        "num_key_value_heads",
        "linear_num_key_heads",
        "linear_num_value_heads",
    )
    for field in head_fields:
        value = int(getattr(text, field))
        if value <= 0:
            raise ValueError(f"{field} must be positive")
        if value % tp_size:
            raise ValueError(
                f"{field}={value} must be divisible by tensor parallel size {tp_size}"
            )
    if int(text.num_attention_heads) % int(text.num_key_value_heads):
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if int(text.linear_num_value_heads) % int(text.linear_num_key_heads):
        raise ValueError(
            "linear_num_value_heads must be divisible by linear_num_key_heads"
        )
    for field in ("head_dim", "linear_key_head_dim", "linear_value_head_dim"):
        if int(getattr(text, field)) <= 0:
            raise ValueError(f"{field} must be positive")


def plan_qwen35_allocations(
    config: Any,
    *,
    tp_size: int,
    page_size: int,
    budget_bytes: int,
    max_active: int,
) -> Qwen35AllocationPlan:
    """Pure allocation math for the paged KV and recurrent-state pools."""

    _validate_qwen35_tp(config, tp_size)
    if page_size <= 0 or budget_bytes < 0 or max_active <= 0:
        raise ValueError("page_size, budget_bytes, and max_active must be positive")
    text = _text_config(config)
    layer_types = tuple(text.layer_types)
    full_layers = layer_types.count(FULL_ATTENTION)
    linear_layers = layer_types.count(LINEAR_ATTENTION)
    if full_layers + linear_layers != len(layer_types):
        raise ValueError(
            "Qwen3.5 layer_types may contain only linear_attention/full_attention"
        )

    local_kv_heads = int(text.num_key_value_heads) // tp_size
    local_value_heads = int(text.linear_num_value_heads) // tp_size
    key_dim = int(text.linear_key_head_dim)
    value_dim = int(text.linear_value_head_dim)
    conv_width = int(text.linear_conv_kernel_dim)
    local_conv_channels = (
        2 * int(text.linear_num_key_heads) * key_dim
        + int(text.linear_num_value_heads) * value_dim
    ) // tp_size
    head_dim = int(text.head_dim)

    kv_page_elements = 2 * full_layers * page_size * local_kv_heads * head_dim
    recurrent_elements = linear_layers * local_value_heads * key_dim * value_dim
    conv_elements = linear_layers * local_conv_channels * conv_width
    kv_page_bytes = kv_page_elements * torch.bfloat16.itemsize
    state_slot_bytes = (
        recurrent_elements * torch.float32.itemsize
        + conv_elements * torch.bfloat16.itemsize
    )
    state_capacity = (
        budget_bytes // state_slot_bytes if state_slot_bytes else max_active
    )
    if max_active > state_capacity:
        raise ValueError(
            f"max_active={max_active} exceeds recurrent state capacity={state_capacity}"
        )
    state_bytes = max_active * state_slot_bytes
    num_pages = (budget_bytes - state_bytes) // kv_page_bytes if kv_page_bytes else 0
    total_bytes = state_bytes + num_pages * kv_page_bytes
    return Qwen35AllocationPlan(
        kv_shape=(2, full_layers, num_pages, page_size, local_kv_heads, head_dim),
        gdn_shape=(linear_layers, max_active, local_value_heads, key_dim, value_dim),
        shortconv_shape=(linear_layers, max_active, local_conv_channels, conv_width),
        kv_dtype=torch.bfloat16,
        gdn_dtype=torch.float32,
        shortconv_dtype=torch.bfloat16,
        kv_page_bytes=kv_page_bytes,
        state_slot_bytes=state_slot_bytes,
        state_capacity=state_capacity,
        total_bytes=total_bytes,
    )


class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5's zero-centered RMSNorm: learned weight is added to one."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values * (1.0 + self.weight.float())).to(hidden_states.dtype)


class Qwen3_5MLP(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden = int(config.hidden_size)
        intermediate = int(config.intermediate_size)
        self.gate_proj = _configure_linear_source_shape(
            ColumnParallelLinear(hidden, intermediate, bias=False),
            (intermediate, hidden),
        )
        self.up_proj = _configure_linear_source_shape(
            ColumnParallelLinear(hidden, intermediate, bias=False),
            (intermediate, hidden),
        )
        self.down_proj = _configure_linear_source_shape(
            RowParallelLinear(intermediate, hidden, bias=False),
            (hidden, intermediate),
        )
        if config.hidden_act != "silu":
            raise ValueError("Qwen3.5 hybrid runtime requires silu")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, config: Any, layer_idx: int, state_layer_idx: int) -> None:
        super().__init__()
        tp_size, _ = get_je_tp()
        self.layer_idx = layer_idx
        self.state_layer_idx = state_layer_idx
        self.num_k_heads = int(config.linear_num_key_heads) // tp_size
        self.num_v_heads = int(config.linear_num_value_heads) // tp_size
        self.head_k_dim = int(config.linear_key_head_dim)
        self.head_v_dim = int(config.linear_value_head_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)

        self.in_proj_qkv = SegmentedGatedDeltaLinear(
            int(config.hidden_size),
            num_key_heads=int(config.linear_num_key_heads),
            num_value_heads=int(config.linear_num_value_heads),
            key_head_dim=self.head_k_dim,
            value_head_dim=self.head_v_dim,
        )
        self.conv1d = SegmentedDepthwiseConv1d(self.in_proj_qkv, self.conv_kernel_size)
        self.in_proj_z = _configure_linear_source_shape(
            ColumnParallelLinear(
                int(config.hidden_size),
                int(config.linear_num_value_heads) * self.head_v_dim,
            ),
            (
                int(config.linear_num_value_heads) * self.head_v_dim,
                int(config.hidden_size),
            ),
        )
        self.in_proj_b = _configure_linear_source_shape(
            ColumnParallelLinear(
                int(config.hidden_size), int(config.linear_num_value_heads)
            ),
            (int(config.linear_num_value_heads), int(config.hidden_size)),
        )
        self.in_proj_a = _configure_linear_source_shape(
            ColumnParallelLinear(
                int(config.hidden_size), int(config.linear_num_value_heads)
            ),
            (int(config.linear_num_value_heads), int(config.hidden_size)),
        )
        checkpoint_dtype = getattr(config, "torch_dtype", torch.bfloat16)
        self.dt_bias = nn.Parameter(
            torch.empty(self.num_v_heads, dtype=checkpoint_dtype)
        )
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        _set_source_shape(self.dt_bias, (int(config.linear_num_value_heads),))
        _set_source_shape(self.A_log, (int(config.linear_num_value_heads),))
        self.dt_bias.weight_loader = self._value_head_loader
        self.A_log.weight_loader = self._value_head_loader
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, float(config.rms_norm_eps))
        _set_source_shape(self.norm.weight, (self.head_v_dim,))
        self.out_proj = _configure_linear_source_shape(
            RowParallelLinear(
                int(config.linear_num_value_heads) * self.head_v_dim,
                int(config.hidden_size),
            ),
            (
                int(config.hidden_size),
                int(config.linear_num_value_heads) * self.head_v_dim,
            ),
        )
        self.recurrent_pool: torch.Tensor | None = None
        self.shortconv_pool: torch.Tensor | None = None

    def _value_head_loader(self, parameter: nn.Parameter, source: torch.Tensor) -> None:
        tp_size, tp_rank = get_je_tp()
        local = source.chunk(tp_size, dim=0)[tp_rank]
        parameter.data.copy_(local.to(parameter.dtype))

    def run_sequence(
        self,
        hidden_states: torch.Tensor,
        *,
        recurrent_state: torch.Tensor,
        shortconv_state: torch.Tensor,
        read_mode: Literal["causal", "block_end"],
    ) -> "GatedDeltaSequenceResult":
        expected_recurrent = (
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
        )
        expected_conv = (
            2 * self.key_dim + self.value_dim,
            self.conv_kernel_size,
        )
        if tuple(recurrent_state.shape) != expected_recurrent:
            raise ValueError(
                f"recurrent state must have shape {expected_recurrent}, "
                f"found {tuple(recurrent_state.shape)}"
            )
        if tuple(shortconv_state.shape) != expected_conv:
            raise ValueError(
                f"ShortConv state must have shape {expected_conv}, "
                f"found {tuple(shortconv_state.shape)}"
            )

        mixed = self.in_proj_qkv(hidden_states)
        convolution_input = torch.cat(
            (shortconv_state, mixed.transpose(0, 1)), dim=-1
        ).unsqueeze(0)
        convolved = F.conv1d(
            convolution_input,
            self.conv1d.weight,
            bias=self.conv1d.bias,
            groups=convolution_input.shape[1],
        )
        convolved = F.silu(convolved[..., -hidden_states.shape[0] :]).transpose(1, 2)
        query, key, value = convolved.split(
            (self.key_dim, self.key_dim, self.value_dim), dim=-1
        )
        sequence_length = hidden_states.shape[0]
        query = query.reshape(1, sequence_length, self.num_k_heads, self.head_k_dim)
        key = key.reshape(1, sequence_length, self.num_k_heads, self.head_k_dim)
        value = value.reshape(1, sequence_length, self.num_v_heads, self.head_v_dim)
        repeats = self.num_v_heads // self.num_k_heads
        if repeats > 1:
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)
        beta = self.in_proj_b(hidden_states).sigmoid().unsqueeze(0)
        log_decay = (
            -self.A_log.float().exp()
            * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias.float())
        ).unsqueeze(0)
        core_output, final_state = gated_delta_reference(
            recurrent_state.unsqueeze(0),
            query,
            key,
            value,
            log_decay,
            beta,
            read_mode=read_mode,
        )
        gate = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
        normalized = self.norm(core_output.reshape(-1, self.head_v_dim), gate)
        output = self.out_proj(normalized.reshape(sequence_length, self.value_dim))
        new_shortconv = convolution_input[0, :, -self.conv_kernel_size :].to(
            shortconv_state.dtype
        )
        return GatedDeltaSequenceResult(
            output=output,
            recurrent_state=final_state[0],
            shortconv_state=new_shortconv,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.recurrent_pool is None or self.shortconv_pool is None:
            raise RuntimeError("Qwen3.5 recurrent state pools are not bound")
        context = get_context()
        if context.run_type not in (RunType.PREFILL, RunType.DENOISE, RunType.COMMIT):
            raise RuntimeError(
                "Qwen3.5 Gated DeltaNet requires an explicit execution mode"
            )
        if context.state_slots is None:
            raise RuntimeError("Qwen3.5 Gated DeltaNet requires state_slots")
        lengths = (
            [hidden_states.shape[0]]
            if context.valid_lengths is None
            else [int(length) for length in context.valid_lengths.tolist()]
        )
        if sum(lengths) != hidden_states.shape[0]:
            raise ValueError("valid_lengths must sum to the flattened token count")
        outputs = []
        offset = 0
        for batch_index, length in enumerate(lengths):
            slot = int(context.state_slots[batch_index])
            persistent_recurrent = self.recurrent_pool[self.state_layer_idx, slot]
            persistent_conv = self.shortconv_pool[self.state_layer_idx, slot]
            result = self.run_sequence(
                hidden_states[offset : offset + length],
                recurrent_state=persistent_recurrent.clone(),
                shortconv_state=persistent_conv.clone(),
                read_mode=(
                    "block_end" if context.run_type is RunType.DENOISE else "causal"
                ),
            )
            if context.run_type in (RunType.PREFILL, RunType.COMMIT):
                persistent_recurrent.copy_(result.recurrent_state)
                persistent_conv.copy_(result.shortconv_state)
            outputs.append(result.output)
            offset += length
        return torch.cat(outputs, dim=0)


@dataclass(frozen=True)
class GatedDeltaSequenceResult:
    output: torch.Tensor
    recurrent_state: torch.Tensor
    shortconv_state: torch.Tensor


class Qwen3_5Attention(nn.Module):
    def __init__(self, config: Any, layer_idx: int, cache_layer_idx: int) -> None:
        super().__init__()
        tp_size, _ = get_je_tp()
        self.layer_idx = layer_idx
        self.cache_layer_idx = cache_layer_idx
        hidden = int(config.hidden_size)
        heads = int(config.num_attention_heads)
        kv_heads = int(config.num_key_value_heads)
        head_dim = int(config.head_dim)
        self.num_heads = heads // tp_size
        self.num_kv_heads = kv_heads // tp_size
        self.head_dim = head_dim
        self.q_proj = _configure_linear_source_shape(
            ColumnParallelLinear(hidden, 2 * heads * head_dim),
            (2 * heads * head_dim, hidden),
        )
        self.k_proj = _configure_linear_source_shape(
            ColumnParallelLinear(hidden, kv_heads * head_dim),
            (kv_heads * head_dim, hidden),
        )
        self.v_proj = _configure_linear_source_shape(
            ColumnParallelLinear(hidden, kv_heads * head_dim),
            (kv_heads * head_dim, hidden),
        )
        self.o_proj = _configure_linear_source_shape(
            RowParallelLinear(heads * head_dim, hidden),
            (hidden, heads * head_dim),
        )
        self.q_norm = Qwen3_5RMSNorm(head_dim, float(config.rms_norm_eps))
        self.k_norm = Qwen3_5RMSNorm(head_dim, float(config.rms_norm_eps))
        self.scale = head_dim**-0.5
        self.attn = Qwen35PagedAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=head_dim,
            scale=self.scale,
        )
        rope = (
            getattr(config, "rope_parameters", None)
            or getattr(config, "rope_scaling", None)
            or {}
        )
        self.rope_theta = float(rope.get("rope_theta", 10_000.0))
        self.rotary_dim = int(head_dim * float(rope.get("partial_rotary_factor", 1.0)))
        if self.rotary_dim % 2:
            raise ValueError("partial rotary dimension must be even")
        self.mrope_section = tuple(rope.get("mrope_section", (11, 11, 10)))

    def _rotary_frequencies(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 1:
            axes = position_ids.unsqueeze(0).expand(3, -1)
        elif position_ids.ndim == 2:
            axes = (
                position_ids[-3:]
                if position_ids.shape[0] >= 3
                else position_ids.expand(3, -1)
            )
        else:
            raise ValueError("position_ids must have rank one or two")
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0,
                    self.rotary_dim,
                    2,
                    dtype=torch.float32,
                    device=position_ids.device,
                )
                / self.rotary_dim
            )
        )
        frequencies = axes.float().unsqueeze(-1) * inv_freq
        selected = frequencies[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            stop = self.mrope_section[axis] * 3
            selected[:, offset:stop:3] = frequencies[axis, :, offset:stop:3]
        embedding = torch.cat((selected, selected), dim=-1)
        return embedding.cos().to(dtype), embedding.sin().to(dtype)

    @staticmethod
    def _rotate_half(values: torch.Tensor) -> torch.Tensor:
        first, second = values.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _apply_rope(
        self, query: torch.Tensor, key: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cosine, sine = self._rotary_frequencies(position_ids, query.dtype)
        cosine = cosine.unsqueeze(1)
        sine = sine.unsqueeze(1)
        query_rot, query_pass = (
            query[..., : self.rotary_dim],
            query[..., self.rotary_dim :],
        )
        key_rot, key_pass = key[..., : self.rotary_dim], key[..., self.rotary_dim :]
        query_rot = query_rot * cosine + self._rotate_half(query_rot) * sine
        key_rot = key_rot * cosine + self._rotate_half(key_rot) * sine
        return torch.cat((query_rot, query_pass), -1), torch.cat(
            (key_rot, key_pass), -1
        )

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        token_count = hidden_states.shape[0]
        projected = self.q_proj(hidden_states).view(
            token_count, self.num_heads, self.head_dim * 2
        )
        query, gate = projected.chunk(2, dim=-1)
        query = self.q_norm(query)
        key = self.k_norm(
            self.k_proj(hidden_states).view(
                token_count, self.num_kv_heads, self.head_dim
            )
        )
        value = self.v_proj(hidden_states).view(
            token_count, self.num_kv_heads, self.head_dim
        )
        context_positions = get_context().position_ids
        if context_positions is not None:
            position_ids = context_positions
        query, key = self._apply_rope(query, key, position_ids)
        output = self.attn(query, key, value).reshape(token_count, -1)
        output = output * torch.sigmoid(gate.reshape(token_count, -1))
        return self.o_proj(output)


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Any,
        layer_idx: int,
        *,
        state_layer_idx: int | None,
        cache_layer_idx: int | None,
    ) -> None:
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == LINEAR_ATTENTION:
            assert state_layer_idx is not None
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx, state_layer_idx)
        elif self.block_type == FULL_ATTENTION:
            assert cache_layer_idx is not None
            self.self_attn = Qwen3_5Attention(config, layer_idx, cache_layer_idx)
        else:
            raise ValueError(f"unsupported Qwen3.5 layer type {self.block_type!r}")
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.block_type == LINEAR_ATTENTION:
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(hidden_states, position_ids)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(hidden_states)


class Qwen3_5HybridTextModel(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        _set_source_shape(
            self.embed_tokens.weight, (config.vocab_size, config.hidden_size)
        )
        linear_index = 0
        full_index = 0
        layers = []
        for layer_idx, layer_type in enumerate(config.layer_types):
            layers.append(
                Qwen3_5DecoderLayer(
                    config,
                    layer_idx,
                    state_layer_idx=linear_index
                    if layer_type == LINEAR_ATTENTION
                    else None,
                    cache_layer_idx=full_index
                    if layer_type == FULL_ATTENTION
                    else None,
                )
            )
            linear_index += layer_type == LINEAR_ATTENTION
            full_index += layer_type == FULL_ATTENTION
        self.layers = nn.ModuleList(layers)
        self.norm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        hidden_states = (
            self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids)
        return self.norm(hidden_states)


class Qwen3_5HybridModel(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.language_model = Qwen3_5HybridTextModel(_text_config(config))
        vision_config = getattr(config, "vision_config", None)
        if vision_config is None:
            self.visual = None
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

            self.visual = Qwen3_5VisionModel(vision_config)

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.language_model.embed_tokens(input_ids)
        hidden_states = self._insert_visual_embeddings(input_ids, hidden_states)
        return self.language_model(
            None,
            position_ids,
            inputs_embeds=hidden_states,
        )

    def _insert_visual_embeddings(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        context = get_context()
        payloads = context.multimodal_payloads
        if not payloads or all(payload is None for payload in payloads):
            return hidden_states
        if context.run_type is not RunType.PREFILL:
            raise RuntimeError("visual inputs are accepted only during PREFILL")
        if self.visual is None:
            raise RuntimeError("Qwen3.5 multimodal input requires a vision tower")

        lengths = (
            [input_ids.numel()]
            if context.valid_lengths is None
            else [int(length) for length in context.valid_lengths.tolist()]
        )
        if len(payloads) != len(lengths):
            raise ValueError("multimodal payloads must align with PREFILL sequences")
        if sum(lengths) != input_ids.numel():
            raise ValueError("valid_lengths must sum to the flattened token count")

        records = []
        offset = 0
        modality_fields = (
            ("pixel_values", "image_grid_thw", int(self.config.image_token_id)),
            (
                "pixel_values_videos",
                "video_grid_thw",
                int(self.config.video_token_id),
            ),
        )
        merge_size = int(self.config.vision_config.spatial_merge_size)
        for length, payload in zip(lengths, payloads, strict=True):
            sequence_ids = input_ids[offset : offset + length]
            if payload is not None:
                for pixel_key, grid_key, token_id in modality_fields:
                    pixels = payload.get(pixel_key)
                    grid = payload.get(grid_key)
                    if (pixels is None) != (grid is None):
                        raise ValueError(
                            f"{pixel_key} and {grid_key} must be provided together"
                        )
                    if pixels is None:
                        continue
                    grid = torch.as_tensor(grid, dtype=torch.long)
                    expected_tokens = int(
                        (grid.prod(dim=-1) // (merge_size**2)).sum().item()
                    )
                    placeholder_indices = (
                        sequence_ids.eq(token_id).nonzero(as_tuple=False).flatten()
                        + offset
                    )
                    if placeholder_indices.numel() != expected_tokens:
                        raise ValueError(
                            f"{pixel_key} requires {expected_tokens} placeholder tokens, "
                            f"found {placeholder_indices.numel()}"
                        )
                    records.append((placeholder_indices, torch.as_tensor(pixels), grid))
            offset += length
        if not records:
            return hidden_states

        visual_dtype = self.visual.dtype
        visual_device = hidden_states.device
        pixel_values = torch.cat(
            [
                pixels.to(device=visual_device, dtype=visual_dtype)
                for _, pixels, _ in records
            ],
            dim=0,
        )
        grid_thw = torch.cat(
            [grid.to(device=visual_device) for _, _, grid in records],
            dim=0,
        )
        visual_output = self.visual(
            pixel_values,
            grid_thw=grid_thw,
            return_dict=True,
        )
        visual_features = visual_output.pooler_output.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        expected_features = sum(indices.numel() for indices, _, _ in records)
        if visual_features.shape != (expected_features, hidden_states.shape[-1]):
            raise ValueError(
                "vision output must match the placeholder count and text hidden size"
            )

        hidden_states = hidden_states.clone()
        feature_offset = 0
        for indices, _, _ in records:
            feature_count = indices.numel()
            hidden_states[indices] = visual_features[
                feature_offset : feature_offset + feature_count
            ]
            feature_offset += feature_count
        return hidden_states


class Qwen3_5HybridForConditionalGeneration(nn.Module):
    strict_qwen35_loading = True

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        text = _text_config(config)
        _validate_qwen35_tp(config, get_je_tp()[0])
        self.model = Qwen3_5HybridModel(config)
        self.lm_head = ParallelLMHead(text.vocab_size, text.hidden_size)
        _set_source_shape(self.lm_head.weight, (text.vocab_size, text.hidden_size))
        if bool(
            getattr(
                config,
                "tie_word_embeddings",
                getattr(text, "tie_word_embeddings", True),
            )
        ):
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

        checkpoint_dtype = getattr(text, "torch_dtype", torch.bfloat16)
        self.to(dtype=checkpoint_dtype)
        self._reset_empty_parameters()
        for layer in self.model.language_model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.A_log.data = layer.linear_attn.A_log.data.float()
                layer.linear_attn.norm.weight.data = (
                    layer.linear_attn.norm.weight.data.float()
                )

    def _reset_empty_parameters(self) -> None:
        for module in self.modules():
            weight = getattr(module, "weight", None)
            if isinstance(weight, nn.Parameter) and weight.ndim >= 2:
                nn.init.normal_(weight, mean=0.0, std=0.02)
        for layer in self.model.language_model.layers:
            if hasattr(layer, "linear_attn"):
                nn.init.zeros_(layer.linear_attn.A_log)
                nn.init.zeros_(layer.linear_attn.dt_bias)

    def bind_runtime_state(
        self,
        recurrent_state: torch.Tensor,
        shortconv_state: torch.Tensor,
        kv_cache: torch.Tensor,
    ) -> None:
        text = _text_config(self.config)
        tp_size, _ = get_je_tp()
        linear_layers = tuple(text.layer_types).count(LINEAR_ATTENTION)
        full_layers = tuple(text.layer_types).count(FULL_ATTENTION)
        slots = recurrent_state.shape[1] if recurrent_state.ndim == 5 else -1
        expected_recurrent = (
            linear_layers,
            slots,
            int(text.linear_num_value_heads) // tp_size,
            int(text.linear_key_head_dim),
            int(text.linear_value_head_dim),
        )
        expected_conv = (
            linear_layers,
            slots,
            (
                2 * int(text.linear_num_key_heads) * int(text.linear_key_head_dim)
                + int(text.linear_num_value_heads) * int(text.linear_value_head_dim)
            )
            // tp_size,
            int(text.linear_conv_kernel_dim),
        )
        if tuple(recurrent_state.shape) != expected_recurrent:
            raise ValueError(f"recurrent pool must have shape {expected_recurrent}")
        if tuple(shortconv_state.shape) != expected_conv:
            raise ValueError(f"ShortConv pool must have shape {expected_conv}")
        if recurrent_state.dtype is not torch.float32:
            raise ValueError("recurrent pool must use torch.float32")
        if shortconv_state.dtype is not torch.bfloat16:
            raise ValueError("ShortConv pool must use torch.bfloat16")
        if kv_cache.ndim != 6 or tuple(kv_cache.shape[:2]) != (2, full_layers):
            raise ValueError(
                "KV pool must have shape [2, full_layers, pages, page, heads, dim]"
            )
        if kv_cache.dtype is not torch.bfloat16:
            raise ValueError("KV pool must use torch.bfloat16")
        self._runtime_recurrent_state = recurrent_state
        self._runtime_shortconv_state = shortconv_state
        self._runtime_kv_cache = kv_cache
        for layer in self.model.language_model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.recurrent_pool = recurrent_state
                layer.linear_attn.shortconv_pool = shortconv_state
            else:
                cache_index = layer.self_attn.cache_layer_idx
                layer.self_attn.attn.k_cache = kv_cache[0, cache_index]
                layer.self_attn.attn.v_cache = kv_cache[1, cache_index]

    def reset_runtime_state_slots(self, state_slots: torch.Tensor) -> None:
        if not hasattr(self, "_runtime_recurrent_state"):
            raise RuntimeError("Qwen3.5 runtime state pools are not bound")
        slots = state_slots.to(
            device=self._runtime_recurrent_state.device, dtype=torch.long
        )
        with torch.no_grad():
            self._runtime_recurrent_state.index_fill_(1, slots, 0)
            self._runtime_shortconv_state.index_fill_(1, slots, 0)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.run_type is RunType.PREFILL:
            if context.state_slots is None:
                raise RuntimeError("Qwen3.5 PREFILL requires state_slots")
            self.reset_runtime_state_slots(context.state_slots)
        elif context.run_type is RunType.DENOISE and context.context_lens is not None:
            if context.state_slots is None:
                raise RuntimeError("Qwen3.5 DENOISE requires state_slots")
            # Empty prompts legitimately skip PREFILL. Their first (and only
            # pre-commit) prefix length is zero, so reset a recycled physical
            # slot before cloning it into DENOISE scratch.
            empty_prefix_slots = context.state_slots[context.context_lens == 0]
            self.reset_runtime_state_slots(empty_prefix_slots)
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


__all__ = [
    "Qwen35AllocationPlan",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5HybridForConditionalGeneration",
    "Qwen3_5RMSNorm",
    "plan_qwen35_allocations",
]
