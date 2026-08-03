from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .backends import (
    LinearAttentionCapabilityError,
    ResolvedLinearAttentionBackend,
)
from .chunked_gated_delta import chunked_two_stream_gated_delta
from .mixers import gated_delta_reference
from .schedule import TwoStreamSchedule
from .shortconv import two_stream_shortconv


LinearAttentionOperator = Callable[
    [object, torch.Tensor, torch.Tensor, TwoStreamSchedule],
    tuple[torch.Tensor, torch.Tensor],
]
GatedDeltaOperator = Callable[..., tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True, slots=True)
class _ProjectedStream:
    flat_qkv: torch.Tensor
    gate: torch.Tensor
    flat_beta: torch.Tensor
    flat_decay: torch.Tensor


def run_linear_attention(
    module,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    schedule: TwoStreamSchedule,
    *,
    backend: ResolvedLinearAttentionBackend,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one Qwen GDN layer over the clean and noisy streams."""
    if backend not in ("reference", "chunked", "fused"):
        raise ValueError(
            "run_linear_attention requires a resolved backend: "
            "'reference', 'chunked', or 'fused'"
        )
    if backend != "reference" and not schedule.production_constraints_validated:
        raise LinearAttentionCapabilityError(
            "production linear-attention backends require a "
            "schedule with validated production constraints"
        )
    if backend == "reference":
        operator = _reference_two_stream_linear_attention
    elif backend == "chunked":
        operator = _chunked_two_stream_linear_attention
    elif backend == "fused":
        operator = _load_fused_operator()
    return operator(module, clean_hidden, noisy_hidden, schedule)


def _load_fused_operator() -> LinearAttentionOperator:
    return _fused_two_stream_linear_attention


def _fused_two_stream_linear_attention(
    module,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    schedule: TwoStreamSchedule,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .fused_gated_delta import fused_two_stream_gated_delta

    return _production_two_stream_linear_attention(
        module,
        clean_hidden,
        noisy_hidden,
        schedule,
        backend="fused",
        gated_delta=fused_two_stream_gated_delta,
    )


def _chunked_two_stream_linear_attention(
    module,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    schedule: TwoStreamSchedule,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _production_two_stream_linear_attention(
        module,
        clean_hidden,
        noisy_hidden,
        schedule,
        backend="chunked",
        gated_delta=chunked_two_stream_gated_delta,
    )


def _production_two_stream_linear_attention(
    module,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    schedule: TwoStreamSchedule,
    *,
    backend: ResolvedLinearAttentionBackend,
    gated_delta: GatedDeltaOperator,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean = _project_stream(module, clean_hidden, schedule.gather_clean)
    noisy = _project_stream(module, noisy_hidden, schedule.gather_noisy)
    clean_qkv, noisy_qkv = two_stream_shortconv(
        clean.flat_qkv,
        noisy.flat_qkv,
        module.conv1d.weight,
        module.conv1d.bias,
        schedule,
        backend=backend,
    )
    clean_query, clean_key, clean_value = _split_native_linear_qkv(
        module,
        clean_qkv[None],
    )
    noisy_query, noisy_key, noisy_value = _split_native_linear_qkv(
        module,
        noisy_qkv[None],
    )
    clean_core, noisy_core = gated_delta(
        clean_query,
        clean_key,
        clean_value,
        clean.flat_decay[None].contiguous(),
        clean.flat_beta[None].contiguous(),
        noisy_query,
        noisy_key,
        noisy_value,
        noisy.flat_decay[None].contiguous(),
        noisy.flat_beta[None].contiguous(),
        schedule,
    )
    clean_core = schedule.scatter_clean(clean_core[0])
    noisy_core = schedule.scatter_noisy(noisy_core[0])
    return (
        _finish_linear_attention(module, clean_core, clean.gate),
        _finish_linear_attention(module, noisy_core, noisy.gate),
    )


def _reference_two_stream_linear_attention(
    module,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    schedule: TwoStreamSchedule,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean = _project_stream(
        module,
        clean_hidden,
        schedule.gather_clean,
    )
    noisy = _project_stream(
        module,
        noisy_hidden,
        schedule.gather_noisy,
    )
    convolved_clean_qkv, convolved_noisy_qkv = two_stream_shortconv(
        clean.flat_qkv,
        noisy.flat_qkv,
        module.conv1d.weight,
        module.conv1d.bias,
        schedule,
        backend="reference",
    )

    flat_clean_core = clean_hidden.new_zeros(
        convolved_clean_qkv.shape[0],
        module.num_v_heads,
        module.head_v_dim,
    )
    boundary_states = _run_reference_clean_stream(
        module,
        convolved_clean_qkv,
        clean.flat_beta,
        clean.flat_decay,
        flat_clean_core,
        schedule,
    )

    flat_noisy_core = noisy_hidden.new_zeros(
        convolved_noisy_qkv.shape[0],
        module.num_v_heads,
        module.head_v_dim,
    )
    _run_reference_noisy_stream(
        module,
        convolved_noisy_qkv,
        noisy.flat_beta,
        noisy.flat_decay,
        flat_noisy_core,
        boundary_states,
        schedule,
    )

    clean_core = schedule.scatter_clean(flat_clean_core)
    noisy_core = schedule.scatter_noisy(flat_noisy_core)
    return (
        _finish_linear_attention(module, clean_core, clean.gate),
        _finish_linear_attention(module, noisy_core, noisy.gate),
    )


def _run_reference_clean_stream(
    module,
    convolved_qkv: torch.Tensor,
    flat_beta: torch.Tensor,
    flat_decay: torch.Tensor,
    flat_core: torch.Tensor,
    schedule: TwoStreamSchedule,
) -> tuple[torch.Tensor, ...]:
    document_offsets = schedule.document_clean_offsets.tolist()
    document_lengths = schedule.document_lengths.tolist()
    block_seeds = schedule.block_clean_seed_offsets.tolist()
    block_documents = schedule.block_document_index.tolist()
    boundary_states: list[torch.Tensor | None] = [None] * len(block_seeds)

    for document, (document_offset, document_length) in enumerate(
        zip(document_offsets, document_lengths, strict=True)
    ):
        document_end = document_offset + document_length
        query, key, value = _split_reference_linear_qkv(
            module,
            convolved_qkv[None, document_offset:document_end],
        )
        document_blocks = [
            block
            for block, block_document in enumerate(block_documents)
            if block_document == document
        ]
        blocks_at_seed = {block_seeds[block]: block for block in document_blocks}
        boundaries = sorted(blocks_at_seed)
        cursor = document_offset
        state: torch.Tensor | None = None

        for boundary in (*boundaries, document_end):
            if boundary > cursor:
                local_start = cursor - document_offset
                local_end = boundary - document_offset
                output, state = gated_delta_reference(
                    state,
                    query[:, local_start:local_end],
                    key[:, local_start:local_end],
                    value[:, local_start:local_end],
                    flat_decay[None, cursor:boundary],
                    flat_beta[None, cursor:boundary],
                    read_mode="causal",
                )
                flat_core[cursor:boundary] = output[0]
                cursor = boundary
            if boundary != document_end:
                if state is None:
                    state = _empty_state(module, convolved_qkv)
                boundary_states[blocks_at_seed[boundary]] = state

    if any(state is None for state in boundary_states):
        raise ValueError("every noisy block must have a clean boundary state")
    return tuple(state for state in boundary_states if state is not None)


def _run_reference_noisy_stream(
    module,
    convolved_qkv: torch.Tensor,
    flat_beta: torch.Tensor,
    flat_decay: torch.Tensor,
    flat_core: torch.Tensor,
    boundary_states: tuple[torch.Tensor, ...],
    schedule: TwoStreamSchedule,
) -> None:
    noisy_offsets = schedule.block_noisy_offsets.tolist()
    block_lengths = schedule.block_lengths.tolist()

    for block, (noisy_offset, block_length) in enumerate(
        zip(noisy_offsets, block_lengths, strict=True)
    ):
        noisy_end = noisy_offset + block_length
        query, key, value = _split_reference_linear_qkv(
            module,
            convolved_qkv[None, noisy_offset:noisy_end],
        )
        output, _ = gated_delta_reference(
            boundary_states[block],
            query,
            key,
            value,
            flat_decay[None, noisy_offset:noisy_end],
            flat_beta[None, noisy_offset:noisy_end],
            read_mode="block_end",
        )
        flat_core[noisy_offset:noisy_end] = output[0]


def _project_stream(
    module,
    hidden: torch.Tensor,
    gather: Callable[[torch.Tensor], torch.Tensor],
) -> _ProjectedStream:
    qkv, gate, beta, decay = _linear_projections(module, hidden)
    return _ProjectedStream(
        flat_qkv=gather(qkv),
        gate=gate,
        flat_beta=gather(beta),
        flat_decay=gather(decay),
    )


def _linear_projections(
    module,
    hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, sequence_length, _ = hidden.shape
    qkv = module.in_proj_qkv(hidden)
    gate = module.in_proj_z(hidden).reshape(
        batch_size,
        sequence_length,
        module.num_v_heads,
        module.head_v_dim,
    )
    beta = module.in_proj_b(hidden).sigmoid()
    log_decay = -module.A_log.float().exp() * F.softplus(
        module.in_proj_a(hidden).float() + module.dt_bias
    )
    return qkv, gate, beta, log_decay


def _split_native_linear_qkv(
    module,
    convolved_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query, key, value = _reshape_linear_qkv(module, convolved_qkv)
    return query.contiguous(), key.contiguous(), value.contiguous()


def _split_reference_linear_qkv(
    module,
    convolved_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query, key, value = _reshape_linear_qkv(module, convolved_qkv)
    repetitions = module.num_v_heads // module.num_k_heads
    if repetitions > 1:
        query = query.repeat_interleave(repetitions, dim=2)
        key = key.repeat_interleave(repetitions, dim=2)
    return query, key, value


def _reshape_linear_qkv(
    module,
    convolved_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, sequence_length, _ = convolved_qkv.shape
    query, key, value = torch.split(
        convolved_qkv,
        (module.key_dim, module.key_dim, module.value_dim),
        dim=-1,
    )
    query = query.reshape(
        batch_size,
        sequence_length,
        module.num_k_heads,
        module.head_k_dim,
    )
    key = key.reshape(
        batch_size,
        sequence_length,
        module.num_k_heads,
        module.head_k_dim,
    )
    value = value.reshape(
        batch_size,
        sequence_length,
        module.num_v_heads,
        module.head_v_dim,
    )
    return query, key, value


def _finish_linear_attention(
    module,
    core_output: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    batch_size, sequence_length = core_output.shape[:2]
    core_output = module.norm(
        core_output.reshape(-1, module.head_v_dim),
        gate.reshape(-1, module.head_v_dim),
    )
    core_output = core_output.reshape(batch_size, sequence_length, module.value_dim)
    return module.out_proj(core_output)


def _empty_state(module, reference: torch.Tensor) -> torch.Tensor:
    return reference.new_zeros(
        1,
        module.num_v_heads,
        module.head_k_dim,
        module.head_v_dim,
        dtype=torch.float32,
    )


__all__ = ["run_linear_attention"]
