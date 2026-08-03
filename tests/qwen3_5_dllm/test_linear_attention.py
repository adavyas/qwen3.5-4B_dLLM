from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

import models.qwen3_5_dllm.linear_attention as linear_attention
from models.qwen3_5_dllm.backends import LinearAttentionCapabilityError
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.mixers import (
    causal_shortconv_reference,
    flare_shortconv_reference,
    gated_delta_reference,
)
from models.qwen3_5_dllm.schedule import TwoStreamSchedule
from models.qwen3_5_dllm.shortconv import two_stream_shortconv


class _GatedNorm(nn.Module):
    def forward(self, values: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return values * torch.sigmoid(gate)


class _TinyGDN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        hidden_size = 6
        self.num_k_heads = 1
        self.num_v_heads = 2
        self.head_k_dim = 2
        self.head_v_dim = 2
        self.key_dim = 2
        self.value_dim = 4
        qkv_dim = 2 * self.key_dim + self.value_dim

        self.in_proj_qkv = nn.Linear(hidden_size, qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.A_log = nn.Parameter(torch.full((self.num_v_heads,), -0.4))
        self.dt_bias = nn.Parameter(torch.full((self.num_v_heads,), 0.2))
        self.conv1d = nn.Conv1d(
            qkv_dim,
            qkv_dim,
            kernel_size=4,
            groups=qkv_dim,
        )
        self.norm = _GatedNorm()
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)


def _layout(*, block_size: int = 2) -> DiffusionBatchLayout:
    return DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0]],
            dtype=torch.bool,
        ),
        noisy_attention_mask=torch.tensor(
            [[1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool
        ),
        loss_mask=torch.tensor(
            [[1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool
        ),
        modality_mask=torch.zeros(2, 8, dtype=torch.bool),
        document_ids=torch.tensor(
            [[0, 0, 0, 0, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2, -1, -1]],
            dtype=torch.long,
        ),
        response_start=torch.tensor([4, 2]),
        block_size=block_size,
    )


def _project(module: _TinyGDN, hidden: torch.Tensor):
    batch_size, length, _ = hidden.shape
    qkv = module.in_proj_qkv(hidden)
    z = module.in_proj_z(hidden).reshape(
        batch_size, length, module.num_v_heads, module.head_v_dim
    )
    beta = module.in_proj_b(hidden).sigmoid()
    decay = -module.A_log.float().exp() * torch.nn.functional.softplus(
        module.in_proj_a(hidden).float() + module.dt_bias
    )
    return qkv, z, beta, decay


def _split(module: _TinyGDN, qkv: torch.Tensor):
    batch_size, length, _ = qkv.shape
    query, key, value = torch.split(
        qkv, (module.key_dim, module.key_dim, module.value_dim), dim=-1
    )
    query = query.reshape(
        batch_size, length, module.num_k_heads, module.head_k_dim
    )
    key = key.reshape(batch_size, length, module.num_k_heads, module.head_k_dim)
    value = value.reshape(
        batch_size, length, module.num_v_heads, module.head_v_dim
    )
    repetitions = module.num_v_heads // module.num_k_heads
    return (
        query.repeat_interleave(repetitions, dim=2),
        key.repeat_interleave(repetitions, dim=2),
        value,
    )


def _finish(module: _TinyGDN, core: torch.Tensor, z: torch.Tensor):
    batch_size, length = core.shape[:2]
    normalized = module.norm(
        core.reshape(-1, module.head_v_dim),
        z.reshape(-1, module.head_v_dim),
    )
    return module.out_proj(normalized.reshape(batch_size, length, module.value_dim))


def _document_spans(layout: DiffusionBatchLayout, row: int):
    valid_length = int(layout.clean_attention_mask[row].sum())
    ids = layout.document_ids[row, :valid_length]
    starts = [0]
    starts.extend(
        index for index in range(1, valid_length) if ids[index] != ids[index - 1]
    )
    return tuple(zip(starts, starts[1:] + [valid_length], strict=True))


def _eager_oracle(
    module: _TinyGDN,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    layout: DiffusionBatchLayout,
):
    clean_qkv, clean_z, clean_beta, clean_decay = _project(module, clean_hidden)
    clean_core = clean_hidden.new_zeros(
        *clean_hidden.shape[:2], module.num_v_heads, module.head_v_dim
    )
    states: dict[tuple[int, int], torch.Tensor] = {}

    for row, blocks in enumerate(layout.blocks):
        starts = {block.clean_start for block in blocks}
        for document_start, document_end in _document_spans(layout, row):
            convolved = causal_shortconv_reference(
                clean_qkv[row : row + 1, document_start:document_end],
                module.conv1d.weight,
                module.conv1d.bias,
            )
            query, key, value = _split(module, convolved)
            cursor = document_start
            state = None
            boundaries = sorted(
                start for start in starts if document_start <= start < document_end
            )
            for boundary in (*boundaries, document_end):
                if boundary > cursor:
                    local = slice(cursor - document_start, boundary - document_start)
                    output, state = gated_delta_reference(
                        state,
                        query[:, local],
                        key[:, local],
                        value[:, local],
                        clean_decay[row : row + 1, cursor:boundary],
                        clean_beta[row : row + 1, cursor:boundary],
                        read_mode="causal",
                    )
                    clean_core[row : row + 1, cursor:boundary] = output
                    cursor = boundary
                if boundary != document_end:
                    if state is None:
                        state = clean_hidden.new_zeros(
                            1,
                            module.num_v_heads,
                            module.head_k_dim,
                            module.head_v_dim,
                            dtype=torch.float32,
                        )
                    states[(row, boundary)] = state

    noisy_qkv, noisy_z, noisy_beta, noisy_decay = _project(module, noisy_hidden)
    noisy_core = noisy_hidden.new_zeros(
        *noisy_hidden.shape[:2], module.num_v_heads, module.head_v_dim
    )
    for blocks in layout.blocks:
        for block in blocks:
            document_start, document_end = next(
                span
                for span in _document_spans(layout, block.sample_index)
                if span[0] <= block.clean_start < span[1]
            )
            convolved = flare_shortconv_reference(
                clean_qkv[
                    block.sample_index : block.sample_index + 1,
                    document_start:document_end,
                ],
                noisy_qkv[
                    block.sample_index : block.sample_index + 1,
                    block.noisy_start:block.noisy_end,
                ],
                clean_start=block.clean_start - document_start,
                weight=module.conv1d.weight,
                bias=module.conv1d.bias,
            )
            query, key, value = _split(module, convolved)
            block_slice = slice(block.noisy_start, block.noisy_end)
            output, _ = gated_delta_reference(
                states[(block.sample_index, block.clean_start)],
                query,
                key,
                value,
                noisy_decay[block.sample_index : block.sample_index + 1, block_slice],
                noisy_beta[block.sample_index : block.sample_index + 1, block_slice],
                read_mode="block_end",
            )
            noisy_core[block.sample_index : block.sample_index + 1, block_slice] = output

    return _finish(module, clean_core, clean_z), _finish(module, noisy_core, noisy_z)


def _inputs():
    torch.manual_seed(901)
    return (
        torch.randn(2, 8, 6, dtype=torch.float64, requires_grad=True),
        torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True),
    )


def test_reference_matches_independent_eager_outputs_and_gradients():
    torch.manual_seed(900)
    expected_module = _TinyGDN().double()
    actual_module = deepcopy(expected_module)
    expected_clean, expected_noisy = _inputs()
    actual_clean = expected_clean.detach().clone().requires_grad_()
    actual_noisy = expected_noisy.detach().clone().requires_grad_()
    layout = _layout()
    schedule = TwoStreamSchedule.from_layout(layout)

    expected = _eager_oracle(
        expected_module, expected_clean, expected_noisy, layout
    )
    actual = linear_attention.run_linear_attention(
        actual_module,
        actual_clean,
        actual_noisy,
        schedule,
        backend="reference",
    )
    for actual_stream, expected_stream in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_stream, expected_stream)

    weights = (
        torch.randn_like(expected[0]),
        torch.randn_like(expected[1]),
    )
    sum((stream * weight).sum() for stream, weight in zip(expected, weights)).backward()
    sum((stream * weight).sum() for stream, weight in zip(actual, weights)).backward()
    torch.testing.assert_close(actual_clean.grad, expected_clean.grad)
    torch.testing.assert_close(actual_noisy.grad, expected_noisy.grad)
    for actual_parameter, expected_parameter in zip(
        actual_module.parameters(), expected_module.parameters(), strict=True
    ):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad)


def test_reference_model_path_uses_flattened_two_stream_shortconv():
    module = _TinyGDN().double()
    clean, noisy = _inputs()
    schedule = TwoStreamSchedule.from_layout(_layout())

    with patch.object(
        linear_attention,
        "two_stream_shortconv",
        wraps=two_stream_shortconv,
    ) as shortconv:
        linear_attention.run_linear_attention(
            module, clean, noisy, schedule, backend="reference"
        )

    shortconv.assert_called_once()
    args = shortconv.call_args.args
    assert args[0].shape == (schedule.clean_gather_index.numel(), 8)
    assert args[1].shape == (schedule.noisy_gather_index.numel(), 8)
    assert args[2] is module.conv1d.weight
    assert args[3] is module.conv1d.bias
    assert args[4] is schedule
    assert shortconv.call_args.kwargs == {"backend": "reference"}


def test_reference_recurrence_does_not_own_shortconv_math():
    source = Path(linear_attention.__file__).read_text()

    assert "causal_shortconv_reference" not in source
    assert "flare_shortconv_reference" not in source


def test_chunked_operator_is_local_and_keeps_gva_heads_native():
    module = _TinyGDN()
    clean = torch.randn(2, 8, 6)
    noisy = torch.randn(2, 4, 6)
    schedule = TwoStreamSchedule.from_layout(_layout())
    captured = {}

    def shortconv(clean_qkv, noisy_qkv, *_args, **_kwargs):
        return clean_qkv, noisy_qkv

    def core(*args):
        captured["args"] = args
        clean_value = args[2]
        noisy_value = args[7]
        return torch.zeros_like(clean_value), torch.zeros_like(noisy_value)

    with (
        patch.object(linear_attention, "two_stream_shortconv", shortconv),
        patch.object(linear_attention, "chunked_two_stream_gated_delta", core),
    ):
        clean_output, noisy_output = linear_attention.run_linear_attention(
            module,
            clean,
            noisy,
            schedule,
            backend="chunked",
        )

    arguments = captured["args"]
    assert arguments[0].shape[2] == module.num_k_heads
    assert arguments[1].shape[2] == module.num_k_heads
    assert arguments[2].shape[2] == module.num_v_heads
    assert arguments[5].shape[2] == module.num_k_heads
    assert arguments[6].shape[2] == module.num_k_heads
    assert arguments[7].shape[2] == module.num_v_heads
    assert all(tensor.is_contiguous() for tensor in arguments[:10])
    assert arguments[10] is schedule
    assert clean_output.shape == clean.shape
    assert noisy_output.shape == noisy.shape
    assert "chunked_linear_attention" not in Path(linear_attention.__file__).read_text()


def test_fused_operator_uses_fused_shortconv_and_keeps_gva_heads_native():
    module = _TinyGDN()
    clean = torch.randn(2, 8, 6)
    noisy = torch.randn(2, 4, 6)
    schedule = TwoStreamSchedule.from_layout(_layout())
    captured = {}

    def shortconv(clean_qkv, noisy_qkv, *_args, **kwargs):
        captured["shortconv_backend"] = kwargs["backend"]
        return clean_qkv, noisy_qkv

    def core(*args):
        captured["args"] = args
        return torch.zeros_like(args[2]), torch.zeros_like(args[7])

    with (
        patch.object(linear_attention, "two_stream_shortconv", shortconv),
        patch(
            "models.qwen3_5_dllm.fused_gated_delta.fused_two_stream_gated_delta",
            core,
        ),
    ):
        clean_output, noisy_output = linear_attention.run_linear_attention(
            module,
            clean,
            noisy,
            schedule,
            backend="fused",
        )

    arguments = captured["args"]
    assert captured["shortconv_backend"] == "fused"
    assert arguments[0].shape[2] == module.num_k_heads
    assert arguments[1].shape[2] == module.num_k_heads
    assert arguments[2].shape[2] == module.num_v_heads
    assert arguments[5].shape[2] == module.num_k_heads
    assert arguments[6].shape[2] == module.num_k_heads
    assert arguments[7].shape[2] == module.num_v_heads
    assert all(tensor.is_contiguous() for tensor in arguments[:10])
    assert arguments[10] is schedule
    assert clean_output.shape == clean.shape
    assert noisy_output.shape == noisy.shape
    assert "fused_linear_attention" not in Path(linear_attention.__file__).read_text()


def test_reference_matches_eager_for_document_boundary_partial_blocks():
    torch.manual_seed(904)
    expected_module = _TinyGDN().double()
    actual_module = deepcopy(expected_module)
    expected_clean = torch.randn(1, 8, 6, dtype=torch.float64)
    expected_noisy = torch.randn(1, 5, 6, dtype=torch.float64)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool
        ),
        noisy_attention_mask=torch.ones(1, 5, dtype=torch.bool),
        loss_mask=torch.ones(1, 5, dtype=torch.bool),
        modality_mask=torch.zeros(1, 8, dtype=torch.bool),
        document_ids=torch.tensor(
            [[10, 10, 10, 10, 20, 20, 20, -1]], dtype=torch.long
        ),
        response_start=2,
        block_size=4,
    )
    schedule = TwoStreamSchedule.from_layout(
        layout,
        enforce_production_constraints=False,
    )

    expected = _eager_oracle(
        expected_module,
        expected_clean,
        expected_noisy,
        layout,
    )
    actual = linear_attention.run_linear_attention(
        actual_module,
        expected_clean,
        expected_noisy,
        schedule,
        backend="reference",
    )

    for actual_stream, expected_stream in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_stream, expected_stream)


def test_production_backend_rejects_a_reference_only_schedule():
    module = _TinyGDN()
    clean = torch.randn(1, 8, 6)
    noisy = torch.randn(1, 5, 6)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool
        ),
        noisy_attention_mask=torch.ones(1, 5, dtype=torch.bool),
        loss_mask=torch.ones(1, 5, dtype=torch.bool),
        modality_mask=torch.zeros(1, 8, dtype=torch.bool),
        document_ids=torch.tensor(
            [[10, 10, 10, 10, 20, 20, 20, -1]], dtype=torch.long
        ),
        response_start=2,
        block_size=4,
    )
    schedule = TwoStreamSchedule.from_layout(
        layout,
        enforce_production_constraints=False,
    )

    with pytest.raises(
        LinearAttentionCapabilityError,
        match="validated production constraints",
    ):
        linear_attention.run_linear_attention(
            module,
            clean,
            noisy,
            schedule,
            backend="fused",
        )


def test_reference_preserves_block_visibility_rules():
    torch.manual_seed(902)
    module = _TinyGDN().double().eval()
    clean = torch.randn(1, 6, 6, dtype=torch.float64)
    noisy = torch.randn(1, 4, 6, dtype=torch.float64)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(1, 6, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        loss_mask=torch.ones(1, 4, dtype=torch.bool),
        modality_mask=torch.zeros(1, 6, dtype=torch.bool),
        response_start=2,
        block_size=2,
    )
    schedule = TwoStreamSchedule.from_layout(layout)

    _, before = linear_attention.run_linear_attention(
        module, clean, noisy, schedule, backend="reference"
    )
    same_block_change = noisy.clone()
    same_block_change[:, 1] += 1.5
    _, same_block = linear_attention.run_linear_attention(
        module, clean, same_block_change, schedule, backend="reference"
    )
    later_block_change = noisy.clone()
    later_block_change[:, 2:] -= 2.0
    _, later_block = linear_attention.run_linear_attention(
        module, clean, later_block_change, schedule, backend="reference"
    )

    assert not torch.allclose(before[:, 0], same_block[:, 0])
    torch.testing.assert_close(before[:, :2], later_block[:, :2], rtol=0, atol=0)


def test_noisy_loss_reaches_every_clean_projection_path():
    torch.manual_seed(903)
    module = _TinyGDN().double()
    clean = torch.randn(1, 6, 6, dtype=torch.float64, requires_grad=True)
    noisy = torch.randn(1, 4, 6, dtype=torch.float64, requires_grad=True)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(1, 6, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        loss_mask=torch.ones(1, 4, dtype=torch.bool),
        modality_mask=torch.zeros(1, 6, dtype=torch.bool),
        response_start=2,
        block_size=2,
    )
    schedule = TwoStreamSchedule.from_layout(layout)
    retained: dict[str, torch.Tensor] = {}

    def retain(name):
        def hook(_module, _args, output):
            if name not in retained:
                output.retain_grad()
                retained[name] = output

        return hook

    handles = [
        module.in_proj_qkv.register_forward_hook(retain("qkv")),
        module.in_proj_b.register_forward_hook(retain("beta")),
        module.in_proj_a.register_forward_hook(retain("decay")),
    ]
    try:
        _, noisy_output = linear_attention.run_linear_attention(
            module, clean, noisy, schedule, backend="reference"
        )
        noisy_output.square().mean().backward()
    finally:
        for handle in handles:
            handle.remove()

    qkv_gradient = retained["qkv"].grad
    assert qkv_gradient is not None
    query_end = module.key_dim
    key_end = 2 * module.key_dim
    assert torch.count_nonzero(qkv_gradient[..., :query_end]) > 0
    assert torch.count_nonzero(qkv_gradient[..., query_end:key_end]) > 0
    assert torch.count_nonzero(qkv_gradient[..., key_end:]) > 0
    assert torch.count_nonzero(retained["beta"].grad) > 0
    assert torch.count_nonzero(retained["decay"].grad) > 0


def _production_dispatch_inputs():
    module = _TinyGDN()
    clean = torch.randn(1, 6, 6)
    noisy = torch.randn(1, 4, 6)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(1, 6, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        loss_mask=torch.ones(1, 4, dtype=torch.bool),
        modality_mask=torch.zeros(1, 6, dtype=torch.bool),
        response_start=2,
        block_size=2,
    )
    schedule = TwoStreamSchedule.from_layout(layout)
    return module, clean, noisy, schedule


def test_dispatch_calls_the_chunked_operator():
    module, clean, noisy, schedule = _production_dispatch_inputs()
    sentinel = (torch.tensor(1.0), torch.tensor(2.0))

    with patch.object(
        linear_attention,
        "_chunked_two_stream_linear_attention",
        return_value=sentinel,
    ) as operator:
        actual = linear_attention.run_linear_attention(
            module, clean, noisy, schedule, backend="chunked"
        )

    assert actual is sentinel
    operator.assert_called_once_with(module, clean, noisy, schedule)


def test_dispatch_lazily_loads_the_fused_operator():
    module, clean, noisy, schedule = _production_dispatch_inputs()
    sentinel = (torch.tensor(1.0), torch.tensor(2.0))

    with patch.object(
        linear_attention,
        "_load_fused_operator",
        return_value=lambda *args: sentinel,
    ) as loader:
        actual = linear_attention.run_linear_attention(
            module, clean, noisy, schedule, backend="fused"
        )

    assert actual is sentinel
    loader.assert_called_once_with()


def test_operator_rejects_an_unresolved_backend():
    module = _TinyGDN()
    clean = torch.randn(1, 6, 6)
    noisy = torch.randn(1, 4, 6)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(1, 6, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        loss_mask=torch.ones(1, 4, dtype=torch.bool),
        modality_mask=torch.zeros(1, 6, dtype=torch.bool),
        response_start=2,
        block_size=2,
    )
    schedule = TwoStreamSchedule.from_layout(layout)

    with pytest.raises(ValueError, match="resolved.*backend"):
        linear_attention.run_linear_attention(
            module, clean, noisy, schedule, backend="auto"
        )
