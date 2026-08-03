from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

import models.qwen3_5_dllm.kernels.shortconv as shortconv_kernels
import models.qwen3_5_dllm.shortconv as shortconv
from models.qwen3_5_dllm.backends import LinearAttentionCapabilityError
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.mixers import (
    causal_shortconv_reference,
    flare_shortconv_reference,
)
from models.qwen3_5_dllm.schedule import TwoStreamSchedule
from models.qwen3_5_dllm.shortconv import two_stream_shortconv


def _function_sources(module) -> dict[str, str]:
    source = Path(module.__file__).read_text()
    tree = ast.parse(source)
    return {
        node.name: ast.get_source_segment(source, node) or ""
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _layout(*, conv_width: int = 4, noisy: bool = True) -> TwoStreamSchedule:
    clean_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    noisy_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    response_start = [4, 4]
    if not noisy:
        noisy_mask = torch.zeros(2, 0, dtype=torch.bool)
        response_start = [9, 6]
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_mask,
        noisy_attention_mask=noisy_mask,
        loss_mask=noisy_mask,
        modality_mask=torch.zeros_like(clean_mask),
        document_ids=torch.tensor(
            [
                [0, 0, 0, 0, 1, 1, 1, 1, 1, -1],
                [2, 2, 2, 2, 2, 2, -1, -1, -1, -1],
            ]
        ),
        response_start=response_start,
        block_size=4,
    )
    return TwoStreamSchedule.from_layout(layout, conv_width=conv_width)


def _parameters(width: int, *, bias: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    generator = torch.Generator().manual_seed(100 + width + bias)
    weight = torch.randn(3, 1, width, generator=generator, dtype=torch.float64)
    weight.requires_grad_()
    if not bias:
        return weight, None
    value = torch.randn(3, generator=generator, dtype=torch.float64)
    return weight, value.requires_grad_()


def _inputs(schedule: TwoStreamSchedule) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(200)
    clean_padded = torch.randn(
        *schedule.clean_shape, 3, generator=generator, dtype=torch.float64
    )
    noisy_padded = torch.randn(
        *schedule.noisy_shape, 3, generator=generator, dtype=torch.float64
    )
    clean_padded[~schedule.clean_valid] = 10_000
    noisy_padded[~schedule.noisy_valid] = -10_000
    return (
        schedule.gather_clean(clean_padded).requires_grad_(),
        schedule.gather_noisy(noisy_padded).requires_grad_(),
    )


def _raw_causal(
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    width = weight.shape[-1]
    values = F.pad(values.transpose(1, 2), (width - 1, 0))
    return F.conv1d(values, weight, bias, groups=weight.shape[0]).transpose(1, 2)


def _raw_flare(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    *,
    clean_start: int,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    history = clean[:, max(0, clean_start - weight.shape[-1] + 1) : clean_start]
    missing = weight.shape[-1] - 1 - history.shape[1]
    if missing:
        history = torch.cat(
            (clean.new_zeros(clean.shape[0], missing, clean.shape[2]), history), dim=1
        )
    values = torch.cat((history, noisy), dim=1)
    return F.conv1d(
        values.transpose(1, 2), weight, bias, groups=weight.shape[0]
    ).transpose(1, 2)


def _oracle(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    schedule: TwoStreamSchedule,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_padded = schedule.scatter_clean(clean)
    noisy_padded = schedule.scatter_noisy(noisy)
    clean_output = torch.zeros_like(clean_padded)
    noisy_output = torch.zeros_like(noisy_padded)

    for row, start, length in zip(
        schedule.document_row_index.tolist(),
        schedule.document_padded_starts.tolist(),
        schedule.document_lengths.tolist(),
        strict=True,
    ):
        values = clean_padded[row : row + 1, start : start + length]
        if activation is None:
            output = _raw_causal(values, weight, bias)
        else:
            output = causal_shortconv_reference(values, weight, bias)
        clean_output[row : row + 1, start : start + length] = output

    for noisy_start, clean_start, length, document in zip(
        schedule.block_noisy_offsets.tolist(),
        schedule.block_clean_seed_offsets.tolist(),
        schedule.block_lengths.tolist(),
        schedule.block_document_index.tolist(),
        strict=True,
    ):
        row = schedule.document_row_index[document].item()
        document_start = schedule.document_padded_starts[document].item()
        document_length = schedule.document_lengths[document].item()
        clean_values = clean_padded[
            row : row + 1, document_start : document_start + document_length
        ]
        noisy_row_start = (
            int(schedule.noisy_gather_index[noisy_start]) % schedule.noisy_shape[1]
        )
        noisy_values = noisy_padded[
            row : row + 1, noisy_row_start : noisy_row_start + length
        ]
        local_clean_start = clean_start - int(schedule.document_clean_offsets[document])
        if activation is None:
            output = _raw_flare(
                clean_values,
                noisy_values,
                clean_start=local_clean_start,
                weight=weight,
                bias=bias,
            )
        else:
            output = flare_shortconv_reference(
                clean_values,
                noisy_values,
                clean_start=local_clean_start,
                weight=weight,
                bias=bias,
            )
        noisy_output[row : row + 1, noisy_row_start : noisy_row_start + length] = output

    return schedule.gather_clean(clean_output), schedule.gather_noisy(noisy_output)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("activation", [None, "silu", "swish"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_reference_matches_document_and_block_oracles_with_vjp(
    width: int,
    activation: str | None,
    with_bias: bool,
):
    schedule = _layout(conv_width=width)
    clean, noisy = _inputs(schedule)
    actual_clean = clean.detach().clone().requires_grad_()
    actual_noisy = noisy.detach().clone().requires_grad_()
    expected_weight, expected_bias = _parameters(width, bias=with_bias)
    actual_weight = expected_weight.detach().clone().requires_grad_()
    actual_bias = (
        None
        if expected_bias is None
        else expected_bias.detach().clone().requires_grad_()
    )

    expected = _oracle(
        clean,
        noisy,
        expected_weight,
        expected_bias,
        schedule,
        activation,
    )
    actual = two_stream_shortconv(
        actual_clean,
        actual_noisy,
        actual_weight,
        actual_bias,
        schedule,
        backend="reference",
        activation=activation,
    )
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])

    generator = torch.Generator().manual_seed(300 + width)
    output_grads = tuple(
        torch.randn(value.shape, generator=generator, dtype=value.dtype)
        for value in expected
    )
    torch.autograd.backward(expected, output_grads)
    torch.autograd.backward(actual, output_grads)
    torch.testing.assert_close(actual_clean.grad, clean.grad)
    torch.testing.assert_close(actual_noisy.grad, noisy.grad)
    torch.testing.assert_close(actual_weight.grad, expected_weight.grad)
    if with_bias:
        torch.testing.assert_close(actual_bias.grad, expected_bias.grad)


def test_reference_handles_no_noisy_tokens_without_losing_clean_gradients():
    schedule = _layout(conv_width=3, noisy=False)
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(3, bias=True)

    clean_output, noisy_output = two_stream_shortconv(
        clean,
        noisy,
        weight,
        bias,
        schedule,
        backend="reference",
    )

    assert noisy_output.shape == (0, 3)
    clean_output.square().sum().backward()
    assert clean.grad is not None
    assert weight.grad is not None
    assert bias.grad is not None


def test_reference_keeps_documents_and_noisy_blocks_isolated():
    schedule = _layout(conv_width=4)
    clean = torch.zeros(schedule.clean_gather_index.numel(), 1, dtype=torch.float64)
    noisy = torch.zeros(schedule.noisy_gather_index.numel(), 1, dtype=torch.float64)
    clean[3] = 1_000
    noisy[3] = -1_000
    weight = torch.ones(1, 1, 4, dtype=torch.float64)

    clean_output, noisy_output = two_stream_shortconv(
        clean,
        noisy,
        weight,
        None,
        schedule,
        backend="reference",
        activation=None,
    )

    assert clean_output[4].item() == 0
    assert noisy_output[4].item() == 0


def test_chunked_reuses_schedule_owned_fla_varlen_metadata(monkeypatch):
    schedule = _layout(conv_width=4)
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(4, bias=True)
    calls = []

    def fake_causal_conv1d(values, conv_weight, conv_bias, **kwargs):
        del conv_weight, conv_bias
        calls.append(kwargs)
        return values.clone(), None

    monkeypatch.setattr(shortconv, "_validate_cuda_capability", lambda *args: None)
    monkeypatch.setattr(
        shortconv, "_load_fla_causal_conv1d", lambda: fake_causal_conv1d
    )

    for _ in range(2):
        two_stream_shortconv(clean, noisy, weight, bias, schedule, backend="chunked")

    assert len(calls) == 4
    for clean_call in calls[::2]:
        assert clean_call["cu_seqlens"] is schedule.clean_cu_seqlens
        assert clean_call["chunk_indices"] is schedule.clean_conv_chunk_indices
    for noisy_call in calls[1::2]:
        assert noisy_call["cu_seqlens"] is schedule.noisy_block_cu_seqlens
        assert noisy_call["chunk_indices"] is schedule.noisy_conv_chunk_indices


def test_shortconv_loader_requires_the_pinned_fla_revision(monkeypatch):
    calls: list[None] = []
    sentinel = object()
    fla = ModuleType("fla")
    fla.__path__ = []
    modules = ModuleType("fla.modules")
    modules.__path__ = []
    conv = ModuleType("fla.modules.conv")
    conv.causal_conv1d = sentinel

    monkeypatch.setattr(shortconv, "require_pinned_fla", lambda: calls.append(None))
    monkeypatch.setitem(sys.modules, "fla", fla)
    monkeypatch.setitem(sys.modules, "fla.modules", modules)
    monkeypatch.setitem(sys.modules, "fla.modules.conv", conv)

    assert shortconv._load_fla_causal_conv1d() is sentinel
    assert calls == [None]


def test_fused_backward_separates_input_scatter_from_parameter_reduction():
    functions = _function_sources(shortconv_kernels)

    assert "_shortconv_backward_kernel" not in functions
    input_backward = functions["_shortconv_input_backward_kernel"]
    parameter_partials = functions["_shortconv_parameter_partials_kernel"]
    parameter_reduce = functions["_shortconv_parameter_reduce_kernel"]
    autograd_backward = functions["backward"]

    assert "tl.atomic_add" in input_backward
    assert "tl.atomic_add" not in parameter_partials
    assert "tl.atomic_add" not in parameter_reduce
    assert "weight_partials" in parameter_partials
    assert "bias_partials" in parameter_partials
    assert "tl.sum" in parameter_partials
    assert "weight_partials" in parameter_reduce
    assert "bias_partials" in parameter_reduce
    assert "for partial_index in range" in parameter_reduce
    assert "dtype=torch.float32" in autograd_backward
    assert "_shortconv_input_backward_kernel" in autograd_backward
    assert "_shortconv_parameter_partials_kernel" in autograd_backward
    assert "_shortconv_parameter_reduce_kernel" in autograd_backward


def test_cuda_suite_does_not_skip_when_fla_is_missing():
    cuda_test = Path(__file__).with_name("test_shortconv_cuda.py").read_text()

    assert 'find_spec("fla")' not in cuda_test
    assert "pinned FLA package is unavailable" not in cuda_test


@pytest.mark.parametrize("backend", ["chunked", "fused"])
def test_cuda_backends_fail_fast_on_cpu(backend: str):
    schedule = _layout()
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(4, bias=True)

    with pytest.raises(LinearAttentionCapabilityError, match="requires CUDA"):
        two_stream_shortconv(clean, noisy, weight, bias, schedule, backend=backend)


def test_fused_rejects_width_above_four_before_launch():
    schedule = _layout(conv_width=5)
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(5, bias=True)

    with pytest.raises(LinearAttentionCapabilityError, match="at most 4"):
        two_stream_shortconv(clean, noisy, weight, bias, schedule, backend="fused")


@pytest.mark.parametrize("activation", ["relu", "gelu", "SiLU", 1])
def test_rejects_unsupported_activation(activation):
    schedule = _layout()
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(4, bias=True)

    with pytest.raises(ValueError, match="activation"):
        two_stream_shortconv(
            clean,
            noisy,
            weight,
            bias,
            schedule,
            backend="reference",
            activation=activation,
        )


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    [
        ("clean", lambda x: x[0], "clean must have rank 2"),
        ("noisy", lambda x: x[:, None], "noisy must have rank 2"),
        ("weight", lambda x: x[:, 0], "weight must have rank 3"),
        ("weight", lambda x: x[:2], "weight must have shape"),
        ("weight", lambda x: x.expand(-1, 2, -1), "depthwise"),
        ("bias", lambda x: x[:2], "bias must have shape"),
        ("clean", lambda x: x[:-1], "clean must contain"),
        ("noisy", lambda x: x[:-1], "noisy must contain"),
        ("clean", lambda x: x.to(torch.int64), "floating-point"),
        ("weight", lambda x: x.float(), "same dtype"),
    ],
)
def test_rejects_invalid_shapes_counts_and_dtypes(field, replacement, match):
    schedule = _layout()
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(4, bias=True)
    values = {"clean": clean, "noisy": noisy, "weight": weight, "bias": bias}
    values[field] = replacement(values[field])

    with pytest.raises(ValueError, match=match):
        two_stream_shortconv(
            values["clean"],
            values["noisy"],
            values["weight"],
            values["bias"],
            schedule,
            backend="reference",
        )


def test_rejects_width_different_from_schedule():
    schedule = _layout(conv_width=3)
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(4, bias=True)

    with pytest.raises(ValueError, match="schedule.conv_width"):
        two_stream_shortconv(clean, noisy, weight, bias, schedule, backend="reference")


def test_rejects_mixed_devices_before_computation():
    schedule = _layout()
    clean, noisy = _inputs(schedule)
    weight, _ = _parameters(4, bias=False)
    meta_weight = torch.empty_like(weight, device="meta")

    with pytest.raises(ValueError, match="same device"):
        two_stream_shortconv(
            clean, noisy, meta_weight, None, schedule, backend="reference"
        )


def test_rejects_unknown_resolved_backend():
    schedule = _layout()
    clean, noisy = _inputs(schedule)
    weight, bias = _parameters(4, bias=True)

    with pytest.raises(ValueError, match="backend"):
        two_stream_shortconv(clean, noisy, weight, bias, schedule, backend="auto")
