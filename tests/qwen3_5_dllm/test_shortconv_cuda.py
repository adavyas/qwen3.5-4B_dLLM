from __future__ import annotations

import importlib.util

import pytest
import torch

from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.schedule import TwoStreamSchedule
from models.qwen3_5_dllm.shortconv import two_stream_shortconv


OUTPUT_ATOL = 3e-2
OUTPUT_RTOL = 3e-2
GRAD_ATOL = 7e-2
GRAD_RTOL = 7e-2


def _missing_cuda_dependency() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if importlib.util.find_spec("triton") is None:
        return "Triton is unavailable"
    return None


pytestmark = pytest.mark.skipif(
    _missing_cuda_dependency() is not None,
    reason=_missing_cuda_dependency() or "",
)


def _schedule(width: int, block_size: int) -> TwoStreamSchedule:
    device = torch.device("cuda")
    clean_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
        device=device,
    )
    noisy_mask = torch.tensor(
        [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]],
        dtype=torch.bool,
        device=device,
    )
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_mask,
        noisy_attention_mask=noisy_mask,
        loss_mask=noisy_mask,
        modality_mask=torch.zeros_like(clean_mask),
        document_ids=torch.tensor(
            [
                [0, 0, 0, 0, 1, 1, 1, 1, 1, -1],
                [2, 2, 2, 2, 2, 2, -1, -1, -1, -1],
            ],
            device=device,
        ),
        response_start=[4, 4],
        block_size=block_size,
    )
    return TwoStreamSchedule.from_layout(layout, conv_width=width)


def _packed_boundary_schedule() -> TwoStreamSchedule:
    clean_mask = torch.tensor([[1] * 132 + [0] * 4], dtype=torch.bool, device="cuda")
    noisy_mask = torch.tensor([[1] * 40 + [0] * 4], dtype=torch.bool, device="cuda")
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_mask,
        noisy_attention_mask=noisy_mask,
        loss_mask=noisy_mask,
        modality_mask=torch.zeros_like(clean_mask),
        document_ids=torch.tensor(
            [[0] * 32 + [1] * 32 + [2] * 68 + [-1] * 4],
            device="cuda",
        ),
        response_start=28,
        block_size=4,
    )
    return TwoStreamSchedule.from_layout(layout, conv_width=4)


def _values(schedule: TwoStreamSchedule, width: int, with_bias: bool):
    torch.manual_seed(500 + width + with_bias)
    clean = torch.randn(
        schedule.clean_gather_index.numel(),
        17,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    noisy = torch.randn(
        schedule.noisy_gather_index.numel(),
        17,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    weight = torch.randn(
        17, 1, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    bias = None
    if with_bias:
        bias = torch.randn(17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    return clean, noisy, weight, bias


def _run_and_vjp(backend, clean, noisy, weight, bias, schedule, activation):
    output = two_stream_shortconv(
        clean,
        noisy,
        weight,
        bias,
        schedule,
        backend=backend,
        activation=activation,
    )
    torch.manual_seed(700)
    grads = tuple(
        torch.randn(value.shape, device=value.device, dtype=value.dtype)
        for value in output
    )
    torch.autograd.backward(output, grads)
    return output, (
        clean.grad,
        noisy.grad,
        weight.grad,
        None if bias is None else bias.grad,
    )


def test_fused_public_wrapper_rejects_double_backward(
    assert_rejects_double_backward,
):
    schedule = _schedule(width=4, block_size=4)
    clean, noisy, weight, bias = _values(schedule, width=4, with_bias=True)
    _, noisy_output = two_stream_shortconv(
        clean,
        noisy,
        weight,
        bias,
        schedule,
        backend="fused",
    )

    assert bias is not None
    assert_rejects_double_backward(
        noisy_output,
        (clean, noisy, weight, bias),
    )


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("activation", [None, "silu", "swish"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("backend", ["chunked", "fused"])
@pytest.mark.parametrize("block_size", [1, 4])
def test_cuda_bf16_matches_reference_forward_and_nonuniform_vjp(
    width: int,
    activation: str | None,
    with_bias: bool,
    backend: str,
    block_size: int,
):
    schedule = _schedule(width, block_size)
    actual_values = _values(schedule, width, with_bias)
    reference_values = tuple(
        None if value is None else value.detach().clone().requires_grad_()
        for value in actual_values
    )

    expected, expected_grads = _run_and_vjp(
        "reference", *reference_values, schedule, activation
    )
    actual, actual_grads = _run_and_vjp(backend, *actual_values, schedule, activation)

    for actual_value, expected_value in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_value,
            expected_value,
            atol=OUTPUT_ATOL,
            rtol=OUTPUT_RTOL,
        )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        if expected_grad is not None:
            torch.testing.assert_close(
                actual_grad,
                expected_grad,
                atol=GRAD_ATOL,
                rtol=GRAD_RTOL,
            )


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("block_size", [1, 4])
def test_forced_fused_and_chunked_have_same_outputs_and_gradients(
    width: int, block_size: int
):
    schedule = _schedule(width, block_size)
    fused_values = _values(schedule, width, True)
    chunked_values = tuple(
        value.detach().clone().requires_grad_() for value in fused_values
    )

    fused, fused_grads = _run_and_vjp("fused", *fused_values, schedule, "silu")
    chunked, chunked_grads = _run_and_vjp("chunked", *chunked_values, schedule, "silu")

    for fused_value, chunked_value in zip(fused, chunked, strict=True):
        torch.testing.assert_close(
            fused_value,
            chunked_value,
            atol=OUTPUT_ATOL,
            rtol=OUTPUT_RTOL,
        )
    for fused_grad, chunked_grad in zip(fused_grads, chunked_grads, strict=True):
        torch.testing.assert_close(
            fused_grad,
            chunked_grad,
            atol=GRAD_ATOL,
            rtol=GRAD_RTOL,
        )


@pytest.mark.parametrize("backend", ["chunked", "fused"])
def test_block_one_document_start_zero_history_matches_reference_vjp(backend: str):
    schedule = _schedule(width=4, block_size=1)
    first_noisy = schedule.block_noisy_offsets[0]
    assert schedule.noisy_conv_source_valid[first_noisy].tolist() == [
        False,
        False,
        False,
        True,
    ]
    actual_values = _values(schedule, width=4, with_bias=True)
    reference_values = tuple(
        value.detach().clone().requires_grad_() for value in actual_values
    )

    expected, expected_grads = _run_and_vjp(
        "reference", *reference_values, schedule, "silu"
    )
    actual, actual_grads = _run_and_vjp(backend, *actual_values, schedule, "silu")

    for actual_value, expected_value in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_value, expected_value, atol=OUTPUT_ATOL, rtol=OUTPUT_RTOL
        )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(
            actual_grad, expected_grad, atol=GRAD_ATOL, rtol=GRAD_RTOL
        )


@pytest.mark.parametrize("backend", ["chunked", "fused"])
def test_packed_boundaries_inside_and_at_64_match_reference_vjp(backend: str):
    schedule = _packed_boundary_schedule()
    assert schedule.clean_cu_seqlens.tolist() == [0, 32, 64, 132]
    assert schedule.clean_conv_chunk_indices.tolist() == [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 1],
    ]
    actual_values = _values(schedule, width=4, with_bias=True)
    reference_values = tuple(
        value.detach().clone().requires_grad_() for value in actual_values
    )

    expected, expected_grads = _run_and_vjp(
        "reference", *reference_values, schedule, "silu"
    )
    actual, actual_grads = _run_and_vjp(backend, *actual_values, schedule, "silu")

    for actual_value, expected_value in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_value, expected_value, atol=OUTPUT_ATOL, rtol=OUTPUT_RTOL
        )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(
            actual_grad, expected_grad, atol=GRAD_ATOL, rtol=GRAD_RTOL
        )
