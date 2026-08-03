from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from models.qwen3_5_dllm.chunked_gated_delta import (
    chunked_two_stream_gated_delta,
)


OUTPUT_ATOL = 6e-2
OUTPUT_RTOL = 6e-2
GRAD_ATOL = 1.2e-1
GRAD_RTOL = 1.2e-1


def _missing_cuda_runtime() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if importlib.util.find_spec("triton") is None:
        return "Triton is unavailable"
    return None


pytestmark = pytest.mark.skipif(
    _missing_cuda_runtime() is not None,
    reason=_missing_cuda_runtime() or "",
)


def _load_oracle_module():
    path = Path(__file__).with_name("test_chunked_gated_delta_cuda.py")
    spec = importlib.util.spec_from_file_location("_gated_delta_oracle", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ORACLE = _load_oracle_module()
_make_schedule = _ORACLE._make_schedule
_packed_schedule = _ORACLE._packed_schedule
_random_inputs = _ORACLE._random_inputs
_trainable_copy = _ORACLE._trainable_copy
_eager_two_stream = _ORACLE._eager_two_stream
_nonuniform_weight = _ORACLE._nonuniform_weight


@pytest.fixture(autouse=True)
def _force_reviewed_triton_path(monkeypatch):
    monkeypatch.setenv("FLA_FLASH_QLA", "0")
    monkeypatch.setenv("FLA_TILELANG", "0")
    monkeypatch.setenv("FLA_INTRACARD_CP", "0")


def _run_fused(inputs, schedule, *, checkpoint_stride=None):
    from models.qwen3_5_dllm.fused_gated_delta import (
        fused_two_stream_gated_delta,
    )

    return fused_two_stream_gated_delta(
        *inputs,
        schedule,
        checkpoint_stride=checkpoint_stride,
    )


def _assert_close(actual, expected, *, gradient=False):
    torch.testing.assert_close(
        actual,
        expected,
        atol=GRAD_ATOL if gradient else OUTPUT_ATOL,
        rtol=GRAD_RTOL if gradient else OUTPUT_RTOL,
    )


def _outputs_and_vjp(run, base_inputs, schedule):
    inputs = _trainable_copy(base_inputs)
    outputs = run(inputs, schedule)
    weights = (
        _nonuniform_weight(outputs[0], 1801),
        _nonuniform_weight(outputs[1], 1802),
    )
    loss = sum(
        output.float().mul(weight).sum()
        for output, weight in zip(outputs, weights, strict=True)
    )
    loss.backward()
    return outputs, tuple(tensor.grad for tensor in inputs)


def _assert_full_vjp_parity(base_inputs, schedule):
    actual_inputs = _trainable_copy(base_inputs)
    oracle_inputs = _trainable_copy(base_inputs)
    actual = _run_fused(actual_inputs, schedule)
    expected = _eager_two_stream(oracle_inputs, schedule)

    for actual_output, expected_output in zip(actual, expected, strict=True):
        _assert_close(actual_output, expected_output)
    weights = (
        _nonuniform_weight(actual[0], 1811),
        _nonuniform_weight(actual[1], 1812),
    )
    sum(
        output.float().mul(weight).sum()
        for output, weight in zip(actual, weights, strict=True)
    ).backward()
    sum(
        output.float().mul(weight).sum()
        for output, weight in zip(expected, weights, strict=True)
    ).backward()

    for actual_input, expected_input in zip(actual_inputs, oracle_inputs, strict=True):
        assert actual_input.grad is not None
        assert expected_input.grad is not None
        _assert_close(actual_input.grad, expected_input.grad, gradient=True)


def test_public_wrapper_rejects_double_backward(assert_rejects_double_backward):
    schedule = _packed_schedule(block_size=8)
    inputs = _trainable_copy(_random_inputs(schedule, seed=1815))
    _, noisy_output = _run_fused(inputs, schedule)

    assert_rejects_double_backward(noisy_output, inputs)


@pytest.mark.parametrize("block_size", [1, 2, 4, 8, 16, 32])
def test_bf16_forward_and_full_vjp_match_eager_oracle(block_size):
    schedule = _packed_schedule(block_size)
    inputs = _random_inputs(schedule, seed=1820 + block_size)

    _assert_full_vjp_parity(inputs, schedule)


def test_partial_terminal_block_matches_eager_forward_and_full_vjp():
    schedule = _make_schedule(
        block_size=8,
        document_rows=((4,) * 19,),
        response_starts=(8,),
        noisy_lengths=(11,),
    )
    inputs = _random_inputs(schedule, seed=1830)

    assert schedule.block_lengths.tolist() == [8, 3]
    _assert_full_vjp_parity(inputs, schedule)


def test_empty_noisy_stream_preserves_clean_forward_and_vjp():
    schedule = _make_schedule(
        block_size=8,
        document_rows=((4,) * 19,),
        response_starts=(19,),
        noisy_lengths=(0,),
    )
    base = _random_inputs(schedule, seed=1835)
    actual_inputs = _trainable_copy(base)
    oracle_inputs = _trainable_copy(base)
    actual = _run_fused(actual_inputs, schedule)
    expected = _eager_two_stream(oracle_inputs, schedule)

    _assert_close(actual[0], expected[0])
    assert actual[1].shape == expected[1].shape == (1, 0, 4, 32)
    weight = _nonuniform_weight(actual[0], 1836)
    actual[0].float().mul(weight).sum().backward()
    expected[0].float().mul(weight).sum().backward()

    for actual_input, expected_input in zip(
        actual_inputs[:5], oracle_inputs[:5], strict=True
    ):
        assert actual_input.grad is not None
        assert expected_input.grad is not None
        _assert_close(actual_input.grad, expected_input.grad, gradient=True)
    for noisy_input in actual_inputs[5:]:
        assert noisy_input.grad is not None
        assert torch.equal(noisy_input.grad, torch.zeros_like(noisy_input))


def test_packed_document_boundaries_inside_and_at_64_match_full_vjp():
    schedule = _make_schedule(
        block_size=4,
        document_rows=((10,) * 32 + (20,) * 32 + (30,) * 12,),
        response_starts=(28,),
        noisy_lengths=(48,),
    )
    inputs = _random_inputs(schedule, seed=1840)

    assert schedule.clean_cu_seqlens.tolist() == [0, 32, 64, 76]
    _assert_full_vjp_parity(inputs, schedule)


def test_qwen35_16_query_to_32_value_head_topology_matches_repeat_oracle():
    schedule = _make_schedule(
        block_size=4,
        document_rows=((3,) * 12,),
        response_starts=(4,),
        noisy_lengths=(8,),
    )
    inputs = _random_inputs(
        schedule,
        query_heads=16,
        value_heads=32,
        key_size=128,
        value_size=128,
        seed=1850,
    )

    _assert_full_vjp_parity(inputs, schedule)


def test_noisy_only_loss_reaches_clean_recurrence_not_clean_query():
    schedule = _packed_schedule(4)
    base = _random_inputs(schedule, seed=1860)
    actual_inputs = _trainable_copy(base)
    oracle_inputs = _trainable_copy(base)
    actual = _run_fused(actual_inputs, schedule)[1]
    expected = _eager_two_stream(oracle_inputs, schedule)[1]
    weight = _nonuniform_weight(actual, 1861)

    actual.float().mul(weight).sum().backward()
    expected.float().mul(weight).sum().backward()

    assert actual_inputs[0].grad is not None
    assert oracle_inputs[0].grad is None
    assert torch.equal(actual_inputs[0].grad, torch.zeros_like(actual_inputs[0]))
    for index in (1, 2, 3, 4):
        assert torch.count_nonzero(actual_inputs[index].grad) > 0
    for actual_input, expected_input in zip(
        actual_inputs[1:],
        oracle_inputs[1:],
        strict=True,
    ):
        assert actual_input.grad is not None
        assert expected_input.grad is not None
        _assert_close(actual_input.grad, expected_input.grad, gradient=True)


def test_strong_decay_noisy_vjp_matches_eager_with_distinct_kv_sizes():
    schedule = _make_schedule(
        block_size=4,
        document_rows=((3,) * 68,),
        response_starts=(64,),
        noisy_lengths=(4,),
    )
    base = list(
        _random_inputs(
            schedule,
            query_heads=2,
            value_heads=4,
            key_size=16,
            value_size=24,
            seed=1865,
        )
    )
    torch.manual_seed(1866)
    base[3] = -0.3 - 1.7 * torch.rand_like(base[3])
    base[8] = -0.3 - 1.7 * torch.rand_like(base[8])
    actual_inputs = _trainable_copy(tuple(base))
    oracle_inputs = _trainable_copy(tuple(base))
    actual = _run_fused(actual_inputs, schedule)[1]
    expected = _eager_two_stream(oracle_inputs, schedule)[1]
    weight = _nonuniform_weight(actual, 1867)

    actual.float().mul(weight).sum().backward()
    expected.float().mul(weight).sum().backward()

    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)
    for actual_input, expected_input in zip(
        actual_inputs[1:],
        oracle_inputs[1:],
        strict=True,
    ):
        assert actual_input.grad is not None
        assert expected_input.grad is not None
        torch.testing.assert_close(
            actual_input.grad,
            expected_input.grad,
            atol=6e-2,
            rtol=6e-2,
        )


def test_every_noisy_query_reads_shared_block_final_state():
    schedule = _make_schedule(
        block_size=4,
        document_rows=((7,) * 8,),
        response_starts=(4,),
        noisy_lengths=(4,),
    )
    inputs = _random_inputs(schedule, seed=1870)
    actual = _run_fused(inputs, schedule)[1]
    shared = _eager_two_stream(inputs, schedule)[1]
    causal = _eager_two_stream(
        inputs,
        schedule,
        noisy_reads_final_state=False,
    )[1]

    _assert_close(actual, shared)
    assert (shared.float() - causal.float()).abs().max() > 1e-2


@pytest.mark.parametrize("block_size", [8, 16])
def test_forced_fused_and_chunked_routes_overlap_forward_and_full_vjp(block_size):
    schedule = _packed_schedule(block_size)
    base = _random_inputs(schedule, seed=1880 + block_size)
    fused_outputs, fused_gradients = _outputs_and_vjp(_run_fused, base, schedule)
    chunked_outputs, chunked_gradients = _outputs_and_vjp(
        lambda values, metadata: chunked_two_stream_gated_delta(*values, metadata),
        base,
        schedule,
    )

    for fused, chunked in zip(fused_outputs, chunked_outputs, strict=True):
        _assert_close(fused, chunked)
    for fused, chunked in zip(fused_gradients, chunked_gradients, strict=True):
        assert fused is not None and chunked is not None
        _assert_close(fused, chunked, gradient=True)


@pytest.mark.parametrize(
    ("block_size", "stride"),
    [(1, 16), (2, 8), (4, 2), (8, 8), (16, 4), (32, 2)],
)
def test_default_checkpoint_stride_executes_with_finite_bf16_vjp(block_size, stride):
    schedule = _packed_schedule(block_size)
    base = _random_inputs(schedule, seed=1900 + block_size)
    outputs, gradients = _outputs_and_vjp(
        lambda values, metadata: _run_fused(
            values,
            metadata,
            checkpoint_stride=stride,
        ),
        base,
        schedule,
    )

    assert all(output.dtype == torch.bfloat16 for output in outputs)
    assert all(torch.isfinite(output).all() for output in outputs)
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in gradients
    )


@pytest.mark.parametrize("boundary", [32, 64])
def test_noisy_vjp_does_not_cross_packed_document_boundary(boundary):
    prefix = 32 if boundary == 32 else 64
    schedule = _make_schedule(
        block_size=4,
        document_rows=((10,) * prefix + (20,) * 8,),
        response_starts=(prefix,),
        noisy_lengths=(8,),
    )
    inputs = _trainable_copy(_random_inputs(schedule, seed=1920 + boundary))
    noisy = _run_fused(inputs, schedule)[1]
    weight = _nonuniform_weight(noisy[:, 4:], 1921 + boundary)

    noisy[:, 4:].float().mul(weight).sum().backward()

    assert torch.count_nonzero(inputs[1].grad[:, :prefix]) == 0
    assert torch.count_nonzero(inputs[2].grad[:, :prefix]) == 0
    assert torch.count_nonzero(inputs[3].grad[:, :prefix]) == 0
    assert torch.count_nonzero(inputs[4].grad[:, :prefix]) == 0
    assert torch.count_nonzero(inputs[1].grad[:, prefix : prefix + 4]) > 0
