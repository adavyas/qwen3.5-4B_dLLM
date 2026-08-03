from __future__ import annotations

import importlib.util
from itertools import pairwise

import pytest
import torch

from models.qwen3_5_dllm.chunked_gated_delta import (
    chunked_two_stream_gated_delta,
)
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.schedule import TwoStreamSchedule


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


@pytest.fixture(autouse=True)
def _force_reviewed_triton_path(monkeypatch):
    monkeypatch.setenv("FLA_FLASH_QLA", "0")
    monkeypatch.setenv("FLA_TILELANG", "0")
    monkeypatch.setenv("FLA_INTRACARD_CP", "0")


def _make_schedule(
    *,
    block_size: int,
    document_rows: tuple[tuple[int, ...], ...],
    response_starts: tuple[int, ...],
    noisy_lengths: tuple[int, ...],
) -> TwoStreamSchedule:
    clean_width = max(len(row) for row in document_rows)
    noisy_width = max(noisy_lengths, default=0)
    clean_mask = torch.tensor(
        [
            [True] * len(row) + [False] * (clean_width - len(row))
            for row in document_rows
        ],
        device="cuda",
        dtype=torch.bool,
    )
    noisy_mask = torch.tensor(
        [
            [True] * length + [False] * (noisy_width - length)
            for length in noisy_lengths
        ],
        device="cuda",
        dtype=torch.bool,
    )
    document_ids = torch.tensor(
        [
            [*row, *([-1] * (clean_width - len(row)))]
            for row in document_rows
        ],
        device="cuda",
        dtype=torch.long,
    )
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_mask,
        noisy_attention_mask=noisy_mask,
        loss_mask=noisy_mask,
        modality_mask=torch.zeros_like(clean_mask),
        document_ids=document_ids,
        response_start=response_starts,
        block_size=block_size,
    )
    return TwoStreamSchedule.from_layout(layout)


def _packed_schedule(block_size: int) -> TwoStreamSchedule:
    return _make_schedule(
        block_size=block_size,
        document_rows=(
            (10,) * (2 * block_size) + (20,) * (2 * block_size),
            (30,) * (3 * block_size),
        ),
        response_starts=(block_size, block_size),
        noisy_lengths=(3 * block_size, 2 * block_size),
    )


def _random_inputs(
    schedule: TwoStreamSchedule,
    *,
    query_heads: int = 2,
    value_heads: int = 4,
    key_size: int = 32,
    value_size: int = 32,
    seed: int = 900,
) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(seed)
    clean_shape = (*schedule.clean_shape,)
    noisy_shape = (*schedule.noisy_shape,)

    clean_query = torch.randn(
        *clean_shape,
        query_heads,
        key_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    clean_key = torch.randn_like(clean_query)
    clean_value = torch.randn(
        *clean_shape,
        value_heads,
        value_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    clean_log_decay = -0.03 * torch.rand(
        *clean_shape,
        value_heads,
        device="cuda",
        dtype=torch.float32,
    )
    clean_beta = torch.rand(
        *clean_shape,
        value_heads,
        device="cuda",
        dtype=torch.bfloat16,
    )

    noisy_query = torch.randn(
        *noisy_shape,
        query_heads,
        key_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    noisy_key = torch.randn_like(noisy_query)
    noisy_value = torch.randn(
        *noisy_shape,
        value_heads,
        value_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    noisy_log_decay = -0.03 * torch.rand(
        *noisy_shape,
        value_heads,
        device="cuda",
        dtype=torch.float32,
    )
    noisy_beta = torch.rand(
        *noisy_shape,
        value_heads,
        device="cuda",
        dtype=torch.bfloat16,
    )

    clean = (
        clean_query,
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
    )
    noisy = (
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
    )
    return tuple(
        schedule.gather_clean(tensor).unsqueeze(0).contiguous()
        for tensor in clean
    ) + tuple(
        schedule.gather_noisy(tensor).unsqueeze(0).contiguous()
        for tensor in noisy
    )


def _trainable_copy(inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(tensor.detach().clone().requires_grad_(True) for tensor in inputs)


def _run_actual(
    inputs: tuple[torch.Tensor, ...],
    schedule: TwoStreamSchedule,
) -> tuple[torch.Tensor, torch.Tensor]:
    return chunked_two_stream_gated_delta(*inputs, schedule)


def _normalize(tensor: torch.Tensor) -> torch.Tensor:
    return tensor * torch.rsqrt(
        torch.sum(tensor * tensor, dim=-1, keepdim=True) + 1e-6
    )


def _advance_state(
    state: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    state = state * log_decay.float().exp()[..., None, None]
    prediction = torch.einsum("hkv,hk->hv", state, key)
    delta = (value.float() - prediction) * beta.float()[..., None]
    return state + torch.einsum("hk,hv->hkv", key, delta)


def _read_state(
    query: torch.Tensor,
    state: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return torch.einsum("hk,hkv->hv", query * scale, state)


def _stack_outputs(
    outputs: list[torch.Tensor],
    template: torch.Tensor,
    *,
    value_heads: int,
    value_size: int,
) -> torch.Tensor:
    if not outputs:
        return template.new_empty((1, 0, value_heads, value_size))
    return torch.stack(outputs).unsqueeze(0).to(template.dtype)


def _eager_two_stream(
    inputs: tuple[torch.Tensor, ...],
    schedule: TwoStreamSchedule,
    *,
    noisy_reads_final_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    (
        clean_query,
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
    ) = inputs
    value_heads = clean_value.shape[2]
    key_size = clean_key.shape[-1]
    value_size = clean_value.shape[-1]
    groups = value_heads // clean_query.shape[2]
    scale = key_size**-0.5

    clean_query = _normalize(clean_query).repeat_interleave(groups, dim=2).float()
    clean_key = _normalize(clean_key).repeat_interleave(groups, dim=2).float()
    noisy_query = _normalize(noisy_query).repeat_interleave(groups, dim=2).float()
    noisy_key = _normalize(noisy_key).repeat_interleave(groups, dim=2).float()

    clean_outputs: list[torch.Tensor] = []
    seed_states: dict[int, torch.Tensor] = {}
    requested_seeds = set(schedule.block_clean_seed_offsets.tolist())
    document_offsets = schedule.clean_cu_seqlens.tolist()
    for begin, end in pairwise(document_offsets):
        state = torch.zeros(
            value_heads,
            key_size,
            value_size,
            device=clean_query.device,
            dtype=torch.float32,
        )
        for token in range(begin, end):
            if token in requested_seeds:
                seed_states[token] = state
            state = _advance_state(
                state,
                clean_key[0, token],
                clean_value[0, token],
                clean_log_decay[0, token],
                clean_beta[0, token],
            )
            clean_outputs.append(_read_state(clean_query[0, token], state, scale))

    noisy_outputs: list[torch.Tensor] = []
    block_offsets = schedule.block_noisy_offsets.tolist()
    block_lengths = schedule.block_lengths.tolist()
    block_seeds = schedule.block_clean_seed_offsets.tolist()
    for noisy_start, length, clean_seed in zip(
        block_offsets,
        block_lengths,
        block_seeds,
        strict=True,
    ):
        assert noisy_start == len(noisy_outputs)
        state = seed_states[clean_seed]
        causal_outputs: list[torch.Tensor] = []
        for token in range(noisy_start, noisy_start + length):
            state = _advance_state(
                state,
                noisy_key[0, token],
                noisy_value[0, token],
                noisy_log_decay[0, token],
                noisy_beta[0, token],
            )
            if not noisy_reads_final_state:
                causal_outputs.append(
                    _read_state(noisy_query[0, token], state, scale)
                )
        if noisy_reads_final_state:
            noisy_outputs.extend(
                _read_state(noisy_query[0, token], state, scale)
                for token in range(noisy_start, noisy_start + length)
            )
        else:
            noisy_outputs.extend(causal_outputs)

    return (
        _stack_outputs(
            clean_outputs,
            clean_value,
            value_heads=value_heads,
            value_size=value_size,
        ),
        _stack_outputs(
            noisy_outputs,
            noisy_value,
            value_heads=value_heads,
            value_size=value_size,
        ),
    )


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    gradient: bool = False,
) -> None:
    torch.testing.assert_close(
        actual,
        expected,
        atol=GRAD_ATOL if gradient else OUTPUT_ATOL,
        rtol=GRAD_RTOL if gradient else OUTPUT_RTOL,
    )


def _nonuniform_weight(tensor: torch.Tensor, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(tensor.shape, device=tensor.device, dtype=torch.float32)


def _assert_full_vjp_parity(
    base_inputs: tuple[torch.Tensor, ...],
    schedule: TwoStreamSchedule,
) -> None:
    actual_inputs = _trainable_copy(base_inputs)
    oracle_inputs = _trainable_copy(base_inputs)
    actual_outputs = _run_actual(actual_inputs, schedule)
    oracle_outputs = _eager_two_stream(oracle_inputs, schedule)

    for actual, expected in zip(actual_outputs, oracle_outputs, strict=True):
        _assert_close(actual, expected)

    clean_weight = _nonuniform_weight(actual_outputs[0], 910)
    noisy_weight = _nonuniform_weight(actual_outputs[1], 911)
    actual_loss = (
        actual_outputs[0].float().mul(clean_weight).sum()
        + actual_outputs[1].float().mul(noisy_weight).sum()
    )
    oracle_loss = (
        oracle_outputs[0].float().mul(clean_weight).sum()
        + oracle_outputs[1].float().mul(noisy_weight).sum()
    )
    actual_loss.backward()
    oracle_loss.backward()

    for actual, expected in zip(actual_inputs, oracle_inputs, strict=True):
        assert actual.grad is not None
        assert expected.grad is not None
        _assert_close(actual.grad, expected.grad, gradient=True)


def test_public_wrapper_rejects_double_backward(assert_rejects_double_backward):
    schedule = _packed_schedule(block_size=8)
    inputs = _trainable_copy(_random_inputs(schedule, seed=915))
    _, noisy_output = _run_actual(inputs, schedule)

    assert_rejects_double_backward(noisy_output, inputs)


@pytest.mark.parametrize("block_size", [8, 16, 32])
def test_packed_clean_and_noisy_outputs_and_full_vjp_match_eager_oracle(block_size):
    schedule = _packed_schedule(block_size)
    inputs = _random_inputs(schedule, seed=920 + block_size)

    _assert_full_vjp_parity(inputs, schedule)


def test_noisy_only_vjp_reaches_clean_recurrence_but_not_clean_query():
    schedule = _packed_schedule(16)
    base_inputs = _random_inputs(schedule, seed=930)
    actual_inputs = _trainable_copy(base_inputs)
    oracle_inputs = _trainable_copy(base_inputs)
    actual_noisy = _run_actual(actual_inputs, schedule)[1]
    oracle_noisy = _eager_two_stream(oracle_inputs, schedule)[1]
    weight = _nonuniform_weight(actual_noisy, 931)

    actual_noisy.float().mul(weight).sum().backward()
    oracle_noisy.float().mul(weight).sum().backward()

    assert actual_inputs[0].grad is not None
    assert oracle_inputs[0].grad is None
    assert torch.equal(actual_inputs[0].grad, torch.zeros_like(actual_inputs[0]))
    for index in (1, 2, 3, 4):
        assert actual_inputs[index].grad is not None
        assert torch.count_nonzero(actual_inputs[index].grad) > 0
    for actual, expected in zip(
        actual_inputs[1:],
        oracle_inputs[1:],
        strict=True,
    ):
        assert actual.grad is not None
        assert expected.grad is not None
        _assert_close(actual.grad, expected.grad, gradient=True)


def test_every_query_reads_the_shared_block_final_noisy_state():
    block_size = 8
    schedule = _make_schedule(
        block_size=block_size,
        document_rows=((7,) * (2 * block_size),),
        response_starts=(block_size,),
        noisy_lengths=(block_size,),
    )
    inputs = _random_inputs(schedule, seed=940)
    actual_noisy = _run_actual(inputs, schedule)[1]
    shared_noisy = _eager_two_stream(inputs, schedule)[1]
    causal_noisy = _eager_two_stream(
        inputs,
        schedule,
        noisy_reads_final_state=False,
    )[1]

    _assert_close(actual_noisy, shared_noisy)
    assert (shared_noisy.float() - causal_noisy.float()).abs().max() > 1e-2


def test_noisy_recurrent_state_is_discarded_between_blocks():
    block_size = 8
    schedule = _make_schedule(
        block_size=block_size,
        document_rows=((7,) * (3 * block_size),),
        response_starts=(block_size,),
        noisy_lengths=(2 * block_size,),
    )
    inputs = _random_inputs(schedule, seed=950)
    changed = list(tensor.clone() for tensor in inputs)
    changed[6][:, :block_size] = -changed[6][:, :block_size]
    changed[7][:, :block_size] = changed[7][:, :block_size] + 1

    baseline = _run_actual(inputs, schedule)[1]
    perturbed = _run_actual(tuple(changed), schedule)[1]

    first_block_difference = (
        baseline[:, :block_size].float()
        - perturbed[:, :block_size].float()
    ).abs()
    assert first_block_difference.max() > 1e-2
    torch.testing.assert_close(
        baseline[:, block_size:],
        perturbed[:, block_size:],
        atol=0,
        rtol=0,
    )


def test_partial_terminal_block_matches_eager_output_and_full_vjp():
    block_size = 16
    terminal_length = 7
    schedule = _make_schedule(
        block_size=block_size,
        document_rows=((4,) * (block_size + terminal_length),),
        response_starts=(block_size,),
        noisy_lengths=(terminal_length,),
    )
    inputs = _random_inputs(schedule, seed=960)

    assert schedule.block_lengths.tolist() == [terminal_length]
    _assert_full_vjp_parity(inputs, schedule)


def test_packed_documents_reset_at_exact_global_64_boundary():
    block_size = 16
    first_document_length = 64
    schedule = _make_schedule(
        block_size=block_size,
        document_rows=(
            (10,) * first_document_length + (20,) * (2 * block_size),
        ),
        response_starts=(0,),
        noisy_lengths=(first_document_length + 2 * block_size,),
    )
    inputs = _random_inputs(schedule, seed=970)
    changed = list(tensor.clone() for tensor in inputs)
    for index in (0, 1, 2, 5, 6, 7):
        changed[index][:, :first_document_length] = -changed[index][
            :, :first_document_length
        ]
    for index in (3, 8):
        changed[index][:, :first_document_length] *= 0.5
    for index in (4, 9):
        changed[index][:, :first_document_length] = 1 - changed[index][
            :, :first_document_length
        ]

    baseline_clean, baseline_noisy = _run_actual(inputs, schedule)
    changed_clean, changed_noisy = _run_actual(tuple(changed), schedule)

    assert schedule.clean_cu_seqlens.tolist() == [0, 64, 96]
    clean_difference = (
        baseline_clean[:, :64].float() - changed_clean[:, :64].float()
    ).abs()
    noisy_difference = (
        baseline_noisy[:, :64].float() - changed_noisy[:, :64].float()
    ).abs()
    assert clean_difference.max() > 1e-2
    assert noisy_difference.max() > 1e-2
    torch.testing.assert_close(
        baseline_clean[:, 64:],
        changed_clean[:, 64:],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        baseline_noisy[:, 64:],
        changed_noisy[:, 64:],
        atol=0,
        rtol=0,
    )


def test_qwen35_gva_topology_matches_explicit_qk_repeat_oracle():
    block_size = 8
    schedule = _make_schedule(
        block_size=block_size,
        document_rows=((3,) * (2 * block_size),),
        response_starts=(block_size,),
        noisy_lengths=(block_size,),
    )
    inputs = _random_inputs(
        schedule,
        query_heads=16,
        value_heads=32,
        key_size=128,
        value_size=128,
        seed=980,
    )

    _assert_full_vjp_parity(inputs, schedule)


def test_empty_noisy_stream_preserves_clean_forward_and_backward():
    block_size = 16
    schedule = _make_schedule(
        block_size=block_size,
        document_rows=((1,) * 32 + (2,) * 32,),
        response_starts=(64,),
        noisy_lengths=(0,),
    )
    base_inputs = _random_inputs(schedule, seed=990)
    actual_inputs = _trainable_copy(base_inputs)
    oracle_inputs = _trainable_copy(base_inputs)
    actual_clean, actual_noisy = _run_actual(actual_inputs, schedule)
    oracle_clean, oracle_noisy = _eager_two_stream(oracle_inputs, schedule)

    assert actual_noisy.shape == (1, 0, 4, 32)
    assert oracle_noisy.shape == actual_noisy.shape
    _assert_close(actual_clean, oracle_clean)
    weight = _nonuniform_weight(actual_clean, 991)
    actual_clean.float().mul(weight).sum().backward()
    oracle_clean.float().mul(weight).sum().backward()

    for actual, expected in zip(actual_inputs[:5], oracle_inputs[:5], strict=True):
        assert actual.grad is not None
        assert expected.grad is not None
        _assert_close(actual.grad, expected.grad, gradient=True)
    for tensor in actual_inputs[5:]:
        assert tensor.grad is None or tensor.grad.numel() == 0
