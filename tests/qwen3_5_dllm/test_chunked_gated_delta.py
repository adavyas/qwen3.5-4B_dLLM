from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.qwen3_5_dllm import chunked_gated_delta
from models.qwen3_5_dllm.chunked_gated_delta import (
    _ChunkedTwoStreamGatedDelta,
    chunked_two_stream_gated_delta,
)
from models.qwen3_5_dllm.fla_adapter import (
    CleanChunkGradients,
    StateChunkGradients,
)
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.schedule import TwoStreamSchedule


DATA_ARGUMENTS = chunked_gated_delta._DATA_FIELDS


def test_public_wrapper_accepts_data_tensors_and_one_readable_schedule():
    signature = inspect.signature(chunked_two_stream_gated_delta)

    assert tuple(signature.parameters) == DATA_ARGUMENTS + ("schedule",)
    assert all(
        parameter.default is inspect.Parameter.empty
        for parameter in signature.parameters.values()
    )


def test_public_wrapper_forwards_every_precomputed_schedule_tensor():
    schedule = _schedule()
    tensors = chunked_gated_delta._schedule_tensors(schedule)

    assert len(tensors) == chunked_gated_delta._SCHEDULE_TENSOR_COUNT
    assert all(
        tensor is getattr(schedule, name)
        for name, tensor in zip(
            chunked_gated_delta._SCHEDULE_FIELDS,
            tensors,
            strict=True,
        )
    )


def test_public_wrapper_rejects_stream_lengths_that_disagree_with_schedule():
    schedule = _schedule()
    inputs = _inputs_for(schedule)

    with pytest.raises(ValueError, match="clean stream must contain 16 tokens"):
        chunked_two_stream_gated_delta(inputs[0][:, :-1], *inputs[1:], schedule)

    noisy_mismatch = (*inputs[:5], inputs[5][:, :-1], *inputs[6:])
    with pytest.raises(ValueError, match="noisy stream must contain 8 tokens"):
        chunked_two_stream_gated_delta(*noisy_mismatch, schedule)


def test_custom_autograd_boundary_keeps_schedule_as_tensor_arguments():
    parameters = tuple(
        inspect.signature(_ChunkedTwoStreamGatedDelta.forward).parameters.values()
    )

    assert tuple(parameter.name for parameter in parameters[:11]) == (
        "ctx",
        *DATA_ARGUMENTS,
    )
    assert parameters[11].name == "schedule_tensors"
    assert parameters[11].kind is inspect.Parameter.VAR_POSITIONAL


def test_backward_contracts_query_vjp_against_noisy_final_state():
    source = textwrap.dedent(
        inspect.getsource(_ChunkedTwoStreamGatedDelta.backward)
    )
    tree = ast.parse(source)
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_noisy_output_vjp"
    )

    assert isinstance(call.args[1], ast.Attribute)
    assert isinstance(call.args[1].value, ast.Name)
    assert call.args[1].value.id == "noisy_context"
    assert call.args[1].attr == "final_state"


def test_backward_routes_fp32_state_injections_to_clean_recurrence(monkeypatch):
    schedule = _state_injection_schedule()
    inputs = tuple(
        tensor.requires_grad_(True) for tensor in _inputs_for(schedule)
    )
    state_shape = (1, 1, 1, 8, 8)
    sentinel = 256.5
    captured = []

    def clean_forward(data, _metadata):
        return SimpleNamespace(
            output=torch.zeros_like(data.clean_value),
            states=torch.zeros(state_shape, dtype=torch.bfloat16),
        )

    noisy_context = SimpleNamespace(
        final_state=torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    )

    def refinement_forward(_clean_context, data, _metadata):
        block_states = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        return None, noisy_context, block_states

    def state_backward(_context, _final_state_gradient):
        return StateChunkGradients(
            key=torch.zeros_like(inputs[6]),
            value=torch.zeros_like(inputs[7]),
            log_decay=torch.zeros_like(inputs[8]),
            beta=torch.zeros_like(inputs[9]),
            initial_state=torch.full(
                (1, 1, 8, 8),
                sentinel,
                dtype=torch.float32,
            ),
        )

    def clean_backward(_context, _output_gradient, state_injections):
        captured.append(state_injections.detach().clone())
        return CleanChunkGradients(
            query=torch.zeros_like(inputs[0]),
            key=torch.zeros_like(inputs[1]),
            value=torch.zeros_like(inputs[2]),
            log_decay=torch.zeros_like(inputs[3]),
            beta=torch.zeros_like(inputs[4]),
            initial_state=torch.zeros((1, 1, 8, 8), dtype=torch.float32),
        )

    monkeypatch.setattr(chunked_gated_delta, "_clean_forward", clean_forward)
    monkeypatch.setattr(
        chunked_gated_delta,
        "_refinement_forward",
        refinement_forward,
    )
    monkeypatch.setattr(
        chunked_gated_delta,
        "_noisy_output",
        lambda noisy_query, *_args: torch.zeros_like(noisy_query),
    )
    monkeypatch.setattr(
        chunked_gated_delta,
        "query_l2norm_forward",
        lambda tensor: (
            tensor,
            torch.ones_like(tensor[..., :1], dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        chunked_gated_delta,
        "query_l2norm_backward",
        lambda _query, _rstd, gradient: gradient.to(torch.bfloat16),
    )
    monkeypatch.setattr(
        chunked_gated_delta,
        "_noisy_output_vjp",
        lambda query, final_state, *_args: (
            torch.zeros_like(query),
            torch.zeros_like(final_state),
        ),
    )
    monkeypatch.setattr(
        chunked_gated_delta,
        "state_chunk_backward",
        state_backward,
    )
    monkeypatch.setattr(
        chunked_gated_delta,
        "clean_chunk_backward",
        clean_backward,
    )

    _, noisy_output = chunked_two_stream_gated_delta(*inputs, schedule)
    noisy_output.float().sum().backward()

    assert len(captured) == 1
    assert captured[0].dtype == torch.float32
    torch.testing.assert_close(
        captured[0],
        torch.full(state_shape, sentinel, dtype=torch.float32),
        rtol=0,
        atol=0,
    )


def test_grouped_block_final_read_and_vjp_match_explicit_qk_repeat():
    token_count = 11
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(1, token_count, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, token_count, dtype=torch.bool),
        loss_mask=torch.ones(1, token_count, dtype=torch.bool),
        modality_mask=torch.zeros(1, token_count, dtype=torch.bool),
        response_start=0,
        block_size=8,
    )
    schedule = TwoStreamSchedule.from_layout(layout)
    metadata = chunked_gated_delta._metadata(
        chunked_gated_delta._schedule_tensors(schedule)
    )
    torch.manual_seed(1001)
    query = torch.randn(
        1,
        token_count,
        2,
        3,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    final_state = torch.randn(2, 4, 3, 5, dtype=torch.float32, requires_grad=True)
    output_gradient = torch.randn(
        1,
        token_count,
        4,
        5,
        dtype=torch.bfloat16,
    )

    actual = chunked_gated_delta._read_block_final_states(
        query,
        final_state,
        metadata,
    )
    repeated_query = query.repeat_interleave(2, dim=2).float()
    token_to_block = torch.tensor([0] * 8 + [1] * 3)
    token_states = final_state.index_select(0, token_to_block)
    expected = torch.einsum(
        "thk,thkv->thv",
        repeated_query[0] * 3**-0.5,
        token_states,
    )[None].to(query)
    torch.testing.assert_close(actual, expected)

    actual.backward(output_gradient)
    query_gradient, state_gradient = chunked_gated_delta._noisy_output_vjp(
        query.detach(),
        final_state.detach(),
        output_gradient,
        metadata,
    )
    torch.testing.assert_close(query_gradient.to(query), query.grad)
    torch.testing.assert_close(state_gradient, final_state.grad)


def test_output_gradient_materializes_none_and_contiguous_buffers():
    reference = torch.zeros(1, 3, 4, 5, dtype=torch.bfloat16)
    storage = torch.randn(1, 3, 4, 10, dtype=torch.bfloat16)
    strided = storage[..., ::2]
    assert not strided.is_contiguous()

    missing = chunked_gated_delta._output_gradient(None, reference)
    copied = chunked_gated_delta._output_gradient(strided, reference)

    assert missing.is_contiguous()
    assert torch.count_nonzero(missing) == 0
    assert copied.is_contiguous()
    torch.testing.assert_close(copied, strided)


def test_fill_states_replace_entries_in_the_fresh_seed_buffer_in_place():
    source = inspect.getsource(chunked_gated_delta._refinement_forward)

    assert ".index_copy_(" in source
    assert ".index_copy(" not in source


def test_production_core_has_no_qk_repeat_host_sync_or_metadata_rebuild():
    source = Path(chunked_gated_delta.__file__).read_text()
    tree = ast.parse(source)
    forbidden_calls = {
        "_lower_chunk_refinement_metadata",
        "_lower_fla_sequences",
        "arange",
        "bool",
        "cpu",
        "from_layout",
        "item",
        "numpy",
        "prepare_chunk_indices",
        "prepare_chunk_offsets",
        "repeat",
        "repeat_interleave",
        "synchronize",
        "tolist",
    }
    calls = {
        node.func.attr
        if isinstance(node.func, ast.Attribute)
        else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }

    assert forbidden_calls.isdisjoint(calls)


def _schedule() -> TwoStreamSchedule:
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(1, 16, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, 8, dtype=torch.bool),
        loss_mask=torch.ones(1, 8, dtype=torch.bool),
        modality_mask=torch.zeros(1, 16, dtype=torch.bool),
        response_start=8,
        block_size=8,
    )
    return TwoStreamSchedule.from_layout(layout)


def _state_injection_schedule() -> TwoStreamSchedule:
    mask = torch.ones(1, 8, dtype=torch.bool)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=mask,
        noisy_attention_mask=mask,
        loss_mask=mask,
        modality_mask=torch.zeros_like(mask),
        response_start=0,
        block_size=8,
    )
    return TwoStreamSchedule.from_layout(layout)


def _inputs_for(schedule: TwoStreamSchedule) -> tuple[torch.Tensor, ...]:
    clean_tokens = schedule.clean_gather_index.numel()
    noisy_tokens = schedule.noisy_gather_index.numel()

    def stream(token_count: int) -> tuple[torch.Tensor, ...]:
        query = torch.zeros(1, token_count, 1, 8, dtype=torch.bfloat16)
        value = torch.zeros_like(query)
        log_decay = torch.zeros(1, token_count, 1, dtype=torch.float32)
        beta = torch.zeros(1, token_count, 1, dtype=torch.bfloat16)
        return query, query.clone(), value, log_decay, beta

    return (*stream(clean_tokens), *stream(noisy_tokens))
