from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.qwen3_5_dllm.fla_adapter import CleanChunkGradients
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.schedule import TwoStreamSchedule


DATA_ARGUMENTS = (
    "clean_query",
    "clean_key",
    "clean_value",
    "clean_log_decay",
    "clean_beta",
    "noisy_query",
    "noisy_key",
    "noisy_value",
    "noisy_log_decay",
    "noisy_beta",
)


def _fused_module():
    return importlib.import_module("models.qwen3_5_dllm.fused_gated_delta")


def _schedule(
    *,
    block_size: int,
    document_ids: tuple[int, ...],
    response_start: int,
    noisy_length: int,
) -> TwoStreamSchedule:
    clean_mask = torch.ones(1, len(document_ids), dtype=torch.bool)
    noisy_mask = torch.ones(1, noisy_length, dtype=torch.bool)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_mask,
        noisy_attention_mask=noisy_mask,
        loss_mask=noisy_mask,
        modality_mask=torch.zeros_like(clean_mask),
        document_ids=torch.tensor([document_ids], dtype=torch.long),
        response_start=response_start,
        block_size=block_size,
    )
    return TwoStreamSchedule.from_layout(layout)


def test_modules_import_without_cuda_triton_or_fla_initialization():
    assert _fused_module().__name__.endswith("fused_gated_delta")
    kernel = importlib.import_module("models.qwen3_5_dllm.kernels.fused_gated_delta")
    assert kernel.__name__.endswith("kernels.fused_gated_delta")


def test_public_wrapper_has_readable_schedule_and_optional_stride():
    module = _fused_module()
    signature = inspect.signature(module.fused_two_stream_gated_delta)

    assert tuple(signature.parameters) == DATA_ARGUMENTS + (
        "schedule",
        "checkpoint_stride",
    )
    assert signature.parameters["schedule"].default is inspect.Parameter.empty
    stride = signature.parameters["checkpoint_stride"]
    assert stride.kind is inspect.Parameter.KEYWORD_ONLY
    assert stride.default is None


@pytest.mark.parametrize(
    ("block_size", "expected"),
    [(1, 16), (2, 8), (4, 2), (8, 8), (16, 4), (32, 2)],
)
def test_default_checkpoint_stride_contract(block_size: int, expected: int):
    module = _fused_module()

    assert module.resolve_checkpoint_stride(block_size) == expected


def test_checkpoint_stride_override_must_divide_blocks_per_chunk():
    module = _fused_module()

    assert module.resolve_checkpoint_stride(8, requested=4) == 4
    with pytest.raises(ValueError, match="checkpoint stride.*divide"):
        module.resolve_checkpoint_stride(8, requested=3)
    with pytest.raises(ValueError, match="positive integer"):
        module.resolve_checkpoint_stride(8, requested=0)


def test_schedule_maps_prompt_holes_to_dense_clean_chunk_slots():
    schedule = _schedule(
        block_size=8,
        document_ids=(7,) * 64,
        response_start=24,
        noisy_length=40,
    )

    assert schedule.fla_chunk_block_index.shape == (1, 8)
    assert schedule.fla_chunk_block_index.tolist() == [[0, 0, 0, 0, 1, 2, 3, 4]]
    assert schedule.fla_chunk_block_valid.tolist() == [
        [False, False, False, True, True, True, True, True]
    ]
    assert schedule.fla_chunk_block_index.is_contiguous()
    assert schedule.fla_chunk_block_valid.is_contiguous()
    assert schedule.fla_chunk_block_index.dtype == torch.long
    assert schedule.fla_chunk_block_valid.dtype == torch.bool


def test_schedule_maps_packed_document_resets_inside_and_at_global_64():
    schedule = _schedule(
        block_size=4,
        document_ids=(10,) * 32 + (20,) * 32 + (30,) * 12,
        response_start=28,
        noisy_length=48,
    )

    assert schedule.clean_cu_seqlens.tolist() == [0, 32, 64, 76]
    assert schedule.clean_chunk_offsets.tolist() == [0, 32, 64]
    assert schedule.fla_chunk_block_index.tolist() == [
        [0] * 16,
        list(range(1, 9)) + [0] * 8,
        [9, 10, 11] + [0] * 13,
    ]
    assert schedule.fla_chunk_block_valid.tolist() == [
        [False] * 7 + [True] + [False] * 8,
        [True] * 8 + [False] * 8,
        [True] * 3 + [False] * 13,
    ]


def test_schedule_keeps_partial_tail_and_excludes_padded_block_slots():
    schedule = _schedule(
        block_size=8,
        document_ids=(4,) * 19,
        response_start=8,
        noisy_length=11,
    )

    assert schedule.block_lengths.tolist() == [8, 3]
    assert schedule.fla_chunk_block_index.tolist() == [[0, 0, 1, 0, 0, 0, 0, 0]]
    assert schedule.fla_chunk_block_valid.tolist() == [
        [False, True, True, False, False, False, False, False]
    ]


def test_schedule_uses_canonical_empty_dense_chunk_mapping():
    no_noisy = _schedule(
        block_size=8,
        document_ids=(1,) * 64,
        response_start=64,
        noisy_length=0,
    )
    empty_mask = torch.empty((1, 0), dtype=torch.bool)
    empty_layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=empty_mask,
        noisy_attention_mask=empty_mask,
        loss_mask=empty_mask,
        modality_mask=empty_mask,
        document_ids=torch.empty((1, 0), dtype=torch.long),
        response_start=0,
        block_size=8,
    )
    no_clean = TwoStreamSchedule.from_layout(empty_layout)

    assert no_noisy.fla_chunk_block_index.shape == (1, 8)
    assert torch.equal(
        no_noisy.fla_chunk_block_index,
        torch.zeros((1, 8), dtype=torch.long),
    )
    assert not torch.any(no_noisy.fla_chunk_block_valid)
    assert no_clean.fla_chunk_block_index.shape == (0, 8)
    assert no_clean.fla_chunk_block_valid.shape == (0, 8)
    assert no_clean.fla_chunk_block_index.is_contiguous()
    assert no_clean.fla_chunk_block_valid.is_contiguous()


def test_autograd_boundary_expands_schedule_and_keeps_stride_as_constexpr():
    module = _fused_module()
    parameters = tuple(
        inspect.signature(module._FusedTwoStreamGatedDelta.forward).parameters.values()
    )

    assert tuple(parameter.name for parameter in parameters[:11]) == (
        "ctx",
        *DATA_ARGUMENTS,
    )
    assert parameters[11].name == "schedule_tensors"
    assert parameters[11].kind is inspect.Parameter.VAR_POSITIONAL
    source = inspect.getsource(module.fused_two_stream_gated_delta)
    assert "*_schedule_tensors(schedule)" in source
    assert "ctx.schedule" not in inspect.getsource(module._FusedTwoStreamGatedDelta)


def test_backward_routes_fp32_state_injections_to_clean_recurrence(monkeypatch):
    module = _fused_module()
    schedule = _schedule(
        block_size=8,
        document_ids=(7,) * 8,
        response_start=0,
        noisy_length=8,
    )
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
            q=torch.zeros_like(data.clean_query),
            q_rstd=torch.ones_like(
                data.clean_query[..., :1],
                dtype=torch.float32,
            ),
            k=torch.zeros_like(data.clean_key),
            k_rstd=torch.ones_like(
                data.clean_key[..., :1],
                dtype=torch.float32,
            ),
        )

    def kernel_backward(_clean_context, data, *_args):
        return SimpleNamespace(
            clean_key=torch.zeros_like(data.clean_key, dtype=torch.float32),
            clean_value=torch.zeros_like(data.clean_value, dtype=torch.float32),
            clean_log_decay=torch.zeros_like(data.clean_log_decay),
            clean_beta=torch.zeros_like(data.clean_beta, dtype=torch.float32),
            noisy_query=torch.zeros_like(data.noisy_query, dtype=torch.float32),
            noisy_key=torch.zeros_like(data.noisy_key, dtype=torch.float32),
            noisy_value=torch.zeros_like(data.noisy_value, dtype=torch.float32),
            noisy_log_decay=torch.zeros_like(data.noisy_log_decay),
            noisy_beta=torch.zeros_like(data.noisy_beta, dtype=torch.float32),
            state_injections=torch.full(
                state_shape,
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

    monkeypatch.setattr(module, "_clean_forward", clean_forward)
    monkeypatch.setattr(
        module,
        "query_l2norm_forward",
        lambda tensor: (
            tensor,
            torch.ones_like(tensor[..., :1], dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        module,
        "query_l2norm_backward",
        lambda _query, _rstd, gradient: gradient.to(torch.bfloat16),
    )
    monkeypatch.setattr(
        module,
        "_kernel_forward",
        lambda _context, data, *_args: (
            torch.zeros_like(data.noisy_value),
            torch.empty(0, dtype=torch.bfloat16),
        ),
    )
    monkeypatch.setattr(module, "_kernel_backward", kernel_backward)
    monkeypatch.setattr(module, "clean_chunk_backward", clean_backward)

    _, noisy_output = module.fused_two_stream_gated_delta(*inputs, schedule)
    noisy_output.float().sum().backward()

    assert len(captured) == 1
    assert captured[0].dtype == torch.float32
    torch.testing.assert_close(
        captured[0],
        torch.full(state_shape, sentinel, dtype=torch.float32),
        rtol=0,
        atol=0,
    )


def test_forward_saves_bf16_strided_checkpoints_for_backward():
    module = _fused_module()
    source = inspect.getsource(module._FusedTwoStreamGatedDelta.forward)
    kernel_source = Path(
        importlib.import_module(
            "models.qwen3_5_dllm.kernels.fused_gated_delta"
        ).__file__
    ).read_text()

    assert "checkpoints" in source
    assert "save_for_backward" in source
    assert "torch.bfloat16" in kernel_source


def test_production_python_has_no_qk_repeat_sync_or_token_loop():
    module = _fused_module()
    source = Path(module.__file__).read_text()
    tree = ast.parse(source)
    forbidden_calls = {
        "bool",
        "cpu",
        "from_layout",
        "item",
        "numpy",
        "repeat",
        "repeat_interleave",
        "synchronize",
        "tolist",
    }
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }

    assert forbidden_calls.isdisjoint(calls)
    assert not any(
        isinstance(node, (ast.For, ast.While))
        and any(
            isinstance(child, ast.Name) and child.id in {"token", "position"}
            for child in ast.walk(node.target if isinstance(node, ast.For) else node)
        )
        for node in ast.walk(tree)
    )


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
