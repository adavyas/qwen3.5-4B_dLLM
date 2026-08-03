from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch.autograd.function import once_differentiable

from .backends import LinearAttentionCapabilityError
from .constants import FLA_CHUNK_SIZE
from .fla_adapter import (
    CleanChunkContext,
    clean_chunk_backward,
    clean_chunk_forward,
    query_l2norm_backward,
    query_l2norm_forward,
)
from .schedule import TwoStreamSchedule


DEFAULT_CHECKPOINT_STRIDE = {1: 16, 2: 8, 4: 2, 8: 8}


@dataclass(frozen=True, slots=True)
class _DataTensors:
    clean_query: torch.Tensor
    clean_key: torch.Tensor
    clean_value: torch.Tensor
    clean_log_decay: torch.Tensor
    clean_beta: torch.Tensor
    noisy_query: torch.Tensor
    noisy_key: torch.Tensor
    noisy_value: torch.Tensor
    noisy_log_decay: torch.Tensor
    noisy_beta: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in _DATA_FIELDS)


@dataclass(frozen=True, slots=True)
class _ScheduleTensors:
    clean_cu_seqlens: torch.Tensor
    clean_fla_chunk_indices: torch.Tensor
    clean_chunk_cu_seqlens: torch.Tensor
    clean_chunk_offsets: torch.Tensor
    clean_chunk_lengths: torch.Tensor
    fla_chunk_block_index: torch.Tensor
    fla_chunk_block_valid: torch.Tensor
    block_padded_noisy_index: torch.Tensor
    block_padded_noisy_valid: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in _SCHEDULE_FIELDS)


_DATA_FIELDS = tuple(field.name for field in fields(_DataTensors))
_SCHEDULE_FIELDS = tuple(field.name for field in fields(_ScheduleTensors))
_DATA_TENSOR_COUNT = len(_DATA_FIELDS)
_SCHEDULE_TENSOR_COUNT = len(_SCHEDULE_FIELDS)


def resolve_checkpoint_stride(
    block_size: int,
    *,
    chunk_size: int = FLA_CHUNK_SIZE,
    requested: int | None = None,
) -> int:
    """Resolve a bounded replay stride for one clean recurrence chunk."""
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise ValueError("block_size must be a positive integer")
    if block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if chunk_size != FLA_CHUNK_SIZE or chunk_size % block_size:
        raise ValueError("chunk size must be 64 and divisible by block_size")

    blocks_per_chunk = chunk_size // block_size
    if requested is None:
        stride = DEFAULT_CHECKPOINT_STRIDE.get(
            block_size,
            min(8, blocks_per_chunk),
        )
    else:
        if isinstance(requested, bool) or not isinstance(requested, int):
            raise ValueError("checkpoint stride must be a positive integer")
        if requested <= 0:
            raise ValueError("checkpoint stride must be a positive integer")
        stride = requested
    if blocks_per_chunk % stride:
        raise ValueError("checkpoint stride must divide the number of blocks per chunk")
    return stride


def fused_two_stream_gated_delta(
    clean_query: torch.Tensor,
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    clean_log_decay: torch.Tensor,
    clean_beta: torch.Tensor,
    noisy_query: torch.Tensor,
    noisy_key: torch.Tensor,
    noisy_value: torch.Tensor,
    noisy_log_decay: torch.Tensor,
    noisy_beta: torch.Tensor,
    schedule: TwoStreamSchedule,
    *,
    checkpoint_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run clean causal GDR with fused independent noisy-block refinement."""
    if not isinstance(schedule, TwoStreamSchedule):
        raise ValueError("schedule must be a TwoStreamSchedule")
    if not schedule.production_constraints_validated:
        raise LinearAttentionCapabilityError(
            "fused GDR requires a production-validated schedule"
        )
    _validate_schedule_token_counts(clean_query, noisy_query, schedule)
    stride = resolve_checkpoint_stride(
        schedule.block_size,
        chunk_size=schedule.chunk_size,
        requested=checkpoint_stride,
    )
    return _FusedTwoStreamGatedDelta.apply(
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
        *_schedule_tensors(schedule),
        stride,
    )


def _schedule_tensors(schedule: TwoStreamSchedule) -> tuple[torch.Tensor, ...]:
    return tuple(getattr(schedule, name) for name in _SCHEDULE_FIELDS)


class _FusedTwoStreamGatedDelta(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        *schedule_tensors,
    ):
        inputs = _DataTensors(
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
        )
        metadata, checkpoint_stride = _metadata_and_stride(schedule_tensors)
        _validate_inputs(inputs, metadata)

        clean_context = _clean_forward(inputs, metadata)
        if noisy_query.shape[1] == 0:
            noisy_output = noisy_value.new_empty(noisy_value.shape)
            checkpoints = _empty_checkpoints(
                clean_context,
                metadata,
                checkpoint_stride,
            )
        else:
            normalized_noisy_query, _ = query_l2norm_forward(noisy_query)
            normalized_noisy_key, _ = query_l2norm_forward(noisy_key)
            noisy_output, checkpoints = _kernel_forward(
                clean_context,
                inputs,
                normalized_noisy_query,
                normalized_noisy_key,
                metadata,
                checkpoint_stride,
            )

        ctx.set_materialize_grads(False)
        ctx.checkpoint_stride = checkpoint_stride
        ctx.save_for_backward(
            *inputs.as_tuple(),
            *metadata.as_tuple(),
            checkpoints,
        )
        return clean_context.output, noisy_output

    @staticmethod
    @once_differentiable
    def backward(ctx, clean_output_gradient, noisy_output_gradient):
        saved = ctx.saved_tensors
        inputs = _inputs(saved[:_DATA_TENSOR_COUNT])
        schedule_end = _DATA_TENSOR_COUNT + _SCHEDULE_TENSOR_COUNT
        metadata = _metadata(saved[_DATA_TENSOR_COUNT:schedule_end])
        checkpoints = saved[schedule_end]
        clean_context = _clean_forward(inputs, metadata)

        clean_output_gradient = _output_gradient(
            clean_output_gradient,
            clean_context.output,
        )
        if noisy_output_gradient is None or inputs.noisy_value.shape[1] == 0:
            local_gradients = _zero_local_gradients(inputs, clean_context)
        else:
            normalized_noisy_query, noisy_query_rstd = query_l2norm_forward(
                inputs.noisy_query
            )
            normalized_noisy_key, noisy_key_rstd = query_l2norm_forward(
                inputs.noisy_key
            )
            noisy_output_gradient = _output_gradient(
                noisy_output_gradient,
                inputs.noisy_value,
            )
            local_gradients = _kernel_backward(
                clean_context,
                inputs,
                normalized_noisy_query,
                normalized_noisy_key,
                noisy_output_gradient,
                checkpoints,
                metadata,
                ctx.checkpoint_stride,
            )

        clean_gradients = clean_chunk_backward(
            clean_context,
            clean_output_gradient,
            local_gradients.state_injections.contiguous(),
        )
        clean_key_gradient = query_l2norm_backward(
            clean_context.k,
            clean_context.k_rstd,
            local_gradients.clean_key.contiguous(),
        ).to(inputs.clean_key)

        if inputs.noisy_query.shape[1] == 0 or noisy_output_gradient is None:
            noisy_query_gradient = torch.zeros_like(inputs.noisy_query)
            noisy_key_gradient = torch.zeros_like(inputs.noisy_key)
        else:
            noisy_query_gradient = query_l2norm_backward(
                normalized_noisy_query,
                noisy_query_rstd,
                local_gradients.noisy_query.contiguous(),
            ).to(inputs.noisy_query)
            noisy_key_gradient = query_l2norm_backward(
                normalized_noisy_key,
                noisy_key_rstd,
                local_gradients.noisy_key.contiguous(),
            ).to(inputs.noisy_key)

        data_gradients = (
            clean_gradients.query,
            (clean_gradients.key + clean_key_gradient).contiguous(),
            (
                clean_gradients.value
                + local_gradients.clean_value.to(inputs.clean_value)
            ).contiguous(),
            (
                clean_gradients.log_decay
                + local_gradients.clean_log_decay.to(inputs.clean_log_decay)
            ).contiguous(),
            (
                clean_gradients.beta + local_gradients.clean_beta.to(inputs.clean_beta)
            ).contiguous(),
            noisy_query_gradient.contiguous(),
            noisy_key_gradient.contiguous(),
            local_gradients.noisy_value.to(inputs.noisy_value).contiguous(),
            local_gradients.noisy_log_decay.to(inputs.noisy_log_decay).contiguous(),
            local_gradients.noisy_beta.to(inputs.noisy_beta).contiguous(),
        )
        return (
            *data_gradients,
            *((None,) * _SCHEDULE_TENSOR_COUNT),
            None,
        )


def _kernel_forward(
    clean_context: CleanChunkContext,
    inputs: _DataTensors,
    normalized_noisy_query: torch.Tensor,
    normalized_noisy_key: torch.Tensor,
    metadata: _ScheduleTensors,
    checkpoint_stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernels.fused_gated_delta import fused_gated_delta_forward

    block_size = metadata.block_padded_noisy_index.shape[1]
    return fused_gated_delta_forward(
        clean_context.k,
        inputs.clean_value,
        inputs.clean_log_decay,
        inputs.clean_beta,
        normalized_noisy_query,
        normalized_noisy_key,
        inputs.noisy_value,
        inputs.noisy_log_decay,
        inputs.noisy_beta,
        clean_context.states,
        *metadata.as_tuple(),
        block_size=block_size,
        checkpoint_stride=checkpoint_stride,
    )


def _kernel_backward(
    clean_context: CleanChunkContext,
    inputs: _DataTensors,
    normalized_noisy_query: torch.Tensor,
    normalized_noisy_key: torch.Tensor,
    noisy_output_gradient: torch.Tensor,
    checkpoints: torch.Tensor,
    metadata: _ScheduleTensors,
    checkpoint_stride: int,
):
    from .kernels.fused_gated_delta import fused_gated_delta_backward

    block_size = metadata.block_padded_noisy_index.shape[1]
    return fused_gated_delta_backward(
        clean_context.k,
        inputs.clean_value,
        inputs.clean_log_decay,
        inputs.clean_beta,
        normalized_noisy_query,
        normalized_noisy_key,
        inputs.noisy_value,
        inputs.noisy_log_decay,
        inputs.noisy_beta,
        clean_context.states,
        noisy_output_gradient,
        checkpoints,
        *metadata.as_tuple(),
        block_size=block_size,
        checkpoint_stride=checkpoint_stride,
    )


def _clean_forward(
    inputs: _DataTensors,
    metadata: _ScheduleTensors,
) -> CleanChunkContext:
    initial_state = torch.zeros(
        metadata.clean_cu_seqlens.numel() - 1,
        inputs.clean_value.shape[2],
        inputs.clean_key.shape[-1],
        inputs.clean_value.shape[-1],
        dtype=torch.float32,
        device=inputs.clean_query.device,
    )
    return clean_chunk_forward(
        inputs.clean_query,
        inputs.clean_key,
        inputs.clean_value,
        inputs.clean_log_decay,
        inputs.clean_beta,
        metadata.clean_cu_seqlens,
        metadata.clean_fla_chunk_indices,
        metadata.clean_chunk_cu_seqlens,
        initial_state,
    )


def _empty_checkpoints(
    clean_context: CleanChunkContext,
    metadata: _ScheduleTensors,
    checkpoint_stride: int,
) -> torch.Tensor:
    blocks_per_chunk = metadata.fla_chunk_block_index.shape[1]
    checkpoint_count = (blocks_per_chunk - 1) // checkpoint_stride
    states = clean_context.states
    return states.new_empty(
        states.shape[0],
        states.shape[1],
        checkpoint_count,
        *states.shape[2:],
    )


def _inputs(tensors: tuple[torch.Tensor, ...]) -> _DataTensors:
    if len(tensors) != _DATA_TENSOR_COUNT:
        raise ValueError(
            f"expected {_DATA_TENSOR_COUNT} data tensors, got {len(tensors)}"
        )
    return _DataTensors(*tensors)


def _metadata(tensors: tuple[torch.Tensor, ...]) -> _ScheduleTensors:
    if len(tensors) != _SCHEDULE_TENSOR_COUNT:
        raise ValueError(
            f"expected {_SCHEDULE_TENSOR_COUNT} schedule tensors, got {len(tensors)}"
        )
    return _ScheduleTensors(*tensors)


def _metadata_and_stride(
    arguments: tuple[torch.Tensor | int, ...],
) -> tuple[_ScheduleTensors, int]:
    expected = _SCHEDULE_TENSOR_COUNT + 1
    if len(arguments) != expected:
        raise ValueError(
            f"expected {expected} schedule arguments, got {len(arguments)}"
        )
    *schedule_tensors, checkpoint_stride = arguments
    if not isinstance(checkpoint_stride, int):
        raise ValueError("checkpoint stride must be a positive integer")
    return _metadata(tuple(schedule_tensors)), checkpoint_stride


def _zero_local_gradients(
    inputs: _DataTensors,
    clean_context: CleanChunkContext,
):
    from .kernels.fused_gated_delta import FusedGatedDeltaGradients

    return FusedGatedDeltaGradients(
        clean_key=torch.zeros_like(clean_context.k, dtype=torch.float32),
        clean_value=torch.zeros_like(inputs.clean_value, dtype=torch.float32),
        clean_log_decay=torch.zeros_like(inputs.clean_log_decay),
        clean_beta=torch.zeros_like(inputs.clean_beta, dtype=torch.float32),
        noisy_query=torch.zeros_like(inputs.noisy_query, dtype=torch.float32),
        noisy_key=torch.zeros_like(inputs.noisy_key, dtype=torch.float32),
        noisy_value=torch.zeros_like(inputs.noisy_value, dtype=torch.float32),
        noisy_log_decay=torch.zeros_like(inputs.noisy_log_decay),
        noisy_beta=torch.zeros_like(inputs.noisy_beta, dtype=torch.float32),
        state_injections=torch.zeros_like(
            clean_context.states,
            dtype=torch.float32,
        ),
    )


def _output_gradient(
    gradient: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor:
    if gradient is None:
        return torch.zeros_like(reference)
    if gradient.shape != reference.shape:
        raise ValueError("output gradient has an unexpected shape")
    return gradient.to(reference).contiguous()


def _validate_schedule_token_counts(
    clean_query: torch.Tensor,
    noisy_query: torch.Tensor,
    schedule: TwoStreamSchedule,
) -> None:
    if clean_query.ndim < 2 or noisy_query.ndim < 2:
        raise ValueError("clean and noisy query tensors must include a token axis")
    expected_clean = schedule.clean_gather_index.numel()
    expected_noisy = schedule.noisy_gather_index.numel()
    if clean_query.shape[1] != expected_clean:
        raise ValueError(
            f"clean stream must contain {expected_clean} tokens; "
            f"got {clean_query.shape[1]}"
        )
    if noisy_query.shape[1] != expected_noisy:
        raise ValueError(
            f"noisy stream must contain {expected_noisy} tokens; "
            f"got {noisy_query.shape[1]}"
        )


def _validate_inputs(
    inputs: _DataTensors,
    metadata: _ScheduleTensors,
) -> None:
    clean_query = inputs.clean_query
    noisy_query = inputs.noisy_query
    if clean_query.ndim != 4 or clean_query.shape[0] != 1:
        raise ValueError("clean tensors must have physical batch size 1")
    if noisy_query.ndim != 4 or noisy_query.shape[0] != 1:
        raise ValueError("noisy tensors must have physical batch size 1")
    if inputs.clean_key.shape != clean_query.shape:
        raise ValueError("clean query and key must have identical shapes")
    if inputs.noisy_key.shape != noisy_query.shape:
        raise ValueError("noisy query and key must have identical shapes")
    if inputs.clean_value.shape[:2] != clean_query.shape[:2]:
        raise ValueError("clean value must match clean token dimensions")
    if inputs.noisy_value.shape[:2] != noisy_query.shape[:2]:
        raise ValueError("noisy value must match noisy token dimensions")
    if clean_query.shape[2:] != noisy_query.shape[2:]:
        raise ValueError("clean and noisy query topologies must match")
    if inputs.clean_value.shape[2:] != inputs.noisy_value.shape[2:]:
        raise ValueError("clean and noisy value topologies must match")

    query_heads = clean_query.shape[2]
    value_heads = inputs.clean_value.shape[2]
    if query_heads == 0 or value_heads % query_heads:
        raise ValueError("value heads must be divisible by nonzero query heads")
    if any(
        tensor.dtype != torch.bfloat16
        for tensor in (
            inputs.clean_query,
            inputs.clean_key,
            inputs.clean_value,
            inputs.clean_beta,
            inputs.noisy_query,
            inputs.noisy_key,
            inputs.noisy_value,
            inputs.noisy_beta,
        )
    ):
        raise ValueError("Q/K/V/beta tensors must use BF16 precision")
    if inputs.clean_log_decay.dtype != torch.float32:
        raise ValueError("clean_log_decay must use FP32 precision")
    if inputs.noisy_log_decay.dtype != torch.float32:
        raise ValueError("noisy_log_decay must use FP32 precision")
    if inputs.clean_log_decay.shape != inputs.clean_beta.shape:
        raise ValueError("clean log-decay and beta shapes must match")
    if inputs.noisy_log_decay.shape != inputs.noisy_beta.shape:
        raise ValueError("noisy log-decay and beta shapes must match")

    tensors = (*inputs.as_tuple(), *metadata.as_tuple())
    if any(tensor.device != clean_query.device for tensor in tensors):
        raise ValueError("data and schedule tensors must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("data and schedule tensors must be contiguous")
    chunk_count = metadata.clean_fla_chunk_indices.shape[0]
    if metadata.clean_chunk_offsets.shape != (chunk_count,):
        raise ValueError("clean chunk offsets must describe every FLA chunk")
    if metadata.clean_chunk_lengths.shape != (chunk_count,):
        raise ValueError("clean chunk lengths must describe every FLA chunk")
    if metadata.fla_chunk_block_index.shape != metadata.fla_chunk_block_valid.shape:
        raise ValueError("clean chunk block maps must have identical shapes")
    if metadata.fla_chunk_block_index.shape[0] != chunk_count:
        raise ValueError("clean chunk block maps must describe every FLA chunk")
    if metadata.block_padded_noisy_index.shape != (
        metadata.block_padded_noisy_valid.shape
    ):
        raise ValueError("padded noisy metadata must have identical shapes")
    if metadata.block_padded_noisy_index.shape[1] == 0:
        raise ValueError("padded noisy metadata must retain the block width")


__all__ = [
    "DEFAULT_CHECKPOINT_STRIDE",
    "fused_two_stream_gated_delta",
    "resolve_checkpoint_stride",
]
