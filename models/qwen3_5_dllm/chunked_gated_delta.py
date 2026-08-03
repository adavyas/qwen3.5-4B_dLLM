from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch.autograd.function import once_differentiable

from .backends import LinearAttentionCapabilityError
from .fla_adapter import (
    CleanChunkContext,
    StateChunkContext,
    clean_chunk_backward,
    clean_chunk_forward,
    query_l2norm_backward,
    query_l2norm_forward,
    state_chunk_backward,
    state_chunk_forward,
)
from .schedule import TwoStreamSchedule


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
    block_to_fla_chunk: torch.Tensor
    block_seed_is_fla_chunk_start: torch.Tensor
    fill_gather_index: torch.Tensor
    fill_cu_seqlens: torch.Tensor
    fill_chunk_indices: torch.Tensor
    fill_chunk_cu_seqlens: torch.Tensor
    fill_block_index: torch.Tensor
    fill_clean_chunk_index: torch.Tensor
    block_padded_noisy_index: torch.Tensor
    block_padded_noisy_valid: torch.Tensor
    noisy_to_block_padded_index: torch.Tensor
    noisy_block_cu_seqlens: torch.Tensor
    noisy_gdr_chunk_indices: torch.Tensor
    noisy_gdr_chunk_cu_seqlens: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in _SCHEDULE_FIELDS)


_DATA_FIELDS = tuple(field.name for field in fields(_DataTensors))
_SCHEDULE_FIELDS = tuple(field.name for field in fields(_ScheduleTensors))
_DATA_TENSOR_COUNT = len(_DATA_FIELDS)
_SCHEDULE_TENSOR_COUNT = len(_SCHEDULE_FIELDS)


def chunked_two_stream_gated_delta(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run clean causal GDR and independent block-final noisy refinements."""
    if not isinstance(schedule, TwoStreamSchedule):
        raise ValueError("schedule must be a TwoStreamSchedule")
    if not schedule.production_constraints_validated:
        raise LinearAttentionCapabilityError(
            "chunked GDR requires a production-validated schedule"
        )
    _validate_schedule_token_counts(clean_query, noisy_query, schedule)
    return _ChunkedTwoStreamGatedDelta.apply(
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
    )


def _schedule_tensors(schedule: TwoStreamSchedule) -> tuple[torch.Tensor, ...]:
    return tuple(getattr(schedule, name) for name in _SCHEDULE_FIELDS)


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


class _ChunkedTwoStreamGatedDelta(torch.autograd.Function):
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
        metadata = _metadata(schedule_tensors)
        _validate_inputs(inputs, metadata)

        clean_context = _clean_forward(inputs, metadata)
        _, noisy_context, block_states = _refinement_forward(
            clean_context,
            inputs,
            metadata,
        )
        noisy_output = _noisy_output(
            noisy_query,
            noisy_context,
            block_states,
            metadata,
        )

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*inputs.as_tuple(), *schedule_tensors)
        return clean_context.output, noisy_output

    @staticmethod
    @once_differentiable
    def backward(ctx, clean_output_gradient, noisy_output_gradient):
        saved = ctx.saved_tensors
        inputs = _inputs(saved[:_DATA_TENSOR_COUNT])
        metadata = _metadata(saved[_DATA_TENSOR_COUNT:])

        clean_context = _clean_forward(inputs, metadata)
        clean_output_gradient = _output_gradient(
            clean_output_gradient,
            inputs.clean_value,
        )
        chunk_injections = torch.zeros_like(
            clean_context.states,
            dtype=torch.float32,
        )
        fill_key_gradient = torch.zeros_like(inputs.clean_key)
        fill_value_gradient = torch.zeros_like(inputs.clean_value)
        fill_log_decay_gradient = torch.zeros_like(inputs.clean_log_decay)
        fill_beta_gradient = torch.zeros_like(inputs.clean_beta)

        if noisy_output_gradient is None or inputs.noisy_value.shape[1] == 0:
            noisy_gradients = tuple(
                torch.zeros_like(tensor) for tensor in inputs.as_tuple()[5:]
            )
        else:
            fill_context, noisy_context, _ = _refinement_forward(
                clean_context,
                inputs,
                metadata,
            )
            if noisy_context is None:
                raise RuntimeError(
                    "nonempty noisy input did not produce a state context"
                )
            normalized_query, query_rstd = query_l2norm_forward(
                inputs.noisy_query
            )
            noisy_output_gradient = _output_gradient(
                noisy_output_gradient,
                inputs.noisy_value,
            )
            normalized_query_gradient, final_state_gradient = _noisy_output_vjp(
                normalized_query,
                noisy_context.final_state,
                noisy_output_gradient,
                metadata,
            )
            noisy_query_gradient = query_l2norm_backward(
                normalized_query,
                query_rstd,
                normalized_query_gradient,
            ).to(inputs.noisy_query)
            state_gradients = state_chunk_backward(
                noisy_context,
                final_state_gradient,
            )
            seed_gradient = state_gradients.initial_state
            noisy_gradients = (
                noisy_query_gradient,
                state_gradients.key,
                state_gradients.value,
                state_gradients.log_decay,
                state_gradients.beta,
            )

            _add_chunk_start_injections(
                chunk_injections,
                seed_gradient,
                metadata,
            )
            if fill_context is not None:
                fill_gradients = state_chunk_backward(
                    fill_context,
                    seed_gradient.index_select(
                        0,
                        metadata.fill_block_index,
                    ).contiguous(),
                )
                chunk_injections[0].index_add_(
                    0,
                    metadata.fill_clean_chunk_index,
                    fill_gradients.initial_state,
                )
                fill_key_gradient = _scatter_fill_gradient(
                    fill_gradients.key,
                    metadata.fill_gather_index,
                    inputs.clean_key,
                )
                fill_value_gradient = _scatter_fill_gradient(
                    fill_gradients.value,
                    metadata.fill_gather_index,
                    inputs.clean_value,
                )
                fill_log_decay_gradient = _scatter_fill_gradient(
                    fill_gradients.log_decay,
                    metadata.fill_gather_index,
                    inputs.clean_log_decay,
                )
                fill_beta_gradient = _scatter_fill_gradient(
                    fill_gradients.beta,
                    metadata.fill_gather_index,
                    inputs.clean_beta,
                )

        clean_gradients = clean_chunk_backward(
            clean_context,
            clean_output_gradient,
            chunk_injections.contiguous(),
        )
        data_gradients = (
            clean_gradients.query,
            (clean_gradients.key + fill_key_gradient).contiguous(),
            (clean_gradients.value + fill_value_gradient).contiguous(),
            (
                clean_gradients.log_decay + fill_log_decay_gradient
            ).contiguous(),
            (clean_gradients.beta + fill_beta_gradient).contiguous(),
            *noisy_gradients,
        )
        return (*data_gradients, *((None,) * _SCHEDULE_TENSOR_COUNT))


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


def _refinement_forward(
    clean_context: CleanChunkContext,
    inputs: _DataTensors,
    metadata: _ScheduleTensors,
) -> tuple[StateChunkContext | None, StateChunkContext | None, torch.Tensor]:
    block_states = clean_context.states[0].index_select(
        0,
        metadata.block_to_fla_chunk,
    ).float()

    fill_context = _fill_forward(
        clean_context,
        inputs.clean_key,
        inputs.clean_value,
        inputs.clean_log_decay,
        inputs.clean_beta,
        metadata,
    )
    if fill_context is not None:
        block_states.index_copy_(
            0,
            metadata.fill_block_index,
            fill_context.final_state,
        )
    block_states = block_states.contiguous()

    noisy_context = None
    if inputs.noisy_key.shape[1] != 0:
        noisy_context = state_chunk_forward(
            inputs.noisy_key,
            inputs.noisy_value,
            inputs.noisy_log_decay,
            inputs.noisy_beta,
            block_states,
            metadata.noisy_block_cu_seqlens,
            metadata.noisy_gdr_chunk_indices,
            metadata.noisy_gdr_chunk_cu_seqlens,
        )
    return fill_context, noisy_context, block_states


def _fill_forward(
    clean_context: CleanChunkContext,
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    clean_log_decay: torch.Tensor,
    clean_beta: torch.Tensor,
    metadata: _ScheduleTensors,
) -> StateChunkContext | None:
    if metadata.fill_gather_index.numel() == 0:
        return None
    initial_state = clean_context.states[0].index_select(
        0,
        metadata.fill_clean_chunk_index,
    ).float().contiguous()
    return state_chunk_forward(
        _gather_tokens(clean_key, metadata.fill_gather_index),
        _gather_tokens(clean_value, metadata.fill_gather_index),
        _gather_tokens(clean_log_decay, metadata.fill_gather_index),
        _gather_tokens(clean_beta, metadata.fill_gather_index),
        initial_state,
        metadata.fill_cu_seqlens,
        metadata.fill_chunk_indices,
        metadata.fill_chunk_cu_seqlens,
    )


def _noisy_output(
    noisy_query: torch.Tensor,
    noisy_context: StateChunkContext | None,
    block_states: torch.Tensor,
    metadata: _ScheduleTensors,
) -> torch.Tensor:
    if noisy_context is None:
        return noisy_query.new_empty(
            1,
            0,
            block_states.shape[1],
            block_states.shape[-1],
        )
    normalized_query, _ = query_l2norm_forward(noisy_query)
    return _read_block_final_states(
        normalized_query,
        noisy_context.final_state,
        metadata,
    )


def _read_block_final_states(
    normalized_query: torch.Tensor,
    final_state: torch.Tensor,
    metadata: _ScheduleTensors,
) -> torch.Tensor:
    padded_query = _pad_noisy_tokens(
        normalized_query[0],
        metadata,
    ).float()
    block_count, block_size, query_heads, key_size = padded_query.shape
    value_heads, value_size = final_state.shape[1], final_state.shape[-1]
    groups = value_heads // query_heads
    grouped_state = final_state.reshape(
        block_count,
        query_heads,
        groups,
        key_size,
        value_size,
    )
    padded_output = torch.einsum(
        "nbhk,nhgkv->nbhgv",
        padded_query,
        grouped_state,
    ).mul(key_size**-0.5)
    padded_output = padded_output.reshape(
        block_count,
        block_size,
        value_heads,
        value_size,
    )
    padded_output = padded_output.masked_fill(
        ~metadata.block_padded_noisy_valid[..., None, None],
        0,
    )
    return padded_output.reshape(
        block_count * block_size,
        value_heads,
        value_size,
    ).index_select(
        0,
        metadata.noisy_to_block_padded_index,
    )[None].to(normalized_query)


def _noisy_output_vjp(
    normalized_query: torch.Tensor,
    final_state: torch.Tensor,
    output_gradient: torch.Tensor,
    metadata: _ScheduleTensors,
) -> tuple[torch.Tensor, torch.Tensor]:
    padded_query = _pad_noisy_tokens(normalized_query[0], metadata).float()
    padded_gradient = _pad_noisy_tokens(output_gradient[0], metadata).float()
    block_count, block_size, query_heads, key_size = padded_query.shape
    value_heads, value_size = final_state.shape[1], final_state.shape[-1]
    groups = value_heads // query_heads
    grouped_gradient = padded_gradient.reshape(
        block_count,
        block_size,
        query_heads,
        groups,
        value_size,
    )
    grouped_state = final_state.reshape(
        block_count,
        query_heads,
        groups,
        key_size,
        value_size,
    )
    scale = key_size**-0.5
    query_gradient = torch.einsum(
        "nbhgv,nhgkv->nbhk",
        grouped_gradient,
        grouped_state,
    ).mul(scale)
    final_state_gradient = torch.einsum(
        "nbhk,nbhgv->nhgkv",
        padded_query,
        grouped_gradient,
    ).mul(scale)
    query_gradient = query_gradient.reshape(
        block_count * block_size,
        query_heads,
        key_size,
    ).index_select(
        0,
        metadata.noisy_to_block_padded_index,
    )[None]
    return (
        query_gradient.contiguous(),
        final_state_gradient.reshape_as(final_state).contiguous(),
    )


def _pad_noisy_tokens(
    tensor: torch.Tensor,
    metadata: _ScheduleTensors,
) -> torch.Tensor:
    block_count, block_size = metadata.block_padded_noisy_index.shape
    padded = tensor.index_select(
        0,
        metadata.block_padded_noisy_index.flatten(),
    ).reshape(block_count, block_size, *tensor.shape[1:])
    return padded.masked_fill(
        ~metadata.block_padded_noisy_valid.reshape(
            block_count,
            block_size,
            *((1,) * (tensor.ndim - 1)),
        ),
        0,
    )


def _add_chunk_start_injections(
    chunk_injections: torch.Tensor,
    seed_gradient: torch.Tensor,
    metadata: _ScheduleTensors,
) -> None:
    start_gradient = seed_gradient * metadata.block_seed_is_fla_chunk_start.to(
        dtype=torch.float32,
    ).reshape(-1, 1, 1, 1)
    chunk_injections[0].index_add_(
        0,
        metadata.block_to_fla_chunk,
        start_gradient,
    )


def _scatter_fill_gradient(
    fill_gradient: torch.Tensor,
    gather_index: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    gradient = torch.zeros_like(reference)
    gradient.index_add_(1, gather_index, fill_gradient)
    return gradient


def _gather_tokens(tensor: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return tensor.index_select(1, index).contiguous()


def _output_gradient(
    gradient: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor:
    if gradient is None:
        return torch.zeros_like(reference)
    if gradient.shape != reference.shape:
        raise ValueError("output gradient has an unexpected shape")
    return gradient.to(reference).contiguous()


def _validate_inputs(
    inputs: _DataTensors,
    metadata: _ScheduleTensors,
) -> None:
    clean_query = inputs.clean_query
    clean_key = inputs.clean_key
    clean_value = inputs.clean_value
    clean_log_decay = inputs.clean_log_decay
    clean_beta = inputs.clean_beta
    noisy_query = inputs.noisy_query
    noisy_key = inputs.noisy_key
    noisy_value = inputs.noisy_value
    noisy_log_decay = inputs.noisy_log_decay
    noisy_beta = inputs.noisy_beta
    if clean_query.ndim != 4 or clean_query.shape[0] != 1:
        raise ValueError("clean tensors must have physical batch size 1")
    if noisy_query.ndim != 4 or noisy_query.shape[0] != 1:
        raise ValueError("noisy tensors must have physical batch size 1")
    if clean_key.shape != clean_query.shape:
        raise ValueError("clean query and key must have identical shapes")
    if noisy_key.shape != noisy_query.shape:
        raise ValueError("noisy query and key must have identical shapes")
    if clean_value.shape[:2] != clean_query.shape[:2]:
        raise ValueError("clean value must match clean token dimensions")
    if noisy_value.shape[:2] != noisy_query.shape[:2]:
        raise ValueError("noisy value must match noisy token dimensions")
    if clean_query.shape[2:] != noisy_query.shape[2:]:
        raise ValueError("clean and noisy query topologies must match")
    if clean_value.shape[2:] != noisy_value.shape[2:]:
        raise ValueError("clean and noisy value topologies must match")

    query_heads = clean_query.shape[2]
    value_heads = clean_value.shape[2]
    if query_heads == 0 or value_heads % query_heads:
        raise ValueError("value heads must be divisible by nonzero query heads")
    if any(
        tensor.dtype != torch.bfloat16
        for tensor in (
            clean_query,
            clean_key,
            clean_value,
            clean_beta,
            noisy_query,
            noisy_key,
            noisy_value,
            noisy_beta,
        )
    ):
        raise ValueError("Q/K/V/beta tensors must use BF16 precision")
    if clean_log_decay.dtype != torch.float32:
        raise ValueError("clean_log_decay must use FP32 precision")
    if noisy_log_decay.dtype != torch.float32:
        raise ValueError("noisy_log_decay must use FP32 precision")
    if clean_log_decay.shape != clean_beta.shape:
        raise ValueError("clean log-decay and beta shapes must match")
    if noisy_log_decay.shape != noisy_beta.shape:
        raise ValueError("noisy log-decay and beta shapes must match")

    tensors = (*inputs.as_tuple(), *metadata.as_tuple())
    if any(tensor.device != clean_query.device for tensor in tensors):
        raise ValueError("data and schedule tensors must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("data and schedule tensors must be contiguous")
    if metadata.block_padded_noisy_index.shape != (
        metadata.block_to_fla_chunk.shape[0],
        metadata.block_padded_noisy_valid.shape[1],
    ):
        raise ValueError("padded noisy metadata has inconsistent shapes")
    if metadata.block_padded_noisy_valid.shape != (
        metadata.block_to_fla_chunk.shape[0],
        metadata.block_padded_noisy_index.shape[1],
    ):
        raise ValueError("padded noisy validity has inconsistent shapes")
    if metadata.noisy_to_block_padded_index.shape != (noisy_query.shape[1],):
        raise ValueError("noisy reverse map must contain every noisy token")
    if metadata.fill_block_index.shape != metadata.fill_clean_chunk_index.shape:
        raise ValueError("fill block and clean-chunk maps must align")


__all__ = ["chunked_two_stream_gated_delta"]
