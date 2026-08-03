from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .backends import LinearAttentionCapabilityError, ResolvedLinearAttentionBackend
from .fla_adapter import require_pinned_fla
from .schedule import TwoStreamSchedule


_BACKENDS = ("fused", "chunked", "reference")


def two_stream_shortconv(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    schedule: TwoStreamSchedule,
    *,
    backend: ResolvedLinearAttentionBackend,
    activation: str | None = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply document-causal clean and block-local noisy depthwise convolutions."""
    activation = _normalize_activation(activation)
    _validate_inputs(clean, noisy, weight, bias, schedule, backend)

    if backend == "reference":
        return _reference_shortconv(
            clean, noisy, weight, bias, schedule, activation=activation
        )

    _validate_cuda_capability(clean, weight, schedule, backend)
    clean_output = _fla_clean_shortconv(
        clean, weight, bias, schedule, activation=activation
    )
    if backend == "chunked":
        noisy_output = _fla_noisy_shortconv(
            clean, noisy, weight, bias, schedule, activation=activation
        )
    else:
        from .kernels.shortconv import fused_shortconv

        noisy_output = fused_shortconv(
            clean,
            noisy,
            weight[:, 0, :],
            bias,
            schedule.noisy_conv_source_index,
            schedule.noisy_conv_source_valid,
            use_silu=activation is not None,
        )
    return clean_output, noisy_output


def _reference_shortconv(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    schedule: TwoStreamSchedule,
    *,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = torch.cat((clean, noisy), dim=0)
    coefficients = weight[:, 0, :]
    clean_output = _gather_reduce(
        combined,
        coefficients,
        bias,
        schedule.clean_conv_source_index,
        schedule.clean_conv_source_valid,
        activation,
    )
    noisy_output = _gather_reduce(
        combined,
        coefficients,
        bias,
        schedule.noisy_conv_source_index,
        schedule.noisy_conv_source_valid,
        activation,
    )
    return clean_output, noisy_output


def _gather_reduce(
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    source_index: torch.Tensor,
    source_valid: torch.Tensor,
    activation: str | None,
) -> torch.Tensor:
    output_tokens, width = source_index.shape
    if output_tokens == 0:
        return values.new_empty((0, values.shape[1]))
    sources = values.index_select(0, source_index.flatten()).reshape(
        output_tokens, width, values.shape[1]
    )
    sources = sources.masked_fill(~source_valid[..., None], 0)
    output = torch.einsum("nwc,cw->nc", sources, weight)
    if bias is not None:
        output = output + bias
    return F.silu(output) if activation is not None else output


def _fla_clean_shortconv(
    clean: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    schedule: TwoStreamSchedule,
    *,
    activation: str | None,
) -> torch.Tensor:
    if clean.shape[0] == 0:
        return clean.new_empty(clean.shape)
    causal_conv1d = _load_fla_causal_conv1d()
    output, _ = causal_conv1d(
        clean[None],
        weight[:, 0, :],
        bias,
        activation=activation,
        backend="triton",
        cu_seqlens=schedule.clean_cu_seqlens,
        chunk_indices=schedule.clean_conv_chunk_indices,
    )
    return output[0]


def _fla_noisy_shortconv(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    schedule: TwoStreamSchedule,
    *,
    activation: str | None,
) -> torch.Tensor:
    if noisy.shape[0] == 0:
        return noisy.new_empty(noisy.shape)
    causal_conv1d = _load_fla_causal_conv1d()
    initial_state = _block_initial_state(clean, schedule)
    output, _ = causal_conv1d(
        noisy[None],
        weight[:, 0, :],
        bias,
        initial_state=initial_state,
        activation=activation,
        backend="triton",
        cu_seqlens=schedule.noisy_block_cu_seqlens,
        chunk_indices=schedule.noisy_conv_chunk_indices,
    )
    return output[0]


def _block_initial_state(
    clean: torch.Tensor,
    schedule: TwoStreamSchedule,
) -> torch.Tensor:
    width = schedule.conv_width
    block_sources = schedule.noisy_conv_source_index.index_select(
        0, schedule.block_noisy_offsets
    )[:, : width - 1]
    block_source_valid = schedule.noisy_conv_source_valid.index_select(
        0, schedule.block_noisy_offsets
    )[:, : width - 1]
    if width == 1:
        history = clean.new_empty((block_sources.shape[0], 0, clean.shape[1]))
    else:
        history = clean.index_select(0, block_sources.flatten()).reshape(
            block_sources.shape[0], width - 1, clean.shape[1]
        )
        history = history.masked_fill(~block_source_valid[..., None], 0)
    padding = clean.new_zeros((block_sources.shape[0], clean.shape[1], 1))
    return torch.cat((padding, history.transpose(1, 2)), dim=2).contiguous()


def _load_fla_causal_conv1d() -> Callable:
    require_pinned_fla()
    try:
        from fla.modules.conv import causal_conv1d
    except ModuleNotFoundError as error:
        raise LinearAttentionCapabilityError(
            "production ShortConv backends require the pinned FLA package"
        ) from error
    return causal_conv1d


def _normalize_activation(activation: object) -> str | None:
    if activation is None:
        return None
    if activation in ("silu", "swish"):
        return "silu"
    raise ValueError("activation must be None, 'silu', or 'swish'")


def _validate_inputs(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    schedule: TwoStreamSchedule,
    backend: object,
) -> None:
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}; got {backend!r}")
    if not isinstance(schedule, TwoStreamSchedule):
        raise ValueError("schedule must be a TwoStreamSchedule")
    _require_rank("clean", clean, 2)
    _require_rank("noisy", noisy, 2)
    _require_rank("weight", weight, 3)
    channels = clean.shape[1]
    if noisy.shape[1] != channels:
        raise ValueError("clean and noisy must have the same channel count")
    if weight.shape[0] != channels or weight.shape[1] != 1:
        if weight.shape[1] != 1:
            raise ValueError("weight must be depthwise with shape [channels, 1, width]")
        raise ValueError(
            "weight must have shape [channels, 1, width] matching the inputs"
        )
    if weight.shape[2] != schedule.conv_width:
        raise ValueError("weight width must equal schedule.conv_width")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != channels):
        raise ValueError(f"bias must have shape ({channels},)")
    expected_clean = schedule.clean_gather_index.numel()
    expected_noisy = schedule.noisy_gather_index.numel()
    if clean.shape[0] != expected_clean:
        raise ValueError(f"clean must contain {expected_clean} flattened tokens")
    if noisy.shape[0] != expected_noisy:
        raise ValueError(f"noisy must contain {expected_noisy} flattened tokens")

    tensors = [clean, noisy, weight]
    if bias is not None:
        tensors.append(bias)
    if not all(tensor.dtype.is_floating_point for tensor in tensors):
        raise ValueError("ShortConv tensors must have floating-point dtype")
    if len({tensor.dtype for tensor in tensors}) != 1:
        raise ValueError("ShortConv tensors must have the same dtype")
    schedule_tensors = (
        schedule.clean_cu_seqlens,
        schedule.clean_conv_chunk_indices,
        schedule.block_lengths,
        schedule.noisy_block_cu_seqlens,
        schedule.noisy_conv_chunk_indices,
        schedule.clean_conv_source_index,
        schedule.noisy_conv_source_index,
        schedule.clean_conv_source_valid,
        schedule.noisy_conv_source_valid,
    )
    devices = {tensor.device for tensor in (*tensors, *schedule_tensors)}
    if len(devices) != 1:
        raise ValueError("ShortConv tensors and schedule must be on the same device")


def _validate_cuda_capability(
    clean: torch.Tensor,
    weight: torch.Tensor,
    schedule: TwoStreamSchedule,
    backend: ResolvedLinearAttentionBackend,
) -> None:
    if backend == "fused" and weight.shape[-1] > 4:
        raise LinearAttentionCapabilityError(
            "the fused ShortConv backend supports convolution widths of at most 4"
        )
    if clean.device.type != "cuda":
        raise LinearAttentionCapabilityError(
            f"ShortConv backend {backend!r} requires CUDA; got {clean.device.type!r}"
        )
    if clean.dtype != torch.bfloat16:
        raise LinearAttentionCapabilityError(
            f"ShortConv backend {backend!r} requires BF16 tensors"
        )
    if not schedule.production_constraints_validated:
        raise LinearAttentionCapabilityError(
            "production ShortConv backends require a production-validated schedule"
        )


def _require_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != rank:
        shape = None if not isinstance(tensor, torch.Tensor) else tuple(tensor.shape)
        raise ValueError(f"{name} must have rank {rank}; got shape {shape}")


__all__ = ["two_stream_shortconv"]
