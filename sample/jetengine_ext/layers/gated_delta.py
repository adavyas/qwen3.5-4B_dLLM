from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jetengine_ext.utils.context import get_je_tp


def _source_shape(parameter: nn.Parameter, shape: tuple[int, ...]) -> None:
    parameter.expected_source_shape = torch.Size(shape)


class SegmentedGatedDeltaLinear(nn.Module):
    """Q/K/V projection whose three head ranges are sharded independently."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_key_heads: int,
        num_value_heads: int,
        key_head_dim: int,
        value_head_dim: int,
    ) -> None:
        super().__init__()
        self.tp_size, self.tp_rank = get_je_tp()
        if num_key_heads % self.tp_size or num_value_heads % self.tp_size:
            raise ValueError(
                "Gated DeltaNet heads must be divisible by tensor parallel size"
            )
        self.global_segment_sizes = (
            num_key_heads * key_head_dim,
            num_key_heads * key_head_dim,
            num_value_heads * value_head_dim,
        )
        self.local_segment_sizes = tuple(
            size // self.tp_size for size in self.global_segment_sizes
        )
        self.weight = nn.Parameter(
            torch.empty(sum(self.local_segment_sizes), hidden_size)
        )
        _source_shape(self.weight, (sum(self.global_segment_sizes), hidden_size))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, parameter: nn.Parameter, source: torch.Tensor) -> None:
        if tuple(source.shape) != tuple(parameter.expected_source_shape):
            raise ValueError(
                f"expected source shape {tuple(parameter.expected_source_shape)}, "
                f"found {tuple(source.shape)}"
            )
        local_segments = []
        for global_segment, local_size in zip(
            source.split(self.global_segment_sizes, dim=0),
            self.local_segment_sizes,
            strict=True,
        ):
            local_segments.append(
                global_segment.narrow(0, self.tp_rank * local_size, local_size)
            )
        parameter.data.copy_(torch.cat(local_segments, dim=0).to(parameter.dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states, self.weight)


class SegmentedDepthwiseConv1d(nn.Module):
    """Depthwise ShortConv with the same segmented channel sharding as Q/K/V."""

    def __init__(self, projection: SegmentedGatedDeltaLinear, width: int) -> None:
        super().__init__()
        self.tp_size = projection.tp_size
        self.tp_rank = projection.tp_rank
        self.global_segment_sizes = projection.global_segment_sizes
        self.local_segment_sizes = projection.local_segment_sizes
        self.kernel_size = (width,)
        self.groups = sum(self.local_segment_sizes)
        self.weight = nn.Parameter(torch.empty(self.groups, 1, width))
        _source_shape(self.weight, (sum(self.global_segment_sizes), 1, width))
        self.weight.weight_loader = self.weight_loader
        self.register_parameter("bias", None)

    def weight_loader(self, parameter: nn.Parameter, source: torch.Tensor) -> None:
        if tuple(source.shape) != tuple(parameter.expected_source_shape):
            raise ValueError(
                f"expected source shape {tuple(parameter.expected_source_shape)}, "
                f"found {tuple(source.shape)}"
            )
        local_segments = []
        for global_segment, local_size in zip(
            source.split(self.global_segment_sizes, dim=0),
            self.local_segment_sizes,
            strict=True,
        ):
            local_segments.append(
                global_segment.narrow(0, self.tp_rank * local_size, local_size)
            )
        parameter.data.copy_(torch.cat(local_segments, dim=0).to(parameter.dtype))


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, head_dim: int, eps: float) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        normalized = hidden_states.float()
        variance = normalized.square().mean(dim=-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + self.variance_epsilon)
        normalized = self.weight * normalized.to(input_dtype)
        return (normalized * F.silu(gate.float())).to(input_dtype)


__all__ = [
    "Qwen3_5RMSNormGated",
    "SegmentedDepthwiseConv1d",
    "SegmentedGatedDeltaLinear",
]
