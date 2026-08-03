from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from ..backends import LinearAttentionCapabilityError


_PARAMETER_PARTIAL_TOKENS = 64
_PARAMETER_BLOCK_CHANNELS = 32


try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR: ModuleNotFoundError | None = error
else:
    _TRITON_IMPORT_ERROR = None


if triton is not None:

    @triton.jit
    def _shortconv_forward_kernel(
        clean,
        noisy,
        weight,
        bias,
        source_index,
        source_valid,
        output,
        clean_tokens: tl.constexpr,
        channels: tl.constexpr,
        width: tl.constexpr,
        block_channels: tl.constexpr,
        has_bias: tl.constexpr,
        use_silu: tl.constexpr,
    ):
        output_index = tl.program_id(0)
        channel = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
        channel_valid = channel < channels
        accumulator = tl.zeros((block_channels,), dtype=tl.float32)

        for tap in tl.static_range(0, width):
            source = tl.load(source_index + output_index * width + tap)
            valid = tl.load(source_valid + output_index * width + tap)
            from_clean = source < clean_tokens
            clean_value = tl.load(
                clean + source * channels + channel,
                mask=channel_valid & valid & from_clean,
                other=0.0,
            ).to(tl.float32)
            noisy_value = tl.load(
                noisy + (source - clean_tokens) * channels + channel,
                mask=channel_valid & valid & ~from_clean,
                other=0.0,
            ).to(tl.float32)
            coefficient = tl.load(
                weight + channel * width + tap,
                mask=channel_valid,
                other=0.0,
            ).to(tl.float32)
            accumulator += (clean_value + noisy_value) * coefficient

        if has_bias:
            accumulator += tl.load(bias + channel, mask=channel_valid).to(tl.float32)
        if use_silu:
            accumulator *= tl.sigmoid(accumulator)
        tl.store(
            output + output_index * channels + channel,
            accumulator,
            mask=channel_valid,
        )

    @triton.jit
    def _shortconv_input_backward_kernel(
        clean,
        noisy,
        weight,
        bias,
        source_index,
        source_valid,
        output_gradient,
        clean_gradient,
        noisy_gradient,
        clean_tokens: tl.constexpr,
        channels: tl.constexpr,
        width: tl.constexpr,
        block_channels: tl.constexpr,
        has_bias: tl.constexpr,
        use_silu: tl.constexpr,
    ):
        output_index = tl.program_id(0)
        channel = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
        channel_valid = channel < channels
        preactivation = tl.zeros((block_channels,), dtype=tl.float32)

        for tap in tl.static_range(0, width):
            source = tl.load(source_index + output_index * width + tap)
            valid = tl.load(source_valid + output_index * width + tap)
            from_clean = source < clean_tokens
            clean_value = tl.load(
                clean + source * channels + channel,
                mask=channel_valid & valid & from_clean,
                other=0.0,
            ).to(tl.float32)
            noisy_value = tl.load(
                noisy + (source - clean_tokens) * channels + channel,
                mask=channel_valid & valid & ~from_clean,
                other=0.0,
            ).to(tl.float32)
            coefficient = tl.load(
                weight + channel * width + tap,
                mask=channel_valid,
                other=0.0,
            ).to(tl.float32)
            preactivation += (clean_value + noisy_value) * coefficient

        if has_bias:
            preactivation += tl.load(bias + channel, mask=channel_valid).to(tl.float32)
        gradient = tl.load(
            output_gradient + output_index * channels + channel,
            mask=channel_valid,
            other=0.0,
        ).to(tl.float32)
        if use_silu:
            sigmoid = tl.sigmoid(preactivation)
            gradient *= sigmoid * (1.0 + preactivation * (1.0 - sigmoid))
        for tap in tl.static_range(0, width):
            source = tl.load(source_index + output_index * width + tap)
            valid = tl.load(source_valid + output_index * width + tap)
            from_clean = source < clean_tokens
            coefficient = tl.load(
                weight + channel * width + tap,
                mask=channel_valid,
                other=0.0,
            ).to(tl.float32)
            tl.atomic_add(
                clean_gradient + source * channels + channel,
                gradient * coefficient,
                mask=channel_valid & valid & from_clean,
            )
            tl.atomic_add(
                noisy_gradient + (source - clean_tokens) * channels + channel,
                gradient * coefficient,
                mask=channel_valid & valid & ~from_clean,
            )

    @triton.jit
    def _shortconv_parameter_partials_kernel(
        clean,
        noisy,
        weight,
        bias,
        source_index,
        source_valid,
        output_gradient,
        weight_partials,
        bias_partials,
        output_tokens,
        clean_tokens: tl.constexpr,
        channels: tl.constexpr,
        width: tl.constexpr,
        block_tokens: tl.constexpr,
        block_channels: tl.constexpr,
        has_bias: tl.constexpr,
        use_silu: tl.constexpr,
    ):
        partial_index = tl.program_id(0)
        output_index = partial_index * block_tokens + tl.arange(0, block_tokens)
        channel = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
        output_valid = output_index < output_tokens
        channel_valid = channel < channels
        value_valid = output_valid[:, None] & channel_valid[None, :]
        preactivation = tl.zeros((block_tokens, block_channels), dtype=tl.float32)

        for tap in tl.static_range(0, width):
            source = tl.load(
                source_index + output_index * width + tap,
                mask=output_valid,
                other=0,
            )
            valid = tl.load(
                source_valid + output_index * width + tap,
                mask=output_valid,
                other=0,
            )
            from_clean = source < clean_tokens
            clean_value = tl.load(
                clean + source[:, None] * channels + channel[None, :],
                mask=value_valid & valid[:, None] & from_clean[:, None],
                other=0.0,
            ).to(tl.float32)
            noisy_value = tl.load(
                noisy + (source - clean_tokens)[:, None] * channels + channel[None, :],
                mask=value_valid & valid[:, None] & ~from_clean[:, None],
                other=0.0,
            ).to(tl.float32)
            coefficient = tl.load(
                weight + channel * width + tap,
                mask=channel_valid,
                other=0.0,
            ).to(tl.float32)
            preactivation += (clean_value + noisy_value) * coefficient[None, :]

        if has_bias:
            preactivation += tl.load(bias + channel, mask=channel_valid, other=0.0)[
                None, :
            ].to(tl.float32)
        gradient = tl.load(
            output_gradient + output_index[:, None] * channels + channel[None, :],
            mask=value_valid,
            other=0.0,
        ).to(tl.float32)
        if use_silu:
            sigmoid = tl.sigmoid(preactivation)
            gradient *= sigmoid * (1.0 + preactivation * (1.0 - sigmoid))
        if has_bias:
            bias_partial = tl.sum(gradient, axis=0)
            tl.store(
                bias_partials + partial_index * channels + channel,
                bias_partial,
                mask=channel_valid,
            )

        for tap in tl.static_range(0, width):
            source = tl.load(
                source_index + output_index * width + tap,
                mask=output_valid,
                other=0,
            )
            valid = tl.load(
                source_valid + output_index * width + tap,
                mask=output_valid,
                other=0,
            )
            from_clean = source < clean_tokens
            clean_value = tl.load(
                clean + source[:, None] * channels + channel[None, :],
                mask=value_valid & valid[:, None] & from_clean[:, None],
                other=0.0,
            ).to(tl.float32)
            noisy_value = tl.load(
                noisy + (source - clean_tokens)[:, None] * channels + channel[None, :],
                mask=value_valid & valid[:, None] & ~from_clean[:, None],
                other=0.0,
            ).to(tl.float32)
            weight_partial = tl.sum(gradient * (clean_value + noisy_value), axis=0)
            tl.store(
                weight_partials
                + partial_index * channels * width
                + channel * width
                + tap,
                weight_partial,
                mask=channel_valid,
            )

    @triton.jit
    def _shortconv_parameter_reduce_kernel(
        weight_partials,
        bias_partials,
        weight_gradient,
        bias_gradient,
        partial_count,
        channels: tl.constexpr,
        width: tl.constexpr,
        block_channels: tl.constexpr,
        has_bias: tl.constexpr,
    ):
        channel = tl.program_id(0) * block_channels + tl.arange(0, block_channels)
        channel_valid = channel < channels

        if has_bias:
            bias_sum = tl.zeros((block_channels,), dtype=tl.float32)
            for partial_index in range(0, partial_count):
                bias_sum += tl.load(
                    bias_partials + partial_index * channels + channel,
                    mask=channel_valid,
                    other=0.0,
                )
            tl.store(bias_gradient + channel, bias_sum, mask=channel_valid)

        for tap in tl.static_range(0, width):
            weight_sum = tl.zeros((block_channels,), dtype=tl.float32)
            for partial_index in range(0, partial_count):
                weight_sum += tl.load(
                    weight_partials
                    + partial_index * channels * width
                    + channel * width
                    + tap,
                    mask=channel_valid,
                    other=0.0,
                )
            tl.store(
                weight_gradient + channel * width + tap,
                weight_sum,
                mask=channel_valid,
            )


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        clean: torch.Tensor,
        noisy: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        source_index: torch.Tensor,
        source_valid: torch.Tensor,
        use_silu: bool,
    ) -> torch.Tensor:
        _require_triton()
        assert triton is not None
        bias_tensor = clean.new_empty(0) if bias is None else bias
        output = torch.empty_like(noisy)
        channels = clean.shape[1]
        block_channels = min(128, triton.next_power_of_2(channels))
        grid = (noisy.shape[0], triton.cdiv(channels, block_channels))
        _shortconv_forward_kernel[grid](
            clean,
            noisy,
            weight,
            bias_tensor,
            source_index,
            source_valid,
            output,
            clean_tokens=clean.shape[0],
            channels=channels,
            width=weight.shape[1],
            block_channels=block_channels,
            has_bias=bias is not None,
            use_silu=use_silu,
            num_warps=4,
        )
        ctx.save_for_backward(
            clean,
            noisy,
            weight,
            bias_tensor,
            source_index,
            source_valid,
        )
        ctx.has_bias = bias is not None
        ctx.use_silu = use_silu
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, output_gradient: torch.Tensor):
        _require_triton()
        assert triton is not None
        clean, noisy, weight, bias, source_index, source_valid = ctx.saved_tensors
        clean_gradient = torch.zeros_like(clean, dtype=torch.float32)
        noisy_gradient = torch.zeros_like(noisy, dtype=torch.float32)
        weight_gradient = torch.empty_like(weight, dtype=torch.float32)
        bias_gradient = torch.empty_like(bias, dtype=torch.float32)
        channels = clean.shape[1]
        block_channels = min(128, triton.next_power_of_2(channels))
        parameter_block_channels = min(
            _PARAMETER_BLOCK_CHANNELS, triton.next_power_of_2(channels)
        )
        output_gradient = output_gradient.contiguous()

        input_grid = (noisy.shape[0], triton.cdiv(channels, block_channels))
        _shortconv_input_backward_kernel[input_grid](
            clean,
            noisy,
            weight,
            bias,
            source_index,
            source_valid,
            output_gradient,
            clean_gradient,
            noisy_gradient,
            clean_tokens=clean.shape[0],
            channels=channels,
            width=weight.shape[1],
            block_channels=block_channels,
            has_bias=ctx.has_bias,
            use_silu=ctx.use_silu,
            num_warps=4,
        )

        partial_count = triton.cdiv(noisy.shape[0], _PARAMETER_PARTIAL_TOKENS)
        weight_partials = torch.empty(
            (partial_count, *weight.shape),
            device=weight.device,
            dtype=torch.float32,
        )
        bias_partials = torch.empty(
            (partial_count, channels) if ctx.has_bias else (0,),
            device=weight.device,
            dtype=torch.float32,
        )
        partial_grid = (
            partial_count,
            triton.cdiv(channels, parameter_block_channels),
        )
        _shortconv_parameter_partials_kernel[partial_grid](
            clean,
            noisy,
            weight,
            bias,
            source_index,
            source_valid,
            output_gradient,
            weight_partials,
            bias_partials,
            noisy.shape[0],
            clean_tokens=clean.shape[0],
            channels=channels,
            width=weight.shape[1],
            block_tokens=_PARAMETER_PARTIAL_TOKENS,
            block_channels=parameter_block_channels,
            has_bias=ctx.has_bias,
            use_silu=ctx.use_silu,
            num_warps=4,
        )

        reduction_grid = (triton.cdiv(channels, parameter_block_channels),)
        _shortconv_parameter_reduce_kernel[reduction_grid](
            weight_partials,
            bias_partials,
            weight_gradient,
            bias_gradient,
            partial_count,
            channels=channels,
            width=weight.shape[1],
            block_channels=parameter_block_channels,
            has_bias=ctx.has_bias,
            num_warps=4,
        )
        return (
            clean_gradient.to(clean.dtype),
            noisy_gradient.to(noisy.dtype),
            weight_gradient.to(weight.dtype),
            bias_gradient.to(bias.dtype) if ctx.has_bias else None,
            None,
            None,
            None,
        )


def fused_shortconv(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    source_index: torch.Tensor,
    source_valid: torch.Tensor,
    *,
    use_silu: bool,
) -> torch.Tensor:
    """Apply the fused noisy-stream ShortConv CUDA kernel."""
    if noisy.shape[0] == 0:
        return noisy.new_empty(noisy.shape)
    _require_triton()
    return _FusedShortConv.apply(
        clean.contiguous(),
        noisy.contiguous(),
        weight.contiguous(),
        None if bias is None else bias.contiguous(),
        source_index.contiguous(),
        source_valid.contiguous(),
        use_silu,
    )


def triton_available() -> bool:
    return _TRITON_IMPORT_ERROR is None


def _require_triton() -> None:
    if _TRITON_IMPORT_ERROR is not None:
        raise LinearAttentionCapabilityError(
            "the fused ShortConv backend requires Triton"
        ) from _TRITON_IMPORT_ERROR


__all__ = ["fused_shortconv", "triton_available"]
