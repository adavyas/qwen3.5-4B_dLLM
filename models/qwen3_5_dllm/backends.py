from typing import Literal, cast

import torch


LinearAttentionBackend = Literal["auto", "fused", "chunked", "reference"]
ResolvedLinearAttentionBackend = Literal["fused", "chunked", "reference"]

SUPPORTED_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64)
_BACKEND_NAMES = ("auto", "fused", "chunked", "reference")


class LinearAttentionCapabilityError(RuntimeError):
    """Raised when the requested backend cannot run on the target device."""


def validate_linear_attention_backend(backend: object) -> LinearAttentionBackend:
    if backend not in _BACKEND_NAMES:
        choices = ", ".join(_BACKEND_NAMES)
        raise ValueError(
            f"linear_attention_backend must be one of {choices}; got {backend!r}"
        )
    return cast(LinearAttentionBackend, backend)


def resolve_linear_attention_backend(
    backend: object,
    *,
    block_size: int,
    device: torch.device,
) -> ResolvedLinearAttentionBackend:
    backend = validate_linear_attention_backend(backend)
    _validate_block_size(block_size)

    if backend == "reference":
        return "reference"

    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise LinearAttentionCapabilityError(
            "production linear-attention backends require one of the supported "
            f"block sizes {SUPPORTED_BLOCK_SIZES}; got {block_size}"
        )
    if device.type != "cuda":
        raise LinearAttentionCapabilityError(
            f"linear-attention backend {backend!r} requires CUDA; got {device.type!r}"
        )

    if backend == "auto":
        return "fused" if block_size < 16 else "chunked"
    return backend


def _validate_block_size(block_size: object) -> None:
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        raise ValueError(f"block_size must be a positive integer; got {block_size!r}")
