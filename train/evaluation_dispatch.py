from __future__ import annotations

from collections.abc import Sequence
from typing import Any


BLOCK_DIFFUSION_MODEL_BASES = frozenset({"sdar", "qwen", "bd3lm", "qwen3_5_dllm"})


def block_evaluation_variants(
    model_base: str,
    *,
    block_size: int,
    top_k: Any,
    remasking_strategy: Any,
) -> tuple[tuple[int, Any, Any], ...] | None:
    """Return scalar block-sampling variants, or ``None`` for causal models."""
    if model_base not in BLOCK_DIFFUSION_MODEL_BASES:
        return None
    top_ks = _as_list(top_k)
    strategies = _as_list(remasking_strategy)
    if len(top_ks) != len(strategies):
        raise ValueError(
            "evaluation.top_k and remasking_strategy must have equal lengths"
        )
    return tuple(
        (block_size, top_k_i, strategy)
        for top_k_i, strategy in zip(top_ks, strategies, strict=True)
    )


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]
