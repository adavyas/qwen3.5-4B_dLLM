from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoProcessor

from jetengine_ext.models.qwen3_5_hybrid import (
    Qwen3_5HybridForConditionalGeneration,
)


def create_model(
    hf_config: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Single construction dispatch used by startup and every wake path."""

    if dtype is None:
        dtype = runtime_model_dtype(hf_config)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        if device is None:
            return _create_model(hf_config)
        with torch.device(device):
            return _create_model(hf_config)
    finally:
        torch.set_default_dtype(previous_dtype)


def runtime_model_dtype(hf_config: Any) -> torch.dtype:
    runtime_config = (
        hf_config.text_config
        if getattr(hf_config, "model_type", None) == "qwen3_5"
        else hf_config
    )
    dtype = getattr(runtime_config, "torch_dtype", None) or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return dtype


def load_input_processor(model: str, hf_config: Any) -> Any | None:
    """Load the multimodal processor owned by a Qwen3.5 checkpoint."""

    if getattr(hf_config, "model_type", None) != "qwen3_5":
        return None
    return AutoProcessor.from_pretrained(
        model,
        trust_remote_code=False,
        use_fast=True,
    )


def _create_model(hf_config: Any) -> nn.Module:
    model_type = str(hf_config.model_type)
    if model_type == "qwen3_5":
        return Qwen3_5HybridForConditionalGeneration(hf_config)
    if "sdar" in model_type and "moe" in model_type:
        from jetengine_ext.models.sdar_moe import SDARMoeForCausalLM

        return SDARMoeForCausalLM(hf_config)
    if "sdar" in model_type or model_type in ("qwen3", "qwen2", "a2d-qwen3"):
        from jetengine_ext.models.sdar import SDARForCausalLM

        return SDARForCausalLM(hf_config)
    raise ValueError(f"Unsupported model type: {model_type}")


__all__ = ["create_model", "load_input_processor", "runtime_model_dtype"]
