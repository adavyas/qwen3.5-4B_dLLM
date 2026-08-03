from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from models.qwen3_5_dllm.backends import (
    LinearAttentionBackend,
    validate_linear_attention_backend,
)
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.modeling import (
    Qwen3_5DiffusionForConditionalGeneration,
)


_LOW_CONFIDENCE = {
    "low_confidence",
    "low_confidence_dynamic",
    "low_confidence_static",
}


def resolve_diffusion_runtime(
    config: Any,
    *,
    tokenizer: Any | None = None,
    requested_block_size: int | None = None,
) -> tuple[int, int]:
    """Resolve converted Qwen metadata while retaining legacy tokenizer IDs."""

    is_qwen35 = getattr(config, "model_type", None) == "qwen3_5"
    configured_mask = getattr(config, "mask_token_id", None)
    if is_qwen35:
        mask_token_id = _required_config_int(config, "mask_token_id")
    elif isinstance(configured_mask, int) and not isinstance(configured_mask, bool):
        mask_token_id = configured_mask
    else:
        tokenizer_mask = getattr(tokenizer, "mask_token_id", None)
        if isinstance(tokenizer_mask, bool) or not isinstance(tokenizer_mask, int):
            raise ValueError("mask_token_id is missing from config and tokenizer")
        mask_token_id = tokenizer_mask

    configured_block = getattr(config, "diffusion_block_size", None)
    if is_qwen35:
        block_size = _required_config_int(
            config,
            "diffusion_block_size",
            positive=True,
        )
        if requested_block_size is not None and requested_block_size != block_size:
            raise ValueError(
                f"requested block size {requested_block_size} disagrees with "
                f"checkpoint value {block_size}"
            )
    else:
        block_size = (
            requested_block_size
            if requested_block_size is not None
            else configured_block
        )
        _require_positive("block_size", block_size)

    pad_token_id = _optional_token_id(config, "pad_token_id")
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None and mask_token_id == int(pad_token_id):
        raise ValueError("mask_token_id must differ from pad_token_id")
    return mask_token_id, block_size


@torch.no_grad()
def sample_qwen35(
    model: Qwen3_5DiffusionForConditionalGeneration,
    prompt_input_ids: torch.LongTensor,
    *,
    max_new_tokens: int,
    denoising_steps: int = 4,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    pixel_values: torch.Tensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    mm_token_type_ids: torch.IntTensor | None = None,
    linear_attention_backend: LinearAttentionBackend = "auto",
) -> torch.LongTensor:
    """Generate one request with full two-stream recomputation on every round.

    No cache is kept. A block remains scratch until every position is finalized;
    committing it means appending its EOS-trimmed tokens to the next clean pass.
    Up to ``block_size - 1`` visible ``pad_token_id`` embeddings are prepended
    to align the recurrence schedule; they participate in the model but are not
    included in the returned token IDs.
    """

    _validate_prompt(prompt_input_ids)
    _require_nonnegative("max_new_tokens", max_new_tokens)
    _require_positive("denoising_steps", denoising_steps)

    mask_token_id, block_size = resolve_diffusion_runtime(model.config)
    linear_attention_backend = validate_linear_attention_backend(
        linear_attention_backend
    )
    pad_token_id = _optional_token_id(model.config, "pad_token_id")
    if pad_token_id is None:
        raise ValueError("config.pad_token_id is required for block-aligned sampling")
    eos_token_ids = _eos_token_ids(model.config)
    if mask_token_id in eos_token_ids:
        raise ValueError("mask_token_id must differ from eos_token_id")

    _validate_mm_token_types(mm_token_type_ids, prompt_input_ids)
    aligned_prompt_ids, aligned_mm_token_types = _align_prompt(
        prompt_input_ids,
        mm_token_type_ids,
        block_size=block_size,
        pad_token_id=pad_token_id,
    )
    committed = prompt_input_ids.new_empty((1, 0))
    prompt_length = aligned_prompt_ids.shape[1]

    while committed.shape[1] < max_new_tokens:
        block_length = min(
            block_size,
            max_new_tokens - committed.shape[1],
        )
        clean_block = torch.full(
            (1, block_length),
            mask_token_id,
            dtype=prompt_input_ids.dtype,
            device=prompt_input_ids.device,
        )
        clean_input_ids = torch.cat(
            (aligned_prompt_ids, committed, clean_block),
            dim=1,
        )
        noisy_input_ids = clean_block.clone()
        response_start = prompt_length + committed.shape[1]
        clean_mm_types = _extend_mm_token_types(
            aligned_mm_token_types,
            clean_input_ids.shape[1],
        )
        layout = _build_layout(
            clean_input_ids,
            block_length=block_length,
            block_size=block_size,
            response_start=response_start,
            mm_token_type_ids=clean_mm_types,
        )
        transfer_counts = _get_num_transfer_tokens(
            noisy_input_ids == mask_token_id,
            denoising_steps,
        )

        for transfer_count in transfer_counts[0]:
            mask = noisy_input_ids == mask_token_id
            if not bool(mask.any()):
                break
            forward_kwargs: dict[str, Any] = {
                "clean_input_ids": clean_input_ids,
                "noisy_input_ids": noisy_input_ids,
                "layout": layout,
                "linear_attention_backend": linear_attention_backend,
            }
            _add_if_present(
                forward_kwargs,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=clean_mm_types,
            )
            logits = model.forward_diffusion(**forward_kwargs).logits
            if logits.shape[:2] != noisy_input_ids.shape:
                raise ValueError(
                    "forward_diffusion logits must have shape [1, block, vocab]"
                )
            noisy_input_ids = _diffusion_step(
                logits,
                noisy_input_ids,
                mask,
                transfer_count,
                mask_token_id=mask_token_id,
                temperature=temperature,
                remasking=remasking,
            )

        if bool((noisy_input_ids == mask_token_id).any()):
            raise RuntimeError("denoising ended before the current block finalized")
        finalized, found_eos = _truncate_at_eos(noisy_input_ids, eos_token_ids)
        committed = torch.cat((committed, finalized), dim=1)
        if found_eos:
            break

    return torch.cat((prompt_input_ids, committed), dim=1)


def _build_layout(
    clean_input_ids: torch.Tensor,
    *,
    block_length: int,
    block_size: int,
    response_start: int,
    mm_token_type_ids: torch.Tensor | None,
) -> DiffusionBatchLayout:
    clean_mask = torch.ones_like(clean_input_ids, dtype=torch.bool)
    noisy_mask = torch.ones(
        (1, block_length),
        dtype=torch.bool,
        device=clean_input_ids.device,
    )
    modality_mask = (
        mm_token_type_ids != 0
        if mm_token_type_ids is not None
        else torch.zeros_like(clean_mask)
    )
    return DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_mask,
        noisy_attention_mask=noisy_mask,
        loss_mask=noisy_mask,
        modality_mask=modality_mask,
        response_start=response_start,
        block_size=block_size,
    )


def _align_prompt(
    prompt_input_ids: torch.LongTensor,
    mm_token_type_ids: torch.IntTensor | None,
    *,
    block_size: int,
    pad_token_id: int,
) -> tuple[torch.LongTensor, torch.IntTensor | None]:
    alignment_length = (-prompt_input_ids.shape[1]) % block_size
    if alignment_length == 0:
        return prompt_input_ids, mm_token_type_ids

    # These are visible prefix tokens, not ignored attention padding.
    alignment_tokens = prompt_input_ids.new_full(
        (1, alignment_length),
        pad_token_id,
    )
    aligned_prompt = torch.cat((alignment_tokens, prompt_input_ids), dim=1)
    if mm_token_type_ids is None:
        return aligned_prompt, None
    alignment_types = mm_token_type_ids.new_zeros((1, alignment_length))
    return aligned_prompt, torch.cat((alignment_types, mm_token_type_ids), dim=1)


def _diffusion_step(
    logits: torch.Tensor,
    noisy_input_ids: torch.Tensor,
    mask: torch.Tensor,
    transfer_count: torch.Tensor,
    *,
    mask_token_id: int,
    temperature: float,
    remasking: str,
) -> torch.Tensor:
    transfer_count = transfer_count.reshape(-1)
    if transfer_count.numel() == 1:
        transfer_count = transfer_count.expand(noisy_input_ids.shape[0])
    if not 0 <= mask_token_id < logits.shape[-1]:
        raise ValueError("mask_token_id must index the model vocabulary")
    candidate_logits = logits.clone()
    candidate_logits[..., mask_token_id] = -torch.inf
    noisy_logits = _add_gumbel_noise(candidate_logits, temperature)
    candidates = noisy_logits.argmax(dim=-1)
    if remasking in _LOW_CONFIDENCE:
        probabilities = F.softmax(candidate_logits.float(), dim=-1)
        confidence = probabilities.gather(
            dim=-1,
            index=candidates.unsqueeze(-1),
        ).squeeze(-1)
    elif remasking == "random":
        confidence = torch.rand_like(candidates, dtype=torch.float32)
    else:
        raise ValueError(f"unsupported remasking strategy {remasking!r}")

    candidates = torch.where(mask, candidates, noisy_input_ids)
    confidence = torch.where(
        mask,
        confidence,
        torch.full_like(confidence, -torch.inf),
    )
    updated = noisy_input_ids.clone()
    for row in range(updated.shape[0]):
        count = min(int(transfer_count[row].item()), int(mask[row].sum().item()))
        if count > 0:
            selected = confidence[row].topk(count).indices
            updated[row, selected] = candidates[row, selected]
    return updated


def _add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    return logits.exp() / (-torch.log(noise)).pow(temperature)


def _get_num_transfer_tokens(mask: torch.Tensor, steps: int) -> torch.LongTensor:
    remaining = mask.sum(dim=1, keepdim=True)
    counts = torch.zeros(
        (mask.shape[0], steps),
        dtype=torch.long,
        device=mask.device,
    )
    for row in range(mask.shape[0]):
        left = remaining[row, 0].clone()
        for step, time in enumerate(range(steps, 0, -1)):
            count = torch.round(left.to(torch.float64) / time).to(torch.long)
            count = torch.minimum(count, left)
            counts[row, step] = count
            left -= count
            if left.item() == 0:
                break
    nonzero_columns = (counts > 0).any(dim=0)
    if not bool(nonzero_columns.any()):
        return counts[:, :1]
    return counts[:, nonzero_columns]


def _truncate_at_eos(
    block: torch.Tensor,
    eos_token_ids: set[int],
) -> tuple[torch.Tensor, bool]:
    if not eos_token_ids:
        return block, False
    eos = torch.zeros_like(block, dtype=torch.bool)
    for token_id in eos_token_ids:
        eos |= block == token_id
    positions = torch.nonzero(eos[0], as_tuple=False)
    if positions.numel() == 0:
        return block, False
    end = int(positions[0, 0].item()) + 1
    return block[:, :end], True


def _extend_mm_token_types(
    prompt_types: torch.Tensor | None,
    clean_length: int,
) -> torch.Tensor | None:
    if prompt_types is None:
        return None
    suffix = torch.zeros(
        (1, clean_length - prompt_types.shape[1]),
        dtype=prompt_types.dtype,
        device=prompt_types.device,
    )
    return torch.cat((prompt_types, suffix), dim=1)


def _add_if_present(target: dict[str, Any], **values: Any) -> None:
    target.update({name: value for name, value in values.items() if value is not None})


def _required_config_int(config: Any, name: str, *, positive: bool = False) -> int:
    value = getattr(config, name, None)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"config.{name} must be an integer")
    if value < 0 or (positive and value == 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"config.{name} must be {qualifier}")
    return value


def _optional_token_id(config: Any, name: str) -> int | None:
    value = getattr(config, name, None)
    if value is None:
        value = getattr(getattr(config, "text_config", None), name, None)
    return int(value) if value is not None else None


def _eos_token_ids(config: Any) -> set[int]:
    value = getattr(config, "eos_token_id", None)
    if value is None:
        value = getattr(getattr(config, "text_config", None), "eos_token_id", None)
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {int(token_id) for token_id in value}
    return {int(value)}


def _validate_prompt(prompt_input_ids: torch.Tensor) -> None:
    if not isinstance(prompt_input_ids, torch.Tensor):
        raise ValueError("prompt_input_ids must be a torch.Tensor")
    if prompt_input_ids.ndim != 2 or prompt_input_ids.shape[0] != 1:
        raise ValueError("prompt_input_ids must have shape [1, prompt_length]")
    if prompt_input_ids.shape[1] == 0:
        raise ValueError("prompt_input_ids must not be empty")
    if prompt_input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("prompt_input_ids must have integer dtype")


def _validate_mm_token_types(
    mm_token_type_ids: torch.Tensor | None,
    prompt_input_ids: torch.Tensor,
) -> None:
    if mm_token_type_ids is None:
        return
    if mm_token_type_ids.shape != prompt_input_ids.shape:
        raise ValueError("mm_token_type_ids must match the prompt shape")
    if mm_token_type_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("mm_token_type_ids must have integer dtype")
    if mm_token_type_ids.device != prompt_input_ids.device:
        raise ValueError("mm_token_type_ids and prompt_input_ids must share a device")


def _require_nonnegative(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


__all__ = ["resolve_diffusion_runtime", "sample_qwen35"]
