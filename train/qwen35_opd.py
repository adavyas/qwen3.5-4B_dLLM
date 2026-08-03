from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import torch

from models.qwen3_5_dllm.backends import (
    LinearAttentionBackend,
    validate_linear_attention_backend,
)

from .opd_batch import OPDTrainingBatch
from .opd_objective import opd_nll_loss


@dataclass(frozen=True, slots=True)
class Qwen35OPDObjective:
    """One pure Qwen3.5 OPD NLL result without optimizer side effects."""

    loss: torch.Tensor
    token_count: int
    batch: OPDTrainingBatch
    response_mask: torch.BoolTensor


def first_eos_response_mask(
    labels: torch.Tensor,
    explicit_response_mask: torch.Tensor,
    *,
    eos_token_id: int | None,
    exclude_eos: bool,
) -> torch.BoolTensor:
    """Keep valid response positions through the first EOS in each row."""

    _require_rank_two_long("labels", labels)
    _require_rank_two_bool("explicit_response_mask", explicit_response_mask)
    if labels.shape != explicit_response_mask.shape:
        raise ValueError("response mask must align with labels")
    if labels.device != explicit_response_mask.device:
        raise ValueError("labels and response mask must share one device")
    if not isinstance(exclude_eos, bool):
        raise ValueError("exclude_eos must be a bool")
    if eos_token_id is None:
        return explicit_response_mask.clone()
    if (
        not isinstance(eos_token_id, Integral)
        or isinstance(eos_token_id, bool)
        or eos_token_id < 0
    ):
        raise ValueError("eos_token_id must be a nonnegative integer or None")

    response_mask = explicit_response_mask.clone()
    is_eos = labels.eq(int(eos_token_id)) & response_mask
    prior_eos = torch.nn.functional.pad(
        is_eos.cumsum(dim=1)[:, :-1],
        (1, 0),
    )
    response_mask &= prior_eos.eq(0)
    if exclude_eos:
        response_mask &= ~is_eos
    return response_mask


def build_qwen35_opd_batch(
    *,
    extended_input_ids: torch.Tensor,
    labels: torch.Tensor,
    selected_response_mask: torch.Tensor,
    clean_attention_mask: torch.Tensor,
    noisy_attention_mask: torch.Tensor,
    modality_mask: torch.Tensor,
    block_size: int,
    document_ids: torch.Tensor | None = None,
    multimodal: Mapping[str, torch.Tensor] | None = None,
) -> OPDTrainingBatch:
    """Build the canonical batch from an explicit response selection mask."""

    _require_rank_two_long("labels", labels)
    _require_rank_two_bool("selected_response_mask", selected_response_mask)
    _require_rank_two_bool("noisy_attention_mask", noisy_attention_mask)
    if selected_response_mask.shape != noisy_attention_mask.shape:
        raise ValueError("selected_response_mask must align with noisy_attention_mask")
    response_length = noisy_attention_mask.shape[1]
    if response_length > labels.shape[1]:
        raise ValueError("response length cannot exceed clean length")

    response_start = labels.shape[1] - response_length
    selected_mask = torch.zeros_like(labels, dtype=torch.bool)
    selected_mask[:, response_start:] = selected_response_mask
    return OPDTrainingBatch.from_extended(
        extended_input_ids=extended_input_ids,
        labels=labels,
        selected_mask=selected_mask,
        clean_attention_mask=clean_attention_mask,
        noisy_attention_mask=noisy_attention_mask,
        modality_mask=modality_mask,
        block_size=block_size,
        document_ids=document_ids,
        multimodal=multimodal,
    )


def qwen35_opd_nll(
    *,
    student,
    teacher=None,
    extended_input_ids: torch.Tensor,
    labels: torch.Tensor,
    selected_response_mask: torch.Tensor,
    clean_attention_mask: torch.Tensor,
    noisy_attention_mask: torch.Tensor,
    modality_mask: torch.Tensor,
    block_size: int,
    eos_token_id: int | None = None,
    exclude_eos: bool = False,
    linear_attention_backend: LinearAttentionBackend = "auto",
    document_ids: torch.Tensor | None = None,
    multimodal: Mapping[str, torch.Tensor] | None = None,
) -> Qwen35OPDObjective:
    """Evaluate the teacher-free same-position OPD SFT objective."""

    if teacher is not None:
        raise ValueError("the Qwen3.5 OPD NLL objective does not use a teacher")
    batch = build_qwen35_opd_batch(
        extended_input_ids=extended_input_ids,
        labels=labels,
        selected_response_mask=selected_response_mask,
        clean_attention_mask=clean_attention_mask,
        noisy_attention_mask=noisy_attention_mask,
        modality_mask=modality_mask,
        block_size=block_size,
        document_ids=document_ids,
        multimodal=multimodal,
    )
    return qwen35_opd_nll_from_batch(
        student=student,
        teacher=teacher,
        batch=batch,
        eos_token_id=eos_token_id,
        exclude_eos=exclude_eos,
        linear_attention_backend=linear_attention_backend,
    )


def qwen35_opd_nll_from_batch(
    *,
    student,
    batch: OPDTrainingBatch,
    teacher=None,
    eos_token_id: int | None = None,
    exclude_eos: bool = False,
    linear_attention_backend: LinearAttentionBackend = "auto",
) -> Qwen35OPDObjective:
    """Evaluate OPD NLL from one already validated canonical batch."""

    if not isinstance(batch, OPDTrainingBatch):
        raise ValueError("batch must be an OPDTrainingBatch")
    if teacher is not None:
        raise ValueError("the Qwen3.5 OPD NLL objective does not use a teacher")
    linear_attention_backend = validate_linear_attention_backend(
        linear_attention_backend
    )
    student_logits = student(
        diffusion_mode=True,
        clean_input_ids=batch.clean_input_ids,
        noisy_input_ids=batch.noisy_input_ids,
        layout=batch.layout,
        linear_attention_backend=linear_attention_backend,
        **batch.multimodal,
    ).logits
    response_mask = first_eos_response_mask(
        batch.labels,
        batch.layout.noisy_attention_mask,
        eos_token_id=eos_token_id,
        exclude_eos=exclude_eos,
    )
    loss, token_count = opd_nll_loss(
        student_logits,
        batch.labels,
        selected_mask=batch.selected_mask,
        response_mask=response_mask,
    )
    return Qwen35OPDObjective(
        loss=loss,
        token_count=token_count,
        batch=batch,
        response_mask=response_mask,
    )


def _require_rank_two_long(name: str, tensor: object) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 tensor")
    if tensor.dtype != torch.long:
        raise ValueError(f"{name} must have dtype torch.long")


def _require_rank_two_bool(name: str, tensor: object) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 tensor")
    if tensor.dtype != torch.bool:
        raise ValueError(f"{name} must have dtype torch.bool")


__all__ = [
    "Qwen35OPDObjective",
    "build_qwen35_opd_batch",
    "first_eos_response_mask",
    "qwen35_opd_nll",
    "qwen35_opd_nll_from_batch",
]
