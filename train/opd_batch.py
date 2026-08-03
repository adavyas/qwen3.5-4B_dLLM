from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from models.qwen3_5_dllm.layout import DiffusionBatchLayout


@dataclass(frozen=True, slots=True)
class OPDTrainingBatch:
    """Canonical OPD tensors separated from the legacy extended-row format."""

    clean_input_ids: torch.LongTensor
    noisy_input_ids: torch.LongTensor
    labels: torch.LongTensor
    selected_mask: torch.BoolTensor
    layout: DiffusionBatchLayout
    multimodal: dict[str, torch.Tensor]

    @classmethod
    def from_extended(
        cls,
        *,
        extended_input_ids: torch.Tensor,
        labels: torch.Tensor,
        selected_mask: torch.Tensor,
        clean_attention_mask: torch.Tensor,
        noisy_attention_mask: torch.Tensor,
        modality_mask: torch.Tensor,
        block_size: int,
        document_ids: torch.Tensor | None = None,
        multimodal: Mapping[str, torch.Tensor] | None = None,
    ) -> OPDTrainingBatch:
        """Convert ``[clean | noisy-response]`` rows to canonical OPD tensors.

        ``selected_mask`` is an explicit legacy clean-row mask with shape
        ``[B, C]``. For legacy objective parity callers pass the positions
        selected by the noisy tail (historically ``eq(mask_token_id)``), not
        the sampler's ``p_mask``. Attention validity is always supplied
        separately and is never inferred from token values.
        """

        _require_rank_two_long("extended_input_ids", extended_input_ids)
        _require_rank_two_long("labels", labels)
        _require_rank_two_bool("selected_mask", selected_mask)
        _require_rank_two_bool("clean_attention_mask", clean_attention_mask)
        _require_rank_two_bool("noisy_attention_mask", noisy_attention_mask)
        _require_rank_two_bool("modality_mask", modality_mask)
        if document_ids is not None:
            _require_rank_two_long("document_ids", document_ids)

        batch_size, clean_length = labels.shape
        noisy_batch_size, response_length = noisy_attention_mask.shape
        expected_extended_shape = (batch_size, clean_length + response_length)
        if extended_input_ids.shape != expected_extended_shape:
            raise ValueError(
                "extended length must equal clean length plus response length: "
                f"expected {expected_extended_shape}, got {tuple(extended_input_ids.shape)}"
            )
        if noisy_batch_size != batch_size:
            raise ValueError("clean and noisy tensors must have the same batch size")
        if clean_attention_mask.shape != (batch_size, clean_length):
            raise ValueError("clean_attention_mask shape must match labels")
        if selected_mask.shape != (batch_size, clean_length):
            raise ValueError("selected_mask shape must match labels")
        if modality_mask.shape != (batch_size, clean_length):
            raise ValueError("modality_mask shape must match labels")
        if document_ids is not None and document_ids.shape != (
            batch_size,
            clean_length,
        ):
            raise ValueError("document_ids shape must match labels")
        if response_length > clean_length:
            raise ValueError("response length cannot exceed clean length")

        model_tensors = [
            extended_input_ids,
            labels,
            selected_mask,
            clean_attention_mask,
            noisy_attention_mask,
            modality_mask,
        ]
        if document_ids is not None:
            model_tensors.append(document_ids)
        if len({tensor.device for tensor in model_tensors}) != 1:
            raise ValueError("OPD batch tensors must be on the same device")

        response_start = clean_length - response_length
        if bool(selected_mask[:, :response_start].any()):
            raise ValueError(
                "selected diffusion positions cannot be outside the response"
            )

        response_selected_mask = selected_mask[:, response_start:].clone()
        layout = DiffusionBatchLayout.from_tensors(
            clean_attention_mask=clean_attention_mask,
            noisy_attention_mask=noisy_attention_mask,
            loss_mask=response_selected_mask,
            modality_mask=modality_mask,
            response_start=response_start,
            block_size=block_size,
            document_ids=document_ids,
        )

        multimodal_tensors = dict(multimodal or {})
        for name, tensor in multimodal_tensors.items():
            if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
                raise TypeError("multimodal must map string names to tensors")

        clean_input_ids = extended_input_ids[:, :clean_length].clone()
        noisy_input_ids = extended_input_ids[:, clean_length:].clone()
        noisy_input_ids = torch.where(
            noisy_attention_mask,
            noisy_input_ids,
            clean_input_ids[:, response_start:],
        )

        return cls(
            clean_input_ids=clean_input_ids,
            noisy_input_ids=noisy_input_ids,
            labels=labels[:, response_start:].clone(),
            selected_mask=response_selected_mask,
            layout=layout,
            multimodal=multimodal_tensors,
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
