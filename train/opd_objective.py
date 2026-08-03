from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


TeacherFill = Literal["argmax_fill", "clean_fill"]
Divergence = Literal["kl", "jsd"]


@dataclass(frozen=True, slots=True)
class TeacherCausalInputs:
    """Causal teacher rows ``[batch, rows, sequence]`` and alignment metadata."""

    input_ids: torch.LongTensor
    response_start: int
    response_length: int
    block_size: int
    is_blockwise: bool

    @property
    def flat_input_ids(self) -> torch.LongTensor:
        """Return rows in the rank-2 shape expected by a causal model."""

        return self.input_ids.flatten(0, 1)


def select_student_response_logits(
    extended_logits: torch.Tensor,
    *,
    clean_length: int,
    response_length: int,
) -> torch.Tensor:
    """Select same-position student logits from the noisy response branch."""

    _require_rank_three("extended_logits", extended_logits)
    _validate_lengths(clean_length, response_length)
    expected_length = clean_length + response_length
    if extended_logits.shape[1] != expected_length:
        raise ValueError(
            f"extended student logits must have length {expected_length}, "
            f"got {extended_logits.shape[1]}"
        )
    return extended_logits[:, clean_length:]


def build_teacher_causal_inputs(
    clean_input_ids: torch.Tensor,
    noisy_input_ids: torch.Tensor,
    *,
    fill_mask: torch.Tensor,
    strategy: TeacherFill,
    block_size: int,
    student_logits: torch.Tensor | None = None,
) -> TeacherCausalInputs:
    """Build causal teacher rows without leaking predictions across blocks.

    Argmax fill always emits one row per response block. Each row has clean
    prior and future blocks, while its current block contains the filled noisy
    tokens. Clean fill collapses to one row only when filling recovers the
    complete clean sequence.
    """

    _require_rank_two_long("clean_input_ids", clean_input_ids)
    _require_rank_two_long("noisy_input_ids", noisy_input_ids)
    _require_rank_two_bool("fill_mask", fill_mask)
    batch_size, clean_length = clean_input_ids.shape
    if noisy_input_ids.shape[0] != batch_size:
        raise ValueError("clean and noisy inputs must have the same batch size")
    response_length = noisy_input_ids.shape[1]
    if response_length > clean_length:
        raise ValueError("response length cannot exceed clean length")
    if response_length == 0:
        raise ValueError("response length must be positive")
    if fill_mask.shape != noisy_input_ids.shape:
        raise ValueError("fill_mask shape must match noisy_input_ids")
    if len({clean_input_ids.device, noisy_input_ids.device, fill_mask.device}) != 1:
        raise ValueError("teacher-fill tensors must be on the same device")
    _require_positive_int("block_size", block_size)

    response_start = clean_length - response_length
    clean_response = clean_input_ids[:, response_start:]
    filled_response = noisy_input_ids.clone()
    if strategy == "clean_fill":
        filled_response[fill_mask] = clean_response[fill_mask]
    elif strategy == "argmax_fill":
        if student_logits is None:
            raise ValueError("student_logits are required for argmax_fill")
        _require_rank_three("student_logits", student_logits)
        if student_logits.shape[:2] != noisy_input_ids.shape:
            raise ValueError("student_logits must align with noisy_input_ids")
        if student_logits.device != noisy_input_ids.device:
            raise ValueError("student_logits must be on the teacher-fill device")
        predictions = student_logits.argmax(dim=-1)
        filled_response[fill_mask] = predictions[fill_mask]
    else:
        raise ValueError(f"unknown teacher fill strategy: {strategy}")

    if strategy == "clean_fill" and torch.equal(filled_response, clean_response):
        return TeacherCausalInputs(
            input_ids=clean_input_ids[:, None, :].clone(),
            response_start=response_start,
            response_length=response_length,
            block_size=block_size,
            is_blockwise=False,
        )

    block_count = (response_length + block_size - 1) // block_size
    rows = clean_input_ids[:, None, :].expand(-1, block_count, -1).clone()
    for block_index in range(block_count):
        noisy_start = block_index * block_size
        noisy_end = min(noisy_start + block_size, response_length)
        clean_start = response_start + noisy_start
        clean_end = response_start + noisy_end
        rows[:, block_index, clean_start:clean_end] = filled_response[
            :, noisy_start:noisy_end
        ]

    return TeacherCausalInputs(
        input_ids=rows,
        response_start=response_start,
        response_length=response_length,
        block_size=block_size,
        is_blockwise=True,
    )


def replace_teacher_boundary_logits(
    noisy_teacher_logits: torch.Tensor,
    clean_teacher_logits: torch.Tensor,
    *,
    response_start: int,
    block_size: int,
) -> torch.Tensor:
    """Replace each pre-shift block-end logit with the clean-teacher logit."""

    _validate_teacher_logit_pair(noisy_teacher_logits, clean_teacher_logits)
    sequence_length = noisy_teacher_logits.shape[1]
    if isinstance(response_start, bool) or not isinstance(response_start, int):
        raise ValueError("response_start must be an integer")
    if response_start < 0 or response_start > sequence_length:
        raise ValueError("response_start must be within the clean sequence")
    _require_positive_int("block_size", block_size)

    replaced = noisy_teacher_logits.clone()
    first_boundary = response_start + block_size - 1
    if first_boundary >= sequence_length:
        return replaced
    boundary_indices = torch.arange(
        first_boundary,
        sequence_length,
        block_size,
        device=noisy_teacher_logits.device,
    )
    if boundary_indices.numel():
        replaced[:, boundary_indices] = clean_teacher_logits[:, boundary_indices]
    return replaced


def shift_causal_teacher_logits(logits: torch.Tensor) -> torch.Tensor:
    """Apply the legacy causal-teacher shift exactly once."""

    _require_rank_three("logits", logits)
    return logits.roll(shifts=1, dims=1)


def align_teacher_response_logits(
    teacher_logits: torch.Tensor,
    *,
    teacher_inputs: TeacherCausalInputs,
    clean_teacher_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather blockwise causal logits, replace boundaries, and shift once."""

    if not isinstance(teacher_inputs, TeacherCausalInputs):
        raise TypeError("teacher_inputs must be a TeacherCausalInputs instance")
    _require_rank_three("teacher_logits", teacher_logits)
    input_rows = teacher_inputs.input_ids
    if not isinstance(input_rows, torch.Tensor) or input_rows.ndim != 3:
        raise ValueError("teacher input rows must be a rank-3 tensor")

    batch_size, rows_per_sample, clean_length = input_rows.shape
    expected_rows = batch_size * rows_per_sample
    if teacher_logits.shape[:2] != (expected_rows, clean_length):
        row_description = (
            "one row per response block"
            if teacher_inputs.is_blockwise
            else "one clean row per sample"
        )
        raise ValueError(
            f"teacher logits must contain {row_description}: expected "
            f"({expected_rows}, {clean_length}, V), got {tuple(teacher_logits.shape)}"
        )
    if teacher_logits.device != input_rows.device:
        raise ValueError("teacher logits and teacher inputs must be on the same device")

    response_start = teacher_inputs.response_start
    response_length = teacher_inputs.response_length
    block_size = teacher_inputs.block_size
    if response_start + response_length != clean_length:
        raise ValueError("teacher input metadata does not match the input row length")

    row_logits = teacher_logits.unflatten(0, (batch_size, rows_per_sample))
    if teacher_inputs.is_blockwise:
        block_count = (response_length + block_size - 1) // block_size
        if rows_per_sample != block_count:
            raise ValueError("teacher inputs must contain one row per response block")
        if clean_teacher_logits is None:
            raise ValueError(
                "clean_teacher_logits are required for blockwise alignment"
            )
        _validate_clean_teacher_logits(
            clean_teacher_logits,
            batch_size=batch_size,
            clean_length=clean_length,
            vocab_size=teacher_logits.shape[-1],
            device=teacher_logits.device,
        )
        noisy_teacher_logits = clean_teacher_logits.clone()
        for block_index in range(block_count):
            response_offset = block_index * block_size
            response_end = min(response_offset + block_size, response_length)
            clean_start = response_start + response_offset
            clean_end = response_start + response_end
            noisy_teacher_logits[:, clean_start:clean_end] = row_logits[
                :, block_index, clean_start:clean_end
            ]
    else:
        if rows_per_sample != 1:
            raise ValueError("teacher inputs must contain one clean row per sample")
        noisy_teacher_logits = row_logits[:, 0]
        if clean_teacher_logits is None:
            clean_teacher_logits = noisy_teacher_logits
        else:
            _validate_clean_teacher_logits(
                clean_teacher_logits,
                batch_size=batch_size,
                clean_length=clean_length,
                vocab_size=teacher_logits.shape[-1],
                device=teacher_logits.device,
            )

    replaced = replace_teacher_boundary_logits(
        noisy_teacher_logits,
        clean_teacher_logits,
        response_start=response_start,
        block_size=block_size,
    )
    shifted = shift_causal_teacher_logits(replaced)
    return shifted[:, response_start:]


def gather_teacher_topk(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    *,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather teacher top-K support without renormalizing either distribution."""

    _validate_teacher_logit_pair(student_logprobs, teacher_logprobs)
    _require_positive_int("top_k", top_k)
    if top_k > teacher_logprobs.shape[-1]:
        raise ValueError("top_k cannot exceed the vocabulary size")
    teacher_topk, indices = teacher_logprobs.topk(k=top_k, dim=-1)
    return student_logprobs.gather(-1, indices), teacher_topk


def opd_tokenwise_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    divergence: Divergence = "kl",
    top_k: int = 0,
    reverse_kl_weight: float = 0.0,
    jsd_alpha: float = 0.5,
) -> torch.Tensor:
    """Return the legacy OPD KL or JSD value for each response position."""

    _validate_teacher_logit_pair(student_logits, teacher_logits)
    if divergence not in ("kl", "jsd"):
        raise ValueError(f"unknown divergence: {divergence}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if top_k > teacher_logits.shape[-1]:
        raise ValueError("top_k cannot exceed the vocabulary size")
    if not 0.0 <= reverse_kl_weight <= 1.0:
        raise ValueError("reverse_kl_weight must be in [0, 1]")
    if not 0.0 <= jsd_alpha <= 1.0:
        raise ValueError("jsd_alpha must be in [0, 1]")

    if divergence == "jsd" and jsd_alpha in (0.0, 1.0):
        finite_logits = torch.where(
            torch.isfinite(student_logits),
            student_logits,
            torch.zeros_like(student_logits),
        )
        return finite_logits.float().sum(dim=-1) * 0.0

    student_logprobs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_logprobs = F.log_softmax(teacher_logits.float(), dim=-1)
    if top_k:
        student_logprobs, teacher_logprobs = gather_teacher_topk(
            student_logprobs,
            teacher_logprobs,
            top_k=top_k,
        )

    teacher_finite = torch.isfinite(teacher_logprobs)
    teacher_probs = teacher_logprobs.exp()
    student_probs = student_logprobs.exp()
    if divergence == "jsd":
        teacher_component = teacher_logprobs + math.log(jsd_alpha)
        student_component = student_logprobs + math.log1p(-jsd_alpha)
        mixture_support = torch.isfinite(teacher_component) | torch.isfinite(
            student_component
        )
        teacher_component = torch.where(
            mixture_support,
            teacher_component,
            torch.zeros_like(teacher_component),
        )
        student_component = torch.where(
            mixture_support,
            student_component,
            torch.zeros_like(student_component),
        )
        log_mixture = torch.logaddexp(teacher_component, student_component)
        forward_delta = torch.where(
            teacher_finite,
            teacher_logprobs - log_mixture,
            torch.zeros_like(teacher_logprobs),
        )
        student_finite = torch.isfinite(student_logprobs)
        reverse_delta = torch.where(
            student_finite,
            student_logprobs - log_mixture,
            torch.zeros_like(student_logprobs),
        )
        forward_terms = teacher_probs * forward_delta
        reverse_terms = student_probs * reverse_delta
        return jsd_alpha * forward_terms.sum(dim=-1) + (
            1.0 - jsd_alpha
        ) * reverse_terms.sum(dim=-1)

    forward_terms = torch.where(
        teacher_finite,
        teacher_probs * (teacher_logprobs - student_logprobs),
        torch.zeros_like(teacher_logprobs),
    )
    forward_kl = forward_terms.sum(dim=-1)
    if reverse_kl_weight == 0.0:
        return forward_kl
    reverse_kl = (student_probs * (student_logprobs - teacher_logprobs)).sum(dim=-1)
    return (1.0 - reverse_kl_weight) * forward_kl + reverse_kl_weight * reverse_kl


def opd_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    selected_mask: torch.Tensor,
    response_mask: torch.Tensor,
    divergence: Divergence = "kl",
    top_k: int = 0,
    reverse_kl_weight: float = 0.0,
    jsd_alpha: float = 0.5,
) -> tuple[torch.Tensor, int]:
    """Reduce OPD divergence per sample and return valid response-token count."""

    token_values = opd_tokenwise_divergence(
        student_logits,
        teacher_logits,
        divergence=divergence,
        top_k=top_k,
        reverse_kl_weight=reverse_kl_weight,
        jsd_alpha=jsd_alpha,
    )
    loss = _reduce_selected_tokens(token_values, selected_mask, response_mask)
    return loss, int(response_mask.sum().item())


def opd_nll_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    selected_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Compute same-position response NLL with the legacy OPD reduction."""

    _require_rank_three("student_logits", student_logits)
    _require_rank_two_long("labels", labels)
    if student_logits.shape[:2] != labels.shape:
        raise ValueError("labels must align with student response logits")
    _validate_objective_masks(labels, selected_mask, response_mask)
    active = selected_mask & response_mask
    vocab_size = student_logits.shape[-1]
    invalid_active = active & ((labels < 0) | (labels >= vocab_size))
    if bool(invalid_active.any()):
        raise ValueError("active NLL targets must be valid vocabulary indices")

    safe_labels = torch.where(active, labels, torch.zeros_like(labels))
    logprobs = F.log_softmax(student_logits.float(), dim=-1)
    token_nll = -logprobs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    loss = _reduce_selected_tokens(token_nll, selected_mask, response_mask)
    return loss, int(response_mask.sum().item())


def _validate_objective_masks(
    reference: torch.Tensor,
    selected_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> None:
    _require_rank_two_bool("selected_mask", selected_mask)
    _require_rank_two_bool("response_mask", response_mask)
    if selected_mask.shape != reference.shape:
        raise ValueError("selected_mask must align with response token values")
    if response_mask.shape != reference.shape:
        raise ValueError("response_mask must align with response token values")
    if len({reference.device, selected_mask.device, response_mask.device}) != 1:
        raise ValueError("objective tensors must be on the same device")


def _reduce_selected_tokens(
    token_values: torch.Tensor,
    selected_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(token_values, torch.Tensor) or token_values.ndim != 2:
        raise ValueError("token_values must be a rank-2 tensor")
    _validate_objective_masks(token_values, selected_mask, response_mask)

    loss_mask = selected_mask & response_mask
    masked_values = torch.where(loss_mask, token_values, torch.zeros_like(token_values))
    per_sample = masked_values.sum(dim=1) / loss_mask.sum(dim=1).clamp_min(1).to(
        token_values.dtype
    )
    return per_sample.mean()


def _validate_teacher_logit_pair(first: torch.Tensor, second: torch.Tensor) -> None:
    _require_rank_three("first logits", first)
    _require_rank_three("second logits", second)
    if first.shape != second.shape:
        raise ValueError("student/teacher logit tensors must have the same shape")
    if first.device != second.device:
        raise ValueError("student/teacher logit tensors must be on the same device")


def _validate_clean_teacher_logits(
    logits: torch.Tensor,
    *,
    batch_size: int,
    clean_length: int,
    vocab_size: int,
    device: torch.device,
) -> None:
    _require_rank_three("clean_teacher_logits", logits)
    expected_shape = (batch_size, clean_length, vocab_size)
    if logits.shape != expected_shape:
        raise ValueError(
            f"clean_teacher_logits must have shape {expected_shape}, "
            f"got {tuple(logits.shape)}"
        )
    if logits.device != device:
        raise ValueError(
            "clean and blockwise teacher logits must be on the same device"
        )


def _validate_lengths(clean_length: int, response_length: int) -> None:
    _require_non_negative_int("clean_length", clean_length)
    _require_non_negative_int("response_length", response_length)


def _require_rank_three(name: str, tensor: object) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError(f"{name} must be a rank-3 tensor")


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


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_non_negative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
