from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from train.fp32_master_adamw import FP32MasterAdamW
from train.opd_batch import OPDTrainingBatch
from train.qwen35_opd import (
    Qwen35OPDObjective,
    first_eos_response_mask,
    qwen35_opd_nll,
)


@pytest.mark.parametrize(
    ("exclude_eos", "expected"),
    [
        (False, [[True, True, True, False, False, False], [True] * 6]),
        (True, [[True, True, False, False, False, False], [True] * 6]),
    ],
)
def test_first_eos_response_mask_include_exclude_semantics(
    exclude_eos: bool,
    expected: list[list[bool]],
) -> None:
    labels = torch.tensor([[1, 2, 9, 4, 9, 5], [8, 2, 3, 4, 5, 6]])
    explicit = torch.tensor([[True, True, True, True, True, False], [True] * 6])

    actual = first_eos_response_mask(
        labels,
        explicit,
        eos_token_id=9,
        exclude_eos=exclude_eos,
    )

    assert actual.tolist() == expected
    assert actual.data_ptr() != explicit.data_ptr()


class _Student(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.logit_bias = nn.Parameter(torch.linspace(-0.5, 0.5, vocab_size))
        self.call: dict[str, object] | None = None

    def forward(self, **kwargs):
        self.call = kwargs
        noisy = kwargs["noisy_input_ids"]
        logits = self.logit_bias.view(1, 1, -1).expand(
            noisy.shape[0], noisy.shape[1], -1
        )
        return SimpleNamespace(logits=logits)


class _MixedPrecisionStudent(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.mixer_weight = nn.Parameter(
            torch.linspace(-0.5, 0.5, vocab_size, dtype=torch.bfloat16)
        )
        self.stability_weight = nn.Parameter(
            torch.linspace(0.25, -0.25, vocab_size, dtype=torch.float32)
        )

    def forward(self, **kwargs):
        noisy = kwargs["noisy_input_ids"]
        logits = self.mixer_weight.float() + self.stability_weight
        return SimpleNamespace(
            logits=logits.view(1, 1, -1).expand(noisy.shape[0], noisy.shape[1], -1)
        )


def _objective_inputs() -> dict[str, object]:
    clean = torch.tensor([[10, 11, 1, 2, 3, 4, 0]])
    labels = torch.tensor([[10, 11, 1, 2, 3, 4, -100]])
    noisy = torch.tensor([[15, 2, 15, 15, 0]])
    clean_attention = torch.tensor([[True, True, True, True, True, True, False]])
    noisy_attention = torch.tensor([[True, True, True, True, False]])
    selected_response = torch.tensor([[True, False, True, True, False]])
    modality = torch.tensor([[False, True, False, False, False, False, False]])
    pixels = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    return {
        "extended_input_ids": torch.cat((clean, noisy), dim=1),
        "labels": labels,
        "selected_response_mask": selected_response,
        "clean_attention_mask": clean_attention,
        "noisy_attention_mask": noisy_attention,
        "modality_mask": modality,
        "block_size": 4,
        "eos_token_id": 4,
        "exclude_eos": False,
        "multimodal": {"pixel_values": pixels},
    }


def test_nll_adapter_builds_canonical_batch_without_teacher() -> None:
    student = _Student(vocab_size=16)
    inputs = _objective_inputs()

    result = qwen35_opd_nll(student=student, teacher=None, **inputs)

    assert isinstance(result, Qwen35OPDObjective)
    assert isinstance(result.batch, OPDTrainingBatch)
    assert result.token_count == 4
    assert result.response_mask.tolist() == [[True, True, True, True, False]]
    assert torch.isfinite(result.loss)
    assert student.call is not None
    assert student.call["diffusion_mode"] is True
    assert student.call["linear_attention_backend"] == "auto"
    assert student.call["layout"] is result.batch.layout
    assert student.call["pixel_values"] is inputs["multimodal"]["pixel_values"]
    assert torch.equal(result.batch.selected_mask, inputs["selected_response_mask"])
    result.loss.backward()
    assert student.logit_bias.grad is not None
    assert torch.count_nonzero(student.logit_bias.grad) > 0


def test_nll_adapter_reuses_response_aligned_modality_rejection() -> None:
    inputs = _objective_inputs()
    inputs["modality_mask"] = inputs["modality_mask"].clone()
    inputs["modality_mask"][0, 2] = True

    with pytest.raises(ValueError, match="modality positions"):
        qwen35_opd_nll(student=_Student(vocab_size=16), teacher=None, **inputs)


def test_nll_adapter_rejects_a_teacher() -> None:
    with pytest.raises(ValueError, match="does not use a teacher"):
        qwen35_opd_nll(
            student=_Student(vocab_size=16),
            teacher=object(),
            **_objective_inputs(),
        )


def test_nll_adapter_validates_and_forwards_explicit_backend() -> None:
    student = _Student(vocab_size=16)

    qwen35_opd_nll(
        student=student,
        teacher=None,
        linear_attention_backend="chunked",
        **_objective_inputs(),
    )

    assert student.call is not None
    assert student.call["linear_attention_backend"] == "chunked"
    with pytest.raises(ValueError, match="linear_attention_backend"):
        qwen35_opd_nll(
            student=student,
            teacher=None,
            linear_attention_backend="eager",
            **_objective_inputs(),
        )


def test_mixed_precision_sft_step_keeps_fp32_master_optimizer_state() -> None:
    student = _MixedPrecisionStudent(vocab_size=16)
    optimizer = FP32MasterAdamW(
        student.parameters(),
        lr=5e-2,
        weight_decay=0.0,
    )
    mixer_before = student.mixer_weight.detach().clone()
    stability_before = student.stability_weight.detach().clone()

    result = qwen35_opd_nll(
        student=student,
        teacher=None,
        linear_attention_backend="reference",
        **_objective_inputs(),
    )
    result.loss.backward()

    assert student.mixer_weight.dtype == torch.bfloat16
    assert student.stability_weight.dtype == torch.float32
    for parameter in student.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0

    optimizer.step()

    assert not torch.equal(student.mixer_weight, mixer_before)
    assert not torch.equal(student.stability_weight, stability_before)
    for parameter in student.parameters():
        state = optimizer.state[parameter]
        assert state["master"].dtype == torch.float32
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg_sq"].dtype == torch.float32
