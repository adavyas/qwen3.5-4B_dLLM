from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.qwen3_5_dllm.backends import resolve_linear_attention_backend
from models.qwen3_5_dllm.modeling import (
    Qwen3_5DiffusionForConditionalGeneration,
)
from models.qwen3_5_dllm.schedule import TwoStreamSchedule
from sample.qwen3_5_diffusion import resolve_diffusion_runtime, sample_qwen35


MASK_ID = 99
EOS_ID = 2


class FakeDiffusionModel:
    def __init__(self, *, prompt_length: int, tokens: list[int] | None = None) -> None:
        self.tokens = tokens
        self.calls: list[dict[str, object]] = []
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            mask_token_id=MASK_ID,
            diffusion_block_size=4,
            pad_token_id=0,
            text_config=SimpleNamespace(eos_token_id=EOS_ID, pad_token_id=0),
        )
        block_size = self.config.diffusion_block_size
        self.prompt_length = (
            (prompt_length + block_size - 1) // block_size
        ) * block_size

    def forward_diffusion(self, **kwargs):
        clean = kwargs["clean_input_ids"]
        noisy = kwargs["noisy_input_ids"]
        layout = kwargs["layout"]
        self.calls.append(
            {
                "clean": clean.clone(),
                "noisy": noisy.clone(),
                "layout": layout,
                "kwargs": {
                    name: value
                    for name, value in kwargs.items()
                    if name not in {"clean_input_ids", "noisy_input_ids", "layout"}
                },
            }
        )

        committed = layout.blocks[0][0].clean_start - self.prompt_length
        candidates = self.tokens or [10 + committed + index for index in range(4)]
        candidates = candidates[: noisy.shape[1]]
        logits = torch.zeros(
            (*noisy.shape, 128),
            dtype=torch.float32,
            device=noisy.device,
        )
        for index, token_id in enumerate(candidates):
            logits[0, index, token_id] = 4.0 - index
        return SimpleNamespace(logits=logits)


class ScheduleCheckingModel(FakeDiffusionModel):
    def forward_diffusion(self, **kwargs):
        layout = kwargs["layout"]
        backend = kwargs.get("linear_attention_backend", "auto")
        resolved = resolve_linear_attention_backend(
            backend,
            block_size=layout.block_size,
            device=torch.device("cuda"),
        )
        TwoStreamSchedule.from_layout(
            layout,
            enforce_production_constraints=resolved != "reference",
        )
        return super().forward_diffusion(**kwargs)


class MaskPreferringModel(FakeDiffusionModel):
    def forward_diffusion(self, **kwargs):
        output = super().forward_diffusion(**kwargs)
        noisy = kwargs["noisy_input_ids"]
        for index in range(noisy.shape[1]):
            output.logits[0, index, 40 + index] = 4.5
            output.logits[0, index, MASK_ID] = 5.0
        return output


def test_rounds_recompute_from_unchanged_clean_context_and_scratch_guesses() -> None:
    prompt = torch.tensor([[7, 8]])
    model = FakeDiffusionModel(prompt_length=prompt.shape[1])

    sequence = sample_qwen35(
        model,
        prompt,
        max_new_tokens=8,
        denoising_steps=2,
        temperature=0.0,
        remasking="low_confidence",
    )

    assert sequence.tolist() == [[7, 8, 10, 11, 12, 13, 14, 15, 16, 17]]
    assert len(model.calls) == 4

    first_clean = torch.tensor(
        [[0, 0, 7, 8, MASK_ID, MASK_ID, MASK_ID, MASK_ID]]
    )
    second_clean = torch.tensor(
        [
            [
                0,
                0,
                7,
                8,
                10,
                11,
                12,
                13,
                MASK_ID,
                MASK_ID,
                MASK_ID,
                MASK_ID,
            ]
        ]
    )
    torch.testing.assert_close(model.calls[0]["clean"], first_clean)
    torch.testing.assert_close(model.calls[1]["clean"], first_clean)
    torch.testing.assert_close(model.calls[2]["clean"], second_clean)
    torch.testing.assert_close(model.calls[3]["clean"], second_clean)

    torch.testing.assert_close(
        model.calls[0]["noisy"],
        torch.tensor([[MASK_ID, MASK_ID, MASK_ID, MASK_ID]]),
    )
    torch.testing.assert_close(
        model.calls[1]["noisy"],
        torch.tensor([[10, 11, MASK_ID, MASK_ID]]),
    )
    torch.testing.assert_close(
        model.calls[2]["noisy"],
        torch.tensor([[MASK_ID, MASK_ID, MASK_ID, MASK_ID]]),
    )
    torch.testing.assert_close(
        model.calls[3]["noisy"],
        torch.tensor([[14, 15, MASK_ID, MASK_ID]]),
    )

    for call in model.calls:
        assert "past_key_values" not in call["kwargs"]
        layout = call["layout"]
        assert layout.blocks[0][0].clean_start in {4, 8}


def test_arbitrary_prompt_and_terminal_block_satisfy_production_schedule() -> None:
    model = ScheduleCheckingModel(prompt_length=4)

    sequence = sample_qwen35(
        model,
        torch.tensor([[7, 8]]),
        max_new_tokens=7,
        denoising_steps=1,
    )

    assert sequence.tolist() == [[7, 8, 10, 11, 12, 13, 14, 15, 16]]
    assert [call["layout"].block_size for call in model.calls] == [4, 4]


def test_sampler_forwards_explicit_linear_attention_backend() -> None:
    model = FakeDiffusionModel(prompt_length=4)

    sample_qwen35(
        model,
        torch.tensor([[7, 8, 9, 10]]),
        max_new_tokens=4,
        denoising_steps=1,
        linear_attention_backend="reference",
    )

    assert model.calls[0]["kwargs"]["linear_attention_backend"] == "reference"


def test_sampler_never_selects_the_mask_token_as_a_final_candidate() -> None:
    model = MaskPreferringModel(prompt_length=1)

    sequence = sample_qwen35(
        model,
        torch.tensor([[7]]),
        max_new_tokens=4,
        denoising_steps=1,
        temperature=0.0,
    )

    assert sequence.tolist() == [[7, 40, 41, 42, 43]]


@pytest.mark.parametrize("eos_position", range(4))
def test_earliest_eos_at_each_b4_position_truncates_before_commit(
    eos_position: int,
) -> None:
    tokens = [30, 31, 32, 33]
    tokens[eos_position] = EOS_ID
    if eos_position < 3:
        tokens[3] = EOS_ID
    model = FakeDiffusionModel(prompt_length=1, tokens=tokens)

    sequence = sample_qwen35(
        model,
        torch.tensor([[7]]),
        max_new_tokens=8,
        denoising_steps=1,
        temperature=0.0,
        remasking="low_confidence",
    )

    assert sequence.tolist() == [[7, *tokens[: eos_position + 1]]]
    assert len(model.calls) == 1
    torch.testing.assert_close(
        model.calls[0]["clean"],
        torch.tensor([[0, 0, 0, 7, MASK_ID, MASK_ID, MASK_ID, MASK_ID]]),
    )


def test_multimodal_prompt_metadata_stays_clean_and_is_not_diffused() -> None:
    model = FakeDiffusionModel(prompt_length=2)
    pixel_values = torch.ones(1, 3)
    image_grid_thw = torch.tensor([[1, 1, 1]])

    sample_qwen35(
        model,
        torch.tensor([[55, 7]]),
        max_new_tokens=4,
        denoising_steps=2,
        mm_token_type_ids=torch.tensor([[1, 0]], dtype=torch.int32),
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )

    assert len(model.calls) == 2
    for call in model.calls:
        kwargs = call["kwargs"]
        torch.testing.assert_close(
            kwargs["mm_token_type_ids"],
            torch.tensor([[0, 0, 1, 0, 0, 0, 0, 0]], dtype=torch.int32),
        )
        assert kwargs["pixel_values"] is pixel_values
        assert kwargs["image_grid_thw"] is image_grid_thw
        assert call["layout"].modality_mask.tolist() == [
            [False, False, True, False, False, False, False, False]
        ]


def test_requires_converted_mask_and_block_configuration() -> None:
    model = FakeDiffusionModel(prompt_length=1)
    model.config.mask_token_id = None
    model.config.pad_token_id = MASK_ID

    with pytest.raises(ValueError, match="config.mask_token_id"):
        sample_qwen35(model, torch.tensor([[7]]), max_new_tokens=4)

    model.config.mask_token_id = MASK_ID
    model.config.diffusion_block_size = None
    with pytest.raises(ValueError, match="config.diffusion_block_size"):
        sample_qwen35(model, torch.tensor([[7]]), max_new_tokens=4)


def test_rejects_explicit_pad_as_mask_configuration() -> None:
    model = FakeDiffusionModel(prompt_length=1)
    model.config.pad_token_id = MASK_ID

    with pytest.raises(ValueError, match="mask_token_id must differ from pad_token_id"):
        sample_qwen35(model, torch.tensor([[7]]), max_new_tokens=4)


def test_sampler_uses_the_centralized_qwen35_model_class() -> None:
    import sample.qwen3_5_diffusion as sampler

    assert (
        sampler.Qwen3_5DiffusionForConditionalGeneration
        is Qwen3_5DiffusionForConditionalGeneration
    )


def test_qwen35_runtime_uses_converted_config_without_tokenizer_fallback() -> None:
    config = SimpleNamespace(
        model_type="qwen3_5",
        mask_token_id=248077,
        diffusion_block_size=4,
        text_config=SimpleNamespace(pad_token_id=248044),
    )
    tokenizer = SimpleNamespace(mask_token_id=None, pad_token_id=248044)

    assert resolve_diffusion_runtime(
        config,
        tokenizer=tokenizer,
        requested_block_size=4,
    ) == (248077, 4)

    config.mask_token_id = None
    tokenizer.mask_token_id = 151669
    with pytest.raises(ValueError, match="config.mask_token_id"):
        resolve_diffusion_runtime(
            config,
            tokenizer=tokenizer,
            requested_block_size=4,
        )


def test_qwen35_runtime_rejects_a_conflicting_block_override() -> None:
    config = SimpleNamespace(
        model_type="qwen3_5",
        mask_token_id=248077,
        diffusion_block_size=4,
        text_config=SimpleNamespace(pad_token_id=248044),
    )

    with pytest.raises(ValueError, match="requested block size 8.*checkpoint value 4"):
        resolve_diffusion_runtime(config, requested_block_size=8)


def test_legacy_runtime_keeps_its_tokenizer_mask_contract() -> None:
    config = SimpleNamespace(model_type="a2d-qwen3", mask_token_id=None)
    tokenizer = SimpleNamespace(mask_token_id=151669, pad_token_id=151643)

    assert resolve_diffusion_runtime(
        config,
        tokenizer=tokenizer,
        requested_block_size=4,
    ) == (151669, 4)
