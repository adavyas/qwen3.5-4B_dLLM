from __future__ import annotations

import importlib.util
from importlib.machinery import ModuleSpec
import logging
from pathlib import Path
import sys
import types

import pytest
import torch
import yaml

if "accelerate" not in sys.modules and importlib.util.find_spec("accelerate") is None:
    accelerate = types.ModuleType("accelerate")
    accelerate.__spec__ = ModuleSpec("accelerate", loader=None)
    accelerate.Accelerator = type("Accelerator", (), {})
    accelerate_logging = types.ModuleType("accelerate.logging")
    accelerate_logging.__spec__ = ModuleSpec("accelerate.logging", loader=None)
    accelerate_logging.get_logger = lambda name, **_kwargs: logging.getLogger(name)
    accelerate_utils = types.ModuleType("accelerate.utils")
    accelerate_utils.__spec__ = ModuleSpec("accelerate.utils", loader=None)
    accelerate_utils.DeepSpeedPlugin = type("DeepSpeedPlugin", (), {})
    accelerate_utils.DistributedDataParallelKwargs = type(
        "DistributedDataParallelKwargs", (), {}
    )
    accelerate_utils.DistributedType = type("DistributedType", (), {})
    accelerate_utils.set_seed = lambda _seed: None
    sys.modules["accelerate"] = accelerate
    sys.modules["accelerate.logging"] = accelerate_logging
    sys.modules["accelerate.utils"] = accelerate_utils

from models.qwen3_5_dllm.schedule import TwoStreamSchedule
from train.opd_batch import OPDTrainingBatch
from train.prompting_utils import UniversalPrompting


class _Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, **kwargs):
        if kwargs.get("return_length"):
            return {"length": [1 for _ in texts]}
        rows = [[31] for _ in texts]
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long),
            "attention_mask": torch.ones(len(rows), 1, dtype=torch.long),
        }


class _ResponseTokenizer(_Tokenizer):
    eos_token = "<|endoftext|>"
    eos_token_id = 2

    def __init__(self, rows: dict[str, list[int]]) -> None:
        self.rows = rows

    def __call__(self, texts, **kwargs):
        if kwargs.get("return_length"):
            return {"length": [1 for _ in texts]}
        return {"input_ids": [self.rows[text] for text in texts]}


class _ExpandingProcessor:
    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()

    def __call__(self, *, text, images=None, **_kwargs):
        assert len(text) == 1
        length = 6 if images is not None else 3
        return {
            "input_ids": torch.arange(1, length + 1).unsqueeze(0),
            "attention_mask": torch.ones(1, length, dtype=torch.long),
            "mm_token_type_ids": torch.zeros(1, length, dtype=torch.int32),
        }


def test_prompt_limit_is_applied_after_processor_visual_expansion() -> None:
    tokenizer = _Tokenizer()
    prompting = UniversalPrompting(
        tokenizer,
        processor=_ExpandingProcessor(),
        max_prompt_len=4,
        max_gen_length=2,
    )

    prepared = prompting.prepare_opd(
        (["with image", "text only"], ["wrong response", "kept response"]),
        block_size=4,
        multimodal=({"images": [object()]}, {}),
    )

    assert prepared.keep_indices == (1,)
    assert prepared.start_pos == 4
    assert prepared.input_ids.shape == (1, 5)


def test_opd_alignment_prefix_satisfies_the_production_schedule_contract() -> None:
    prompting = UniversalPrompting(
        _Tokenizer(),
        processor=_ExpandingProcessor(),
        max_prompt_len=8,
        max_gen_length=2,
    )

    prepared = prompting.prepare_opd(
        (["with image", "text only"], ["first", "second"]),
        multimodal=({"images": [object()]}, {}),
        block_size=4,
    )

    assert prepared.start_pos == 8
    assert prepared.input_ids[:, : prepared.start_pos].tolist() == [
        [0, 0, 1, 2, 3, 4, 5, 6],
        [0, 0, 0, 0, 0, 1, 2, 3],
    ]
    assert prepared.attention_mask.tolist() == [[True] * 9, [True] * 9]
    assert not bool(prepared.modality_mask[:, : prepared.start_pos].any())
    response_mask = prepared.attention_mask[:, prepared.start_pos :]
    selected = torch.zeros_like(prepared.input_ids, dtype=torch.bool)
    selected[:, prepared.start_pos :] = response_mask
    batch = OPDTrainingBatch.from_extended(
        extended_input_ids=torch.cat(
            (
                prepared.input_ids,
                torch.full_like(response_mask, 59, dtype=torch.long),
            ),
            dim=1,
        ),
        labels=prepared.input_ids,
        selected_mask=selected,
        clean_attention_mask=prepared.attention_mask,
        noisy_attention_mask=response_mask,
        modality_mask=prepared.modality_mask,
        block_size=4,
    )

    TwoStreamSchedule.from_layout(
        batch.layout,
        enforce_production_constraints=True,
    )


def test_prompting_rejects_batch_when_every_expanded_prompt_is_too_long() -> None:
    prompting = UniversalPrompting(
        _Tokenizer(),
        processor=_ExpandingProcessor(),
        max_prompt_len=4,
        max_gen_length=2,
    )

    with pytest.raises(ValueError, match="all prompts exceed max_prompt_len"):
        prompting.prepare_opd(
            (["with image"], ["response"]),
            block_size=4,
            multimodal=({"images": [object()]},),
        )


def test_dllm_sft_appends_and_preserves_configured_eos_before_truncation() -> None:
    tokenizer = _ResponseTokenizer(
        {
            "missing eos": [10, 11, 12, 13],
            "already terminated": [20, 2, 21],
            "ends in eos": [30, 2],
        }
    )
    prompting = UniversalPrompting(
        tokenizer,
        processor=_ExpandingProcessor(),
        max_prompt_len=4,
        max_gen_length=3,
        dllm_style_sft=True,
    )

    prepared = prompting.prepare_opd(
        (
            ["a", "b", "c"],
            ["missing eos", "already terminated", "ends in eos"],
        ),
        block_size=4,
    )
    responses = prepared.input_ids[:, prepared.start_pos :]
    response_attention = prepared.attention_mask[:, prepared.start_pos :]

    assert responses.tolist() == [
        [10, 11, tokenizer.eos_token_id],
        [20, tokenizer.eos_token_id, tokenizer.pad_token_id],
        [30, tokenizer.eos_token_id, tokenizer.pad_token_id],
    ]
    assert response_attention.tolist() == [
        [True, True, True],
        [True, True, False],
        [True, True, False],
    ]


def test_qwen35_config_enables_eos_terminated_dllm_sft() -> None:
    config = yaml.safe_load(Path("configs/rl_bd3lm.yaml").read_text())

    assert config["training"]["dllm_style_sft"] is True
    assert config["training"]["exclude_eos"] is False
