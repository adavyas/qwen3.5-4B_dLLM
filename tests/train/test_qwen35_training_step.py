from __future__ import annotations

import importlib.util
import inspect
import logging
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch
import yaml
from torch import nn
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

import models.qwen3_5_dllm.conversion as conversion
import train.model_loading as model_loading
from models.qwen3_5_dllm.modeling import (
    Qwen3_5DiffusionForConditionalGeneration,
)

if importlib.util.find_spec("omegaconf") is None:
    omegaconf = types.ModuleType("omegaconf")
    omegaconf.__spec__ = ModuleSpec("omegaconf", loader=None)
    omegaconf.DictConfig = type("DictConfig", (), {})
    omegaconf.ListConfig = type("ListConfig", (), {})
    omegaconf.OmegaConf = SimpleNamespace()
    sys.modules["omegaconf"] = omegaconf
if importlib.util.find_spec("wandb") is None:
    wandb = types.ModuleType("wandb")
    wandb.__spec__ = ModuleSpec("wandb", loader=None)
    wandb.define_metric = lambda *_args, **_kwargs: None
    sys.modules["wandb"] = wandb
if importlib.util.find_spec("accelerate") is None:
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


import train.rl_sdar as rl_sdar
from train.model_loading import (
    load_processor,
    load_student,
    load_teacher,
    validate_qwen35_training_setup,
)
from train.prompting_utils import UniversalPrompting, collate_multimodal_payloads
from train.rl_sdar import (
    _sample_teacher_response_mask,
    TrainDataset,
    build_qwen35_opd_batch,
    collate_training_batch,
    qwen35_opd_step,
    save_checkpoint,
    train_one_step,
)


def test_teacher_mask_forces_one_valid_target_when_random_draw_selects_none() -> None:
    valid_response = torch.tensor([False, True, False])

    selected = _sample_teacher_response_mask(
        valid_response,
        block_size=4,
        lower_probability=0.0,
        upper_probability=0.0,
    )

    assert selected.dtype == torch.bool
    assert torch.equal(selected, valid_response)


def _tiny_config() -> Qwen3_5Config:
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "attention_dropout": 0.0,
            "use_cache": False,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    config.text_config._attn_implementation = "sdpa"
    config.vision_config._attn_implementation = "sdpa"
    return config


def _write_mixed_dtype_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    config = _tiny_config()
    config.dtype = torch.bfloat16
    config.mask_token_id = 59
    config.diffusion_block_size = 4
    model = Qwen3_5ForConditionalGeneration(config).to(dtype=torch.bfloat16)
    expected_fp32: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters()):
            if not (
                name.endswith("linear_attn.A_log")
                or name.endswith("linear_attn.norm.weight")
            ):
                continue
            values = torch.linspace(
                0.1234567 + index,
                0.7654321 + index,
                parameter.numel(),
                dtype=torch.float32,
            ).reshape(parameter.shape)
            parameter.data = values
            expected_fp32[name] = values.clone()

    model.save_pretrained(path, safe_serialization=True)
    conversion.ConversionMetadata(
        source_model="test-org/tiny-qwen3.5",
        mask_token="<|dllm_mask|>",
        mask_token_id=59,
        diffusion_block_size=4,
        vocab_size=config.text_config.vocab_size,
    ).save(path / conversion.METADATA_FILENAME)
    return expected_fp32


def _assert_mixed_dtype_checkpoint_was_restored(
    model: nn.Module,
    expected_fp32: dict[str, torch.Tensor],
) -> None:
    parameters = dict(model.named_parameters())
    for name, expected in expected_fp32.items():
        assert parameters[name].dtype == torch.float32
        torch.testing.assert_close(parameters[name].cpu(), expected, rtol=0, atol=0)
    assert {
        parameter.dtype
        for name, parameter in parameters.items()
        if parameter.is_floating_point() and name not in expected_fp32
    } == {torch.bfloat16}


def _text_b2_rows(mask_token_id: int = 59) -> dict[str, torch.Tensor]:
    clean = torch.tensor(
        [
            [3, 5, 7, 9, 11, 13, 15, 17],
            [4, 6, 8, 10, 12, 14, 16, 18],
        ],
        dtype=torch.long,
    )
    noisy = clean[:, 4:].clone()
    noisy[0, [0, 2]] = mask_token_id
    noisy[1, [1, 3]] = mask_token_id
    return {
        "extended_input_ids": torch.cat((clean, noisy), dim=1),
        "labels": clean,
        "clean_attention_mask": torch.ones_like(clean, dtype=torch.bool),
        "noisy_attention_mask": torch.ones_like(noisy, dtype=torch.bool),
        "modality_mask": torch.zeros_like(clean, dtype=torch.bool),
    }


def test_tiny_b2_opd_optimizer_step_updates_student_mixer_only() -> None:
    torch.manual_seed(42)
    teacher = Qwen3_5ForConditionalGeneration(_tiny_config()).eval()
    student = Qwen3_5DiffusionForConditionalGeneration(_tiny_config()).train()
    student.load_state_dict(teacher.state_dict(), strict=True)
    teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    mixer_weight = student.model.language_model.layers[0].linear_attn.in_proj_qkv.weight
    before = mixer_weight.detach().clone()

    loss, _metrics, token_count = qwen35_opd_step(
        student=student,
        teacher=teacher,
        mask_token_id=59,
        block_size=4,
        teacher_fill="clean_fill",
        loss_type="kl",
        linear_attention_backend="reference",
        **_text_b2_rows(),
    )
    loss.backward()
    optimizer.step()

    assert token_count == 8
    assert not torch.equal(mixer_weight.detach(), before)
    assert all(parameter.grad is None for parameter in teacher.parameters())


class _RecordingStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([0.0, 0.5, -0.5, 1.0]))
        self.calls: list[dict[str, object]] = []

    def forward(self, *, diffusion_mode=False, **kwargs):
        assert diffusion_mode
        return self.forward_diffusion(**kwargs)

    def forward_diffusion(self, **kwargs):
        self.calls.append(kwargs)
        noisy = kwargs["noisy_input_ids"]
        logits = self.logits.expand(noisy.shape[0], noisy.shape[1], -1)
        return SimpleNamespace(logits=logits)


class _RecordingTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, object]] = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        positions = torch.arange(input_ids.shape[1], dtype=torch.float32)
        logits = positions[None, :, None] + torch.tensor([0.0, 0.2, 0.4, 0.6])
        return SimpleNamespace(logits=logits.expand(input_ids.shape[0], -1, -1))


def test_qwen35_step_uses_explicit_masks_clean_teacher_row_and_multimodal_payload() -> (
    None
):
    mask_token_id = 59
    rows = _text_b2_rows(mask_token_id)
    student = _RecordingStudent()
    teacher = _RecordingTeacher()
    mm_token_type_ids = torch.tensor(
        [[0, 1, 0, 0, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0, 0, 0]],
        dtype=torch.int32,
    )
    rows["modality_mask"] = mm_token_type_ids.ne(0)
    multimodal = {
        "pixel_values": torch.randn(2, 12),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
        "mm_token_type_ids": mm_token_type_ids,
    }

    loss, _metrics, count = qwen35_opd_step(
        student=student,
        teacher=teacher,
        mask_token_id=mask_token_id,
        block_size=4,
        teacher_fill="clean_fill",
        loss_type="jsd",
        multimodal=multimodal,
        **rows,
    )

    expected_selected = rows["extended_input_ids"][:, 8:].eq(mask_token_id)
    assert torch.equal(student.calls[0]["layout"].loss_mask, expected_selected)
    assert student.calls[0]["pixel_values"] is multimodal["pixel_values"]
    assert len(teacher.calls) == 1
    assert teacher.calls[0]["input_ids"].shape == (2, 8)
    assert torch.equal(teacher.calls[0]["input_ids"], rows["labels"])
    assert teacher.calls[0]["mm_token_type_ids"] is mm_token_type_ids
    assert torch.isfinite(loss)
    assert count == 8


@pytest.mark.parametrize("backend", ["fused", "chunked", "reference", "auto"])
def test_qwen35_step_threads_linear_attention_backend_to_student(
    backend: str,
) -> None:
    rows = _text_b2_rows()
    rows["labels"] = rows["labels"].remainder(4)
    student = _RecordingStudent()

    qwen35_opd_step(
        student=student,
        teacher=None,
        mask_token_id=59,
        block_size=4,
        teacher_fill="clean_fill",
        loss_type="nll",
        linear_attention_backend=backend,
        **rows,
    )

    assert student.calls[0]["linear_attention_backend"] == backend


def test_qwen35_step_rejects_non_blockwise_argmax_teacher_fill() -> None:
    with pytest.raises(ValueError, match="blockwise"):
        qwen35_opd_step(
            student=_RecordingStudent(),
            teacher=_RecordingTeacher(),
            mask_token_id=59,
            block_size=4,
            teacher_fill="argmax_fill",
            loss_type="kl",
            **_text_b2_rows(),
        )


def test_central_loaders_dispatch_to_explicit_qwen35_classes() -> None:
    student = SimpleNamespace(
        config=SimpleNamespace(mask_token_id=59, diffusion_block_size=4)
    )
    teacher = SimpleNamespace(config=SimpleNamespace())
    processor = SimpleNamespace(tokenizer=SimpleNamespace(mask_token_id=59))

    with (
        patch(
            "train.model_loading.Qwen3_5DiffusionForConditionalGeneration.from_pretrained",
            return_value=student,
        ) as student_loader,
        patch(
            "train.model_loading.Qwen3_5ForConditionalGeneration.from_pretrained",
            return_value=teacher,
        ) as teacher_loader,
        patch(
            "train.model_loading.AutoProcessor.from_pretrained",
            return_value=processor,
        ) as processor_loader,
        patch("train.model_loading.validate_qwen35_4b"),
        patch("train.model_loading.validate_checkpoint_keys") as validate_source,
        patch(
            "train.model_loading.validate_converted_checkpoint_keys"
        ) as validate_converted,
        patch("train.model_loading.restore_intentional_fp32_parameters"),
        patch("train.model_loading.validate_qwen35_parameter_dtypes"),
        patch(
            "train.model_loading.resolve_checkpoint_path",
            side_effect=lambda checkpoint: Path("/snapshots") / str(checkpoint),
        ) as resolver,
    ):
        assert (
            load_student("student", model_base="qwen3_5_dllm", block_size=4) is student
        )
        assert load_teacher("teacher", model_base="qwen3_5_dllm") is teacher
        assert load_processor("student") is processor

    expected_load_kwargs = {
        "attn_implementation": "sdpa",
        "dtype": "auto",
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
    }
    student_loader.assert_called_once_with(
        Path("/snapshots/student"),
        **expected_load_kwargs,
    )
    teacher_loader.assert_called_once_with(
        Path("/snapshots/teacher"),
        **expected_load_kwargs,
    )
    processor_loader.assert_called_once_with("student", trust_remote_code=False)
    assert resolver.call_args_list == [call("student"), call("teacher")]
    assert validate_source.call_count == 2
    validate_converted.assert_not_called()


def test_qwen35_student_strictly_validates_a_converted_manifest(
    tmp_path: Path,
) -> None:
    (tmp_path / "conversion_metadata.json").write_text("{}")
    student = SimpleNamespace(
        config=SimpleNamespace(mask_token_id=59, diffusion_block_size=4)
    )

    with (
        patch(
            "train.model_loading.Qwen3_5DiffusionForConditionalGeneration.from_pretrained",
            return_value=student,
        ),
        patch("train.model_loading.resolve_checkpoint_path", return_value=tmp_path),
        patch("train.model_loading.validate_qwen35_4b"),
        patch("train.model_loading.validate_checkpoint_keys") as validate_source,
        patch(
            "train.model_loading.validate_converted_checkpoint_keys"
        ) as validate_converted,
        patch("train.model_loading.restore_intentional_fp32_parameters"),
        patch("train.model_loading.validate_qwen35_parameter_dtypes"),
    ):
        loaded = load_student(
            tmp_path,
            model_base="qwen3_5_dllm",
            block_size=4,
        )

    assert loaded is student
    validate_converted.assert_called_once_with(student, tmp_path)
    validate_source.assert_not_called()


@pytest.mark.parametrize("source_kind", ["local", "hub"])
def test_qwen35_student_and_teacher_restore_checkpoint_mixed_dtypes(
    source_kind: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    expected_fp32 = _write_mixed_dtype_checkpoint(snapshot)
    model_id = "test-org/tiny-qwen3.5"
    source: str | Path = snapshot if source_kind == "local" else model_id
    snapshot_calls: list[dict[str, object]] = []
    load_calls: list[tuple[str, Path, dict[str, object]]] = []
    validate_calls: list[tuple[object, int]] = []

    def fake_snapshot_download(**kwargs):
        snapshot_calls.append(kwargs)
        return snapshot

    def record_validation(config, *, block_size: int) -> None:
        validate_calls.append((config, block_size))

    original_student_load = Qwen3_5DiffusionForConditionalGeneration.from_pretrained
    original_teacher_load = Qwen3_5ForConditionalGeneration.from_pretrained

    def load_student_snapshot(path, **kwargs):
        resolved = Path(path).resolve()
        load_calls.append(("student", resolved, kwargs))
        assert resolved == snapshot.resolve()
        return original_student_load(path, **kwargs)

    def load_teacher_snapshot(path, **kwargs):
        resolved = Path(path).resolve()
        load_calls.append(("teacher", resolved, kwargs))
        assert resolved == snapshot.resolve()
        return original_teacher_load(path, **kwargs)

    monkeypatch.setattr(conversion, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(model_loading, "validate_qwen35_4b", record_validation)
    monkeypatch.setattr(
        Qwen3_5DiffusionForConditionalGeneration,
        "from_pretrained",
        load_student_snapshot,
    )
    monkeypatch.setattr(
        Qwen3_5ForConditionalGeneration,
        "from_pretrained",
        load_teacher_snapshot,
    )

    student = load_student(source, model_base="qwen3_5_dllm", block_size=4)
    teacher = load_teacher(source, model_base="qwen3_5_dllm")

    _assert_mixed_dtype_checkpoint_was_restored(student, expected_fp32)
    _assert_mixed_dtype_checkpoint_was_restored(teacher, expected_fp32)
    assert [block_size for _config, block_size in validate_calls] == [4, 1]
    expected_load_kwargs = {
        "attn_implementation": "sdpa",
        "dtype": "auto",
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
    }
    assert load_calls == [
        ("student", snapshot.resolve(), expected_load_kwargs),
        ("teacher", snapshot.resolve(), expected_load_kwargs),
    ]
    expected_snapshot_call = {
        "repo_id": model_id,
        "allow_patterns": list(conversion._SNAPSHOT_PATTERNS),
    }
    expected_snapshot_calls = (
        [] if source_kind == "local" else [expected_snapshot_call] * 2
    )
    assert snapshot_calls == expected_snapshot_calls


def test_central_loaders_preserve_legacy_sdar_bd3lm_and_teacher_routes() -> None:
    processor = object()
    sdar_student = object()
    bd3lm_student = object()
    teacher = object()
    sdar_loader = Mock(return_value=sdar_student)
    fake_sdar_class = SimpleNamespace(from_pretrained=sdar_loader)

    with (
        patch.dict(
            sys.modules["models"].__dict__,
            {"SDARForCausalLM": fake_sdar_class},
        ),
        patch(
            "train.model_loading.AutoProcessor.from_pretrained",
            return_value=processor,
        ) as processor_loader,
        patch(
            "train.model_loading.AutoModelForMaskedLM.from_pretrained",
            return_value=bd3lm_student,
        ) as bd3lm_loader,
        patch(
            "train.model_loading.AutoModelForCausalLM.from_pretrained",
            return_value=teacher,
        ) as teacher_loader,
        patch("train.model_loading._register_legacy_bd3lm") as register_bd3lm,
    ):
        assert load_processor("legacy", model_base="sdar") is processor
        assert load_student("sdar", model_base="sdar", block_size=4) is sdar_student
        assert load_student("bd3lm", model_base="bd3lm", block_size=4) is bd3lm_student
        assert load_teacher("teacher", model_base="sdar") is teacher

    processor_loader.assert_called_once_with("legacy", trust_remote_code=True)
    sdar_loader.assert_called_once_with(
        "sdar", trust_remote_code=True, torch_dtype="auto"
    )
    register_bd3lm.assert_called_once_with()
    bd3lm_loader.assert_called_once_with(
        "bd3lm", trust_remote_code=False, torch_dtype="auto"
    )
    teacher_loader.assert_called_once_with(
        "teacher", trust_remote_code=True, torch_dtype="auto"
    )


class _SetupTokenizer:
    mask_token = "<|dllm_mask|>"
    mask_token_id = 59
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self.added_vocab = {
            "<|im_start|>": 3,
            self.mask_token: self.mask_token_id,
        }

    def convert_tokens_to_ids(self, token: str) -> int:
        assert token == self.mask_token
        return self.mask_token_id

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self.added_vocab)


class _SetupModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(64, 4)
        self.config = SimpleNamespace(
            mask_token_id=59,
            diffusion_block_size=4,
            pad_token_id=0,
            eos_token_id=1,
            image_token_id=60,
            video_token_id=61,
            vision_start_token_id=62,
            vision_end_token_id=63,
            text_config=SimpleNamespace(
                vocab_size=64,
                pad_token_id=0,
                eos_token_id=1,
            ),
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding


def _training_setup() -> tuple[_SetupModel, SimpleNamespace]:
    return _SetupModel(), SimpleNamespace(tokenizer=_SetupTokenizer())


def test_qwen35_training_setup_validates_mask_and_block_size() -> None:
    model, processor = _training_setup()

    validate_qwen35_training_setup(
        model,
        processor,
        block_size=4,
    )
    with pytest.raises(ValueError, match="mask token"):
        validate_qwen35_training_setup(
            model,
            SimpleNamespace(tokenizer=SimpleNamespace(mask_token_id=58)),
            block_size=4,
        )
    with pytest.raises(ValueError, match="block size"):
        validate_qwen35_training_setup(
            model,
            processor,
            block_size=8,
        )


def test_qwen35_training_setup_rejects_unknown_linear_attention_backend() -> None:
    config = SimpleNamespace(
        model=SimpleNamespace(linear_attention_backend="eager"),
    )

    with pytest.raises(ValueError, match="linear_attention_backend"):
        rl_sdar._configured_qwen35_linear_attention_backend(config)


def test_qwen35_training_setup_rejects_mask_outside_model_vocabulary() -> None:
    model, processor = _training_setup()
    model.config.mask_token_id = 64
    processor.tokenizer.mask_token_id = 64

    with pytest.raises(ValueError, match="unused padded vocabulary row"):
        validate_qwen35_training_setup(
            model,
            processor,
            block_size=4,
        )


@pytest.mark.parametrize(
    "role",
    [
        "pad_token_id",
        "eos_token_id",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ],
)
def test_qwen35_training_setup_rejects_mask_collision_with_reserved_role(
    role: str,
) -> None:
    model, processor = _training_setup()
    setattr(model.config, role, model.config.mask_token_id)

    with pytest.raises(ValueError, match=f"config.{role}"):
        validate_qwen35_training_setup(
            model,
            processor,
            block_size=4,
        )


def test_qwen35_training_setup_rejects_mask_collision_with_chat_control() -> None:
    model, processor = _training_setup()
    processor.tokenizer.added_vocab["<|im_start|>"] = model.config.mask_token_id

    with pytest.raises(ValueError, match="added token '<\\|im_start\\|>'"):
        validate_qwen35_training_setup(
            model,
            processor,
            block_size=4,
        )


class _FakeTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, texts, **kwargs):
        if kwargs.get("return_length"):
            return {"length": [len(text.split()) for text in texts]}
        rows = {
            "answer long": [31, 32],
            "answer": [33],
        }
        encoded = [rows[text] for text in texts]
        width = max(len(row) for row in encoded)
        ids = [row + [0] * (width - len(row)) for row in encoded]
        attention = [[1] * len(row) + [0] * (width - len(row)) for row in encoded]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()

    def __call__(self, *, text, images=None, **_kwargs):
        prompt = text[0]
        if prompt == "prompt one":
            ids = torch.tensor([[10, 60, 11]])
            mm_types = torch.tensor([[0, 1, 0]], dtype=torch.int32)
            patches = torch.ones(2, 4)
        else:
            ids = torch.tensor([[60, 20]])
            mm_types = torch.tensor([[1, 0]], dtype=torch.int32)
            patches = torch.ones(3, 4) * 2
        assert images is not None
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": mm_types,
            "pixel_values": patches,
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }


def test_prompting_and_collation_preserve_variable_multimodal_processor_tensors() -> (
    None
):
    prompting = UniversalPrompting(
        _FakeTokenizer(),
        processor=_FakeProcessor(),
        max_prompt_len=20,
        max_gen_length=4,
    )

    prepared = prompting.prepare_opd(
        (["prompt one", "prompt two"], ["answer long", "answer"]),
        block_size=4,
        multimodal=[{"images": ["image-a"]}, {"images": ["image-b"]}],
    )
    original_modality = prepared.modality_mask.clone()
    collated = collate_multimodal_payloads(prepared.multimodal)

    assert prepared.input_ids.shape == (2, 6)
    assert torch.equal(
        prepared.attention_mask,
        torch.tensor(
            [[True, True, True, True, True, True], [True, True, True, True, True, False]]
        ),
    )
    assert torch.equal(prepared.modality_mask, original_modality)
    assert torch.equal(
        collated["mm_token_type_ids"],
        torch.tensor(
            [[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0]],
            dtype=torch.int32,
        ),
    )
    assert collated["pixel_values"].shape == (5, 4)
    assert collated["image_grid_thw"].shape == (2, 3)


def test_training_collator_preserves_explicit_qwen_masks_when_eos_equals_pad() -> None:
    eos_and_pad_id = 0
    extended = torch.tensor(
        [
            [5, 6, 7, eos_and_pad_id, 5, 6, 59, eos_and_pad_id],
            [8, 9, 10, 11, 8, 59, 10, 11],
        ]
    )
    labels = extended[:, :4].clone()
    p_mask = torch.zeros_like(labels, dtype=torch.bool)
    clean_attention = torch.ones_like(labels, dtype=torch.bool)
    modality = torch.tensor([[False, True, False, False], [False, False, False, False]])
    multimodal = [
        {"mm_token_type_ids": torch.tensor([0, 1, 0, 0], dtype=torch.int32)},
        {"mm_token_type_ids": torch.zeros(4, dtype=torch.int32)},
    ]
    dataset = TrainDataset(
        extended,
        p_mask,
        None,
        labels,
        [1.0, 1.0],
        clean_attention_mask=clean_attention,
        modality_mask=modality,
        multimodal=multimodal,
    )

    batch = collate_training_batch([dataset[0], dataset[1]])

    assert bool(batch["clean_attention_mask"][0, 3])
    assert batch["extended_input_ids"][0, 3].item() == eos_and_pad_id
    assert torch.equal(batch["modality_mask"], modality)
    assert torch.equal(
        batch["mm_token_type_ids"],
        torch.stack([payload["mm_token_type_ids"] for payload in multimodal]),
    )


def test_qwen35_selected_mask_keeps_valid_eos_but_excludes_masked_padding() -> None:
    labels = torch.tensor([[5, 6, 0, 0]])
    noisy = torch.tensor([[59, 59]])
    batch = build_qwen35_opd_batch(
        extended_input_ids=torch.cat((labels, noisy), dim=1),
        labels=labels,
        clean_attention_mask=torch.tensor([[True, True, True, False]]),
        noisy_attention_mask=torch.tensor([[True, False]]),
        modality_mask=torch.zeros_like(labels, dtype=torch.bool),
        mask_token_id=59,
        block_size=4,
    )

    assert labels[0, 2].item() == 0
    assert torch.equal(batch.selected_mask, torch.tensor([[True, False]]))
    assert torch.equal(batch.noisy_input_ids, torch.tensor([[59, 0]]))


def test_qwen35_clean_fill_restores_an_invalid_masked_noisy_tail() -> None:
    labels = torch.tensor([[5, 6, 0, 0]])
    noisy = torch.tensor([[59, 59]])
    teacher = _RecordingTeacher()

    loss, _metrics, token_count = qwen35_opd_step(
        student=_RecordingStudent(),
        teacher=teacher,
        extended_input_ids=torch.cat((labels, noisy), dim=1),
        labels=labels,
        clean_attention_mask=torch.tensor([[True, True, True, False]]),
        noisy_attention_mask=torch.tensor([[True, False]]),
        modality_mask=torch.zeros_like(labels, dtype=torch.bool),
        mask_token_id=59,
        block_size=4,
        teacher_fill="clean_fill",
        loss_type="kl",
    )

    assert torch.isfinite(loss)
    assert token_count == 1
    assert torch.equal(teacher.calls[0]["input_ids"], labels)


def test_active_train_one_step_dispatches_qwen35_to_explicit_opd_adapter() -> None:
    source = inspect.getsource(train_one_step)

    assert "if model_base == QWEN35_MODEL_BASE" in source
    assert "qwen35_opd_step(" in source
    assert "linear_attention_backend=linear_attention_backend" in source
    assert "clean_attention_mask" in source
    assert "noisy_attention_mask" in source
    assert "modality_mask" in source


class _Saveable:
    def __init__(self) -> None:
        self.saved: list[Path] = []

    def save_pretrained(self, path, **_kwargs) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{self.__class__.__name__}.saved").touch()
        self.saved.append(path)


class _FakeAccelerator:
    is_main_process = True

    def wait_for_everyone(self) -> None:
        pass

    def unwrap_model(self, model):
        return model

    def get_state_dict(self, _model):
        return {}

    def save(self, *_args, **_kwargs) -> None:
        pass


class _StateAccelerator(_FakeAccelerator):
    def get_state_dict(self, model):
        return model.state_dict()


def test_checkpoint_saves_processor_not_only_tokenizer(tmp_path: Path) -> None:
    model = _Saveable()
    tokenizer = _Saveable()
    processor = _Saveable()

    class _Experiment(SimpleNamespace):
        def get(self, name, default=None):
            return getattr(self, name, default)

    config = SimpleNamespace(
        experiment=_Experiment(project=str(tmp_path), current_epoch=1)
    )

    save_checkpoint(
        model,
        tokenizer,
        config,
        _FakeAccelerator(),
        "optimized",
        save_training_state_flag=False,
        processor=processor,
    )

    assert len(processor.saved) == 1
    assert tokenizer.saved == []
    assert (tmp_path / "ckpt" / "optimized" / "_Saveable.saved").exists()
    assert not (tmp_path / "ckpt" / "optimized" / conversion.METADATA_FILENAME).exists()


def test_qwen35_checkpoint_save_preserves_converted_resume_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _write_mixed_dtype_checkpoint(source)
    model = Qwen3_5DiffusionForConditionalGeneration.from_pretrained(
        source,
        dtype="auto",
        local_files_only=True,
        use_safetensors=True,
    )
    conversion.restore_intentional_fp32_parameters(model, source)

    processor = _Saveable()
    processor.tokenizer = SimpleNamespace(
        mask_token="<|dllm_mask|>",
        mask_token_id=59,
    )

    class _Experiment(SimpleNamespace):
        def get(self, name, default=None):
            return getattr(self, name, default)

    config = SimpleNamespace(
        experiment=_Experiment(project=str(tmp_path / "run"), current_epoch=2),
        model=SimpleNamespace(
            model_base="qwen3_5_dllm",
            pretrained_model=str(source),
        ),
        training=SimpleNamespace(block_size=4),
    )

    save_checkpoint(
        model,
        processor.tokenizer,
        config,
        _StateAccelerator(),
        "optimized",
        save_training_state_flag=False,
        processor=processor,
    )

    checkpoint = tmp_path / "run" / "ckpt" / "optimized"
    metadata = conversion.ConversionMetadata.load(
        checkpoint / conversion.METADATA_FILENAME
    )
    assert metadata.source_model == str(source)
    assert metadata.mask_token == "<|dllm_mask|>"
    assert metadata.mask_token_id == 59
    assert metadata.diffusion_block_size == 4
    assert metadata.vocab_size == model.config.text_config.vocab_size

    monkeypatch.setattr(model_loading, "validate_qwen35_4b", lambda *_a, **_k: None)
    resumed = load_student(
        checkpoint,
        model_base="qwen3_5_dllm",
        block_size=4,
    )
    assert isinstance(resumed, Qwen3_5DiffusionForConditionalGeneration)


def test_qwen35_config_uses_one_interpolated_block_size() -> None:
    path = Path("configs/rl_bd3lm.yaml")
    config = yaml.safe_load(path.read_text())

    assert config["rollout"]["block_size"] == "${diffusion.block_size}"
    assert config["training"]["block_size"] == "${diffusion.block_size}"
    assert config["evaluation"]["block_size"] == "${diffusion.block_size}"
    assert config["diffusion"]["block_size"] == 4
    assert config["model"]["model_base"] == "qwen3_5_dllm"
    assert config["model"]["linear_attention_backend"] == "auto"
    assert config["model"]["pretrained_model"] == (
        "pretrained_models/Qwen3.5-4B-Base-opd-flare"
    )
    assert config["model"]["teacher_model"] == "Qwen/Qwen3.5-4B-Base"
    assert config["training"]["student_arm_shift"] is False
    assert config["training"]["gradient_checkpointing_enable"] is True


def test_rl_sdar_no_longer_duplicates_inline_a2d_classes() -> None:
    source = Path("train/rl_sdar.py").read_text()

    assert "class _A2DQwen3" not in source
