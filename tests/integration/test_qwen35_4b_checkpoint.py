from __future__ import annotations

import gc
import os
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import save_file
from torch import nn

from models.qwen3_5_dllm.conversion import ConversionMetadata
from scripts import validate_qwen35_4b as validator
from train.fp32_master_adamw import FP32MasterAdamW


class _TinyTiedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head


class _TinyOptimizerSmokeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm_weight = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                norm=SimpleNamespace(weight=self.norm_weight),
            )
        )

    def gradient_checkpointing_disable(self) -> None:
        pass

    def forward_diffusion(self, *, noisy_input_ids: torch.Tensor, **_kwargs):
        batch_size, length = noisy_input_ids.shape
        logits = self.norm_weight.expand(batch_size, length, -1)
        return SimpleNamespace(logits=logits)


def test_remote_checkpoint_requires_explicit_download_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        validator,
        "resolve_checkpoint_path",
        lambda _checkpoint: pytest.fail("the Hub must not be queried"),
    )

    with pytest.raises(ValueError, match="--allow-download"):
        validator.resolve_checkpoint(
            "Qwen/Qwen3.5-4B-Base",
            allow_download=False,
        )


def test_cli_reports_validation_errors_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        validator,
        "resolve_checkpoint_path",
        lambda _checkpoint: pytest.fail("the Hub must not be queried"),
    )

    exit_code = validator.main(["Qwen/Qwen3.5-4B-Base"])

    assert exit_code == 1
    assert "validation failed:" in capsys.readouterr().err


def test_explicit_download_permission_resolves_the_hub_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls: list[str] = []

    def fake_resolve(checkpoint: str) -> Path:
        calls.append(checkpoint)
        return snapshot

    monkeypatch.setattr(validator, "resolve_checkpoint_path", fake_resolve)

    actual = validator.resolve_checkpoint(
        "Qwen/Qwen3.5-4B-Base",
        allow_download=True,
    )

    assert actual == snapshot
    assert calls == ["Qwen/Qwen3.5-4B-Base"]


def test_existing_local_checkpoint_never_queries_the_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.setattr(
        validator,
        "resolve_checkpoint_path",
        lambda _checkpoint: pytest.fail("local checkpoints must not query the Hub"),
    )

    actual = validator.resolve_checkpoint(checkpoint, allow_download=False)

    assert actual == checkpoint.resolve()


def test_conversion_rejects_zero_block_size_before_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(
        validator,
        "convert_checkpoint",
        lambda *_a, **_k: pytest.fail("invalid options must fail before conversion"),
    )

    with pytest.raises(ValueError, match="positive integer"):
        validator.validate_checkpoint(
            validator.ValidationOptions(
                checkpoint=source,
                convert_output=tmp_path / "output",
                block_size=0,
            )
        )


def test_converted_manifest_allows_only_the_omitted_tied_lm_head(
    tmp_path: Path,
) -> None:
    model = _TinyTiedModel()
    save_file(
        {"embed.weight": model.embed.weight.detach().clone()},
        tmp_path / "model.safetensors",
    )

    validator.validate_converted_manifest(model, tmp_path)


@pytest.mark.parametrize("defect", ["missing", "unexpected", "shape"])
def test_converted_manifest_rejects_non_exact_tensors(
    tmp_path: Path,
    defect: str,
) -> None:
    model = _TinyTiedModel()
    tensors: dict[str, torch.Tensor] = {
        "embed.weight": model.embed.weight.detach().clone()
    }
    if defect == "missing":
        tensors = {"other.weight": torch.zeros(1)}
    elif defect == "unexpected":
        tensors["other.weight"] = torch.zeros(1)
    else:
        tensors["embed.weight"] = torch.zeros(7, 4)
    save_file(tensors, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="Invalid converted checkpoint"):
        validator.validate_converted_manifest(model, tmp_path)


def test_qwen35_training_config_uses_safe_stage_zero_profile() -> None:
    training = yaml.safe_load(
        (validator._ROOT / "configs" / "rl_bd3lm.yaml").read_text()
    )
    profile_name = training["experiment"]["deepspeed_file"]
    profile = yaml.safe_load(
        (validator._ROOT / "accelerate_configs" / f"{profile_name}.yaml").read_text()
    )

    assert profile_name == "qwen35_1gpu_stage0"
    assert profile["mixed_precision"] == "no"
    assert profile["deepspeed_config"]["zero_stage"] == 0
    assert profile["deepspeed_config"]["offload_optimizer_device"] == "none"
    assert profile["deepspeed_config"]["offload_param_device"] == "none"
    assert training["training"]["mixed_precision"] == "no"
    assert training["training"]["zero_stage"] == 0
    assert training["training"]["offload_optimizer_device"] == "none"
    assert training["training"]["offload_param_device"] == "none"


def test_optimizer_smoke_uses_the_training_fp32_master_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances: list[FP32MasterAdamW] = []

    class RecordingFP32MasterAdamW(FP32MasterAdamW):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            instances.append(self)

    monkeypatch.setattr(
        validator,
        "FP32MasterAdamW",
        RecordingFP32MasterAdamW,
        raising=False,
    )
    model = _TinyOptimizerSmokeModel()

    validator._validate_optimizer_step(
        model,
        torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        block_size=2,
        mask_token_id=7,
    )

    assert len(instances) == 1
    state = instances[0].state[model.norm_weight]
    assert state["master"].dtype == torch.float32
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].dtype == torch.float32


def test_conversion_metadata_must_match_model_and_tokenizer(tmp_path: Path) -> None:
    metadata = ConversionMetadata(
        source_model="Qwen/Qwen3.5-4B-Base",
        mask_token="<|dllm_mask|>",
        mask_token_id=248077,
        diffusion_block_size=4,
        vocab_size=248320,
    )
    metadata.save(tmp_path / "conversion_metadata.json")
    model = SimpleNamespace(
        config=SimpleNamespace(
            mask_token_id=248077,
            diffusion_block_size=4,
            text_config=SimpleNamespace(vocab_size=248320),
        )
    )
    tokenizer = SimpleNamespace(
        mask_token="<|dllm_mask|>",
        mask_token_id=248077,
    )

    validator.validate_conversion_metadata(model, tokenizer, tmp_path)
    model.config.diffusion_block_size = 8

    with pytest.raises(ValueError, match="diffusion_block_size"):
        validator.validate_conversion_metadata(model, tokenizer, tmp_path)


def test_jetengine_validation_releases_the_transformers_model_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "conversion_metadata.json").write_text("{}")
    references: list[weakref.ReferenceType[nn.Module]] = []

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = SimpleNamespace(visual=object())

    def load_model(*_args) -> nn.Module:
        model = FakeModel()
        references.append(weakref.ref(model))
        return model

    monkeypatch.setattr(
        validator.AutoConfig,
        "from_pretrained",
        lambda *_a, **_k: SimpleNamespace(diffusion_block_size=4),
    )
    monkeypatch.setattr(
        validator.AutoProcessor,
        "from_pretrained",
        lambda *_a, **_k: SimpleNamespace(tokenizer=object()),
    )
    monkeypatch.setattr(validator, "validate_qwen35_4b", lambda *_a, **_k: None)
    monkeypatch.setattr(validator, "_load_model", load_model)
    monkeypatch.setattr(validator, "validate_converted_manifest", lambda *_a: None)
    monkeypatch.setattr(
        validator,
        "restore_intentional_fp32_parameters",
        lambda *_a: None,
    )
    monkeypatch.setattr(
        validator,
        "validate_qwen35_parameter_dtypes",
        lambda *_a: None,
    )
    monkeypatch.setattr(validator, "validate_conversion_metadata", lambda *_a: None)
    monkeypatch.setattr(validator, "validate_mask_token_assignment", lambda *_a: 7)
    monkeypatch.setattr(
        validator,
        "_validate_text_forwards",
        lambda *_a, **_k: validator._TextReference(
            input_ids=torch.ones(1, 2, dtype=torch.long),
            logits=torch.ones(1, 2, 8),
        ),
    )
    monkeypatch.setattr(
        validator,
        "_validate_multimodal_forward",
        lambda *_a, **_k: None,
    )

    def validate_jetengine(*_args) -> None:
        gc.collect()
        assert references[0]() is None
        return None

    monkeypatch.setattr(validator, "_validate_jetengine", validate_jetengine)

    validator.validate_checkpoint(
        validator.ValidationOptions(checkpoint=tmp_path, jetengine=True)
    )


def test_jetengine_parity_can_exclude_only_the_in_memory_mask_row() -> None:
    expected = torch.zeros(2, 4)
    actual = expected.clone()
    actual[:, 2] = 10

    validator.assert_jetengine_parity(actual, expected, excluded_logit_id=2)
    actual[:, 1] = 10

    with pytest.raises(AssertionError):
        validator.assert_jetengine_parity(actual, expected, excluded_logit_id=2)


def test_jetengine_prefill_compares_only_the_final_token() -> None:
    logits = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    reference = validator._TextReference(
        input_ids=torch.ones(1, 3, dtype=torch.long),
        logits=logits,
    )

    expected = validator._jetengine_prefill_reference(reference)

    assert expected.shape == (1, 8)
    torch.testing.assert_close(expected, logits[:, -1])


def test_real_qwen35_4b_checkpoint() -> None:
    checkpoint = os.environ.get("QWEN35_4B_CHECKPOINT")
    if not checkpoint:
        pytest.skip(
            "set QWEN35_4B_CHECKPOINT to an existing local official or converted "
            "Qwen3.5-4B-Base checkpoint"
        )

    optimizer_step = os.environ.get("QWEN35_4B_OPTIMIZER_STEP") == "1"
    jetengine = os.environ.get("QWEN35_4B_JETENGINE") == "1"
    report = validator.validate_checkpoint(
        validator.ValidationOptions(
            checkpoint=checkpoint,
            allow_download=os.environ.get("QWEN35_4B_ALLOW_DOWNLOAD") == "1",
            optimizer_step=optimizer_step,
            jetengine=jetengine,
        )
    )

    assert report.passed("configuration")
    assert report.passed("tensor_manifest")
    assert report.passed("source_dtypes")
    assert report.passed("loaded_parameter_dtypes")
    assert report.passed("mask_token")
    assert report.passed("causal_text_forward")
    assert report.passed("flare_text_forward")
    assert report.passed("multimodal_image_forward")
    if optimizer_step:
        assert report.passed("optimizer_step")
    if jetengine:
        assert "jetengine_causal_parity" in report.checks
        assert "jetengine_reload" in report.checks
