#!/usr/bin/env python3
"""Validate or convert Qwen/Qwen3.5-4B-Base without implicit downloads."""

from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoProcessor


_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.qwen3_5_dllm.config import validate_qwen35_4b  # noqa: E402
from models.qwen3_5_dllm.conversion import (  # noqa: E402
    METADATA_FILENAME,
    ConversionMetadata,
    allocate_mask_token_without_resize,
    convert_checkpoint,
    resolve_checkpoint_path,
    restore_intentional_fp32_parameters,
    validate_checkpoint_keys,
    validate_converted_checkpoint_keys as validate_converted_manifest,
    validate_mask_token_assignment,
    validate_qwen35_parameter_dtypes,
)
from models.qwen3_5_dllm.layout import DiffusionBatchLayout  # noqa: E402
from models.qwen3_5_dllm.modeling import (  # noqa: E402
    Qwen3_5DiffusionForConditionalGeneration,
)
from train.fp32_master_adamw import FP32MasterAdamW  # noqa: E402


_DEFAULT_BLOCK_SIZE = 4
_TEXT = "Qwen diffusion validation keeps every boundary explicit. "
_IMAGE_TEXT = "Describe the red square briefly. "


@dataclass(frozen=True, slots=True)
class ValidationOptions:
    checkpoint: str | Path
    allow_download: bool = False
    convert_output: str | Path | None = None
    block_size: int | None = None
    device: str = "auto"
    optimizer_step: bool = False
    jetengine: bool = False


@dataclass(slots=True)
class ValidationReport:
    checkpoint: Path
    checks: dict[str, str] = field(default_factory=dict)

    def passed(self, name: str) -> bool:
        return self.checks.get(name) == "passed"

    def pass_check(self, name: str) -> None:
        self.checks[name] = "passed"

    def skip_check(self, name: str, reason: str) -> None:
        self.checks[name] = f"skipped: {reason}"


@dataclass(frozen=True, slots=True)
class _TextReference:
    input_ids: torch.LongTensor
    logits: torch.Tensor
    excluded_logit_id: int | None = None


def resolve_checkpoint(
    checkpoint: str | Path,
    *,
    allow_download: bool,
) -> Path:
    local = Path(checkpoint).expanduser()
    if local.exists():
        return local.resolve()
    if not allow_download:
        raise ValueError(
            f"checkpoint {str(checkpoint)!r} is not a local path; "
            "pass --allow-download to resolve a Hugging Face model ID"
        )
    return resolve_checkpoint_path(str(checkpoint))


def validate_conversion_metadata(
    model: Any,
    tokenizer: Any,
    checkpoint: str | Path,
) -> ConversionMetadata:
    metadata = ConversionMetadata.load(Path(checkpoint) / METADATA_FILENAME)
    expected = {
        "mask_token": tokenizer.mask_token,
        "mask_token_id": model.config.mask_token_id,
        "diffusion_block_size": model.config.diffusion_block_size,
        "vocab_size": model.config.text_config.vocab_size,
    }
    errors = [
        f"{field}: metadata={getattr(metadata, field)!r}, checkpoint={value!r}"
        for field, value in expected.items()
        if getattr(metadata, field) != value
    ]
    if tokenizer.mask_token_id != metadata.mask_token_id:
        errors.append(
            "tokenizer.mask_token_id: "
            f"metadata={metadata.mask_token_id!r}, "
            f"checkpoint={tokenizer.mask_token_id!r}"
        )
    if errors:
        raise ValueError("Invalid conversion metadata: " + "; ".join(errors))
    return metadata


def validate_checkpoint(options: ValidationOptions) -> ValidationReport:
    checkpoint = resolve_checkpoint(
        options.checkpoint,
        allow_download=options.allow_download,
    )
    if not checkpoint.is_dir():
        raise ValueError(f"checkpoint must be a directory: {checkpoint}")

    if options.convert_output is not None:
        block_size = _requested_block_size(options.block_size)
        convert_checkpoint(
            checkpoint,
            options.convert_output,
            block_size=block_size,
        )
        checkpoint = Path(options.convert_output).expanduser().resolve()
        _release_memory()

    converted = (checkpoint / METADATA_FILENAME).is_file()
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    block_size = _effective_block_size(config, options, converted=converted)
    validate_qwen35_4b(config, block_size=block_size)

    report = ValidationReport(checkpoint=checkpoint)
    report.pass_check("configuration")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    device = _resolve_device(options.device)
    model = _load_model(checkpoint, device)
    model.eval()

    if getattr(getattr(model, "model", None), "visual", None) is None:
        raise ValueError("checkpoint is missing the Qwen3.5 vision tower")
    if converted:
        validate_converted_manifest(model, checkpoint)
    else:
        validate_checkpoint_keys(model, checkpoint)
    report.pass_check("tensor_manifest")

    restore_intentional_fp32_parameters(model, checkpoint)
    report.pass_check("source_dtypes")
    validate_qwen35_parameter_dtypes(model)
    report.pass_check("loaded_parameter_dtypes")

    if converted:
        validate_conversion_metadata(model, processor.tokenizer, checkpoint)
        mask_token_id = validate_mask_token_assignment(model, processor.tokenizer)
    else:
        mask_token_id = allocate_mask_token_without_resize(
            model,
            processor.tokenizer,
        )
        model.config.mask_token_id = mask_token_id
        model.config.diffusion_block_size = block_size
    report.pass_check("mask_token")

    text = _validate_text_forwards(
        model,
        processor,
        device=device,
        block_size=block_size,
        mask_token_id=mask_token_id,
        exclude_mask_logit=not converted,
    )
    report.pass_check("causal_text_forward")
    report.pass_check("flare_text_forward")

    _validate_multimodal_forward(
        model,
        processor,
        device=device,
        block_size=block_size,
        mask_token_id=mask_token_id,
    )
    report.pass_check("multimodal_image_forward")

    if options.optimizer_step:
        _validate_optimizer_step(
            model,
            text.input_ids.to(device),
            block_size=block_size,
            mask_token_id=mask_token_id,
        )
        report.pass_check("optimizer_step")
    else:
        report.skip_check("optimizer_step", "not requested")

    if options.jetengine:
        del model
        _release_memory()
        reason = _validate_jetengine(checkpoint, config, text)
        if reason is None:
            report.pass_check("jetengine_causal_parity")
            report.pass_check("jetengine_reload")
        else:
            report.skip_check("jetengine_causal_parity", reason)
            report.skip_check("jetengine_reload", reason)
    else:
        report.skip_check("jetengine_causal_parity", "not requested")
        report.skip_check("jetengine_reload", "not requested")
    return report


def _effective_block_size(
    config: Any,
    options: ValidationOptions,
    *,
    converted: bool,
) -> int:
    configured = getattr(config, "diffusion_block_size", None)
    if converted and configured is None:
        raise ValueError("converted checkpoint is missing diffusion_block_size")
    if converted:
        block_size = _validate_block_size(configured)
        if options.block_size is not None:
            requested = _validate_block_size(options.block_size)
            if requested != block_size:
                raise ValueError(
                    f"--block-size={requested} differs from converted checkpoint "
                    f"diffusion_block_size={block_size}"
                )
        return block_size
    return _requested_block_size(options.block_size)


def _requested_block_size(block_size: int | None) -> int:
    return _validate_block_size(
        _DEFAULT_BLOCK_SIZE if block_size is None else block_size
    )


def _validate_block_size(block_size: Any) -> int:
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    return block_size


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"device must be auto, cpu, or cuda; got {requested!r}")
    return torch.device(requested)


def _load_model(
    checkpoint: Path,
    device: torch.device,
) -> Qwen3_5DiffusionForConditionalGeneration:
    kwargs: dict[str, Any] = {
        "dtype": "auto",
        "local_files_only": True,
        "use_safetensors": True,
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
    }
    if device.type == "cuda":
        kwargs["device_map"] = {"": str(device)}
    model = Qwen3_5DiffusionForConditionalGeneration.from_pretrained(
        checkpoint,
        **kwargs,
    )
    if device.type == "cpu":
        model.to(device)
    return model


def _validate_text_forwards(
    model: Qwen3_5DiffusionForConditionalGeneration,
    processor: Any,
    *,
    device: torch.device,
    block_size: int,
    mask_token_id: int,
    exclude_mask_logit: bool,
) -> _TextReference:
    text = _TEXT
    encoded = processor(text=[text], return_tensors="pt")
    while encoded["input_ids"].shape[1] <= 2 * block_size:
        text += _TEXT
        encoded = processor(text=[text], return_tensors="pt")
    encoded = _move_tensors(encoded, device)
    clean_input_ids = encoded["input_ids"]
    response_length = 2 * block_size
    if clean_input_ids.shape[1] <= response_length:
        raise ValueError("validation text is too short for two diffusion blocks")

    with torch.inference_mode():
        causal_logits = model(
            **encoded,
            use_cache=False,
            logits_to_keep=0,
        ).logits
    _require_finite("causal text logits", causal_logits)

    response_start = clean_input_ids.shape[1] - response_length
    noisy_input_ids = torch.full_like(
        clean_input_ids[:, response_start:],
        mask_token_id,
    )
    layout = _text_layout(
        clean_input_ids,
        response_start=response_start,
        response_length=response_length,
        block_size=block_size,
    )

    with torch.inference_mode():
        baseline = model.forward_diffusion(
            clean_input_ids=clean_input_ids,
            noisy_input_ids=noisy_input_ids,
            layout=layout,
            return_clean_logits=True,
        )
    _require_finite("FLARE noisy logits", baseline.logits)
    if baseline.clean_logits is None:
        raise AssertionError("forward_diffusion did not return clean logits")
    torch.testing.assert_close(
        baseline.clean_logits.float(),
        causal_logits.float(),
        rtol=5e-2,
        atol=5e-2,
    )

    if block_size > 1:
        same_block = noisy_input_ids.clone()
        same_block[0, block_size - 1] = clean_input_ids[
            0,
            response_start + block_size - 1,
        ]
        with torch.inference_mode():
            same_block_logits = model.forward_diffusion(
                clean_input_ids=clean_input_ids,
                noisy_input_ids=same_block,
                layout=layout,
            ).logits
        if torch.equal(baseline.logits[:, 0], same_block_logits[:, 0]):
            raise AssertionError(
                "a later token in one block did not affect the block's first logit"
            )

    later_block = noisy_input_ids.clone()
    later_block[0, -1] = clean_input_ids[0, -1]
    with torch.inference_mode():
        later_block_logits = model.forward_diffusion(
            clean_input_ids=clean_input_ids,
            noisy_input_ids=later_block,
            layout=layout,
        ).logits
    if not torch.equal(
        baseline.logits[:, :block_size],
        later_block_logits[:, :block_size],
    ):
        raise AssertionError("a later noisy block leaked into an earlier block")

    return _TextReference(
        input_ids=clean_input_ids.detach().cpu(),
        logits=causal_logits.detach().float().cpu(),
        excluded_logit_id=mask_token_id if exclude_mask_logit else None,
    )


def _validate_multimodal_forward(
    model: Qwen3_5DiffusionForConditionalGeneration,
    processor: Any,
    *,
    device: torch.device,
    block_size: int,
    mask_token_id: int,
) -> None:
    config = model.config
    image_token = processor.tokenizer.convert_ids_to_tokens(config.image_token_id)
    vision_start = processor.tokenizer.convert_ids_to_tokens(
        config.vision_start_token_id
    )
    vision_end = processor.tokenizer.convert_ids_to_tokens(config.vision_end_token_id)
    prompt = vision_start + image_token + vision_end + " "
    prompt += _IMAGE_TEXT * (block_size + 4)
    encoded = processor(
        images=[Image.new("RGB", (256, 256), color=(192, 32, 32))],
        text=[prompt],
        return_tensors="pt",
    )
    encoded = _move_tensors(encoded, device)
    required = {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "pixel_values",
        "image_grid_thw",
    }
    missing = sorted(required - encoded.keys())
    if missing:
        raise ValueError(f"AutoProcessor omitted multimodal fields: {missing}")

    clean_input_ids = encoded["input_ids"]
    response_start = clean_input_ids.shape[1] - block_size
    if bool(encoded["mm_token_type_ids"][:, response_start:].ne(0).any()):
        raise ValueError("multimodal validation response overlaps image tokens")
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=encoded["attention_mask"].bool(),
        noisy_attention_mask=torch.ones(
            1,
            block_size,
            dtype=torch.bool,
            device=device,
        ),
        loss_mask=torch.ones(
            1,
            block_size,
            dtype=torch.bool,
            device=device,
        ),
        modality_mask=(
            encoded["attention_mask"].bool() & encoded["mm_token_type_ids"].ne(0)
        ),
        response_start=response_start,
        block_size=block_size,
    )
    noisy_input_ids = torch.full(
        (1, block_size),
        mask_token_id,
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        output = model.forward_diffusion(
            clean_input_ids=clean_input_ids,
            noisy_input_ids=noisy_input_ids,
            layout=layout,
            pixel_values=encoded["pixel_values"],
            image_grid_thw=encoded["image_grid_thw"],
            mm_token_type_ids=encoded["mm_token_type_ids"],
        )
    _require_finite("multimodal FLARE logits", output.logits)


def _validate_optimizer_step(
    model: Qwen3_5DiffusionForConditionalGeneration,
    clean_input_ids: torch.LongTensor,
    *,
    block_size: int,
    mask_token_id: int,
) -> None:
    model.gradient_checkpointing_disable()
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter = model.model.language_model.norm.weight
    parameter.requires_grad_(True)
    before = parameter.detach().clone()
    response_start = clean_input_ids.shape[1] - block_size
    noisy_input_ids = torch.full_like(
        clean_input_ids[:, response_start:],
        mask_token_id,
    )
    layout = _text_layout(
        clean_input_ids,
        response_start=response_start,
        response_length=block_size,
        block_size=block_size,
    )
    optimizer = FP32MasterAdamW(
        [parameter],
        lr=0.1,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    optimizer.zero_grad(set_to_none=True)
    output = model.forward_diffusion(
        clean_input_ids=clean_input_ids,
        noisy_input_ids=noisy_input_ids,
        layout=layout,
    )
    targets = clean_input_ids[:, response_start:]
    loss = F.cross_entropy(
        output.logits.float().reshape(-1, output.logits.shape[-1]),
        targets.reshape(-1),
    )
    if not bool(torch.isfinite(loss)):
        raise AssertionError("optimizer smoke loss is not finite")
    loss.backward()
    if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
        raise AssertionError("optimizer smoke gradient is missing or non-finite")
    if not bool(torch.count_nonzero(parameter.grad)):
        raise AssertionError("optimizer smoke gradient is zero")
    optimizer.step()
    if torch.equal(before, parameter.detach()):
        raise AssertionError("optimizer smoke step did not update the final norm")
    model.eval()


def _text_layout(
    clean_input_ids: torch.LongTensor,
    *,
    response_start: int,
    response_length: int,
    block_size: int,
) -> DiffusionBatchLayout:
    device = clean_input_ids.device
    return DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones_like(clean_input_ids, dtype=torch.bool),
        noisy_attention_mask=torch.ones(
            clean_input_ids.shape[0],
            response_length,
            dtype=torch.bool,
            device=device,
        ),
        loss_mask=torch.ones(
            clean_input_ids.shape[0],
            response_length,
            dtype=torch.bool,
            device=device,
        ),
        modality_mask=torch.zeros_like(clean_input_ids, dtype=torch.bool),
        response_start=response_start,
        block_size=block_size,
    )


def _move_tensors(values: Any, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: value.to(device)
        for name, value in values.items()
        if isinstance(value, torch.Tensor)
    }


def _require_finite(name: str, values: torch.Tensor) -> None:
    if not bool(torch.isfinite(values).all()):
        raise AssertionError(f"{name} contain non-finite values")


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _validate_jetengine(
    checkpoint: Path,
    config: Any,
    reference: _TextReference,
) -> str | None:
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    sample_root = Path(__file__).resolve().parents[1] / "sample"
    if str(sample_root) not in sys.path:
        sys.path.insert(0, str(sample_root))
    try:
        from jetengine_ext.engine.sequence import RunType
        from jetengine_ext.models.factory import create_model
        from jetengine_ext.utils.context import reset_context, set_context, set_je_tp
        from jetengine_ext.utils.loader import load_model
    except (ImportError, RuntimeError) as error:
        return f"JetEngine runtime is unavailable: {error}"

    device = torch.device("cuda")
    set_je_tp(1, 0)
    runtime = create_model(config, device=device, dtype=torch.bfloat16)
    load_model(runtime, str(checkpoint), tp_size=1, tp_rank=0)
    runtime.eval()
    input_ids = reference.input_ids.flatten().to(device)
    length = input_ids.numel()
    page_size = max(16, length)
    text = config.text_config
    linear_layers = tuple(text.layer_types).count("linear_attention")
    full_layers = tuple(text.layer_types).count("full_attention")
    recurrent = torch.zeros(
        linear_layers,
        1,
        text.linear_num_value_heads,
        text.linear_key_head_dim,
        text.linear_value_head_dim,
        dtype=torch.float32,
        device=device,
    )
    shortconv = torch.zeros(
        linear_layers,
        1,
        2 * text.linear_num_key_heads * text.linear_key_head_dim
        + text.linear_num_value_heads * text.linear_value_head_dim,
        text.linear_conv_kernel_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.zeros(
        2,
        full_layers,
        1,
        page_size,
        text.num_key_value_heads,
        text.head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    runtime.bind_runtime_state(recurrent, shortconv, kv_cache)

    def run_prefill() -> torch.Tensor:
        positions = torch.arange(length, dtype=torch.long, device=device)
        set_context(
            run_type=RunType.PREFILL,
            slot_mapping=positions.to(torch.int32),
            state_slots=torch.zeros(1, dtype=torch.int32, device=device),
            valid_lengths=torch.tensor([length], dtype=torch.int32, device=device),
            position_ids=positions.repeat(4, 1),
        )
        try:
            with torch.inference_mode():
                return runtime.compute_logits(runtime(input_ids, positions))
        finally:
            reset_context()

    actual = run_prefill().float().cpu()
    assert_jetengine_parity(
        actual,
        _jetengine_prefill_reference(reference),
        excluded_logit_id=reference.excluded_logit_id,
    )
    load_model(runtime, str(checkpoint), tp_size=1, tp_rank=0)
    recurrent.zero_()
    shortconv.zero_()
    kv_cache.zero_()
    reloaded = run_prefill().float().cpu()
    torch.testing.assert_close(reloaded, actual, rtol=0, atol=0)
    return None


def _jetengine_prefill_reference(reference: _TextReference) -> torch.Tensor:
    """Match JetEngine PREFILL, which returns one final-token row per sequence."""

    if reference.logits.ndim != 3 or reference.logits.shape[0] != 1:
        raise ValueError(
            "JetEngine validation requires one batched sequence of reference logits"
        )
    return reference.logits[:, -1]


def assert_jetengine_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    excluded_logit_id: int | None,
) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(
            f"JetEngine logits have shape {tuple(actual.shape)}; "
            f"expected {tuple(expected.shape)}"
        )
    if excluded_logit_id is None:
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)
        return
    if not 0 <= excluded_logit_id < actual.shape[-1]:
        raise ValueError(f"excluded logit id is out of range: {excluded_logit_id}")
    for values in (
        slice(None, excluded_logit_id),
        slice(excluded_logit_id + 1, None),
    ):
        torch.testing.assert_close(
            actual[..., values],
            expected[..., values],
            rtol=5e-2,
            atol=5e-2,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        help="existing checkpoint directory or a Hub ID with --allow-download",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="allow resolving a non-local checkpoint through Hugging Face",
    )
    parser.add_argument(
        "--convert-output",
        type=Path,
        help="convert the source into this empty directory before validation",
    )
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--optimizer-step",
        action="store_true",
        help="run a finite backward and one small FP32-master AdamW smoke step",
    )
    parser.add_argument(
        "--jetengine",
        action="store_true",
        help="run CUDA JetEngine causal parity and strict reload when available",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = validate_checkpoint(
            ValidationOptions(
                checkpoint=args.checkpoint,
                allow_download=args.allow_download,
                convert_output=args.convert_output,
                block_size=args.block_size,
                device=args.device,
                optimizer_step=args.optimizer_step,
                jetengine=args.jetengine,
            )
        )
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        print(f"validation failed: {error}", file=sys.stderr)
        return 1
    print(f"checkpoint: {report.checkpoint}")
    for name, status in report.checks.items():
        print(f"{name}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
