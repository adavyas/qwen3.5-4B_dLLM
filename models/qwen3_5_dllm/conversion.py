from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoProcessor

from .config import LINEAR, validate_qwen35_4b
from .modeling import Qwen3_5DiffusionForConditionalGeneration


MASK_TOKEN = "<|dllm_mask|>"
METADATA_FILENAME = "conversion_metadata.json"
_INDEX_FILENAME = "model.safetensors.index.json"
_SINGLE_FILENAME = "model.safetensors"
_SNAPSHOT_PATTERNS = (
    "*.json",
    "*.jinja",
    "*.model",
    "*.safetensors",
    "*.tiktoken",
    "*.txt",
)


@dataclass(frozen=True, slots=True)
class ConversionMetadata:
    source_model: str
    mask_token: str
    mask_token_id: int
    diffusion_block_size: int
    vocab_size: int
    format_version: int = 1

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ConversionMetadata":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**values)


@dataclass(frozen=True, slots=True)
class _TensorInfo:
    shape: tuple[int, ...]
    dtype: str
    shard: Path


@dataclass(frozen=True, slots=True)
class _CheckpointManifest:
    tensors: dict[str, _TensorInfo]


def allocate_mask_token_without_resize(
    model: nn.Module,
    tokenizer: Any,
    token: str = MASK_TOKEN,
) -> int:
    """Use a tokenizer row already covered by the checkpoint matrices."""

    existing_id = getattr(tokenizer, "mask_token_id", None)
    existing_token = getattr(tokenizer, "mask_token", None)
    if existing_id is not None or existing_token is not None:
        return validate_mask_token_assignment(model, tokenizer)

    next_token_id = len(tokenizer)
    _validate_unused_row(model, next_token_id)
    protected = _protected_token_ids(model, tokenizer)

    added = tokenizer.add_special_tokens({"mask_token": token})
    mask_token_id = int(tokenizer.convert_tokens_to_ids(token))
    if added != 1 or len(tokenizer) != next_token_id + 1:
        raise ValueError(
            f"{token} must consume exactly one unused padded vocabulary row"
        )
    if mask_token_id != next_token_id:
        raise ValueError(
            f"tokenizer assigned {token} to row {mask_token_id}; "
            f"expected padded row {next_token_id}"
        )
    validate_mask_token_assignment(model, tokenizer)

    _initialize_input_embedding_row(
        model.get_input_embeddings().weight,
        row=mask_token_id,
        active_rows=next_token_id,
        excluded_rows=set(protected),
    )
    return mask_token_id


def validate_mask_token_assignment(model: nn.Module, tokenizer: Any) -> int:
    """Validate the converted mask row against vocabulary and control tokens."""

    mask_token = getattr(tokenizer, "mask_token", None)
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if not isinstance(mask_token, str) or not mask_token:
        raise ValueError("tokenizer requires a non-empty mask token")
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int):
        raise ValueError("tokenizer requires an integer mask token id")
    _validate_mask_token_id(
        model,
        tokenizer,
        mask_token=mask_token,
        mask_token_id=mask_token_id,
    )
    return mask_token_id


def validate_checkpoint_keys(
    model: nn.Module,
    checkpoint: str | Path,
) -> _CheckpointManifest:
    """Require exact source keys and shapes for the official Base checkpoint.

    Transformers omits the official 15-tensor MTP pretraining head at inference.
    Its exact names and shapes remain mandatory in the source checkpoint.
    Safetensors may also store a tied embedding without ``lm_head.weight``.
    """

    manifest = _read_checkpoint_manifest(Path(checkpoint))
    _validate_checkpoint_manifest(model, manifest)
    return manifest


def validate_converted_checkpoint_keys(
    model: nn.Module,
    checkpoint: str | Path,
) -> _CheckpointManifest:
    """Require a converted checkpoint to match the runtime model exactly."""

    manifest = _read_checkpoint_manifest(Path(checkpoint))
    model_state = model.state_dict()
    source_keys = set(manifest.tensors)
    model_keys = set(model_state)

    allowed_missing: set[str] = set()
    if "lm_head.weight" in model_keys - source_keys and _has_tied_lm_head(model):
        allowed_missing.add("lm_head.weight")

    missing = sorted(model_keys - source_keys - allowed_missing)
    unexpected = sorted(source_keys - model_keys)
    mismatched = [
        f"{name}: checkpoint={manifest.tensors[name].shape}, "
        f"model={tuple(model_state[name].shape)}"
        for name in sorted(source_keys & model_keys)
        if manifest.tensors[name].shape != tuple(model_state[name].shape)
    ]

    errors = []
    if missing:
        errors.append(f"missing tensors: {missing}")
    if unexpected:
        errors.append(f"unexpected tensors: {unexpected}")
    if mismatched:
        errors.append(f"shape mismatches: {mismatched}")
    if errors:
        raise ValueError("Invalid converted checkpoint: " + "; ".join(errors))
    return manifest


def _validate_checkpoint_manifest(
    model: nn.Module,
    manifest: _CheckpointManifest,
) -> None:
    model_state = model.state_dict()
    source_keys = set(manifest.tensors)
    model_keys = set(model_state)

    expected_mtp = _expected_mtp_shapes(model.config)
    actual_mtp = {
        name: info for name, info in manifest.tensors.items() if name.startswith("mtp.")
    }
    missing_mtp = sorted(expected_mtp.keys() - actual_mtp.keys())
    extra_mtp = sorted(actual_mtp.keys() - expected_mtp.keys())
    mismatched_mtp = [
        f"{name}: source={actual_mtp[name].shape}, expected={shape}"
        for name, shape in expected_mtp.items()
        if name in actual_mtp and actual_mtp[name].shape != shape
    ]

    source_only = source_keys - model_keys
    unexpected = sorted(source_only - actual_mtp.keys())

    model_only = model_keys - source_keys
    allowed_model_only: set[str] = set()
    if "lm_head.weight" in model_only and _has_tied_lm_head(model):
        allowed_model_only.add("lm_head.weight")
    missing = sorted(model_only - allowed_model_only)

    mismatched = []
    for name in sorted(source_keys & model_keys):
        source_shape = manifest.tensors[name].shape
        model_shape = tuple(model_state[name].shape)
        if source_shape != model_shape:
            mismatched.append(f"{name}: source={source_shape}, model={model_shape}")

    errors = []
    if missing_mtp:
        errors.append(f"missing MTP tensors: {missing_mtp}")
    if extra_mtp:
        errors.append(f"unexpected MTP tensors: {extra_mtp}")
    if mismatched_mtp:
        errors.append(f"MTP shape mismatches: {mismatched_mtp}")
    if missing:
        errors.append(f"model tensors missing from source: {missing}")
    if unexpected:
        errors.append(f"unexpected source tensors: {unexpected}")
    if mismatched:
        errors.append(f"shape mismatches: {mismatched}")
    if errors:
        raise ValueError("Invalid Qwen3.5 checkpoint: " + "; ".join(errors))


def restore_intentional_fp32_parameters(
    model: nn.Module,
    checkpoint: str | Path,
) -> None:
    """Restore Qwen GDN stability tensors that ``dtype='auto'`` downcasts."""

    manifest = _read_checkpoint_manifest(Path(checkpoint))
    expected_fp32 = _intentional_fp32_keys(model.config)
    _validate_source_dtypes(manifest, expected_fp32)
    _restore_fp32_parameters(model, manifest, expected_fp32)


def validate_qwen35_parameter_dtypes(model: nn.Module) -> None:
    """Require BF16 learned tensors except Qwen's exact GDN FP32 set."""

    expected_fp32 = _intentional_fp32_keys(model.config)
    parameters = dict(model.named_parameters())
    missing = sorted(expected_fp32 - parameters.keys())
    errors = [f"missing intentional FP32 parameters: {missing}"] if missing else []

    for name, parameter in parameters.items():
        if not parameter.is_floating_point():
            continue
        expected = torch.float32 if name in expected_fp32 else torch.bfloat16
        if parameter.dtype != expected:
            errors.append(f"{name}: expected {expected}, found {parameter.dtype}")

    if errors:
        raise ValueError("Invalid Qwen3.5 parameter dtypes: " + "; ".join(errors))


def convert_checkpoint(
    source: str | Path,
    output: str | Path,
    *,
    block_size: int = 4,
) -> ConversionMetadata:
    """Convert the official checkpoint without adding or reshaping parameters."""

    output_path = _validate_output_path(source, output)
    checkpoint_path = resolve_checkpoint_path(source)
    if output_path.resolve() == checkpoint_path.resolve():
        raise ValueError("output directory must differ from source checkpoint")

    manifest = _read_checkpoint_manifest(checkpoint_path)
    processor = AutoProcessor.from_pretrained(
        checkpoint_path,
        local_files_only=True,
    )
    model = Qwen3_5DiffusionForConditionalGeneration.from_pretrained(
        checkpoint_path,
        attn_implementation="sdpa",
        dtype="auto",
        local_files_only=True,
        use_safetensors=True,
    )
    validate_qwen35_4b(model.config, block_size=block_size)
    if getattr(getattr(model, "model", None), "visual", None) is None:
        raise ValueError("Qwen3.5 checkpoint is missing its multimodal vision tower")

    _validate_checkpoint_manifest(model, manifest)
    expected_fp32 = _intentional_fp32_keys(model.config)
    _validate_source_dtypes(manifest, expected_fp32)
    _restore_fp32_parameters(model, manifest, expected_fp32)
    validate_qwen35_parameter_dtypes(model)

    mask_token_id = allocate_mask_token_without_resize(model, processor.tokenizer)
    mask_token = str(processor.tokenizer.mask_token)
    model.config.mask_token_id = mask_token_id
    model.config.diffusion_block_size = block_size

    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    processor.save_pretrained(output_path)

    metadata = ConversionMetadata(
        source_model=str(source),
        mask_token=mask_token,
        mask_token_id=mask_token_id,
        diffusion_block_size=block_size,
        vocab_size=int(model.config.text_config.vocab_size),
    )
    metadata.save(output_path / METADATA_FILENAME)
    return metadata


def _validate_unused_row(model: nn.Module, token_id: int) -> None:
    if token_id < 0:
        raise ValueError(f"negative mask token id is invalid: {token_id}")
    configured_rows = int(model.config.text_config.vocab_size)
    embedding_rows = int(model.get_input_embeddings().weight.shape[0])
    if token_id >= configured_rows or token_id >= embedding_rows:
        raise ValueError(
            "checkpoint has no unused padded vocabulary row for the dLLM mask token"
        )


def _validate_mask_token_id(
    model: nn.Module,
    tokenizer: Any,
    *,
    mask_token: str,
    mask_token_id: int,
) -> None:
    _validate_unused_row(model, mask_token_id)
    protected = _protected_token_ids(
        model,
        tokenizer,
        existing_mask=(mask_token, mask_token_id),
    )
    if mask_token_id in protected:
        roles = ", ".join(sorted(protected[mask_token_id]))
        raise ValueError(f"mask token id {mask_token_id} collides with {roles}")
    converted = int(tokenizer.convert_tokens_to_ids(mask_token))
    if converted != mask_token_id:
        raise ValueError(
            f"mask token {mask_token!r} resolves to {converted}, not {mask_token_id}"
        )


def _protected_token_ids(
    model: nn.Module,
    tokenizer: Any,
    *,
    existing_mask: tuple[str, int] | None = None,
) -> dict[int, set[str]]:
    protected: dict[int, set[str]] = defaultdict(set)
    role_names = (
        "pad_token_id",
        "eos_token_id",
        "bos_token_id",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    )
    for owner_name, owner in (
        ("tokenizer", tokenizer),
        ("config", model.config),
        ("text_config", model.config.text_config),
    ):
        for role in role_names:
            value = getattr(owner, role, None)
            values = value if isinstance(value, (list, tuple)) else [value]
            for token_id in values:
                if token_id is not None:
                    protected[int(token_id)].add(f"{owner_name}.{role}")

    mask_token, mask_token_id = existing_mask or (None, None)
    for added_token, added_id in tokenizer.get_added_vocab().items():
        if added_token == mask_token and int(added_id) == mask_token_id:
            continue
        protected[int(added_id)].add(f"added token {added_token!r}")
    return dict(protected)


def _initialize_input_embedding_row(
    weight: torch.Tensor,
    *,
    row: int,
    active_rows: int,
    excluded_rows: set[int],
) -> None:
    total = torch.zeros(weight.shape[1], dtype=torch.float32, device=weight.device)
    count = 0
    chunk_size = 4096

    with torch.no_grad():
        for start in range(0, active_rows, chunk_size):
            end = min(start + chunk_size, active_rows)
            keep = [index for index in range(start, end) if index not in excluded_rows]
            if not keep:
                continue
            chunk = weight[keep]
            total.add_(chunk.float().sum(dim=0))
            count += len(keep)
        if count == 0:
            raise ValueError("cannot initialize mask row without ordinary text tokens")
        weight[row].copy_((total / count).to(dtype=weight.dtype))


def resolve_checkpoint_path(source: str | Path) -> Path:
    """Resolve a local checkpoint or materialize one immutable Hub snapshot."""

    local = Path(source)
    if local.exists():
        return local.resolve()
    snapshot = snapshot_download(
        repo_id=str(source),
        allow_patterns=list(_SNAPSHOT_PATTERNS),
    )
    snapshot_path = Path(snapshot).resolve()
    if not snapshot_path.exists():
        raise FileNotFoundError(
            f"snapshot_download returned a missing checkpoint: {snapshot_path}"
        )
    return snapshot_path


def _validate_output_path(source: str | Path, output: str | Path) -> Path:
    output_path = Path(output)
    local_source = Path(source)
    if local_source.exists() and output_path.resolve() == local_source.resolve():
        raise ValueError("output directory must differ from source checkpoint")
    if output_path.exists():
        if not output_path.is_dir() or any(output_path.iterdir()):
            raise ValueError(f"output directory must be empty: {output_path}")
    return output_path


def _read_checkpoint_manifest(checkpoint: Path) -> _CheckpointManifest:
    shards, declared = _checkpoint_shards(checkpoint)
    tensors: dict[str, _TensorInfo] = {}

    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in tensors:
                    raise ValueError(f"duplicate checkpoint tensor {name!r}")
                if declared is not None and declared.get(name) != shard:
                    raise ValueError(
                        f"checkpoint index maps {name!r} to the wrong shard"
                    )
                view = handle.get_slice(name)
                tensors[name] = _TensorInfo(
                    shape=tuple(view.get_shape()),
                    dtype=str(view.get_dtype()),
                    shard=shard,
                )

    if declared is not None:
        missing = sorted(set(declared) - tensors.keys())
        if missing:
            raise ValueError(f"checkpoint index lists missing tensors: {missing}")
    return _CheckpointManifest(tensors=tensors)


def _checkpoint_shards(
    checkpoint: Path,
) -> tuple[list[Path], dict[str, Path] | None]:
    if checkpoint.is_file():
        if checkpoint.suffix != ".safetensors":
            raise ValueError(f"checkpoint file is not safetensors: {checkpoint}")
        return [checkpoint], None

    index_path = checkpoint / _INDEX_FILENAME
    if index_path.exists():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid safetensors index: {index_path}")
        declared: dict[str, Path] = {}
        for name, filename in weight_map.items():
            shard_name = Path(filename)
            if shard_name.is_absolute() or shard_name.name != filename:
                raise ValueError(
                    f"invalid shard path in checkpoint index: {filename!r}"
                )
            declared[str(name)] = checkpoint / shard_name
        shards = sorted(set(declared.values()))
        missing = [str(path) for path in shards if not path.is_file()]
        if missing:
            raise ValueError(f"checkpoint shards are missing: {missing}")
        return shards, declared

    single = checkpoint / _SINGLE_FILENAME
    if single.is_file():
        return [single], None
    candidates = sorted(checkpoint.glob("*.safetensors"))
    if len(candidates) == 1:
        return candidates, None
    raise ValueError(f"could not find one safetensors checkpoint in {checkpoint}")


def _has_tied_lm_head(model: nn.Module) -> bool:
    output = model.get_output_embeddings()
    inputs = model.get_input_embeddings()
    return output is not None and output.weight is inputs.weight


def _intentional_fp32_keys(config: Any) -> set[str]:
    return {
        f"model.language_model.layers.{index}.linear_attn.{suffix}"
        for index, layer_type in enumerate(config.text_config.layer_types)
        if layer_type == LINEAR
        for suffix in ("A_log", "norm.weight")
    }


def _expected_mtp_shapes(config: Any) -> dict[str, tuple[int, ...]]:
    text = config.text_config
    hidden = int(text.hidden_size)
    intermediate = int(text.intermediate_size)
    head_dim = int(text.head_dim)
    query_width = int(text.num_attention_heads) * head_dim
    kv_width = int(text.num_key_value_heads) * head_dim
    return {
        "mtp.fc.weight": (hidden, hidden * 2),
        "mtp.pre_fc_norm_embedding.weight": (hidden,),
        "mtp.pre_fc_norm_hidden.weight": (hidden,),
        "mtp.layers.0.input_layernorm.weight": (hidden,),
        "mtp.layers.0.self_attn.q_proj.weight": (query_width * 2, hidden),
        "mtp.layers.0.self_attn.k_proj.weight": (kv_width, hidden),
        "mtp.layers.0.self_attn.v_proj.weight": (kv_width, hidden),
        "mtp.layers.0.self_attn.o_proj.weight": (hidden, query_width),
        "mtp.layers.0.self_attn.q_norm.weight": (head_dim,),
        "mtp.layers.0.self_attn.k_norm.weight": (head_dim,),
        "mtp.layers.0.post_attention_layernorm.weight": (hidden,),
        "mtp.layers.0.mlp.gate_proj.weight": (intermediate, hidden),
        "mtp.layers.0.mlp.up_proj.weight": (intermediate, hidden),
        "mtp.layers.0.mlp.down_proj.weight": (hidden, intermediate),
        "mtp.norm.weight": (hidden,),
    }


def _validate_source_dtypes(
    manifest: _CheckpointManifest,
    expected_fp32: set[str],
) -> None:
    missing = sorted(expected_fp32 - manifest.tensors.keys())
    errors = [f"missing intentional FP32 tensors: {missing}"] if missing else []
    for name, info in manifest.tensors.items():
        expected = "F32" if name in expected_fp32 else "BF16"
        if info.dtype != expected:
            errors.append(f"{name}: expected {expected}, found {info.dtype}")
    if errors:
        raise ValueError("Invalid Qwen3.5 source dtypes: " + "; ".join(errors))


def _restore_fp32_parameters(
    model: nn.Module,
    manifest: _CheckpointManifest,
    names: set[str],
) -> None:
    parameters = dict(model.named_parameters())
    by_shard: dict[Path, list[str]] = defaultdict(list)
    for name in sorted(names):
        if name not in parameters:
            raise ValueError(f"model is missing intentional FP32 parameter {name!r}")
        by_shard[manifest.tensors[name].shard].append(name)

    with torch.no_grad():
        for shard, shard_names in by_shard.items():
            with safe_open(shard, framework="pt", device="cpu") as handle:
                for name in shard_names:
                    parameter = parameters[name]
                    source = handle.get_tensor(name)
                    parameter.data = source.to(
                        device=parameter.device,
                        dtype=torch.float32,
                    )
