import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open
import torch.distributed as dist
from dataclasses import dataclass
from typing import Any, Mapping


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)

def _register_empty_parameter(module, name: str):
    empty = nn.Parameter(torch.empty(0, device='meta'), requires_grad=False)
    module.register_parameter(name, empty)

def _prepare_fused_tensors(model: nn.Module, device: torch.device | str = "cuda"):
    for module in model.modules():
        if not (hasattr(module, "experts") and module.experts):
            continue

        exp0 = module.experts[0]
        if hasattr(exp0, "gate_up_proj"):
            # gate_up_proj weight shape (2 * intermediate_local, hidden_size)
            shape = (len(module.experts),) + exp0.gate_up_proj.weight.shape
            module.register_buffer("_w1",
                                   torch.empty(shape,
                                               dtype=exp0.gate_up_proj.weight.dtype,
                                               device=device),
                                   persistent=False)

        if hasattr(exp0, "down_proj"):
            # down_proj weight shape (hidden_size, intermediate_local)
            shape = (len(module.experts),) + exp0.down_proj.weight.shape
            module.register_buffer("_w2",
                                   torch.empty(shape,
                                               dtype=exp0.down_proj.weight.dtype,
                                               device=device),
                                   persistent=False)

        # Strip per-expert parameters to save VRAM (weights now live in fused buffers)
        for expert in module.experts:
            if hasattr(expert, "gate_up_proj"):
                _register_empty_parameter(expert.gate_up_proj, "weight")
            if hasattr(expert, "down_proj"):
                _register_empty_parameter(expert.down_proj, "weight")

def _is_moe_expert_weight(weight_name: str) -> bool:
    """Check if weight belongs to an MoE expert."""
    return 'experts.' in weight_name and ('gate_up_proj' in weight_name or 'down_proj' in weight_name)

def _load_expert_weight_to_fused(model: nn.Module, weight_name: str, weight_tensor: torch.Tensor, shard_id=None, tp_size: int | None = None, tp_rank: int | None = None):
    """Load expert weight directly into the appropriate fused tensor with tensor parallel support.

    Tensor Parallel Rules:
      gate_up_proj (ColumnParallel): shard on dim0 (output dimension)
      gate_proj/up_proj shards (when merged loading) each cover half of dim0; we fill into fused _w1 slices
      down_proj (RowParallel): shard on dim1 (input dimension)
    """
    parts = weight_name.split('.')
    layer_path = []
    expert_idx = None
    proj_type = None

    for i, part in enumerate(parts):
        if part == 'experts':
            expert_idx = int(parts[i + 1])
            proj_type = parts[i + 2]  # gate_up_proj or down_proj
            layer_path = parts[:i]
            break

    if expert_idx is None:
        return

    # Resolve module
    moe_module = model
    for attr in layer_path:
        moe_module = getattr(moe_module, attr)

    if tp_size is None:
        tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if tp_rank is None:
        tp_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    if proj_type == 'gate_up_proj' and hasattr(moe_module, '_w1'):
        fused_tensor = moe_module._w1  # (E, 2*I_local, H)
        local_out = fused_tensor.shape[1]
        # Two cases:
        # 1. Loading merged tensor (gate+up) => shard_id is None, weight_tensor shape (2*I_global, H)
        # 2. Loading individual shard (gate or up) => shard_id in {0,1}, weight_tensor shape (I_global, H)
        if shard_id is None:
            # merged load
            if weight_tensor.shape[0] == local_out:
                # Already sharded
                fused_tensor[expert_idx].copy_(weight_tensor)
            else:
                assert weight_tensor.shape[0] % tp_size == 0 and (weight_tensor.shape[0] // tp_size) == local_out, \
                    f"Unexpected gate_up_proj merged shape {weight_tensor.shape} vs local {fused_tensor.shape} tp={tp_size}"
                local_weight = weight_tensor.narrow(0, tp_rank * local_out, local_out)
                fused_tensor[expert_idx].copy_(local_weight)
        else:
            # individual gate or up
            half_local = local_out // 2
            if weight_tensor.shape[0] == half_local:
                # Already sharded
                start_idx = shard_id * half_local
                fused_tensor[expert_idx, start_idx:start_idx + half_local].copy_(weight_tensor)
            else:
                global_half = weight_tensor.shape[0]
                assert global_half % tp_size == 0 and global_half // tp_size == half_local, \
                    f"Unexpected gate/up proj shard shape {weight_tensor.shape} expected per-rank {half_local}"
                local_weight = weight_tensor.narrow(0, tp_rank * half_local, half_local)
                start_idx = shard_id * half_local
                fused_tensor[expert_idx, start_idx:start_idx + half_local].copy_(local_weight)
    elif proj_type == 'down_proj' and hasattr(moe_module, '_w2'):
        fused_tensor = moe_module._w2  # (E, H, I_local)
        local_in = fused_tensor.shape[2]
        if weight_tensor.shape[1] == local_in:
            fused_tensor[expert_idx].copy_(weight_tensor)
        else:
            assert weight_tensor.shape[1] % tp_size == 0 and (weight_tensor.shape[1] // tp_size) == local_in, \
                f"Unexpected down_proj shape {weight_tensor.shape} vs local {fused_tensor.shape} tp={tp_size}"
            local_weight = weight_tensor.narrow(1, tp_rank * local_in, local_in)
            fused_tensor[expert_idx].copy_(local_weight)

def load_model(model: nn.Module, path: str, tp_size: int | None = None, tp_rank: int | None = None):
    """Load model weights from safetensors files.

    Args:
        tp_size: Explicit tensor-parallel world size. When running inside an
            existing distributed context (e.g. accelerate launch) the default
            ``dist.get_world_size()`` reflects the *training* world size, not
            the JetEngine tensor-parallel size. Pass ``tp_size=1, tp_rank=0``
            to load the full (unsharded) model on each rank.
        tp_rank: Explicit tensor-parallel rank.
    """
    if getattr(model, "strict_qwen35_loading", False):
        source_metadata: dict[str, torch.Tensor] = {}
        files = sorted(glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise ValueError(f"no safetensor shards found under {path!r}")
        for file in files:
            with safe_open(file, "pt", "cpu") as handle:
                for name in handle.keys():
                    if name in source_metadata:
                        raise ValueError(f"duplicate source tensor {name!r} in checkpoint")
                    view = handle.get_slice(name)
                    dtype_name = str(view.get_dtype())
                    dtype = {"BF16": torch.bfloat16, "F32": torch.float32}.get(
                        dtype_name
                    )
                    if dtype is None:
                        raise ValueError(
                            f"unsupported source dtype {dtype_name} for tensor {name!r}"
                        )
                    source_metadata[name] = torch.empty(
                        tuple(view.get_shape()), dtype=dtype, device="meta"
                    )
        validation = load_state_dict_strict(
            model,
            source_metadata,
            config=getattr(model, "config", None),
            _validate_only=True,
        )
        targets = dict(model.named_parameters())
        initialized: set[str] = set()
        for file in files:
            with safe_open(file, "pt", "cpu") as handle:
                for name in handle.keys():
                    parameter = targets.get(name)
                    if parameter is None:
                        continue
                    source = handle.get_tensor(name)
                    loader = getattr(parameter, "weight_loader", default_weight_loader)
                    loader(parameter, source)
                    parameter.requires_grad_(False)
                    initialized.add(name)
                    del source
        if initialized != set(targets):
            missing = sorted(set(targets) - initialized)
            raise RuntimeError(f"strict streaming loader failed to initialize {missing}")
        return LoadReport(
            consumed_source=validation.consumed_source,
            initialized_targets=frozenset(initialized),
            ignored_source=validation.ignored_source,
        )

    _prepare_fused_tensors(model)

    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        if _is_moe_expert_weight(param_name):
                            _load_expert_weight_to_fused(model, param_name, f.get_tensor(weight_name), shard_id, tp_size=tp_size, tp_rank=tp_rank)
                        else:
                            param = model.get_parameter(param_name)
                            weight_loader = getattr(param, "weight_loader")
                            weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    if _is_moe_expert_weight(weight_name):
                        _load_expert_weight_to_fused(model, weight_name, f.get_tensor(weight_name), tp_size=tp_size, tp_rank=tp_rank)
                    else:
                        param = model.get_parameter(weight_name)
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, f.get_tensor(weight_name))


def load_from_hf_model(target_model: nn.Module, hf_model: nn.Module):
    """
    Load weights from a HuggingFace transformer model to the custom model.

    Args:
        target_model: model for inference engine
        hf_model: model from HuggingFace modeling
    """
    if getattr(target_model, "strict_qwen35_loading", False):
        return load_state_dict_strict(
            target_model,
            hf_model.state_dict(),
            config=getattr(target_model, "config", getattr(hf_model, "config", None)),
        )

    import torch
    # Get device from HF model
    device = next(hf_model.parameters()).device

    # Track which parameters have been loaded
    loaded_params = set()
    missing_params = []

    # Build a new state dict with materialized tensors
    new_state_dict = {}

    # Process each parameter in the target model
    for name, param in target_model.named_parameters():
        with torch.no_grad():
            # Handle fused qkv_proj
            if 'qkv_proj.weight' in name:
                base_name = name.replace('qkv_proj.weight', '')
                q_name = base_name + 'q_proj.weight'
                k_name = base_name + 'k_proj.weight'
                v_name = base_name + 'v_proj.weight'

                try:
                    q_weight = hf_model.get_parameter(q_name)
                    k_weight = hf_model.get_parameter(k_name)
                    v_weight = hf_model.get_parameter(v_name)

                    # Concatenate Q, K, V weights along dim 0 (output dimension)
                    qkv_weight = torch.cat(
                        [q_weight, k_weight, v_weight], dim=0)

                    # Convert to target dtype and appropriate device
                    if param.is_meta:
                        # Materialize on the HF model's device
                        new_state_dict[name] = qkv_weight.to(
                            device=device, dtype=param.dtype)
                    else:
                        # Keep on parameter's current device
                        new_state_dict[name] = qkv_weight.to(
                            device=param.device, dtype=param.dtype)

                    loaded_params.add(name)
                except AttributeError:
                    missing_params.append(name)
                    # Only keep existing non-meta parameters
                    if not param.is_meta:
                        new_state_dict[name] = param.data

            # Handle fused gate_up_proj (non-MoE)
            elif 'gate_up_proj.weight' in name and 'experts.' not in name:
                base_name = name.replace('gate_up_proj.weight', '')
                gate_name = base_name + 'gate_proj.weight'
                up_name = base_name + 'up_proj.weight'

                try:
                    gate_weight = hf_model.get_parameter(gate_name)
                    up_weight = hf_model.get_parameter(up_name)

                    # Concatenate gate and up weights along dim 0 (output dimension)
                    gate_up_weight = torch.cat([gate_weight, up_weight], dim=0)

                    # Convert to target dtype and appropriate device
                    if param.is_meta:
                        # Materialize on the HF model's device
                        new_state_dict[name] = gate_up_weight.to(
                            device=device, dtype=param.dtype)
                    else:
                        # Keep on parameter's current device
                        new_state_dict[name] = gate_up_weight.to(
                            device=param.device, dtype=param.dtype)

                    loaded_params.add(name)
                except AttributeError:
                    missing_params.append(name)
                    # Only keep existing non-meta parameters
                    if not param.is_meta:
                        new_state_dict[name] = param.data

            # Handle regular parameters (direct mapping)
            else:
                try:
                    hf_param = hf_model.get_parameter(name)

                    # Convert to target dtype and appropriate device
                    if param.is_meta:
                        # Materialize on the HF model's device
                        new_state_dict[name] = hf_param.to(
                            device=device, dtype=param.dtype)
                    else:
                        # Keep on parameter's current device
                        new_state_dict[name] = hf_param.to(
                            device=param.device, dtype=param.dtype)

                    loaded_params.add(name)
                except AttributeError:
                    # Try without model prefix if not found
                    if name.startswith('model.'):
                        try:
                            hf_param = hf_model.get_parameter(name[6:])

                            # Convert to target dtype and appropriate device
                            if param.is_meta:
                                # Materialize on the HF model's device
                                new_state_dict[name] = hf_param.to(
                                    device=device, dtype=param.dtype)
                            else:
                                # Keep on parameter's current device
                                new_state_dict[name] = hf_param.to(
                                    device=param.device, dtype=param.dtype)

                            loaded_params.add(name)
                        except AttributeError:
                            missing_params.append(name)
                            # Only keep existing non-meta parameters
                            if not param.is_meta:
                                new_state_dict[name] = param.data
                    else:
                        missing_params.append(name)
                        # Only keep existing non-meta parameters
                        if not param.is_meta:
                            new_state_dict[name] = param.data

    # Load the new state dict into the target model
    # Use strict=False to handle any mismatches gracefully
    target_model.load_state_dict(new_state_dict, assign=True)

    # Disable gradients for all parameters (inference mode)
    for param in target_model.parameters():
        param.requires_grad_(False)

    # Report loading status
    print(
        f"Successfully loaded {len(loaded_params)}/{len(list(target_model.named_parameters()))} parameters")
    if missing_params:
        print(
            f"Warning: Could not find {len(missing_params)} parameters in HF model:")
        for param in missing_params[:10]:  # Show first 10
            print(f"  - {param}")
        if len(missing_params) > 10:
            print(f"  ... and {len(missing_params) - 10} more")

    # Check if there are still meta parameters after loading
    meta_params = [name for name,
                   param in target_model.named_parameters() if param.is_meta]
    if meta_params:
        print(
            f"ERROR: {len(meta_params)} parameters are still on meta device after loading!")
        for param in meta_params[:5]:
            print(f"  - {param}")
        if len(meta_params) > 5:
            print(f"  ... and {len(meta_params) - 5} more")
        raise RuntimeError(
            f"Failed to materialize {len(meta_params)} meta parameters")


@dataclass(frozen=True)
class LoadReport:
    consumed_source: frozenset[str]
    initialized_targets: frozenset[str]
    ignored_source: frozenset[str]


def _qwen35_text_config(config: Any) -> Any:
    if config is None:
        raise ValueError("strict Qwen3.5 loading requires a model config")
    return getattr(config, "text_config", config)


def _expected_mtp_shapes(config: Any) -> dict[str, tuple[int, ...]]:
    text = _qwen35_text_config(config)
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


def _is_intentional_qwen35_fp32(name: str) -> bool:
    return name.endswith(".linear_attn.A_log") or name.endswith(
        ".linear_attn.norm.weight"
    )


def _format_shape_mismatches(
    mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]]
) -> str:
    return ", ".join(
        f"{name}: expected {expected}, found {actual}"
        for name, expected, actual in mismatches
    )


def load_state_dict_strict(
    model: nn.Module,
    source_state: Mapping[str, torch.Tensor],
    *,
    config: Any | None = None,
    _validate_only: bool = False,
) -> LoadReport:
    """Strictly load a converted Qwen3.5 checkpoint into a possibly-TP target.

    Every learned target is initialized exactly once. The only accepted source-only
    tensors are the complete, shape-exact 15-tensor MTP head and an optional tied
    ``lm_head.weight`` alias.
    """

    config = config if config is not None else getattr(model, "config", None)
    targets = dict(model.named_parameters())
    source_names = set(source_state)
    ignored: set[str] = set()
    errors: list[str] = []

    mtp_shapes = _expected_mtp_shapes(config)
    found_mtp = {name for name in source_names if name.startswith("mtp.")}
    if found_mtp:
        missing_mtp = sorted(set(mtp_shapes) - found_mtp)
        extra_mtp = sorted(found_mtp - set(mtp_shapes))
        mtp_shape_errors = [
            (name, expected, tuple(source_state[name].shape))
            for name, expected in mtp_shapes.items()
            if name in source_state and tuple(source_state[name].shape) != expected
        ]
        mtp_dtype_errors = [
            f"{name}: expected torch.bfloat16, found {source_state[name].dtype}"
            for name in sorted(found_mtp & set(mtp_shapes))
            if source_state[name].dtype is not torch.bfloat16
        ]
        if missing_mtp:
            errors.append(f"missing MTP tensors: {missing_mtp}")
        if extra_mtp:
            errors.append(f"unexpected source tensors: {extra_mtp}")
        if mtp_shape_errors:
            errors.append(f"MTP shape mismatches: {_format_shape_mismatches(mtp_shape_errors)}")
        if mtp_dtype_errors:
            errors.append(f"MTP dtype mismatches: {', '.join(mtp_dtype_errors)}")
        if not (missing_mtp or extra_mtp or mtp_shape_errors or mtp_dtype_errors):
            ignored.update(mtp_shapes)

    tied_lm_alias = "lm_head.weight"
    if tied_lm_alias in source_names and tied_lm_alias not in targets:
        input_name = "model.language_model.embed_tokens.weight"
        input_parameter = targets.get(input_name)
        alias = source_state[tied_lm_alias]
        if input_parameter is None or model.lm_head.weight is not input_parameter:
            errors.append("unexpected source tensors: ['lm_head.weight']")
        else:
            expected_shape = tuple(
                getattr(input_parameter, "expected_source_shape", input_parameter.shape)
            )
            if tuple(alias.shape) != expected_shape:
                errors.append(
                    "shape mismatches: "
                    + _format_shape_mismatches(
                        [(tied_lm_alias, expected_shape, tuple(alias.shape))]
                    )
                )
            elif alias.dtype is not torch.bfloat16:
                errors.append(
                    f"dtype mismatches: {tied_lm_alias}: expected torch.bfloat16, "
                    f"found {alias.dtype}"
                )
            elif (
                input_name in source_state
                and not alias.is_meta
                and not source_state[input_name].is_meta
                and not torch.equal(alias, source_state[input_name])
            ):
                errors.append(
                    "tied lm_head.weight does not equal "
                    "model.language_model.embed_tokens.weight"
                )
            else:
                ignored.add(tied_lm_alias)

    missing = sorted(set(targets) - source_names)
    unexpected = sorted(source_names - set(targets) - ignored - found_mtp)
    if missing:
        errors.append(f"missing target tensors: {missing}")
    if unexpected:
        errors.append(f"unexpected source tensors: {unexpected}")

    shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    dtype_mismatches: list[str] = []
    for name in sorted(set(targets) & source_names):
        parameter = targets[name]
        source = source_state[name]
        expected_shape = tuple(getattr(parameter, "expected_source_shape", parameter.shape))
        if tuple(source.shape) != expected_shape:
            shape_mismatches.append((name, expected_shape, tuple(source.shape)))
        expected_dtype = (
            torch.float32 if _is_intentional_qwen35_fp32(name) else torch.bfloat16
        )
        if source.dtype is not expected_dtype:
            dtype_mismatches.append(
                f"{name}: expected {expected_dtype}, found {source.dtype}"
            )
    if shape_mismatches:
        errors.append(f"shape mismatches: {_format_shape_mismatches(shape_mismatches)}")
    if dtype_mismatches:
        errors.append(f"dtype mismatches: {', '.join(dtype_mismatches)}")
    if errors:
        raise ValueError("Invalid Qwen3.5 checkpoint: " + "; ".join(errors))

    consumed = set(targets) | ignored
    if _validate_only:
        return LoadReport(
            consumed_source=frozenset(consumed),
            initialized_targets=frozenset(),
            ignored_source=frozenset(ignored),
        )

    initialized: set[str] = set()
    with torch.no_grad():
        for name, parameter in targets.items():
            source = source_state[name]
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            loader(parameter, source)
            initialized.add(name)
            parameter.requires_grad_(False)

    return LoadReport(
        consumed_source=frozenset(consumed),
        initialized_targets=frozenset(initialized),
        ignored_source=frozenset(ignored),
    )
