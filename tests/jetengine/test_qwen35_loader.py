from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from safetensors.torch import save_file


_ROOT = Path(__file__).resolve().parents[2]
_JETENGINE_ROOT = _ROOT / "sample" / "jetengine_ext"

if "jetengine_ext" not in sys.modules:
    package = ModuleType("jetengine_ext")
    package.__path__ = [str(_JETENGINE_ROOT)]
    sys.modules["jetengine_ext"] = package

if "xxhash" not in sys.modules and importlib.util.find_spec("xxhash") is None:
    xxhash = ModuleType("xxhash")

    class _XXH64:
        def __init__(self) -> None:
            self._hash = hashlib.blake2b(digest_size=8)

        def update(self, value: bytes) -> None:
            self._hash.update(value)

        def intdigest(self) -> int:
            return int.from_bytes(self._hash.digest(), "little")

    xxhash.xxh64 = _XXH64
    sys.modules["xxhash"] = xxhash


from jetengine_ext.models.qwen3_5_hybrid import (  # noqa: E402
    Qwen3_5HybridForConditionalGeneration,
    plan_qwen35_allocations,
)
from jetengine_ext.utils.context import set_je_tp  # noqa: E402
from jetengine_ext.utils.loader import load_model, load_state_dict_strict  # noqa: E402


def _text_config(**overrides):
    values = {
        "model_type": "qwen3_5_text",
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
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "max_position_embeddings": 128,
        "rope_parameters": {
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 0, 0],
        },
        "torch_dtype": torch.bfloat16,
        "tie_word_embeddings": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _config(**overrides):
    text = _text_config(**overrides)
    return SimpleNamespace(
        model_type="qwen3_5",
        text_config=text,
        tie_word_embeddings=True,
    )


def _full_source_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    source = {}
    for name, parameter in model.named_parameters():
        expected_shape = getattr(parameter, "expected_source_shape", parameter.shape)
        dtype = (
            torch.float32
            if name.endswith(".linear_attn.A_log")
            or name.endswith(".linear_attn.norm.weight")
            else torch.bfloat16
        )
        source[name] = (
            torch.arange(
                torch.tensor(expected_shape).prod().item(), dtype=torch.float32
            )
            .reshape(expected_shape)
            .to(dtype)
        )
    return source


def test_allocation_plan_uses_only_full_layers_for_kv_and_exact_state_dtypes():
    config = _config(
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=[
            layer_type
            for _ in range(8)
            for layer_type in (
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            )
        ],
    )
    tp_size = 4
    page_size = 256
    # Budget exactly two recurrent slots and three KV pages.
    probe = plan_qwen35_allocations(
        config,
        tp_size=tp_size,
        page_size=page_size,
        budget_bytes=10**12,
        max_active=1,
    )
    budget = 2 * probe.state_slot_bytes + 3 * probe.kv_page_bytes
    plan = plan_qwen35_allocations(
        config,
        tp_size=tp_size,
        page_size=page_size,
        budget_bytes=budget,
        max_active=2,
    )

    assert plan.kv_shape == (2, 8, 3, 256, 1, 256)
    assert plan.gdn_shape == (24, 2, 8, 128, 128)
    assert plan.shortconv_shape == (24, 2, 2048, 4)
    assert plan.kv_dtype is torch.bfloat16
    assert plan.gdn_dtype is torch.float32
    assert plan.shortconv_dtype is torch.bfloat16


@pytest.mark.parametrize("tp_size", [3, 8])
def test_allocation_rejects_unsupported_tensor_parallel_sizes(tp_size: int):
    with pytest.raises(ValueError, match="tensor parallel size.*1, 2, or 4"):
        plan_qwen35_allocations(
            _config(),
            tp_size=tp_size,
            page_size=16,
            budget_bytes=1_000_000,
            max_active=1,
        )


def test_allocation_rejects_active_sequences_above_state_capacity():
    probe = plan_qwen35_allocations(
        _config(),
        tp_size=1,
        page_size=16,
        budget_bytes=10**8,
        max_active=1,
    )
    with pytest.raises(ValueError, match="max_active=2.*state capacity=1"):
        plan_qwen35_allocations(
            _config(),
            tp_size=1,
            page_size=16,
            budget_bytes=probe.state_slot_bytes,
            max_active=2,
        )


def test_allocation_rejects_wrong_hybrid_pattern_and_indivisible_heads():
    with pytest.raises(
        ValueError, match="three linear_attention layers followed by one full_attention"
    ):
        plan_qwen35_allocations(
            _config(
                layer_types=[
                    "full_attention",
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                ]
            ),
            tp_size=1,
            page_size=16,
            budget_bytes=1_000_000,
            max_active=1,
        )
    with pytest.raises(ValueError, match="num_key_value_heads=2.*divisible"):
        plan_qwen35_allocations(
            _config(),
            tp_size=4,
            page_size=16,
            budget_bytes=1_000_000,
            max_active=1,
        )
    with pytest.raises(ValueError, match="num_attention_heads must be divisible"):
        plan_qwen35_allocations(
            _config(num_attention_heads=3, num_key_value_heads=2),
            tp_size=1,
            page_size=16,
            budget_bytes=1_000_000,
            max_active=1,
        )
    with pytest.raises(ValueError, match="linear_num_value_heads must be divisible"):
        plan_qwen35_allocations(
            _config(linear_num_key_heads=3, linear_num_value_heads=4),
            tp_size=1,
            page_size=16,
            budget_bytes=1_000_000,
            max_active=1,
        )


def test_native_model_exposes_checkpoint_compatible_nested_names_and_dtypes():
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config())
    parameters = dict(model.named_parameters())

    prefix = "model.language_model.layers"
    assert f"{prefix}.0.linear_attn.in_proj_qkv.weight" in parameters
    assert f"{prefix}.0.linear_attn.in_proj_z.weight" in parameters
    assert f"{prefix}.0.linear_attn.in_proj_b.weight" in parameters
    assert f"{prefix}.0.linear_attn.in_proj_a.weight" in parameters
    assert f"{prefix}.0.linear_attn.conv1d.weight" in parameters
    assert f"{prefix}.3.self_attn.q_proj.weight" in parameters
    assert f"{prefix}.3.self_attn.k_proj.weight" in parameters
    assert f"{prefix}.3.self_attn.v_proj.weight" in parameters
    assert f"{prefix}.3.self_attn.o_proj.weight" in parameters
    assert f"{prefix}.3.mlp.gate_proj.weight" in parameters
    assert f"{prefix}.3.mlp.up_proj.weight" in parameters
    assert f"{prefix}.3.mlp.down_proj.weight" in parameters
    assert parameters[f"{prefix}.0.linear_attn.A_log"].dtype is torch.float32
    assert parameters[f"{prefix}.0.linear_attn.norm.weight"].dtype is torch.float32
    assert parameters[f"{prefix}.0.linear_attn.dt_bias"].dtype is torch.bfloat16


def test_strict_loader_shards_fused_gdn_q_k_v_segments_independently():
    set_je_tp(2, 1)
    model = Qwen3_5HybridForConditionalGeneration(_config())
    source = _full_source_state(model)
    name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    global_weight = source[name]

    report = load_state_dict_strict(model, source, config=_config())
    local_weight = model.get_parameter(name).detach()
    q, k, v = global_weight.split([16, 16, 32], dim=0)
    expected = torch.cat([q[8:], k[8:], v[16:]], dim=0).to(local_weight.dtype)

    torch.testing.assert_close(local_weight, expected)
    assert report.consumed_source == frozenset(source)
    assert report.initialized_targets == frozenset(dict(model.named_parameters()))


def test_strict_loader_reports_missing_unexpected_and_shape_errors():
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config())
    source = _full_source_state(model)
    missing = "model.language_model.layers.0.linear_attn.A_log"
    source.pop(missing)
    source["model.language_model.layers.0.linear_attn.extra"] = torch.zeros(1)
    bad_shape = "model.language_model.layers.3.self_attn.k_proj.weight"
    source[bad_shape] = source[bad_shape][:-1]

    with pytest.raises(ValueError) as exc_info:
        load_state_dict_strict(model, source, config=_config())

    message = str(exc_info.value)
    assert f"missing target tensors: ['{missing}']" in message
    assert "unexpected source tensors: " in message
    assert "linear_attn.extra" in message
    assert f"shape mismatches: {bad_shape}" in message


def test_strict_loader_rejects_non_checkpoint_dtypes():
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config())
    source = _full_source_state(model)
    ordinary = "model.language_model.layers.3.self_attn.q_proj.weight"
    intentional_fp32 = "model.language_model.layers.0.linear_attn.A_log"
    source[ordinary] = source[ordinary].float()
    source[intentional_fp32] = source[intentional_fp32].bfloat16()

    with pytest.raises(ValueError) as exc_info:
        load_state_dict_strict(model, source, config=_config())

    message = str(exc_info.value)
    assert f"{ordinary}: expected torch.bfloat16, found torch.float32" in message
    assert (
        f"{intentional_fp32}: expected torch.float32, found torch.bfloat16" in message
    )


def test_strict_loader_ignores_only_exact_mtp_schema_and_tied_lm_alias():
    set_je_tp(1, 0)
    config = _config()
    model = Qwen3_5HybridForConditionalGeneration(config)
    source = _full_source_state(model)
    # The source checkpoint may carry a tied alias and the official pretraining head.
    source["lm_head.weight"] = source[
        "model.language_model.embed_tokens.weight"
    ].clone()
    hidden = config.text_config.hidden_size
    intermediate = config.text_config.intermediate_size
    head_dim = config.text_config.head_dim
    q_width = config.text_config.num_attention_heads * head_dim
    kv_width = config.text_config.num_key_value_heads * head_dim
    source.update(
        {
            "mtp.fc.weight": torch.empty(hidden, hidden * 2, dtype=torch.bfloat16),
            "mtp.pre_fc_norm_embedding.weight": torch.empty(
                hidden, dtype=torch.bfloat16
            ),
            "mtp.pre_fc_norm_hidden.weight": torch.empty(hidden, dtype=torch.bfloat16),
            "mtp.layers.0.input_layernorm.weight": torch.empty(
                hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.self_attn.q_proj.weight": torch.empty(
                q_width * 2, hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.self_attn.k_proj.weight": torch.empty(
                kv_width, hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.self_attn.v_proj.weight": torch.empty(
                kv_width, hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.self_attn.o_proj.weight": torch.empty(
                hidden, q_width, dtype=torch.bfloat16
            ),
            "mtp.layers.0.self_attn.q_norm.weight": torch.empty(
                head_dim, dtype=torch.bfloat16
            ),
            "mtp.layers.0.self_attn.k_norm.weight": torch.empty(
                head_dim, dtype=torch.bfloat16
            ),
            "mtp.layers.0.post_attention_layernorm.weight": torch.empty(
                hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.mlp.gate_proj.weight": torch.empty(
                intermediate, hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.mlp.up_proj.weight": torch.empty(
                intermediate, hidden, dtype=torch.bfloat16
            ),
            "mtp.layers.0.mlp.down_proj.weight": torch.empty(
                hidden, intermediate, dtype=torch.bfloat16
            ),
            "mtp.norm.weight": torch.empty(hidden, dtype=torch.bfloat16),
        }
    )

    report = load_state_dict_strict(model, source, config=config)
    assert len(report.ignored_source) == 16

    source["lm_head.weight"] = source["lm_head.weight"].clone()
    source["lm_head.weight"][0, 0] += 1
    with pytest.raises(ValueError, match="tied lm_head.weight does not equal"):
        load_state_dict_strict(model, source, config=config)
    source["lm_head.weight"] = source[
        "model.language_model.embed_tokens.weight"
    ].clone()

    source["mtp.extra.weight"] = torch.empty(1)
    with pytest.raises(ValueError, match="unexpected source tensors.*mtp.extra.weight"):
        load_state_dict_strict(model, source, config=config)


def test_strict_loader_consumes_the_complete_visual_target_instead_of_ignoring_it():
    set_je_tp(1, 0)
    config = Qwen3_5Config(
        text_config={
            **vars(_text_config()),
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
    )
    config.text_config.torch_dtype = torch.bfloat16
    model = Qwen3_5HybridForConditionalGeneration(config)
    stock = Qwen3_5ForConditionalGeneration(config)
    assert {
        name: tuple(parameter.shape) for name, parameter in model.named_parameters()
    } == {name: tuple(parameter.shape) for name, parameter in stock.named_parameters()}
    source = _full_source_state(model)

    report = load_state_dict_strict(model, source, config=config)

    visual_targets = {
        name for name, _ in model.named_parameters() if name.startswith("model.visual.")
    }
    assert visual_targets
    assert visual_targets <= report.initialized_targets
    assert visual_targets <= report.consumed_source


def test_safetensor_loader_validates_metadata_then_streams_the_shard(tmp_path: Path):
    set_je_tp(1, 0)
    config = _config()
    source_model = Qwen3_5HybridForConditionalGeneration(config)
    source = _full_source_state(source_model)
    save_file(source, tmp_path / "model.safetensors")
    target = Qwen3_5HybridForConditionalGeneration(config)

    report = load_model(target, str(tmp_path))

    assert report.consumed_source == frozenset(source)
    assert report.initialized_targets == frozenset(dict(target.named_parameters()))
    name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    torch.testing.assert_close(target.get_parameter(name), source[name])
