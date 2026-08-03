from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import pytest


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


from jetengine_ext.engine.sequence import RunType  # noqa: E402
from jetengine_ext.config import Config  # noqa: E402
from jetengine_ext.layers.attention import Qwen35PagedAttention  # noqa: E402
from jetengine_ext.models.qwen3_5_hybrid import (  # noqa: E402
    Qwen3_5HybridForConditionalGeneration,
)
from jetengine_ext.models.factory import create_model  # noqa: E402
from jetengine_ext.engine.llm_engine import (  # noqa: E402
    LLMEngine,
    _resolve_engine_mask_token,
)
from jetengine_ext.utils.loader import load_state_dict_strict  # noqa: E402
from jetengine_ext.utils.context import reset_context, set_context, set_je_tp  # noqa: E402
from models.qwen3_5_dllm.mixers import gated_delta_reference  # noqa: E402


def _config():
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        hidden_act="silu",
        rms_norm_eps=1e-6,
        attention_bias=False,
        attention_dropout=0.0,
        max_position_embeddings=128,
        rope_parameters={
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 0, 0],
        },
        torch_dtype=torch.bfloat16,
        tie_word_embeddings=True,
    )
    return SimpleNamespace(
        model_type="qwen3_5",
        text_config=text,
        tie_word_embeddings=True,
    )


def _manual_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal_current: bool,
    prefix_length: int,
) -> torch.Tensor:
    repeats = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(repeats, dim=1)
    value = value.repeat_interleave(repeats, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query.float(), key.float())
    scores *= query.shape[-1] ** -0.5
    if causal_current:
        q_index = torch.arange(query.shape[0])[:, None]
        k_index = torch.arange(key.shape[0])[None, :]
        allowed = k_index <= prefix_length + q_index
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    probabilities = scores.softmax(dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, value.float()).to(query.dtype)


def test_paged_attention_prefill_denoise_and_commit_match_eager_reference():
    attention = Qwen35PagedAttention(
        num_heads=2,
        num_kv_heads=1,
        head_dim=2,
        scale=2**-0.5,
    )
    attention.k_cache = torch.zeros(2, 8, 1, 2, dtype=torch.bfloat16)
    attention.v_cache = torch.zeros_like(attention.k_cache)
    query = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [1.0, -1.0]]],
        dtype=torch.bfloat16,
    )
    key = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.bfloat16)
    value = torch.tensor([[[2.0, 1.0]], [[4.0, 3.0]]], dtype=torch.bfloat16)

    set_context(
        RunType.PREFILL,
        valid_lengths=torch.tensor([2]),
        slot_mapping=torch.tensor([0, 1]),
        state_slots=torch.tensor([0]),
    )
    actual = attention(query, key, value)
    expected = _manual_attention(
        query, key, value, causal_current=True, prefix_length=0
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    persistent_k = attention.k_cache.clone()
    persistent_v = attention.v_cache.clone()

    noisy_query = query.flip(0)
    noisy_key = key + 0.5
    noisy_value = value + 1
    set_context(
        RunType.DENOISE,
        valid_lengths=torch.tensor([2]),
        context_lens=torch.tensor([2]),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        state_slots=torch.tensor([0]),
    )
    actual = attention(noisy_query, noisy_key, noisy_value)
    prefix_key = persistent_k[0, :2]
    prefix_value = persistent_v[0, :2]
    expected = _manual_attention(
        noisy_query,
        torch.cat((prefix_key, noisy_key)),
        torch.cat((prefix_value, noisy_value)),
        causal_current=False,
        prefix_length=2,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert torch.equal(attention.k_cache, persistent_k)
    assert torch.equal(attention.v_cache, persistent_v)

    set_context(
        RunType.COMMIT,
        valid_lengths=torch.tensor([2]),
        context_lens=torch.tensor([2]),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([2, 3]),
        state_slots=torch.tensor([0]),
    )
    actual = attention(noisy_query, noisy_key, noisy_value)
    expected = _manual_attention(
        noisy_query,
        torch.cat((prefix_key, noisy_key)),
        torch.cat((prefix_value, noisy_value)),
        causal_current=True,
        prefix_length=2,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(attention.k_cache[0, 2:4], noisy_key)
    torch.testing.assert_close(attention.v_cache[0, 2:4], noisy_value)
    reset_context()


def test_gated_delta_sequence_matches_reference_math_and_block_end_read():
    torch.manual_seed(123)
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config()).eval()
    layer = model.model.language_model.layers[0].linear_attn
    hidden = torch.randn(3, 32, dtype=torch.bfloat16)
    recurrent = torch.randn(4, 8, 8, dtype=torch.float32) * 0.01
    shortconv = torch.randn(64, 4, dtype=torch.bfloat16) * 0.01

    result = layer.run_sequence(
        hidden,
        recurrent_state=recurrent,
        shortconv_state=shortconv,
        read_mode="block_end",
    )

    mixed = layer.in_proj_qkv(hidden).T.unsqueeze(0)
    convolution_input = torch.cat((shortconv.unsqueeze(0), mixed), dim=-1)
    convolved = torch.nn.functional.conv1d(
        convolution_input,
        layer.conv1d.weight,
        groups=64,
    )[:, :, -hidden.shape[0] :]
    convolved = torch.nn.functional.silu(convolved).transpose(1, 2)
    query, key, value = convolved.split([16, 16, 32], dim=-1)
    query = query.reshape(1, 3, 2, 8).repeat_interleave(2, dim=2)
    key = key.reshape(1, 3, 2, 8).repeat_interleave(2, dim=2)
    value = value.reshape(1, 3, 4, 8)
    log_decay = -layer.A_log.float().exp() * torch.nn.functional.softplus(
        layer.in_proj_a(hidden).float() + layer.dt_bias.float()
    )
    beta = layer.in_proj_b(hidden).sigmoid()
    expected_core, expected_state = gated_delta_reference(
        recurrent.unsqueeze(0),
        query,
        key,
        value,
        log_decay.unsqueeze(0),
        beta.unsqueeze(0),
        read_mode="block_end",
    )
    z = layer.in_proj_z(hidden).reshape(-1, 8)
    expected = layer.out_proj(
        layer.norm(expected_core.reshape(-1, 8), z).reshape(3, 32)
    )

    torch.testing.assert_close(result.output, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(result.recurrent_state, expected_state[0])
    assert result.shortconv_state.shape == shortconv.shape


def test_hybrid_runtime_denoise_is_byte_stable_and_commit_advances_all_pools():
    torch.manual_seed(321)
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config()).eval()
    recurrent = torch.zeros(3, 1, 4, 8, 8, dtype=torch.float32)
    shortconv = torch.zeros(3, 1, 64, 4, dtype=torch.bfloat16)
    kv = torch.zeros(2, 1, 2, 8, 2, 8, dtype=torch.bfloat16)
    model.bind_runtime_state(recurrent, shortconv, kv)

    set_context(
        RunType.PREFILL,
        valid_lengths=torch.tensor([3]),
        state_slots=torch.tensor([0]),
        slot_mapping=torch.tensor([0, 1, 2]),
        position_ids=torch.arange(3).repeat(4, 1),
    )
    model(torch.tensor([1, 2, 3]), torch.arange(3))
    clean_recurrent = recurrent.clone()
    clean_shortconv = shortconv.clone()
    clean_kv = kv.clone()

    set_context(
        RunType.DENOISE,
        valid_lengths=torch.tensor([2]),
        state_slots=torch.tensor([0]),
        context_lens=torch.tensor([3]),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        position_ids=torch.arange(3, 5).repeat(4, 1),
    )
    model(torch.tensor([4, 5]), torch.arange(3, 5))
    assert torch.equal(recurrent, clean_recurrent)
    assert torch.equal(shortconv, clean_shortconv)
    assert torch.equal(kv, clean_kv)

    set_context(
        RunType.COMMIT,
        valid_lengths=torch.tensor([2]),
        state_slots=torch.tensor([0]),
        context_lens=torch.tensor([3]),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([3, 4]),
        position_ids=torch.arange(3, 5).repeat(4, 1),
    )
    model(torch.tensor([4, 5]), torch.arange(3, 5))
    assert not torch.equal(recurrent, clean_recurrent)
    assert not torch.equal(shortconv, clean_shortconv)
    assert not torch.equal(kv, clean_kv)
    reset_context()


def test_factory_dispatches_qwen35_to_the_native_hybrid_model():
    set_je_tp(1, 0)
    model = create_model(_config())
    assert isinstance(model, Qwen3_5HybridForConditionalGeneration)


def test_qwen_engine_preserves_checkpoint_mask_without_tokenizer_fallback():
    config = SimpleNamespace(
        mask_token_id=17,
        hf_config=SimpleNamespace(model_type="qwen3_5", mask_token_id=17),
    )
    tokenizer = SimpleNamespace(mask_token_id=None, pad_token_id=0)
    assert _resolve_engine_mask_token(config, tokenizer) == 17

    tokenizer.pad_token_id = 17
    with pytest.raises(ValueError, match="must differ from pad_token_id"):
        _resolve_engine_mask_token(config, tokenizer)


def test_llm_engine_aborts_scheduled_sequences_when_model_execution_fails():
    sequence = object()

    class _Scheduler:
        running = [sequence]

        def __init__(self):
            self.aborted = None

        def schedule(self):
            return [sequence], RunType.DENOISE

        def abort(self, sequences):
            self.aborted = sequences

    class _Runner:
        def call(self, *_args):
            raise RuntimeError("model failure")

    engine = LLMEngine.__new__(LLMEngine)
    engine.scheduler = _Scheduler()
    engine.model_runner = _Runner()

    with pytest.raises(RuntimeError, match="model failure"):
        engine.step()
    assert engine.scheduler.aborted == [sequence]


def test_recycled_state_slot_is_zeroed_before_a_new_prefill():
    torch.manual_seed(456)
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config()).eval()

    def run_prefill(initial_value: float):
        recurrent = torch.full((3, 1, 4, 8, 8), initial_value, dtype=torch.float32)
        shortconv = torch.full((3, 1, 64, 4), initial_value, dtype=torch.bfloat16)
        kv = torch.zeros(2, 1, 1, 8, 2, 8, dtype=torch.bfloat16)
        model.bind_runtime_state(recurrent, shortconv, kv)
        set_context(
            RunType.PREFILL,
            valid_lengths=torch.tensor([2]),
            state_slots=torch.tensor([0]),
            slot_mapping=torch.tensor([0, 1]),
            position_ids=torch.arange(2).repeat(4, 1),
        )
        with torch.inference_mode():
            output = model(torch.tensor([6, 7]), torch.arange(2))
        return output.clone(), recurrent.clone(), shortconv.clone()

    stale_result = run_prefill(7.0)
    clean_result = run_prefill(0.0)
    for stale, clean in zip(stale_result, clean_result, strict=True):
        torch.testing.assert_close(stale, clean, rtol=0, atol=0)
    reset_context()


def test_empty_prompt_resets_recycled_state_on_its_first_denoise():
    torch.manual_seed(654)
    set_je_tp(1, 0)
    model = Qwen3_5HybridForConditionalGeneration(_config()).eval()
    recurrent = torch.full((3, 1, 4, 8, 8), 7.0, dtype=torch.float32)
    shortconv = torch.full((3, 1, 64, 4), 7.0, dtype=torch.bfloat16)
    kv = torch.zeros(2, 1, 1, 8, 2, 8, dtype=torch.bfloat16)
    model.bind_runtime_state(recurrent, shortconv, kv)
    set_context(
        RunType.DENOISE,
        valid_lengths=torch.tensor([2]),
        state_slots=torch.tensor([0]),
        context_lens=torch.tensor([0]),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        position_ids=torch.arange(2).repeat(4, 1),
    )

    with torch.inference_mode():
        model(torch.tensor([8, 9]), torch.arange(2))

    assert torch.count_nonzero(recurrent) == 0
    assert torch.count_nonzero(shortconv) == 0
    reset_context()


def test_config_reads_qwen_text_runtime_fields_from_composite_config(tmp_path: Path):
    from transformers import Qwen3_5Config

    hf_config = Qwen3_5Config(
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
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "max_position_embeddings": 128,
        },
        mask_token_id=17,
    )
    hf_config.save_pretrained(tmp_path)

    config = Config(
        str(tmp_path),
        max_model_len=64,
        max_num_batched_tokens=64,
        max_num_seqs=1,
        mask_token_id=17,
    )

    assert config.max_model_len == 64
    assert config.hf_config.text_config.torch_dtype is torch.bfloat16


def test_reload_factory_constructs_on_the_runtime_pool_device(monkeypatch):
    import jetengine_ext.engine.llm_engine as llm_engine_module

    calls = {}

    class _Model:
        def bind_runtime_state(self, recurrent, shortconv, kv):
            calls["bound"] = (recurrent, shortconv, kv)

    def _create_model(_config, *, device=None, dtype=None):
        calls["device"] = device
        calls["dtype"] = dtype
        return _Model()

    monkeypatch.setattr(llm_engine_module, "create_model", _create_model)
    monkeypatch.setattr(
        llm_engine_module, "load_from_hf_model", lambda *_args, **_kwargs: None
    )
    pools = [torch.empty(0, device="meta") for _ in range(3)]
    engine = LLMEngine.__new__(LLMEngine)
    engine.config = SimpleNamespace(
        tensor_parallel_size=1,
        hf_config=SimpleNamespace(
            model_type="qwen3_5",
            text_config=SimpleNamespace(torch_dtype=torch.bfloat16),
        ),
    )
    engine.model_runner = SimpleNamespace(
        model=object(),
        gdn_state=pools[0],
        shortconv_state=pools[1],
        kv_cache=pools[2],
    )

    engine.reload_parameters(torch.nn.Linear(1, 1))

    assert calls["device"].type == "meta"
    assert calls["dtype"] is torch.bfloat16
    assert calls["bound"] == tuple(pools)


def test_qwen_tensor_parallel_lifecycle_fails_before_rank_zero_only_mutation():
    engine = LLMEngine.__new__(LLMEngine)
    engine.config = SimpleNamespace(
        tensor_parallel_size=2,
        hf_config=SimpleNamespace(model_type="qwen3_5"),
    )
    with pytest.raises(RuntimeError, match="worker-wide lifecycle propagation"):
        engine._require_single_rank_qwen_lifecycle("reload_parameters")


def test_tiny_causal_prefill_matches_stock_qwen35_hidden_states_and_logits():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(789)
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
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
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
    )
    config.text_config._attn_implementation = "eager"
    config.text_config.torch_dtype = torch.bfloat16
    stock = Qwen3_5ForConditionalGeneration(config).eval().to(torch.bfloat16)
    for name, parameter in stock.named_parameters():
        if name.endswith(".linear_attn.A_log") or name.endswith(
            ".linear_attn.norm.weight"
        ):
            parameter.data = parameter.data.float()

    set_je_tp(1, 0)
    native = Qwen3_5HybridForConditionalGeneration(config).eval()
    load_state_dict_strict(native, stock.state_dict(), config=config)
    native.bind_runtime_state(
        torch.zeros(3, 1, 4, 8, 8, dtype=torch.float32),
        torch.zeros(3, 1, 64, 4, dtype=torch.bfloat16),
        torch.zeros(2, 1, 1, 8, 2, 8, dtype=torch.bfloat16),
    )
    input_ids = torch.tensor([[1, 5, 9, 13]])
    position_ids = torch.arange(4).view(1, 1, 4).expand(4, 1, 4)
    set_context(
        RunType.PREFILL,
        valid_lengths=torch.tensor([4]),
        state_slots=torch.tensor([0]),
        slot_mapping=torch.arange(4),
        position_ids=position_ids[:, 0],
    )

    with torch.inference_mode():
        stock_hidden = stock.model.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state
        native_hidden = native(input_ids[0], torch.arange(4)).unsqueeze(0)
        stock_logits = stock.lm_head(stock_hidden)
        native_logits = torch.nn.functional.linear(native_hidden, native.lm_head.weight)

    torch.testing.assert_close(native_hidden, stock_hidden, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(native_logits, stock_logits, rtol=5e-2, atol=5e-2)
    reset_context()
