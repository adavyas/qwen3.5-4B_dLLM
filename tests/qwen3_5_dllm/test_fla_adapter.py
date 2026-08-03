from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import json
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.qwen3_5_dllm import fla_adapter
from models.qwen3_5_dllm.backends import LinearAttentionCapabilityError
from models.qwen3_5_dllm.fla_adapter import (
    CleanChunkContext,
    FLA_REVISION,
    StateChunkContext,
    StateChunkGradients,
    clean_chunk_backward,
    clean_chunk_forward,
    query_l2norm_backward,
    query_l2norm_forward,
    require_pinned_fla,
    state_chunk_backward,
    state_chunk_forward,
    validate_clean_chunk_inputs,
    validate_fla_direct_url,
    validate_triton_runtime,
)


def _inputs(*, q_heads: int = 2, value_heads: int = 4, size: int = 8):
    query = torch.randn(1, 3, q_heads, size, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn(1, 3, value_heads, size, dtype=torch.bfloat16)
    log_decay = torch.randn(1, 3, value_heads, dtype=torch.float32)
    beta = torch.rand(1, 3, value_heads, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 3], dtype=torch.int32)
    chunk_indices = torch.tensor([[0, 0]], dtype=torch.int32)
    chunk_cu_seqlens = torch.tensor([0, 1], dtype=torch.int32)
    initial_state = torch.zeros(
        1,
        value_heads,
        size,
        size,
        dtype=torch.float32,
    )
    return (
        query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    )


def test_modules_import_without_fla_or_triton(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "fla" or name.startswith("fla.") or name == "triton":
            raise AssertionError(f"optional dependency imported eagerly: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    importlib.reload(fla_adapter)
    chunk_state = importlib.import_module("models.qwen3_5_dllm.kernels.chunk_state")
    importlib.reload(chunk_state)


def test_accepts_exact_pinned_fla_direct_url():
    direct_url = json.dumps(
        {
            "url": "https://github.com/fla-org/flash-linear-attention.git",
            "vcs_info": {"commit_id": FLA_REVISION, "vcs": "git"},
        }
    )

    assert validate_fla_direct_url(direct_url) == FLA_REVISION


@pytest.mark.parametrize(
    "direct_url",
    [
        None,
        "{}",
        json.dumps({"vcs_info": {"commit_id": "deadbeef"}}),
        json.dumps(
            {
                "url": "https://github.com/fla-org/flash-linear-attention.git",
                "vcs_info": {"commit_id": FLA_REVISION, "vcs": "hg"},
            }
        ),
        json.dumps(
            {
                "url": (
                    "https://example.com/github.com/fla-org/"
                    "flash-linear-attention.git"
                ),
                "vcs_info": {"commit_id": FLA_REVISION, "vcs": "git"},
            }
        ),
        json.dumps(
            {
                "url": (
                    "https://github.com/fla-org/"
                    "flash-linear-attention-evil.git"
                ),
                "vcs_info": {"commit_id": FLA_REVISION, "vcs": "git"},
            }
        ),
        "not-json",
    ],
)
def test_rejects_missing_or_wrong_fla_provenance(direct_url):
    with pytest.raises(LinearAttentionCapabilityError, match="FLA revision"):
        validate_fla_direct_url(direct_url)


def test_require_pinned_fla_rejects_missing_distribution(monkeypatch):
    def missing_distribution(_name):
        raise fla_adapter.metadata.PackageNotFoundError(
            "flash-linear-attention"
        )

    monkeypatch.setattr(
        fla_adapter.metadata,
        "distribution",
        missing_distribution,
    )

    with pytest.raises(LinearAttentionCapabilityError, match="not installed"):
        require_pinned_fla()


@pytest.mark.parametrize(
    "direct_url",
    [
        None,
        "not-json",
        json.dumps(
            {
                "url": "https://github.com/fla-org/flash-linear-attention.git",
                "vcs_info": {"commit_id": "deadbeef", "vcs": "git"},
            }
        ),
    ],
)
def test_require_pinned_fla_rejects_unverified_distribution(
    monkeypatch,
    direct_url,
):
    distribution = SimpleNamespace(read_text=lambda _path: direct_url)
    monkeypatch.setattr(
        fla_adapter.metadata,
        "distribution",
        lambda _name: distribution,
    )

    with pytest.raises(LinearAttentionCapabilityError, match="FLA revision"):
        require_pinned_fla()


def test_require_pinned_fla_accepts_exact_distribution(monkeypatch):
    direct_url = json.dumps(
        {
            "url": "https://github.com/fla-org/flash-linear-attention.git",
            "vcs_info": {"commit_id": FLA_REVISION, "vcs": "git"},
        }
    )
    requested_paths = []

    def read_text(path):
        requested_paths.append(path)
        return direct_url

    distribution = SimpleNamespace(read_text=read_text)
    monkeypatch.setattr(
        fla_adapter.metadata,
        "distribution",
        lambda _name: distribution,
    )

    require_pinned_fla()

    assert requested_paths == ["direct_url.json"]


@pytest.mark.parametrize("version", ["3.4.0", "3.5.1", "3.7.0"])
def test_rejects_known_bad_hopper_triton_versions(version):
    with pytest.raises(LinearAttentionCapabilityError, match="incorrect gradients"):
        validate_triton_runtime(device_capability=(9, 0), triton_version=version)


@pytest.mark.parametrize(
    ("device_capability", "version"),
    [((8, 0), "3.2.0"), ((9, 0), "2.3.1")],
)
def test_rejects_triton_below_supported_floor(device_capability, version):
    with pytest.raises(LinearAttentionCapabilityError, match="at least 3.3"):
        validate_triton_runtime(
            device_capability=device_capability,
            triton_version=version,
        )


@pytest.mark.parametrize(
    ("device_capability", "version"),
    [((9, 0), "3.3.0"), ((9, 0), "3.7.1"), ((8, 0), "3.5.1")],
)
def test_accepts_triton_outside_known_bad_hopper_range(device_capability, version):
    validate_triton_runtime(
        device_capability=device_capability,
        triton_version=version,
    )


def test_requirements_select_resolver_coherent_safe_hopper_lane():
    requirements = (Path(__file__).parents[2] / "requirements.txt").read_text()

    assert "torch>=2.7,<2.8" in requirements
    assert "triton>=3.3,<3.4" in requirements


def test_rejects_cpu_execution_even_for_qwen35_gva_topology():
    inputs = _inputs(q_heads=16, value_heads=32, size=128)

    with pytest.raises(LinearAttentionCapabilityError, match="requires CUDA"):
        validate_clean_chunk_inputs(*inputs)


@pytest.mark.parametrize("value_heads", [0, 2])
def test_rejects_fewer_value_heads_than_query_heads(value_heads):
    inputs = _inputs(q_heads=4, value_heads=value_heads)

    with pytest.raises(ValueError, match="at least as many"):
        validate_clean_chunk_inputs(*inputs)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        (0, torch.zeros(2, 3, 2, 8, dtype=torch.bfloat16), "physical batch"),
        (2, torch.zeros(1, 3, 3, 8, dtype=torch.bfloat16), "divisible"),
        (2, torch.zeros(1, 3, 4, 8, dtype=torch.float32), "BF16"),
        (6, torch.zeros(1, 3, dtype=torch.int32), "chunk_indices"),
        (7, torch.zeros(1, dtype=torch.int32), "chunk offsets"),
    ],
)
def test_rejects_invalid_clean_chunk_shapes(field, replacement, message):
    inputs = list(_inputs())
    inputs[field] = replacement

    with pytest.raises(ValueError, match=message):
        validate_clean_chunk_inputs(*inputs)


def test_forward_preserves_gva_qk_storage_and_schedule_metadata(monkeypatch):
    (
        query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    ) = _inputs()
    calls: list[str] = []

    def l2norm_fwd(tensor, *, eps, output_dtype):
        assert eps == 1e-6
        assert output_dtype is None
        calls.append("l2norm")
        return tensor, torch.ones(tensor.shape[:-1], dtype=torch.float32)

    def chunk_local_cumsum(tensor, **kwargs):
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        calls.append("cumsum")
        return tensor

    def chunk_gated_delta_rule_fwd_intra(*, k, v, g, beta, **kwargs):
        assert k.data_ptr() == key.data_ptr()
        assert k.shape[2] == 2
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        calls.append("wy")
        w = k.new_zeros(1, 3, 4, 8)
        a = k.new_zeros(1, 3, 4, 64)
        return w, v, a

    def forward_chunk_states(*, k, u, **kwargs):
        assert k.data_ptr() == key.data_ptr()
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        assert kwargs["chunk_cu_seqlens"] is chunk_cu_seqlens
        materialized_initial_state = kwargs["initial_state"]
        assert materialized_initial_state.dtype == torch.float32
        assert materialized_initial_state.shape == (1, 4, 8, 8)
        assert torch.count_nonzero(materialized_initial_state) == 0
        calls.append("states")
        states = k.new_zeros(1, 1, 4, 8, 8)
        return states, u, None

    def chunk_fwd_o(*, q, v, **kwargs):
        assert q.data_ptr() == query.data_ptr()
        assert q.shape[2] == 2
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        calls.append("output")
        return v

    operations = SimpleNamespace(
        RCP_LN2=1.4426950408889634,
        l2norm_fwd=l2norm_fwd,
        chunk_local_cumsum=chunk_local_cumsum,
        chunk_gated_delta_rule_fwd_intra=chunk_gated_delta_rule_fwd_intra,
        chunk_fwd_o=chunk_fwd_o,
    )
    monkeypatch.setattr(fla_adapter, "_load_fla_operations", lambda _device: operations)
    monkeypatch.setattr(fla_adapter, "forward_chunk_states", forward_chunk_states)
    monkeypatch.setattr(fla_adapter, "validate_clean_chunk_inputs", lambda *args: None)

    context = clean_chunk_forward(
        query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
    )

    assert calls == ["l2norm", "l2norm", "cumsum", "wy", "states", "output"]
    assert context.q.shape == query.shape
    assert context.k.shape == key.shape
    assert context.chunk_indices is chunk_indices
    assert context.chunk_cu_seqlens is chunk_cu_seqlens
    assert context.cu_seqlens is cu_seqlens
    assert context.initial_state.dtype == torch.float32
    assert torch.count_nonzero(context.initial_state) == 0
    with pytest.raises((AttributeError, FrozenInstanceError)):
        context.chunk_indices = torch.empty_like(chunk_indices)


def test_backward_preserves_schedule_metadata_and_fp32_state_injections(
    monkeypatch,
):
    (
        query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    ) = _inputs()
    states = torch.zeros(1, 1, 4, 8, 8, dtype=torch.bfloat16)
    context = CleanChunkContext(
        output=value,
        states=states,
        q=query,
        q_rstd=torch.ones(query.shape[:-1], dtype=torch.float32),
        k=key,
        k_rstd=torch.ones(key.shape[:-1], dtype=torch.float32),
        v=value,
        cumulative_g=log_decay,
        beta=beta,
        wy_a=torch.zeros(1, 3, 4, 64, dtype=torch.bfloat16),
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
    )

    def assert_schedule(kwargs, *, includes_prefix=False):
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        if includes_prefix:
            assert kwargs["chunk_cu_seqlens"] is chunk_cu_seqlens

    def recompute_w_u_fwd(**kwargs):
        assert_schedule(kwargs)
        return torch.zeros(1, 3, 4, 8), value

    def chunk_bwd_dv_local(**kwargs):
        assert_schedule(kwargs)
        return torch.zeros_like(value)

    def chunk_bwd_dqkwg(**kwargs):
        assert_schedule(kwargs)
        return (
            torch.zeros_like(query),
            torch.zeros_like(key),
            torch.zeros(1, 3, 4, 8),
            torch.zeros_like(log_decay),
        )

    def prepare_wy_repr_bwd(**kwargs):
        assert_schedule(kwargs)
        return (
            torch.zeros_like(key),
            torch.zeros_like(value),
            torch.zeros_like(beta),
            torch.zeros_like(log_decay),
        )

    def chunk_local_cumsum(tensor, **kwargs):
        assert_schedule(kwargs)
        return tensor

    def l2norm_bwd(_tensor, _rstd, gradient, *, eps):
        assert eps == 1e-6
        return gradient

    def forward_chunk_states(**kwargs):
        assert_schedule(kwargs, includes_prefix=True)
        assert not kwargs["output_final_state"]
        return states, kwargs["u"], None

    state_injections = torch.randn_like(states, dtype=torch.float32)

    def injected_chunk_state_backward(**kwargs):
        assert_schedule(kwargs, includes_prefix=True)
        assert torch.count_nonzero(kwargs["final_state_gradient"]) == 0
        assert kwargs["state_injections"] is state_injections
        assert kwargs["state_injections"].dtype == torch.float32
        return states, torch.zeros_like(initial_state), kwargs["dv"]

    operations = SimpleNamespace(
        recompute_w_u_fwd=recompute_w_u_fwd,
        chunk_bwd_dv_local=chunk_bwd_dv_local,
        chunk_bwd_dqkwg=chunk_bwd_dqkwg,
        prepare_wy_repr_bwd=prepare_wy_repr_bwd,
        chunk_local_cumsum=chunk_local_cumsum,
        l2norm_bwd=l2norm_bwd,
    )
    monkeypatch.setattr(fla_adapter, "_load_fla_operations", lambda _device: operations)
    monkeypatch.setattr(fla_adapter, "forward_chunk_states", forward_chunk_states)
    monkeypatch.setattr(
        fla_adapter,
        "injected_chunk_state_backward",
        injected_chunk_state_backward,
    )

    clean_chunk_backward(context, torch.zeros_like(value), state_injections)


def test_state_forward_returns_frozen_tensor_only_context(monkeypatch):
    (
        _query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    ) = _inputs()
    states = torch.zeros(1, 1, 4, 8, 8, dtype=torch.bfloat16)
    final_state = torch.zeros(1, 4, 8, 8, dtype=torch.float32)
    calls = []

    def l2norm_fwd(tensor, *, eps, output_dtype):
        assert tensor is key
        assert eps == 1e-6
        assert output_dtype is None
        calls.append("l2norm")
        return tensor, torch.ones(tensor.shape[:-1], dtype=torch.float32)

    def chunk_local_cumsum(tensor, **kwargs):
        assert tensor is log_decay
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        calls.append("cumsum")
        return tensor

    def chunk_gated_delta_rule_fwd_intra(**kwargs):
        assert kwargs["k"] is key
        assert kwargs["v"] is value
        assert kwargs["beta"] is beta
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        calls.append("wy")
        return torch.zeros(1, 3, 4, 8), value, torch.zeros(1, 3, 4, 64)

    def forward_chunk_states(**kwargs):
        assert kwargs["output_final_state"]
        assert kwargs["initial_state"] is initial_state
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        assert kwargs["chunk_cu_seqlens"] is chunk_cu_seqlens
        calls.append("states")
        return states, kwargs["u"], final_state

    operations = SimpleNamespace(
        RCP_LN2=1.4426950408889634,
        l2norm_fwd=l2norm_fwd,
        chunk_local_cumsum=chunk_local_cumsum,
        chunk_gated_delta_rule_fwd_intra=chunk_gated_delta_rule_fwd_intra,
    )
    monkeypatch.setattr(fla_adapter, "_load_fla_operations", lambda _device: operations)
    monkeypatch.setattr(fla_adapter, "forward_chunk_states", forward_chunk_states)
    monkeypatch.setattr(fla_adapter, "validate_clean_chunk_inputs", lambda *args: None)

    context = state_chunk_forward(
        key,
        value,
        log_decay,
        beta,
        initial_state,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
    )

    assert calls == ["l2norm", "cumsum", "wy", "states"]
    assert context.final_state is final_state
    assert context.states is states
    assert all(
        isinstance(getattr(context, field.name), torch.Tensor)
        for field in fields(StateChunkContext)
    )
    with pytest.raises((AttributeError, FrozenInstanceError)):
        context.final_state = torch.empty_like(final_state)


def test_query_l2norm_pair_uses_reviewed_eps_and_contiguous_tensors(monkeypatch):
    query = _inputs()[0]
    normalized = query.clone()
    rstd = torch.ones(query.shape[:-1], dtype=torch.float32)
    normalized_gradient = torch.randn_like(query)
    raw_gradient = torch.zeros_like(query)
    calls = []

    def l2norm_fwd(tensor, *, eps, output_dtype):
        assert tensor is query
        assert eps == 1e-6
        assert output_dtype is None
        calls.append("forward")
        return normalized, rstd

    def l2norm_bwd(tensor, inverse_rms, gradient, *, eps):
        assert tensor is normalized
        assert inverse_rms is rstd
        assert gradient is normalized_gradient
        assert eps == 1e-6
        calls.append("backward")
        return raw_gradient

    operations = SimpleNamespace(
        l2norm_fwd=l2norm_fwd,
        l2norm_bwd=l2norm_bwd,
    )
    monkeypatch.setattr(fla_adapter, "_load_fla_operations", lambda _device: operations)

    actual_normalized, actual_rstd = query_l2norm_forward(query)
    actual_gradient = query_l2norm_backward(
        actual_normalized,
        actual_rstd,
        normalized_gradient,
    )

    assert actual_normalized is normalized
    assert actual_rstd is rstd
    assert actual_gradient is raw_gradient
    assert calls == ["forward", "backward"]


def test_query_l2norm_pair_rejects_noncontiguous_tensors(monkeypatch):
    query = _inputs()[0]
    storage = torch.zeros(
        *query.shape[:-1],
        query.shape[-1] * 2,
        dtype=query.dtype,
    )
    strided = storage[..., ::2]
    assert strided.shape == query.shape
    assert not strided.is_contiguous()
    monkeypatch.setattr(
        fla_adapter,
        "_load_fla_operations",
        lambda _device: pytest.fail("kernel loading must not be reached"),
    )

    with pytest.raises(ValueError, match="query must be contiguous"):
        query_l2norm_forward(strided)

    normalized = query.clone()
    rstd = torch.ones(query.shape[:-1], dtype=torch.float32)
    with pytest.raises(ValueError, match="gradient must be contiguous"):
        query_l2norm_backward(normalized, rstd, strided)


def test_state_forward_requires_concrete_initial_state():
    inputs = _inputs()

    with pytest.raises(ValueError, match="initial_state is required"):
        state_chunk_forward(
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            None,
            inputs[5],
            inputs[6],
            inputs[7],
        )


def test_state_backward_uses_zero_direct_loss_and_concrete_final_vjp(monkeypatch):
    (
        _query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    ) = _inputs()
    states = torch.zeros(1, 1, 4, 8, 8, dtype=torch.bfloat16)
    final_state = torch.zeros(1, 4, 8, 8, dtype=torch.float32)
    final_state_gradient = torch.randn_like(final_state)
    context = StateChunkContext(
        states=states,
        final_state=final_state,
        k=key,
        k_rstd=torch.ones(key.shape[:-1], dtype=torch.float32),
        v=value,
        cumulative_g=log_decay,
        beta=beta,
        wy_a=torch.zeros(1, 3, 4, 64, dtype=torch.bfloat16),
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
    )
    discarded_query_gradient = torch.zeros_like(key)
    calls = []

    def assert_schedule(kwargs, *, includes_prefix=False):
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is chunk_indices
        if includes_prefix:
            assert kwargs["chunk_cu_seqlens"] is chunk_cu_seqlens

    def recompute_w_u_fwd(**kwargs):
        assert_schedule(kwargs)
        calls.append("wy-forward")
        return torch.zeros(1, 3, 4, 8), value

    def forward_chunk_states(**kwargs):
        assert_schedule(kwargs, includes_prefix=True)
        assert not kwargs["output_final_state"]
        calls.append("states")
        return states, kwargs["u"], None

    def injected_chunk_state_backward(**kwargs):
        assert_schedule(kwargs, includes_prefix=True)
        assert kwargs["q"] is context.k
        assert kwargs["final_state_gradient"] is final_state_gradient
        assert torch.count_nonzero(kwargs["do"]) == 0
        assert torch.count_nonzero(kwargs["dv"]) == 0
        assert torch.count_nonzero(kwargs["state_injections"]) == 0
        calls.append("state-backward")
        return states, torch.zeros_like(initial_state), kwargs["dv"]

    def chunk_bwd_dqkwg(**kwargs):
        assert_schedule(kwargs)
        assert kwargs["q"] is context.k
        assert torch.count_nonzero(kwargs["do"]) == 0
        calls.append("transition-backward")
        return (
            discarded_query_gradient,
            torch.zeros_like(key),
            torch.zeros(1, 3, 4, 8),
            torch.zeros_like(log_decay),
        )

    def prepare_wy_repr_bwd(**kwargs):
        assert_schedule(kwargs)
        calls.append("wy-backward")
        return (
            torch.zeros_like(key),
            torch.zeros_like(value),
            torch.zeros_like(beta),
            torch.zeros_like(log_decay),
        )

    def chunk_local_cumsum(tensor, **kwargs):
        assert_schedule(kwargs)
        calls.append("cumsum-backward")
        return tensor

    def l2norm_bwd(_tensor, _rstd, gradient, *, eps):
        assert eps == 1e-6
        calls.append("l2norm-backward")
        return gradient

    operations = SimpleNamespace(
        recompute_w_u_fwd=recompute_w_u_fwd,
        chunk_bwd_dqkwg=chunk_bwd_dqkwg,
        prepare_wy_repr_bwd=prepare_wy_repr_bwd,
        chunk_local_cumsum=chunk_local_cumsum,
        l2norm_bwd=l2norm_bwd,
    )
    monkeypatch.setattr(fla_adapter, "_load_fla_operations", lambda _device: operations)
    monkeypatch.setattr(fla_adapter, "forward_chunk_states", forward_chunk_states)
    monkeypatch.setattr(
        fla_adapter,
        "injected_chunk_state_backward",
        injected_chunk_state_backward,
    )

    gradients = state_chunk_backward(context, final_state_gradient)

    assert calls == [
        "wy-forward",
        "states",
        "state-backward",
        "transition-backward",
        "wy-backward",
        "cumsum-backward",
        "l2norm-backward",
    ]
    assert torch.count_nonzero(discarded_query_gradient) == 0
    assert all(
        isinstance(getattr(gradients, field.name), torch.Tensor)
        for field in fields(StateChunkGradients)
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("shape", "final_state_gradient must match"),
        ("dtype", "final_state_gradient must use FP32"),
        ("strided", "final_state_gradient must be contiguous"),
    ],
)
def test_state_backward_rejects_invalid_final_state_gradient(failure, message):
    inputs = _inputs()
    final_state = torch.zeros(1, 4, 8, 8, dtype=torch.float32)
    context = StateChunkContext(
        states=torch.zeros(1, 1, 4, 8, 8, dtype=torch.bfloat16),
        final_state=final_state,
        k=inputs[1],
        k_rstd=torch.ones(inputs[1].shape[:-1], dtype=torch.float32),
        v=inputs[2],
        cumulative_g=inputs[3],
        beta=inputs[4],
        wy_a=torch.zeros(1, 3, 4, 64, dtype=torch.bfloat16),
        initial_state=inputs[8],
        cu_seqlens=inputs[5],
        chunk_indices=inputs[6],
        chunk_cu_seqlens=inputs[7],
    )
    if failure == "shape":
        gradient = torch.zeros(1, 4, 8, 7, dtype=torch.float32)
    elif failure == "dtype":
        gradient = torch.zeros_like(final_state, dtype=torch.bfloat16)
    else:
        storage = torch.zeros(1, 4, 8, 16, dtype=torch.float32)
        gradient = storage[..., ::2]
        assert gradient.shape == final_state.shape
        assert not gradient.is_contiguous()

    with pytest.raises(ValueError, match=message):
        state_chunk_backward(context, gradient)


@pytest.mark.parametrize(
    ("gradient_name", "failure", "message"),
    [
        ("output", "dtype", "output_gradient dtype"),
        ("states", "dtype", "state_injections must use BF16 or FP32"),
        ("output", "strided", "output_gradient must be contiguous"),
        ("states", "strided", "state_injections must be contiguous"),
    ],
)
def test_backward_rejects_unsafe_gradient_buffers(
    monkeypatch,
    gradient_name,
    failure,
    message,
):
    (
        query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    ) = _inputs()
    states = torch.zeros(1, 1, 4, 8, 8, dtype=torch.bfloat16)
    context = CleanChunkContext(
        output=value,
        states=states,
        q=query,
        q_rstd=torch.ones(query.shape[:-1], dtype=torch.float32),
        k=key,
        k_rstd=torch.ones(key.shape[:-1], dtype=torch.float32),
        v=value,
        cumulative_g=log_decay,
        beta=beta,
        wy_a=torch.zeros(1, 3, 4, 64, dtype=torch.bfloat16),
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
    )
    output_gradient = torch.zeros_like(context.output)
    state_injections = torch.zeros_like(context.states)
    target = output_gradient if gradient_name == "output" else state_injections
    if failure == "dtype":
        target = target.float() if gradient_name == "output" else target.double()
    else:
        storage = torch.zeros(
            *target.shape[:-1],
            target.shape[-1] * 2,
            dtype=target.dtype,
        )
        target = storage[..., ::2]
        assert target.shape == (
            output_gradient.shape
            if gradient_name == "output"
            else state_injections.shape
        )
        assert not target.is_contiguous()
    if gradient_name == "output":
        output_gradient = target
    else:
        state_injections = target

    monkeypatch.setattr(
        fla_adapter,
        "_load_fla_operations",
        lambda _device: pytest.fail("kernel loading must not be reached"),
    )

    with pytest.raises(ValueError, match=message):
        clean_chunk_backward(context, output_gradient, state_injections)


def test_adapter_source_has_no_qk_repeat_or_hot_path_metadata_preparation():
    source = inspect.getsource(fla_adapter)
    tree = ast.parse(source)
    forbidden_calls = {
        "prepare_chunk_indices",
        "prepare_chunk_offsets",
        "repeat",
        "repeat_interleave",
    }
    calls = {
        node.func.attr
        if isinstance(node.func, ast.Attribute)
        else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }

    assert forbidden_calls.isdisjoint(calls)


def test_every_imported_fla_operation_bypasses_backend_dispatch():
    tree = ast.parse(inspect.getsource(fla_adapter._load_fla_operations))
    expected = {
        "l2norm_fwd",
        "l2norm_bwd",
        "chunk_local_cumsum",
        "chunk_gated_delta_rule_fwd_intra",
        "chunk_fwd_o",
        "recompute_w_u_fwd",
        "chunk_bwd_dv_local",
        "chunk_bwd_dqkwg",
        "prepare_wy_repr_bwd",
    }
    unwrapped = {
        keyword.arg
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_FLAOperations"
        for keyword in node.keywords
        if isinstance(keyword.value, ast.Call)
        and isinstance(keyword.value.func, ast.Attribute)
        and isinstance(keyword.value.func.value, ast.Name)
        and keyword.value.func.value.id == "inspect"
        and keyword.value.func.attr == "unwrap"
        and len(keyword.value.args) == 1
        and isinstance(keyword.value.args[0], ast.Name)
        and keyword.value.args[0].id == keyword.arg
    }

    assert unwrapped == expected
