from __future__ import annotations

import importlib.util
from itertools import pairwise

import pytest
import torch

from models.qwen3_5_dllm import fla_adapter
from models.qwen3_5_dllm.fla_adapter import (
    clean_chunk_backward,
    clean_chunk_forward,
    state_chunk_backward,
    state_chunk_forward,
)


OUTPUT_ATOL = 4e-2
OUTPUT_RTOL = 4e-2
GRAD_ATOL = 9e-2
GRAD_RTOL = 9e-2


def _missing_cuda_runtime() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if importlib.util.find_spec("triton") is None:
        return "Triton is unavailable"
    return None


pytestmark = pytest.mark.skipif(
    _missing_cuda_runtime() is not None,
    reason=_missing_cuda_runtime() or "",
)


@pytest.fixture(autouse=True)
def _force_reviewed_triton_path(monkeypatch):
    monkeypatch.setenv("FLA_FLASH_QLA", "0")
    monkeypatch.setenv("FLA_TILELANG", "0")
    monkeypatch.setenv("FLA_INTRACARD_CP", "0")


def _inputs(
    lengths=(80, 73),
    *,
    heads=2,
    value_heads=4,
    size=32,
    value_size=None,
):
    torch.manual_seed(810)
    total = sum(lengths)
    value_size = size if value_size is None else value_size
    query = torch.randn(
        1, total, heads, size, device="cuda", dtype=torch.bfloat16
    )
    key = torch.randn_like(query)
    value = torch.randn(
        1, total, value_heads, value_size, device="cuda", dtype=torch.bfloat16
    )
    log_decay = -torch.rand(
        1, total, value_heads, device="cuda", dtype=torch.float32
    )
    beta = torch.rand(
        1, total, value_heads, device="cuda", dtype=torch.bfloat16
    )
    offsets = [0]
    chunk_indices = []
    for document, length in enumerate(lengths):
        offsets.append(offsets[-1] + length)
        chunk_indices.extend(
            (document, local_chunk) for local_chunk in range((length + 63) // 64)
        )
    cu_seqlens = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    chunk_indices = torch.tensor(
        chunk_indices, device="cuda", dtype=torch.int32
    ).reshape(-1, 2)
    chunk_cu_seqlens = [0]
    for length in lengths:
        chunk_cu_seqlens.append(chunk_cu_seqlens[-1] + (length + 63) // 64)
    chunk_cu_seqlens = torch.tensor(
        chunk_cu_seqlens, device="cuda", dtype=torch.int32
    )
    initial_state = torch.randn(
        len(lengths),
        value_heads,
        size,
        value_size,
        device="cuda",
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


def _trainable(inputs):
    return tuple(
        tensor.detach().clone().requires_grad_(index not in (5, 6, 7))
        for index, tensor in enumerate(inputs)
    )


def _eager_clean(inputs):
    query, key, value, log_decay, beta, cu_seqlens, _, _, initial_state = inputs
    query = query * torch.rsqrt(
        torch.sum(query * query, dim=-1, keepdim=True) + 1e-6
    )
    key = key * torch.rsqrt(
        torch.sum(key * key, dim=-1, keepdim=True) + 1e-6
    )
    groups = value.shape[2] // query.shape[2]
    query = query.repeat_interleave(groups, dim=2).float()
    key = key.repeat_interleave(groups, dim=2).float()
    scale = key.shape[-1] ** -0.5
    outputs = []
    states = []
    final_states = []
    offsets = cu_seqlens.tolist()

    for document, (start, end) in enumerate(pairwise(offsets)):
        state = initial_state[document]
        for local_index, token in enumerate(range(start, end)):
            if local_index % 64 == 0:
                states.append(state.to(value.dtype))
            state = state * log_decay[0, token].exp()[..., None, None]
            memory = torch.einsum("hkv,hk->hv", state, key[0, token])
            delta = (value[0, token].float() - memory) * beta[
                0, token
            ].float()[..., None]
            state = state + torch.einsum("hk,hv->hkv", key[0, token], delta)
            outputs.append(
                torch.einsum("hk,hkv->hv", query[0, token] * scale, state)
            )
        final_states.append(state)

    return (
        torch.stack(outputs).unsqueeze(0).to(value.dtype),
        torch.stack(states).unsqueeze(0),
        torch.stack(final_states),
    )


def _assert_close(actual, expected, *, output=False):
    torch.testing.assert_close(
        actual,
        expected,
        atol=OUTPUT_ATOL if output else GRAD_ATOL,
        rtol=OUTPUT_RTOL if output else GRAD_RTOL,
    )


def test_zero_injection_matches_public_fla_forward_and_nonuniform_vjp():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    public_inputs = _trainable(_inputs())
    adapter_inputs = _trainable(_inputs())
    torch.manual_seed(811)
    output_gradient = torch.randn_like(public_inputs[2])

    public_output, _ = chunk_gated_delta_rule(
        q=public_inputs[0],
        k=public_inputs[1],
        v=public_inputs[2],
        g=public_inputs[3],
        beta=public_inputs[4],
        initial_state=public_inputs[8],
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=public_inputs[5],
        cu_seqlens_cpu=public_inputs[5].cpu(),
        chunk_size=64,
    )
    public_output.backward(output_gradient)

    context = clean_chunk_forward(*adapter_inputs)
    gradients = clean_chunk_backward(
        context,
        output_gradient,
        torch.zeros_like(context.states),
    )

    _assert_close(context.output, public_output, output=True)
    for actual, expected in zip(
        gradients.as_tuple(),
        (
            public_inputs[0].grad,
            public_inputs[1].grad,
            public_inputs[2].grad,
            public_inputs[3].grad,
            public_inputs[4].grad,
            public_inputs[8].grad,
        ),
        strict=True,
    ):
        _assert_close(actual, expected)


def test_nonzero_state_injection_matches_independent_eager_oracle_and_resets():
    actual_inputs = _trainable(_inputs())
    oracle_inputs = _trainable(_inputs())
    context = clean_chunk_forward(*actual_inputs)
    torch.manual_seed(812)
    state_injections = torch.randn_like(context.states)
    output_gradient = torch.zeros_like(context.output)

    actual = clean_chunk_backward(
        context,
        output_gradient,
        state_injections,
    )
    _, oracle_states, _ = _eager_clean(oracle_inputs)
    torch.autograd.backward(oracle_states, state_injections)

    actual_gradients = actual.as_tuple()
    assert oracle_inputs[0].grad is None
    assert torch.equal(actual_gradients[0], torch.zeros_like(actual_gradients[0]))
    for actual_gradient, oracle_tensor in zip(
        actual_gradients[1:],
        (*oracle_inputs[1:5], oracle_inputs[8]),
        strict=True,
    ):
        assert oracle_tensor.grad is not None
        _assert_close(actual_gradient, oracle_tensor.grad)

    second_document_only = torch.zeros_like(state_injections)
    second_document_only[:, 2:] = state_injections[:, 2:]
    isolated = clean_chunk_backward(
        context,
        output_gradient,
        second_document_only,
    )
    first_document_end = int(actual_inputs[5][1])
    for gradient in isolated.as_tuple()[:5]:
        assert torch.count_nonzero(gradient[:, :first_document_end]) == 0
    assert torch.count_nonzero(isolated.initial_state[0]) == 0


def test_fp32_boundary_injection_survives_strong_decay_with_distinct_kv_sizes():
    inputs = list(
        _inputs(
            lengths=(65,),
            heads=1,
            value_heads=1,
            size=16,
            value_size=24,
        )
    )
    inputs[3].fill_(-1.0 / 16.0)
    inputs[4].zero_()
    inputs[8].zero_()
    context = clean_chunk_forward(*inputs)
    state_injections = torch.zeros_like(context.states, dtype=torch.float32)
    state_injections[:, 1].fill_(256.5)

    gradients = clean_chunk_backward(
        context,
        torch.zeros_like(context.output),
        state_injections,
    )

    expected = torch.full_like(
        gradients.initial_state,
        256.5 * torch.exp(torch.tensor(-4.0)).item(),
    )
    torch.testing.assert_close(
        gradients.initial_state,
        expected,
        atol=2e-4,
        rtol=2e-4,
    )
    assert gradients.initial_state.shape == (1, 1, 16, 24)


def test_chunk_start_injection_flows_only_before_that_boundary():
    inputs = _trainable(_inputs(lengths=(70, 70)))
    context = clean_chunk_forward(*inputs)
    output_gradient = torch.zeros_like(context.output)
    injections = torch.zeros_like(context.states)
    torch.manual_seed(814)
    injections[:, 1] = torch.randn_like(injections[:, 1])

    gradients = clean_chunk_backward(context, output_gradient, injections)

    assert torch.count_nonzero(gradients.query) == 0
    for gradient in (
        gradients.key,
        gradients.value,
        gradients.log_decay,
        gradients.beta,
    ):
        assert torch.count_nonzero(gradient[:, :64]) > 0
        assert torch.count_nonzero(gradient[:, 64:]) == 0
    assert torch.count_nonzero(gradients.initial_state[0]) > 0
    assert torch.count_nonzero(gradients.initial_state[1]) == 0

    initial_only = torch.zeros_like(context.states)
    initial_only[:, 0] = torch.randn_like(initial_only[:, 0])
    initial_gradients = clean_chunk_backward(
        context,
        output_gradient,
        initial_only,
    )
    for gradient in initial_gradients.as_tuple()[:5]:
        assert torch.count_nonzero(gradient) == 0
    torch.testing.assert_close(
        initial_gradients.initial_state[0],
        initial_only[0, 0].float(),
    )
    assert torch.count_nonzero(initial_gradients.initial_state[1]) == 0


def test_gva_shared_qk_gradients_match_explicit_repeat_oracle():
    actual_inputs = _trainable(_inputs(lengths=(70,), heads=2, value_heads=4))
    oracle_inputs = _trainable(_inputs(lengths=(70,), heads=2, value_heads=4))
    context = clean_chunk_forward(*actual_inputs)
    torch.manual_seed(813)
    output_gradient = torch.randn_like(context.output)
    state_injections = torch.randn_like(context.states)

    actual = clean_chunk_backward(context, output_gradient, state_injections)
    oracle_output, oracle_states, _ = _eager_clean(oracle_inputs)
    torch.autograd.backward(
        (oracle_output, oracle_states),
        (output_gradient, state_injections),
    )

    assert actual.query.shape[2] == 2
    assert actual.key.shape[2] == 2
    _assert_close(actual.query, oracle_inputs[0].grad)
    _assert_close(actual.key, oracle_inputs[1].grad)


def test_qwen35_production_topology_matches_public_fla_forward_and_vjp():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    public_inputs = _trainable(
        _inputs(
            lengths=(3,),
            heads=16,
            value_heads=32,
            size=128,
        )
    )
    adapter_inputs = _trainable(
        _inputs(
            lengths=(3,),
            heads=16,
            value_heads=32,
            size=128,
        )
    )
    torch.manual_seed(815)
    output_gradient = torch.randn_like(public_inputs[2])

    public_output, _ = chunk_gated_delta_rule(
        q=public_inputs[0],
        k=public_inputs[1],
        v=public_inputs[2],
        g=public_inputs[3],
        beta=public_inputs[4],
        initial_state=public_inputs[8],
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=public_inputs[5],
        cu_seqlens_cpu=public_inputs[5].cpu(),
        chunk_size=64,
    )
    public_output.backward(output_gradient)

    context = clean_chunk_forward(*adapter_inputs)
    gradients = clean_chunk_backward(
        context,
        output_gradient,
        torch.zeros_like(context.states),
    )

    _assert_close(context.output, public_output, output=True)
    for actual, expected in zip(
        gradients.as_tuple(),
        (
            public_inputs[0].grad,
            public_inputs[1].grad,
            public_inputs[2].grad,
            public_inputs[3].grad,
            public_inputs[4].grad,
            public_inputs[8].grad,
        ),
        strict=True,
    ):
        _assert_close(actual, expected)
    assert context.output.shape == (1, 3, 32, 128)
    assert context.states.shape == (1, 1, 32, 128, 128)
    assert gradients.query.shape == (1, 3, 16, 128)
    assert gradients.key.shape == (1, 3, 16, 128)


def test_qwen35_production_topology_preserves_direction_and_exact_64_reset():
    inputs = _trainable(
        _inputs(
            lengths=(64, 65),
            heads=16,
            value_heads=32,
            size=128,
        )
    )
    context = clean_chunk_forward(*inputs)
    assert inputs[5].tolist() == [0, 64, 129]
    assert inputs[6].tolist() == [[0, 0], [1, 0], [1, 1]]

    injections = torch.zeros_like(context.states)
    torch.manual_seed(816)
    injections[:, 2] = torch.randn_like(injections[:, 2])
    gradients = clean_chunk_backward(
        context,
        torch.zeros_like(context.output),
        injections,
    )

    assert torch.count_nonzero(gradients.query) == 0
    for gradient in (
        gradients.key,
        gradients.value,
        gradients.log_decay,
        gradients.beta,
    ):
        assert torch.count_nonzero(gradient[:, :64]) == 0
        assert torch.count_nonzero(gradient[:, 64:128]) > 0
        assert torch.count_nonzero(gradient[:, 128:]) == 0
    assert torch.count_nonzero(gradients.initial_state[0]) == 0
    assert torch.count_nonzero(gradients.initial_state[1]) > 0


def test_state_only_final_state_and_vjp_match_public_fla():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    public_inputs = _trainable(_inputs(lengths=(70, 65)))
    adapter_inputs = _trainable(_inputs(lengths=(70, 65)))
    torch.manual_seed(817)

    _, public_final_state = chunk_gated_delta_rule(
        q=public_inputs[0],
        k=public_inputs[1],
        v=public_inputs[2],
        g=public_inputs[3],
        beta=public_inputs[4],
        initial_state=public_inputs[8],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=public_inputs[5],
        cu_seqlens_cpu=public_inputs[5].cpu(),
        chunk_size=64,
    )
    final_state_gradient = torch.randn_like(public_final_state)
    public_final_state.backward(final_state_gradient)

    context = state_chunk_forward(
        adapter_inputs[1],
        adapter_inputs[2],
        adapter_inputs[3],
        adapter_inputs[4],
        adapter_inputs[8],
        adapter_inputs[5],
        adapter_inputs[6],
        adapter_inputs[7],
    )
    gradients = state_chunk_backward(context, final_state_gradient)

    _assert_close(context.final_state, public_final_state)
    for actual, expected in zip(
        gradients.as_tuple(),
        (
            public_inputs[1].grad,
            public_inputs[2].grad,
            public_inputs[3].grad,
            public_inputs[4].grad,
            public_inputs[8].grad,
        ),
        strict=True,
    ):
        _assert_close(actual, expected)


def test_combined_final_and_chunk_start_vjps_preserve_direction_and_reset():
    actual_inputs = _trainable(_inputs(lengths=(64, 65)))
    oracle_inputs = _trainable(_inputs(lengths=(64, 65)))
    context = state_chunk_forward(
        actual_inputs[1],
        actual_inputs[2],
        actual_inputs[3],
        actual_inputs[4],
        actual_inputs[8],
        actual_inputs[5],
        actual_inputs[6],
        actual_inputs[7],
    )
    torch.manual_seed(818)
    final_state_gradient = torch.zeros_like(context.final_state)
    final_state_gradient[1] = torch.randn_like(final_state_gradient[1])
    state_injections = torch.zeros_like(context.states)
    state_injections[:, 2] = torch.randn_like(state_injections[:, 2])

    combined = fla_adapter._state_chunk_backward_with_injections(
        context,
        final_state_gradient,
        state_injections,
    )
    _, oracle_states, oracle_final_state = _eager_clean(oracle_inputs)
    torch.autograd.backward(
        (oracle_states, oracle_final_state),
        (state_injections, final_state_gradient),
    )
    for actual, expected in zip(
        combined.as_tuple(),
        (
            oracle_inputs[1].grad,
            oracle_inputs[2].grad,
            oracle_inputs[3].grad,
            oracle_inputs[4].grad,
            oracle_inputs[8].grad,
        ),
        strict=True,
    ):
        _assert_close(actual, expected)

    final_only = state_chunk_backward(context, final_state_gradient)
    injection_only = tuple(
        combined_gradient - final_gradient
        for combined_gradient, final_gradient in zip(
            combined.as_tuple(),
            final_only.as_tuple(),
            strict=True,
        )
    )
    for gradient in injection_only[:4]:
        assert torch.count_nonzero(gradient[:, :64]) == 0
        assert torch.count_nonzero(gradient[:, 64:128]) > 0
        assert torch.count_nonzero(gradient[:, 128:]) == 0
    assert torch.count_nonzero(injection_only[4][0]) == 0
    assert torch.count_nonzero(injection_only[4][1]) > 0
