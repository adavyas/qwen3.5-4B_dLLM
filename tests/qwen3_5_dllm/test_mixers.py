import math

import pytest
import torch

from models.qwen3_5_dllm.mixers import (
    causal_shortconv_reference,
    flare_shortconv_reference,
    gated_delta_reference,
    gated_delta_step,
    read_gated_delta,
)


def _l2_normalize(tensor):
    return tensor * torch.rsqrt(torch.sum(tensor * tensor, dim=-1, keepdim=True) + 1e-6)


def _manual_gated_delta(
    initial_state,
    query,
    key,
    value,
    log_decay,
    beta,
    *,
    read_mode,
):
    query = _l2_normalize(query)
    key = _l2_normalize(key)
    batch_size, sequence_length, num_heads, key_size = query.shape
    value_size = value.shape[-1]
    if initial_state is None:
        state = torch.zeros(
            batch_size,
            num_heads,
            key_size,
            value_size,
            dtype=torch.float32,
            device=query.device,
        )
    else:
        state = initial_state.float()

    causal_outputs = []
    for token_index in range(sequence_length):
        token_key = key[:, token_index].float()
        token_value = value[:, token_index].float()
        token_decay = log_decay[:, token_index].float().exp()
        token_beta = beta[:, token_index].float()

        state = state * token_decay[..., None, None]
        memory_value = torch.einsum("bhkv,bhk->bhv", state, token_key)
        delta = (token_value - memory_value) * token_beta[..., None]
        state = state + torch.einsum("bhk,bhv->bhkv", token_key, delta)

        if read_mode == "causal":
            scaled_query = query[:, token_index].float() * key_size**-0.5
            causal_outputs.append(torch.einsum("bhk,bhkv->bhv", scaled_query, state))

    if read_mode == "causal":
        if causal_outputs:
            output = torch.stack(causal_outputs, dim=1)
        else:
            output = torch.empty(
                batch_size,
                0,
                num_heads,
                value_size,
                dtype=torch.float32,
                device=query.device,
            )
    else:
        scaled_query = query.float() * key_size**-0.5
        output = torch.einsum("bthk,bhkv->bthv", scaled_query, state)
    return output.to(query.dtype), state


def _gated_delta_inputs(*, dtype=torch.float64):
    torch.manual_seed(104)
    batch_size, sequence_length, num_heads, key_size, value_size = 2, 4, 2, 3, 2
    return {
        "initial_state": torch.randn(
            batch_size, num_heads, key_size, value_size, dtype=dtype
        ),
        "query": torch.randn(
            batch_size, sequence_length, num_heads, key_size, dtype=dtype
        ),
        "key": torch.randn(
            batch_size, sequence_length, num_heads, key_size, dtype=dtype
        ),
        "value": torch.randn(
            batch_size, sequence_length, num_heads, value_size, dtype=dtype
        ),
        "log_decay": -torch.rand(batch_size, sequence_length, num_heads, dtype=dtype),
        "beta": torch.rand(batch_size, sequence_length, num_heads, dtype=dtype),
    }


def test_gated_delta_step_and_read_match_the_exact_fp32_math():
    state = torch.tensor([[[[1.0, -2.0], [0.5, 3.0]]]], dtype=torch.float64)
    key = _l2_normalize(torch.tensor([[[2.0, -1.0]]], dtype=torch.float64))
    value = torch.tensor([[[0.25, 2.5]]], dtype=torch.float64)
    log_decay = torch.tensor([[-0.2]], dtype=torch.float64)
    beta = torch.tensor([[0.4]], dtype=torch.float64)

    decayed = state.float() * log_decay.float().exp()[..., None, None]
    memory_value = torch.einsum("bhkv,bhk->bhv", decayed, key.float())
    delta = (value.float() - memory_value) * beta.float()[..., None]
    expected_state = decayed + torch.einsum("bhk,bhv->bhkv", key.float(), delta)

    actual_state = gated_delta_step(state, key, value, log_decay, beta)

    assert actual_state.dtype == torch.float32
    torch.testing.assert_close(actual_state, expected_state)

    query = _l2_normalize(
        torch.tensor([[[[1.5, 0.5]], [[-2.0, 1.0]]]], dtype=torch.float64)
    )
    expected_read = torch.einsum(
        "bthk,bhkv->bthv", query.float() * math.sqrt(0.5), expected_state
    )

    actual_read = read_gated_delta(actual_state, query)

    assert actual_read.dtype == torch.float32
    torch.testing.assert_close(actual_read, expected_read)


def test_causal_gated_delta_matches_an_independent_token_loop():
    inputs = _gated_delta_inputs()
    expected_output, expected_state = _manual_gated_delta(**inputs, read_mode="causal")

    output, final_state = gated_delta_reference(**inputs, read_mode="causal")

    assert output.dtype == inputs["query"].dtype
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(final_state, expected_state)


def test_block_end_reads_every_query_from_one_independently_computed_final_state():
    inputs = _gated_delta_inputs()
    expected_output, expected_state = _manual_gated_delta(
        **inputs, read_mode="block_end"
    )

    output, final_state = gated_delta_reference(**inputs, read_mode="block_end")

    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(final_state, expected_state)


def test_causal_and_block_end_reads_differ_for_a_nontrivial_block():
    inputs = _gated_delta_inputs()

    causal_output, causal_state = gated_delta_reference(**inputs, read_mode="causal")
    block_output, block_state = gated_delta_reference(**inputs, read_mode="block_end")

    assert not torch.allclose(causal_output, block_output)
    torch.testing.assert_close(causal_state, block_state)


def test_query_and_key_direction_is_invariant_to_positive_rescaling():
    query = torch.tensor([[[[300.0, -400.0]]]], dtype=torch.float64)
    key = torch.tensor([[[[500.0, 1200.0]]]], dtype=torch.float64)
    value = torch.tensor([[[[2.0]]]], dtype=torch.float64)
    log_decay = torch.zeros(1, 1, 1, dtype=torch.float64)
    beta = torch.ones(1, 1, 1, dtype=torch.float64)

    output, final_state = gated_delta_reference(
        None,
        query,
        key,
        value,
        log_decay,
        beta,
        read_mode="causal",
    )
    scaled_output, scaled_state = gated_delta_reference(
        None,
        query * 7.0,
        key * 11.0,
        value,
        log_decay,
        beta,
        read_mode="causal",
    )

    torch.testing.assert_close(output, scaled_output, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(final_state, scaled_state, rtol=1e-7, atol=1e-7)


def test_normalization_matches_the_transformers_epsilon_aware_formula():
    query = torch.tensor([[[[1.0e-4, -2.0e-4]]]], dtype=torch.float64)
    key = torch.tensor([[[[3.0e-4, 1.0e-4]]]], dtype=torch.float64)
    value = torch.tensor([[[[2.0]]]], dtype=torch.float64)
    log_decay = torch.zeros(1, 1, 1, dtype=torch.float64)
    beta = torch.ones(1, 1, 1, dtype=torch.float64)

    normalized_query = query * torch.rsqrt(
        torch.sum(query * query, dim=-1, keepdim=True) + 1e-6
    )
    normalized_key = key * torch.rsqrt(
        torch.sum(key * key, dim=-1, keepdim=True) + 1e-6
    )
    expected_state = torch.einsum(
        "bthk,bthv->bhkv", normalized_key.float(), value.float()
    )
    expected_output = torch.einsum(
        "bthk,bhkv->bthv",
        normalized_query.float() * (query.shape[-1] ** -0.5),
        expected_state,
    ).to(query.dtype)

    output, final_state = gated_delta_reference(
        None,
        query,
        key,
        value,
        log_decay,
        beta,
        read_mode="causal",
    )

    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(final_state, expected_state)
    unit_normalized_output = (
        2.0
        * (query / query.norm(dim=-1, keepdim=True))
        .mul(key / key.norm(dim=-1, keepdim=True))
        .sum(dim=-1, keepdim=True)
        * (query.shape[-1] ** -0.5)
    )
    assert not torch.allclose(output, unit_normalized_output)


def test_initial_state_is_not_modified_and_final_state_is_fp32():
    inputs = _gated_delta_inputs(dtype=torch.float16)
    original_state = inputs["initial_state"].clone()

    _, final_state = gated_delta_reference(**inputs, read_mode="block_end")

    assert torch.equal(inputs["initial_state"], original_state)
    assert final_state.dtype == torch.float32


def test_block_end_output_backpropagates_to_the_clean_boundary_state():
    inputs = _gated_delta_inputs(dtype=torch.float32)
    initial_state = inputs["initial_state"].requires_grad_()

    output, final_state = gated_delta_reference(
        **{**inputs, "initial_state": initial_state}, read_mode="block_end"
    )
    output.square().sum().backward()

    assert final_state.requires_grad
    assert initial_state.grad is not None
    assert torch.isfinite(initial_state.grad).all()
    assert torch.count_nonzero(initial_state.grad) > 0


@pytest.mark.parametrize("read_mode", ["causal", "block_end"])
def test_none_state_and_zero_length_sequence_return_empty_output(read_mode):
    query = torch.empty(2, 0, 3, 4, dtype=torch.float16)
    key = torch.empty_like(query)
    value = torch.empty(2, 0, 3, 5, dtype=torch.float16)
    log_decay = torch.empty(2, 0, 3, dtype=torch.float16)
    beta = torch.empty_like(log_decay)

    output, final_state = gated_delta_reference(
        None,
        query,
        key,
        value,
        log_decay,
        beta,
        read_mode=read_mode,
    )

    assert output.shape == (2, 0, 3, 5)
    assert output.dtype == torch.float16
    assert final_state.shape == (2, 3, 4, 5)
    assert final_state.dtype == torch.float32
    assert torch.count_nonzero(final_state) == 0


def test_gated_delta_rejects_an_invalid_read_mode():
    inputs = _gated_delta_inputs()

    with pytest.raises(ValueError, match="read_mode"):
        gated_delta_reference(**inputs, read_mode="future")


def test_gated_delta_rejects_shape_errors():
    inputs = _gated_delta_inputs()

    with pytest.raises(ValueError, match="query.*rank 4"):
        gated_delta_reference(
            **{**inputs, "query": inputs["query"][:, 0]}, read_mode="causal"
        )
    with pytest.raises(ValueError, match="key shape"):
        gated_delta_reference(
            **{**inputs, "key": inputs["key"][..., :2]}, read_mode="causal"
        )
    with pytest.raises(ValueError, match="value shape"):
        gated_delta_reference(
            **{**inputs, "value": inputs["value"][:, :, :1]}, read_mode="causal"
        )
    with pytest.raises(ValueError, match="log_decay shape"):
        gated_delta_reference(
            **{**inputs, "log_decay": inputs["log_decay"][:, :-1]},
            read_mode="causal",
        )
    with pytest.raises(ValueError, match="beta shape"):
        gated_delta_reference(
            **{**inputs, "beta": inputs["beta"][:, :, :1]}, read_mode="causal"
        )
    with pytest.raises(ValueError, match="initial_state shape"):
        gated_delta_reference(
            **{**inputs, "initial_state": inputs["initial_state"][..., :1]},
            read_mode="causal",
        )


def _manual_causal_shortconv(values, weight, bias=None):
    batch_size, sequence_length, channels = values.shape
    width = weight.shape[-1]
    output = torch.empty_like(values)
    for batch_index in range(batch_size):
        for token_index in range(sequence_length):
            for channel_index in range(channels):
                total = values.new_zeros(())
                if bias is not None:
                    total = total + bias[channel_index]
                for kernel_index in range(width):
                    input_index = token_index + kernel_index - width + 1
                    if input_index >= 0:
                        total = total + (
                            values[batch_index, input_index, channel_index]
                            * weight[channel_index, 0, kernel_index]
                        )
                output[batch_index, token_index, channel_index] = total * torch.sigmoid(
                    total
                )
    return output


def test_causal_shortconv_matches_an_independent_manual_loop():
    values = torch.tensor(
        [[[0.2, -0.5], [1.0, 0.3], [-0.7, 0.9], [0.4, -1.2]]],
        dtype=torch.float64,
    )
    weight = torch.tensor([[[0.1, -0.2, 0.3]], [[-0.4, 0.2, 0.5]]], dtype=torch.float64)
    bias = torch.tensor([0.05, -0.1], dtype=torch.float64)

    expected = _manual_causal_shortconv(values, weight, bias)
    output = causal_shortconv_reference(values, weight, bias)

    torch.testing.assert_close(output, expected)


def test_width_four_flare_windows_use_clean_then_current_noisy_values():
    clean_values = torch.tensor([[[1.0], [2.0], [3.0], [4.0], [5.0]]])
    noisy_values = torch.tensor([[[10.0], [20.0]]])
    weight = torch.tensor([[[0.01, 0.02, 0.03, 0.04]]])

    output = flare_shortconv_reference(
        clean_values,
        noisy_values,
        clean_start=3,
        weight=weight,
    )

    first_raw = 1.0 * 0.01 + 2.0 * 0.02 + 3.0 * 0.03 + 10.0 * 0.04
    second_raw = 2.0 * 0.01 + 3.0 * 0.02 + 10.0 * 0.03 + 20.0 * 0.04
    expected_raw = torch.tensor([[[first_raw], [second_raw]]])
    expected = expected_raw * torch.sigmoid(expected_raw)
    torch.testing.assert_close(output, expected)


def test_flare_shortconv_left_zero_pads_the_start_of_clean_context():
    clean_values = torch.tensor([[[2.0], [3.0]]])
    noisy_values = torch.tensor([[[5.0], [7.0]]])
    weight = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]])

    output = flare_shortconv_reference(
        clean_values,
        noisy_values,
        clean_start=1,
        weight=weight,
    )

    first_raw = 0.0 * 0.1 + 0.0 * 0.2 + 2.0 * 0.3 + 5.0 * 0.4
    second_raw = 0.0 * 0.1 + 2.0 * 0.2 + 5.0 * 0.3 + 7.0 * 0.4
    expected_raw = torch.tensor([[[first_raw], [second_raw]]])
    torch.testing.assert_close(output, expected_raw * torch.sigmoid(expected_raw))


def test_flare_shortconv_uses_clean_history_not_arbitrary_prior_noisy_values():
    clean_values = torch.tensor([[[1.0], [2.0], [3.0]]])
    current_noisy = torch.tensor([[[4.0]]])
    arbitrary_prior_noisy = torch.tensor([[[90.0], [80.0], [70.0]]])
    weight = torch.full((1, 1, 4), 0.01)

    output = flare_shortconv_reference(
        clean_values,
        current_noisy,
        clean_start=3,
        weight=weight,
    )

    clean_raw = (clean_values.sum() + current_noisy.sum()) * 0.01
    prior_noisy_raw = (arbitrary_prior_noisy.sum() + current_noisy.sum()) * 0.01
    clean_expected = clean_raw * torch.sigmoid(clean_raw)
    prior_noisy_expected = prior_noisy_raw * torch.sigmoid(prior_noisy_raw)
    torch.testing.assert_close(output.squeeze(), clean_expected)
    assert not torch.allclose(output.squeeze(), prior_noisy_expected)


def test_shortconv_bias_dtype_and_output_shape_are_preserved():
    values = torch.randn(2, 3, 2, dtype=torch.float64)
    weight = torch.zeros(2, 1, 1, dtype=torch.float64)
    bias = torch.tensor([0.5, -0.25], dtype=torch.float64)

    causal_output = causal_shortconv_reference(values, weight, bias)
    flare_output = flare_shortconv_reference(
        values,
        values[:, :2],
        clean_start=2,
        weight=weight,
        bias=bias,
    )

    expected_channels = bias * torch.sigmoid(bias)
    assert causal_output.shape == values.shape
    assert flare_output.shape == (2, 2, 2)
    assert causal_output.dtype == values.dtype
    assert flare_output.dtype == values.dtype
    torch.testing.assert_close(
        causal_output, expected_channels.expand_as(causal_output)
    )
    torch.testing.assert_close(flare_output, expected_channels.expand_as(flare_output))


def test_shortconv_handles_empty_causal_and_noisy_sequences():
    weight = torch.ones(3, 1, 4)

    causal_output = causal_shortconv_reference(torch.empty(2, 0, 3), weight)
    flare_output = flare_shortconv_reference(
        torch.randn(2, 5, 3),
        torch.empty(2, 0, 3),
        clean_start=4,
        weight=weight,
    )

    assert causal_output.shape == (2, 0, 3)
    assert flare_output.shape == (2, 0, 3)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: causal_shortconv_reference(torch.ones(2, 3), torch.ones(3, 1, 4)),
            "values.*rank 3",
        ),
        (
            lambda: causal_shortconv_reference(torch.ones(2, 3, 4), torch.ones(4, 4)),
            "weight.*rank 3",
        ),
        (
            lambda: causal_shortconv_reference(
                torch.ones(2, 3, 4), torch.ones(4, 2, 3)
            ),
            "weight.*second dimension",
        ),
        (
            lambda: causal_shortconv_reference(
                torch.ones(2, 3, 4), torch.ones(3, 1, 3)
            ),
            "channel",
        ),
        (
            lambda: causal_shortconv_reference(
                torch.ones(2, 3, 4), torch.ones(4, 1, 0)
            ),
            "width",
        ),
        (
            lambda: causal_shortconv_reference(
                torch.ones(2, 3, 4), torch.ones(4, 1, 3), torch.ones(3)
            ),
            "bias shape",
        ),
        (
            lambda: causal_shortconv_reference(
                torch.ones(2, 3, 4, dtype=torch.float32),
                torch.ones(4, 1, 3, dtype=torch.float64),
            ),
            "dtype",
        ),
        (
            lambda: causal_shortconv_reference(
                torch.ones(2, 3, 4), torch.ones(4, 1, 3, device="meta")
            ),
            "device",
        ),
        (
            lambda: flare_shortconv_reference(
                torch.ones(2, 3),
                torch.ones(2, 2, 3),
                clean_start=1,
                weight=torch.ones(3, 1, 4),
            ),
            "clean_values.*rank 3",
        ),
        (
            lambda: flare_shortconv_reference(
                torch.ones(2, 4, 3),
                torch.ones(3, 2, 3),
                clean_start=1,
                weight=torch.ones(3, 1, 4),
            ),
            "batch",
        ),
        (
            lambda: flare_shortconv_reference(
                torch.ones(2, 4, 3),
                torch.ones(2, 2, 4),
                clean_start=1,
                weight=torch.ones(3, 1, 4),
            ),
            "channel",
        ),
        (
            lambda: flare_shortconv_reference(
                torch.ones(2, 4, 3, dtype=torch.float32),
                torch.ones(2, 2, 3, dtype=torch.float64),
                clean_start=1,
                weight=torch.ones(3, 1, 4),
            ),
            "dtype",
        ),
        (
            lambda: flare_shortconv_reference(
                torch.ones(2, 4, 3),
                torch.ones(2, 2, 3, device="meta"),
                clean_start=1,
                weight=torch.ones(3, 1, 4),
            ),
            "device",
        ),
    ],
)
def test_shortconv_rejects_invalid_rank_channel_batch_dtype_and_device_contracts(
    call, message
):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("clean_start", [-1, 5, 1.5, True])
def test_flare_shortconv_rejects_invalid_clean_start(clean_start):
    with pytest.raises(ValueError, match="clean_start"):
        flare_shortconv_reference(
            torch.ones(1, 4, 2),
            torch.ones(1, 2, 2),
            clean_start=clean_start,
            weight=torch.ones(2, 1, 4),
        )
