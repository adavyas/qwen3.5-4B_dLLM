from typing import Literal

import torch
import torch.nn.functional as F


ReadMode = Literal["causal", "block_end"]


def causal_shortconv_reference(
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a causal depthwise convolution followed by SiLU."""
    _validate_shortconv_inputs("values", values, weight, bias)
    if values.shape[1] == 0:
        return values.new_empty(values.shape)

    width = weight.shape[-1]
    padded_values = F.pad(values.transpose(1, 2), (width - 1, 0))
    convolved = F.conv1d(
        padded_values,
        weight,
        bias,
        groups=values.shape[-1],
    )
    return F.silu(convolved).transpose(1, 2)


def flare_shortconv_reference(
    clean_values: torch.Tensor,
    noisy_values: torch.Tensor,
    *,
    clean_start: int,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ShortConv to one noisy block using only its clean left boundary."""
    _validate_shortconv_inputs("clean_values", clean_values, weight, bias)
    _require_tensor_rank("noisy_values", noisy_values, 3)
    if noisy_values.shape[0] != clean_values.shape[0]:
        raise ValueError("clean_values and noisy_values must have the same batch size")
    if noisy_values.shape[2] != clean_values.shape[2]:
        raise ValueError("clean_values and noisy_values must have the same channels")
    if noisy_values.device != clean_values.device:
        raise ValueError("ShortConv tensors must be on the same device")
    if noisy_values.dtype != clean_values.dtype:
        raise ValueError("ShortConv tensors must have the same dtype")
    if not noisy_values.dtype.is_floating_point:
        raise ValueError("ShortConv tensors must have floating-point dtype")
    if isinstance(clean_start, bool) or not isinstance(clean_start, int):
        raise ValueError("clean_start must be an integer")
    if not 0 <= clean_start <= clean_values.shape[1]:
        raise ValueError("clean_start must be within the supplied clean context")
    if noisy_values.shape[1] == 0:
        return noisy_values.new_empty(noisy_values.shape)

    width = weight.shape[-1]
    history_length = width - 1
    history_start = max(0, clean_start - history_length)
    clean_history = clean_values[:, history_start:clean_start]
    missing_history = history_length - clean_history.shape[1]
    if missing_history:
        clean_history = torch.cat(
            (
                clean_values.new_zeros(
                    clean_values.shape[0],
                    missing_history,
                    clean_values.shape[2],
                ),
                clean_history,
            ),
            dim=1,
        )

    convolution_input = torch.cat((clean_history, noisy_values), dim=1)
    convolved = F.conv1d(
        convolution_input.transpose(1, 2),
        weight,
        bias,
        groups=clean_values.shape[-1],
    )
    return F.silu(convolved).transpose(1, 2)


def gated_delta_step(
    state: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Write one token to a Gated DeltaNet state using an L2-normalized key."""
    _validate_gated_delta_step(state, key, value, log_decay, beta)

    state = state.float() * log_decay.float().exp()[..., None, None]
    memory_value = torch.einsum("bhkv,bhk->bhv", state, key.float())
    delta = (value.float() - memory_value) * beta.float()[..., None]
    state = state + torch.einsum("bhk,bhv->bhkv", key.float(), delta)
    return state


def read_gated_delta(
    state: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Read an FP32 Gated DeltaNet state with already L2-normalized queries."""
    _require_tensor_rank("state", state, 4)
    _require_tensor_rank("query", query, 4)
    batch_size, num_heads, key_size, _ = state.shape
    if query.shape[0] != batch_size:
        raise ValueError("query and state must have the same batch size")
    if query.shape[2:] != (num_heads, key_size):
        raise ValueError("query shape must match the state head and key dimensions")
    if key_size == 0:
        raise ValueError("Gated DeltaNet key dimension must be positive")
    _validate_float_tensors(state=state, query=query)
    _validate_same_device(state=state, query=query)

    scaled_query = query.float() * key_size**-0.5
    return torch.einsum("bthk,bhkv->bthv", scaled_query, state.float())


def gated_delta_reference(
    initial_state: torch.Tensor | None,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    read_mode: ReadMode,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the recurrent Gated DeltaNet math with causal or block-end reads."""
    if read_mode not in ("causal", "block_end"):
        raise ValueError("read_mode must be 'causal' or 'block_end'")
    _validate_gated_delta_sequence(
        initial_state,
        query,
        key,
        value,
        log_decay,
        beta,
    )

    normalized_query = query * torch.rsqrt(
        torch.sum(query * query, dim=-1, keepdim=True) + 1e-6
    )
    normalized_key = key * torch.rsqrt(
        torch.sum(key * key, dim=-1, keepdim=True) + 1e-6
    )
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

    causal_outputs: list[torch.Tensor] = []
    for token_index in range(sequence_length):
        state = gated_delta_step(
            state,
            normalized_key[:, token_index],
            value[:, token_index],
            log_decay[:, token_index],
            beta[:, token_index],
        )
        if read_mode == "causal":
            causal_outputs.append(
                read_gated_delta(
                    state,
                    normalized_query[:, token_index : token_index + 1],
                )[:, 0]
            )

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
        output = read_gated_delta(state, normalized_query)

    return output.to(query.dtype), state


def _validate_shortconv_inputs(
    values_name: str,
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> None:
    _require_tensor_rank(values_name, values, 3)
    _require_tensor_rank("weight", weight, 3)
    channels = values.shape[-1]
    if weight.shape[1] != 1:
        raise ValueError("weight second dimension must be 1")
    if weight.shape[0] != channels:
        raise ValueError("weight channels must match the input channels")
    if weight.shape[2] == 0:
        raise ValueError("ShortConv width must be positive")
    if values.device != weight.device:
        raise ValueError("ShortConv tensors must be on the same device")
    if values.dtype != weight.dtype:
        raise ValueError("ShortConv tensors must have the same dtype")
    if not values.dtype.is_floating_point:
        raise ValueError("ShortConv tensors must have floating-point dtype")
    if bias is not None:
        _require_tensor_rank("bias", bias, 1)
        if bias.shape != (channels,):
            raise ValueError("bias shape must match the input channels")
        if bias.device != values.device:
            raise ValueError("ShortConv tensors must be on the same device")
        if bias.dtype != values.dtype:
            raise ValueError("ShortConv tensors must have the same dtype")


def _validate_gated_delta_step(
    state: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    _require_tensor_rank("state", state, 4)
    _require_tensor_rank("key", key, 3)
    _require_tensor_rank("value", value, 3)
    _require_tensor_rank("log_decay", log_decay, 2)
    _require_tensor_rank("beta", beta, 2)
    batch_size, num_heads, key_size, value_size = state.shape
    if key.shape != (batch_size, num_heads, key_size):
        raise ValueError(
            "key shape must match the state batch, head, and key dimensions"
        )
    if value.shape != (batch_size, num_heads, value_size):
        raise ValueError(
            "value shape must match the state batch, head, and value dimensions"
        )
    if log_decay.shape != (batch_size, num_heads):
        raise ValueError(
            "log_decay shape must match the state batch and head dimensions"
        )
    if beta.shape != (batch_size, num_heads):
        raise ValueError("beta shape must match the state batch and head dimensions")
    _validate_float_tensors(
        state=state,
        key=key,
        value=value,
        log_decay=log_decay,
        beta=beta,
    )
    _validate_same_device(
        state=state,
        key=key,
        value=value,
        log_decay=log_decay,
        beta=beta,
    )


def _validate_gated_delta_sequence(
    initial_state: torch.Tensor | None,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    _require_tensor_rank("query", query, 4)
    _require_tensor_rank("key", key, 4)
    _require_tensor_rank("value", value, 4)
    _require_tensor_rank("log_decay", log_decay, 3)
    _require_tensor_rank("beta", beta, 3)
    batch_size, sequence_length, num_heads, key_size = query.shape
    if key.shape != query.shape:
        raise ValueError("key shape must match query shape")
    if value.shape[:3] != (batch_size, sequence_length, num_heads):
        raise ValueError("value shape must match the query batch, sequence, and heads")
    if log_decay.shape != (batch_size, sequence_length, num_heads):
        raise ValueError(
            "log_decay shape must match the query batch, sequence, and heads"
        )
    if beta.shape != (batch_size, sequence_length, num_heads):
        raise ValueError("beta shape must match the query batch, sequence, and heads")
    if key_size == 0 or value.shape[-1] == 0:
        raise ValueError("Gated DeltaNet key and value dimensions must be positive")

    tensors = {
        "query": query,
        "key": key,
        "value": value,
        "log_decay": log_decay,
        "beta": beta,
    }
    if initial_state is not None:
        _require_tensor_rank("initial_state", initial_state, 4)
        expected_state_shape = (
            batch_size,
            num_heads,
            key_size,
            value.shape[-1],
        )
        if initial_state.shape != expected_state_shape:
            raise ValueError(
                "initial_state shape must match query and value dimensions"
            )
        tensors["initial_state"] = initial_state
    _validate_float_tensors(**tensors)
    _validate_same_device(**tensors)


def _require_tensor_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}")


def _validate_float_tensors(**tensors: torch.Tensor) -> None:
    for name, tensor in tensors.items():
        if not tensor.dtype.is_floating_point:
            raise ValueError(f"{name} must have floating-point dtype")


def _validate_same_device(**tensors: torch.Tensor) -> None:
    if len({tensor.device for tensor in tensors.values()}) != 1:
        raise ValueError("Gated DeltaNet tensors must be on the same device")


__all__ = [
    "ReadMode",
    "causal_shortconv_reference",
    "flare_shortconv_reference",
    "gated_delta_reference",
    "gated_delta_step",
    "read_gated_delta",
]
