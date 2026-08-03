from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

import torch

from .backends import LinearAttentionCapabilityError
from .constants import FLA_CHUNK_SIZE
from .kernels.chunk_state import (
    forward_chunk_states,
    injected_chunk_state_backward,
)


FLA_REVISION = "b9afc14acc1545ba4149f16895e945962ddaf9a9"
FLA_REPOSITORY = "https://github.com/fla-org/flash-linear-attention"
CHUNK_SIZE = FLA_CHUNK_SIZE


@dataclass(frozen=True, slots=True)
class CleanChunkContext:
    output: torch.Tensor
    states: torch.Tensor
    q: torch.Tensor
    q_rstd: torch.Tensor
    k: torch.Tensor
    k_rstd: torch.Tensor
    v: torch.Tensor
    cumulative_g: torch.Tensor
    beta: torch.Tensor
    wy_a: torch.Tensor
    initial_state: torch.Tensor
    cu_seqlens: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_cu_seqlens: torch.Tensor


@dataclass(frozen=True, slots=True)
class CleanChunkGradients:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    log_decay: torch.Tensor
    beta: torch.Tensor
    initial_state: torch.Tensor

    def as_tuple(self):
        return (
            self.query,
            self.key,
            self.value,
            self.log_decay,
            self.beta,
            self.initial_state,
        )


@dataclass(frozen=True, slots=True)
class StateChunkContext:
    states: torch.Tensor
    final_state: torch.Tensor
    k: torch.Tensor
    k_rstd: torch.Tensor
    v: torch.Tensor
    cumulative_g: torch.Tensor
    beta: torch.Tensor
    wy_a: torch.Tensor
    initial_state: torch.Tensor
    cu_seqlens: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_cu_seqlens: torch.Tensor


@dataclass(frozen=True, slots=True)
class StateChunkGradients:
    key: torch.Tensor
    value: torch.Tensor
    log_decay: torch.Tensor
    beta: torch.Tensor
    initial_state: torch.Tensor

    def as_tuple(self):
        return (
            self.key,
            self.value,
            self.log_decay,
            self.beta,
            self.initial_state,
        )


@dataclass(frozen=True, slots=True)
class _FLAOperations:
    RCP_LN2: float
    l2norm_fwd: Callable
    l2norm_bwd: Callable
    chunk_local_cumsum: Callable
    chunk_gated_delta_rule_fwd_intra: Callable
    chunk_fwd_o: Callable
    recompute_w_u_fwd: Callable
    chunk_bwd_dv_local: Callable
    chunk_bwd_dqkwg: Callable
    prepare_wy_repr_bwd: Callable


def validate_fla_direct_url(direct_url: str | None) -> str:
    try:
        record = json.loads(direct_url) if direct_url is not None else {}
    except (TypeError, json.JSONDecodeError):
        record = {}
    if not isinstance(record, dict):
        record = {}

    vcs_info = record.get("vcs_info", {})
    if not isinstance(vcs_info, dict):
        vcs_info = {}
    revision = vcs_info.get("commit_id")
    vcs = vcs_info.get("vcs")
    repository = _normalize_repository_url(record.get("url"))
    if (
        vcs != "git"
        or revision != FLA_REVISION
        or repository != FLA_REPOSITORY
    ):
        raise LinearAttentionCapabilityError(
            "the installed FLA revision cannot be verified; expected "
            f"git revision {FLA_REVISION} from {FLA_REPOSITORY}"
        )
    return revision


def require_pinned_fla() -> None:
    try:
        distribution = metadata.distribution("flash-linear-attention")
    except metadata.PackageNotFoundError as error:
        raise LinearAttentionCapabilityError(
            "the pinned flash-linear-attention dependency is not installed"
        ) from error
    validate_fla_direct_url(distribution.read_text("direct_url.json"))


def validate_triton_runtime(
    *,
    device_capability: tuple[int, int],
    triton_version: str,
) -> None:
    version = _numeric_version(triton_version)
    if version < (3, 3, 0):
        raise LinearAttentionCapabilityError(
            f"Triton {triton_version} is unsupported; use at least 3.3"
        )
    if device_capability[0] == 9 and (3, 4, 0) <= version < (3, 7, 1):
        raise LinearAttentionCapabilityError(
            "FLA gated chunk backward has incorrect gradients on Hopper with "
            f"Triton {triton_version}; use the supported Triton 3.3 lane"
        )


def validate_clean_chunk_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> None:
    if query.ndim != 4 or query.shape[0] != 1:
        raise ValueError("Q/K/V varlen execution requires physical batch size 1")
    if key.shape != query.shape:
        raise ValueError("query and key must have identical shapes")
    if value.ndim != 4 or value.shape[:2] != query.shape[:2]:
        raise ValueError("value must match the query batch and token dimensions")

    _, token_count, query_heads, key_size = query.shape
    value_heads, value_size = value.shape[2:]
    if query_heads == 0:
        raise ValueError("query/key heads must be nonzero")
    if value_heads < query_heads:
        raise ValueError("value must have at least as many heads as query/key")
    if value_heads % query_heads:
        raise ValueError("value heads must be divisible by query/key heads")
    if key_size == 0 or key_size > 256 or value_size == 0:
        raise ValueError("Gated Delta Rule head dimensions are unsupported")
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
        raise ValueError("query and key must use BF16 precision")
    if value.dtype != torch.bfloat16 or beta.dtype != torch.bfloat16:
        raise ValueError("value and beta must use BF16 precision")
    if log_decay.dtype != torch.float32:
        raise ValueError("log_decay must use FP32 precision")
    if log_decay.shape != (1, token_count, value_heads):
        raise ValueError("log_decay must match the value head topology")
    if beta.shape != log_decay.shape:
        raise ValueError("beta must match the log_decay shape")

    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must contain at least one document")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must use an integer dtype")
    if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
        raise ValueError("chunk_indices must have shape [total_chunks, 2]")
    if chunk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("chunk_indices must use an integer dtype")
    if chunk_cu_seqlens.shape != cu_seqlens.shape:
        raise ValueError("chunk offsets must have one prefix entry per document")
    if chunk_cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("chunk offsets must use an integer dtype")

    tensors = (
        query,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
    )
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("all clean chunk tensors must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all clean chunk tensors must be contiguous")

    if initial_state is not None:
        expected = (
            cu_seqlens.numel() - 1,
            value_heads,
            key_size,
            value_size,
        )
        if initial_state.shape != expected:
            raise ValueError(f"initial_state must have shape {expected}")
        if initial_state.dtype != torch.float32:
            raise ValueError("initial_state must use FP32 precision")
        if initial_state.device != query.device or not initial_state.is_contiguous():
            raise ValueError("initial_state must be contiguous on the input device")

    if query.device.type != "cuda":
        raise LinearAttentionCapabilityError("the FLA clean chunk path requires CUDA")


def clean_chunk_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> CleanChunkContext:
    validate_clean_chunk_inputs(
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
    if initial_state is None:
        initial_state = torch.zeros(
            cu_seqlens.numel() - 1,
            value.shape[2],
            key.shape[-1],
            value.shape[-1],
            dtype=torch.float32,
            device=query.device,
        )
    operations = _load_fla_operations(query.device)
    q, q_rstd = operations.l2norm_fwd(
        query,
        eps=1e-6,
        output_dtype=None,
    )
    k, k_rstd = operations.l2norm_fwd(
        key,
        eps=1e-6,
        output_dtype=None,
    )
    cumulative_g, wy_a, states, v_new, _ = _state_chunk_forward(
        operations=operations,
        key=k,
        value=value,
        log_decay=log_decay,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
        output_final_state=False,
    )
    output = operations.chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=states,
        g=cumulative_g,
        scale=key.shape[-1] ** -0.5,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=False,
        chunk_size=CHUNK_SIZE,
    )
    return CleanChunkContext(
        output=output.to(query.dtype),
        states=states,
        q=q,
        q_rstd=q_rstd,
        k=k,
        k_rstd=k_rstd,
        v=value,
        cumulative_g=cumulative_g,
        beta=beta,
        wy_a=wy_a,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
    )


def clean_chunk_backward(
    context: CleanChunkContext,
    output_gradient: torch.Tensor,
    state_injections: torch.Tensor,
) -> CleanChunkGradients:
    if output_gradient.shape != context.output.shape:
        raise ValueError("output_gradient must match the clean output shape")
    if state_injections.shape != context.states.shape:
        raise ValueError("state_injections must match the exposed states")
    if output_gradient.dtype != context.output.dtype:
        raise ValueError("output_gradient dtype must match the clean output")
    if state_injections.dtype not in (context.states.dtype, torch.float32):
        raise ValueError("state_injections must use BF16 or FP32 precision")
    if output_gradient.device != context.output.device:
        raise ValueError("output_gradient must be on the clean output device")
    if state_injections.device != context.states.device:
        raise ValueError("state_injections must be on the clean state device")
    if not output_gradient.is_contiguous():
        raise ValueError("output_gradient must be contiguous")
    if not state_injections.is_contiguous():
        raise ValueError("state_injections must be contiguous")

    operations = _load_fla_operations(context.q.device)
    w, u = operations.recompute_w_u_fwd(
        k=context.k,
        v=context.v,
        beta=context.beta,
        A=context.wy_a,
        g=context.cumulative_g,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
    )
    _, v_new, _ = forward_chunk_states(
        k=context.k,
        w=w,
        u=u,
        g=context.cumulative_g,
        initial_state=context.initial_state,
        output_final_state=False,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        chunk_cu_seqlens=context.chunk_cu_seqlens,
    )
    dv = operations.chunk_bwd_dv_local(
        q=context.q,
        k=context.k,
        g=context.cumulative_g,
        do=output_gradient,
        scale=context.k.shape[-1] ** -0.5,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        chunk_size=CHUNK_SIZE,
    )

    dh, dh0, dv = injected_chunk_state_backward(
        q=context.q,
        k=context.k,
        w=w,
        g=context.cumulative_g,
        do=output_gradient,
        dv=dv,
        state_injections=state_injections,
        final_state_gradient=torch.zeros_like(context.initial_state),
        initial_state=context.initial_state,
        scale=context.k.shape[-1] ** -0.5,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        chunk_cu_seqlens=context.chunk_cu_seqlens,
    )
    dq, dk, dw, dg = operations.chunk_bwd_dqkwg(
        q=context.q,
        k=context.k,
        v=v_new,
        w=w,
        g=context.cumulative_g,
        h=context.states,
        dv=dv,
        do=output_gradient,
        dh=dh,
        scale=context.k.shape[-1] ** -0.5,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        state_v_first=False,
        chunk_size=CHUNK_SIZE,
    )
    dk_wy, dv, dbeta, dg_wy = operations.prepare_wy_repr_bwd(
        k=context.k,
        v=context.v,
        beta=context.beta,
        g=context.cumulative_g,
        A=context.wy_a,
        dw=dw,
        du=dv,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
    )
    dk = dk + dk_wy
    dg = operations.chunk_local_cumsum(
        dg + dg_wy,
        chunk_size=CHUNK_SIZE,
        reverse=True,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
    )
    dq = operations.l2norm_bwd(context.q, context.q_rstd, dq, eps=1e-6)
    dk = operations.l2norm_bwd(context.k, context.k_rstd, dk, eps=1e-6)
    return CleanChunkGradients(
        query=dq.to(context.q),
        key=dk.to(context.k),
        value=dv.to(context.v),
        log_decay=dg,
        beta=dbeta.to(context.beta),
        initial_state=dh0,
    )


def query_l2norm_forward(
    query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_query_tensor(query)
    operations = _load_fla_operations(query.device)
    normalized, rstd = operations.l2norm_fwd(
        query,
        eps=1e-6,
        output_dtype=None,
    )
    if not normalized.is_contiguous() or not rstd.is_contiguous():
        raise RuntimeError("FLA L2 normalization returned strided tensors")
    return normalized, rstd


def query_l2norm_backward(
    normalized_query: torch.Tensor,
    rstd: torch.Tensor,
    normalized_gradient: torch.Tensor,
) -> torch.Tensor:
    _validate_query_tensor(normalized_query, name="normalized_query")
    if rstd.shape != normalized_query.shape[:-1] or rstd.dtype != torch.float32:
        raise ValueError("rstd must be FP32 with one value per query vector")
    if normalized_gradient.shape != normalized_query.shape:
        raise ValueError("gradient must match normalized_query")
    if normalized_gradient.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("gradient must use BF16 or FP32 precision")
    if rstd.device != normalized_query.device:
        raise ValueError("rstd must be on the normalized query device")
    if normalized_gradient.device != normalized_query.device:
        raise ValueError("gradient must be on the normalized query device")
    if not rstd.is_contiguous():
        raise ValueError("rstd must be contiguous")
    if not normalized_gradient.is_contiguous():
        raise ValueError("gradient must be contiguous")

    operations = _load_fla_operations(normalized_query.device)
    return operations.l2norm_bwd(
        normalized_query,
        rstd,
        normalized_gradient,
        eps=1e-6,
    )


def state_chunk_forward(
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_cu_seqlens: torch.Tensor,
) -> StateChunkContext:
    if initial_state is None:
        raise ValueError("initial_state is required for state-only execution")
    validate_clean_chunk_inputs(
        key,
        key,
        value,
        log_decay,
        beta,
        cu_seqlens,
        chunk_indices,
        chunk_cu_seqlens,
        initial_state,
    )
    operations = _load_fla_operations(key.device)
    k, k_rstd = operations.l2norm_fwd(
        key,
        eps=1e-6,
        output_dtype=None,
    )
    cumulative_g, wy_a, states, _, final_state = _state_chunk_forward(
        operations=operations,
        key=k,
        value=value,
        log_decay=log_decay,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
        output_final_state=True,
    )
    if final_state is None:
        raise RuntimeError("the state-only scan did not return a final state")
    return StateChunkContext(
        states=states,
        final_state=final_state,
        k=k,
        k_rstd=k_rstd,
        v=value,
        cumulative_g=cumulative_g,
        beta=beta,
        wy_a=wy_a,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
    )


def state_chunk_backward(
    context: StateChunkContext,
    final_state_gradient: torch.Tensor,
) -> StateChunkGradients:
    return _state_chunk_backward_with_injections(
        context,
        final_state_gradient,
        torch.zeros_like(context.states),
    )


def _state_chunk_backward_with_injections(
    context: StateChunkContext,
    final_state_gradient: torch.Tensor,
    state_injections: torch.Tensor,
) -> StateChunkGradients:
    _validate_final_state_gradient(context, final_state_gradient)
    _validate_state_injections(context.states, state_injections)
    operations = _load_fla_operations(context.k.device)
    w, u = operations.recompute_w_u_fwd(
        k=context.k,
        v=context.v,
        beta=context.beta,
        A=context.wy_a,
        g=context.cumulative_g,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
    )
    _, v_new, _ = forward_chunk_states(
        k=context.k,
        w=w,
        u=u,
        g=context.cumulative_g,
        initial_state=context.initial_state,
        output_final_state=False,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        chunk_cu_seqlens=context.chunk_cu_seqlens,
    )
    direct_output_gradient = torch.zeros_like(context.v)
    local_value_gradient = torch.zeros_like(context.v)
    dh, dh0, value_gradient = injected_chunk_state_backward(
        q=context.k,
        k=context.k,
        w=w,
        g=context.cumulative_g,
        do=direct_output_gradient,
        dv=local_value_gradient,
        state_injections=state_injections,
        final_state_gradient=final_state_gradient,
        initial_state=context.initial_state,
        scale=context.k.shape[-1] ** -0.5,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        chunk_cu_seqlens=context.chunk_cu_seqlens,
    )
    _, dk, dw, dg = operations.chunk_bwd_dqkwg(
        q=context.k,
        k=context.k,
        v=v_new,
        w=w,
        g=context.cumulative_g,
        h=context.states,
        dv=value_gradient,
        do=direct_output_gradient,
        dh=dh,
        scale=context.k.shape[-1] ** -0.5,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
        state_v_first=False,
        chunk_size=CHUNK_SIZE,
    )
    dk_wy, dv, dbeta, dg_wy = operations.prepare_wy_repr_bwd(
        k=context.k,
        v=context.v,
        beta=context.beta,
        g=context.cumulative_g,
        A=context.wy_a,
        dw=dw,
        du=value_gradient,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
    )
    dk = dk + dk_wy
    dg = operations.chunk_local_cumsum(
        dg + dg_wy,
        chunk_size=CHUNK_SIZE,
        reverse=True,
        cu_seqlens=context.cu_seqlens,
        chunk_indices=context.chunk_indices,
    )
    dk = operations.l2norm_bwd(context.k, context.k_rstd, dk, eps=1e-6)
    return StateChunkGradients(
        key=dk.to(context.k),
        value=dv.to(context.v),
        log_decay=dg,
        beta=dbeta.to(context.beta),
        initial_state=dh0,
    )


def _state_chunk_forward(
    *,
    operations: _FLAOperations,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_cu_seqlens: torch.Tensor,
    output_final_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    cumulative_g = operations.chunk_local_cumsum(
        log_decay,
        chunk_size=CHUNK_SIZE,
        scale=operations.RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    w, u, wy_a = operations.chunk_gated_delta_rule_fwd_intra(
        k=key,
        v=value,
        g=cumulative_g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=CHUNK_SIZE,
    )
    states, v_new, final_state = forward_chunk_states(
        k=key,
        w=w,
        u=u,
        g=cumulative_g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_cu_seqlens=chunk_cu_seqlens,
    )
    return cumulative_g, wy_a, states, v_new, final_state


def _validate_query_tensor(query: torch.Tensor, *, name: str = "query") -> None:
    if query.dtype != torch.bfloat16:
        raise ValueError(f"{name} must use BF16 precision")
    if query.ndim < 2 or query.shape[-1] == 0:
        raise ValueError(f"{name} must contain nonempty query vectors")
    if not query.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_final_state_gradient(
    context: StateChunkContext,
    gradient: torch.Tensor,
) -> None:
    if gradient.shape != context.final_state.shape:
        raise ValueError("final_state_gradient must match the final state")
    if gradient.dtype != torch.float32:
        raise ValueError("final_state_gradient must use FP32 precision")
    if gradient.device != context.final_state.device:
        raise ValueError("final_state_gradient must be on the final state device")
    if not gradient.is_contiguous():
        raise ValueError("final_state_gradient must be contiguous")


def _validate_state_injections(
    states: torch.Tensor,
    injections: torch.Tensor,
) -> None:
    if injections.shape != states.shape:
        raise ValueError("state_injections must match the exposed states")
    if injections.dtype != states.dtype:
        raise ValueError("state_injections dtype must match the exposed states")
    if injections.device != states.device:
        raise ValueError("state_injections must be on the exposed state device")
    if not injections.is_contiguous():
        raise ValueError("state_injections must be contiguous")


@lru_cache(maxsize=None)
def _load_fla_operations(device: torch.device) -> _FLAOperations:
    if device.type != "cuda":
        raise LinearAttentionCapabilityError("the FLA clean chunk path requires CUDA")
    require_pinned_fla()

    try:
        import triton
        from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
        from fla.ops.common.chunk_o import (
            chunk_bwd_dqkwg,
            chunk_bwd_dv_local,
            chunk_fwd_o,
        )
        from fla.ops.gated_delta_rule.chunk_fwd import (
            chunk_gated_delta_rule_fwd_intra,
        )
        from fla.ops.gated_delta_rule.wy_fast import (
            prepare_wy_repr_bwd,
            recompute_w_u_fwd,
        )
        from fla.ops.utils import chunk_local_cumsum
        from fla.ops.utils.constant import RCP_LN2
    except ModuleNotFoundError as error:
        raise LinearAttentionCapabilityError(
            f"the pinned FLA CUDA runtime is incomplete: {error.name} is missing"
        ) from error

    validate_triton_runtime(
        device_capability=torch.cuda.get_device_capability(device),
        triton_version=triton.__version__,
    )
    return _FLAOperations(
        RCP_LN2=RCP_LN2,
        l2norm_fwd=inspect.unwrap(l2norm_fwd),
        l2norm_bwd=inspect.unwrap(l2norm_bwd),
        chunk_local_cumsum=inspect.unwrap(chunk_local_cumsum),
        chunk_gated_delta_rule_fwd_intra=inspect.unwrap(
            chunk_gated_delta_rule_fwd_intra
        ),
        chunk_fwd_o=inspect.unwrap(chunk_fwd_o),
        recompute_w_u_fwd=inspect.unwrap(recompute_w_u_fwd),
        chunk_bwd_dv_local=inspect.unwrap(chunk_bwd_dv_local),
        chunk_bwd_dqkwg=inspect.unwrap(chunk_bwd_dqkwg),
        prepare_wy_repr_bwd=inspect.unwrap(prepare_wy_repr_bwd),
    )


def _numeric_version(version: str) -> tuple[int, int, int]:
    numbers = [int(part) for part in re.findall(r"\d+", version)[:3]]
    if not numbers:
        raise LinearAttentionCapabilityError(
            f"cannot validate Triton version {version!r}"
        )
    return tuple((numbers + [0, 0, 0])[:3])


def _normalize_repository_url(url: object) -> str:
    if not isinstance(url, str):
        return ""
    parsed = urlsplit(url)
    if parsed.query or parsed.fragment:
        return ""
    path = parsed.path.rstrip("/").removesuffix(".git")
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            "",
        )
    )


__all__ = [
    "CHUNK_SIZE",
    "FLA_REVISION",
    "CleanChunkContext",
    "CleanChunkGradients",
    "StateChunkContext",
    "StateChunkGradients",
    "clean_chunk_backward",
    "clean_chunk_forward",
    "query_l2norm_backward",
    "query_l2norm_forward",
    "require_pinned_fla",
    "state_chunk_backward",
    "state_chunk_forward",
    "validate_clean_chunk_inputs",
    "validate_fla_direct_url",
    "validate_triton_runtime",
]
