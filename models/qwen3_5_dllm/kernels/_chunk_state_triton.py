# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the FLA
# repository. The reverse scan is narrowly adapted from:
# https://github.com/fla-org/flash-linear-attention/blob/b9afc14acc1545ba4149f16895e945962ddaf9a9/fla/ops/common/chunk_delta_h.py
#
# Modification: inject an independent gradient at every exposed chunk-start
# state. The flattened one-dimensional launch grid from the pinned source is
# preserved.

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..constants import FLA_CHUNK_SIZE

from fla.ops.common.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2
from fla.utils import autotune_cache_kwargs, check_shared_mem


_CHUNK_SIZE = FLA_CHUNK_SIZE


def forward_chunk_states(
    *,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    batch_size, token_count, query_heads, key_size = k.shape
    value_heads, value_size = u.shape[2:]
    document_count = cu_seqlens.numel() - 1
    chunk_count = chunk_indices.shape[0]
    states = k.new_empty(
        batch_size,
        chunk_count,
        value_heads,
        key_size,
        value_size,
    )
    v_new = torch.empty_like(u)
    final_state = (
        torch.zeros(
            document_count,
            value_heads,
            key_size,
            value_size,
            dtype=torch.float32,
            device=k.device,
        )
        if output_final_state
        else None
    )

    def grid(meta):
        return (
            triton.cdiv(value_size, meta["BV"])
            * document_count
            * value_heads,
        )

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=None,
        h=states,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_cu_seqlens,
        T=token_count,
        H=query_heads,
        HV=value_heads,
        K=key_size,
        V=value_size,
        BT=_CHUNK_SIZE,
        STATE_V_FIRST=False,
    )
    return states, v_new, final_state


@triton.heuristics(
    {
        "STORE_INITIAL_STATE_GRADIENT": lambda args: args["dh0"] is not None,
    }
)
@fla_cache_autotune(
    configs=[
        triton.Config(
            {"BV": block_value},
            num_warps=num_warps,
            num_stages=num_stages,
        )
        for num_warps in (2, 4)
        for num_stages in ([2, 3, 4] if check_shared_mem("ampere") else [1])
        for block_value in (
            [32, 64] if check_shared_mem("ada") else [32]
        )
    ],
    key=["H", "HV", "K", "V", "BT", "BV"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _injected_chunk_state_backward_kernel(
    q,
    k,
    w,
    g,
    state_injections,
    final_state_gradient,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
):
    program = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    value_tile = program % value_tiles
    document_head = (program // value_tiles).to(tl.int64)
    document = document_head // HV
    value_head = document_head % HV

    begin = tl.load(cu_seqlens + document).to(tl.int64)
    end = tl.load(cu_seqlens + document + 1).to(tl.int64)
    document_length = end - begin
    chunk_count = tl.cdiv(document_length, BT)
    first_chunk = tl.load(chunk_offsets + document).to(tl.int64)
    query_head = value_head // (HV // H)

    value_offset = value_tile * BV + tl.arange(0, BV)
    value_mask = value_offset < V
    key_offset_1 = tl.arange(0, 64)
    key_mask_1 = key_offset_1 < K
    key_offset_2 = 64 + key_offset_1
    key_mask_2 = key_offset_2 < K
    key_offset_3 = 128 + key_offset_1
    key_mask_3 = key_offset_3 < K
    key_offset_4 = 192 + key_offset_1
    key_mask_4 = key_offset_4 < K

    state_gradient_1 = tl.zeros((64, BV), dtype=tl.float32)
    if K > 64:
        state_gradient_2 = tl.zeros((64, BV), dtype=tl.float32)
    if K > 128:
        state_gradient_3 = tl.zeros((64, BV), dtype=tl.float32)
    if K > 192:
        state_gradient_4 = tl.zeros((64, BV), dtype=tl.float32)

    final_state_gradient += document_head * K * V
    final_gradient_pointer_1 = (
        final_state_gradient
        + key_offset_1[:, None] * V
        + value_offset[None, :]
    )
    state_gradient_1 += tl.load(
        final_gradient_pointer_1,
        mask=key_mask_1[:, None] & value_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    if K > 64:
        final_gradient_pointer_2 = (
            final_state_gradient
            + key_offset_2[:, None] * V
            + value_offset[None, :]
        )
        state_gradient_2 += tl.load(
            final_gradient_pointer_2,
            mask=key_mask_2[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)
    if K > 128:
        final_gradient_pointer_3 = (
            final_state_gradient
            + key_offset_3[:, None] * V
            + value_offset[None, :]
        )
        state_gradient_3 += tl.load(
            final_gradient_pointer_3,
            mask=key_mask_3[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)
    if K > 192:
        final_gradient_pointer_4 = (
            final_state_gradient
            + key_offset_4[:, None] * V
            + value_offset[None, :]
        )
        state_gradient_4 += tl.load(
            final_gradient_pointer_4,
            mask=key_mask_4[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)

    q += (begin * H + query_head).to(tl.int64) * K
    k += (begin * H + query_head).to(tl.int64) * K
    w += (begin * HV + value_head).to(tl.int64) * K
    do += (begin * HV + value_head).to(tl.int64) * V
    dv += (begin * HV + value_head).to(tl.int64) * V
    dv2 += (begin * HV + value_head).to(tl.int64) * V
    dh += (first_chunk * HV + value_head).to(tl.int64) * K * V
    state_injections += (
        (first_chunk * HV + value_head).to(tl.int64) * K * V
    )
    if STORE_INITIAL_STATE_GRADIENT:
        dh0 += document_head * K * V

    for chunk in range(chunk_count - 1, -1, -1):
        chunk_base = chunk.to(tl.int64) * HV * K * V
        state_pointer_1 = (
            dh
            + chunk_base
            + key_offset_1[:, None] * V
            + value_offset[None, :]
        )
        tl.store(
            state_pointer_1,
            state_gradient_1.to(state_pointer_1.dtype.element_ty),
            mask=key_mask_1[:, None] & value_mask[None, :],
        )
        if K > 64:
            state_pointer_2 = (
                dh
                + chunk_base
                + key_offset_2[:, None] * V
                + value_offset[None, :]
            )
            tl.store(
                state_pointer_2,
                state_gradient_2.to(state_pointer_2.dtype.element_ty),
                mask=key_mask_2[:, None] & value_mask[None, :],
            )
        if K > 128:
            state_pointer_3 = (
                dh
                + chunk_base
                + key_offset_3[:, None] * V
                + value_offset[None, :]
            )
            tl.store(
                state_pointer_3,
                state_gradient_3.to(state_pointer_3.dtype.element_ty),
                mask=key_mask_3[:, None] & value_mask[None, :],
            )
        if K > 192:
            state_pointer_4 = (
                dh
                + chunk_base
                + key_offset_4[:, None] * V
                + value_offset[None, :]
            )
            tl.store(
                state_pointer_4,
                state_gradient_4.to(state_pointer_4.dtype.element_ty),
                mask=key_mask_4[:, None] & value_mask[None, :],
            )

        token_offset = chunk * BT + tl.arange(0, BT)
        token_mask = token_offset < document_length
        last_token = min((chunk + 1) * BT, document_length) - 1
        gate_last = tl.load(
            g + (begin + last_token) * HV + value_head
        ).to(tl.float32)
        gate_pointer = g + begin * HV + value_head + token_offset * HV
        gate = tl.load(gate_pointer, mask=token_mask, other=0.0).to(tl.float32)
        gate_last_exp = exp2(gate_last)
        gate_exp = exp2(gate)

        key_pointer_1 = (
            k + token_offset[:, None] * (H * K) + key_offset_1[None, :]
        )
        key_block_1 = tl.load(
            key_pointer_1,
            mask=token_mask[:, None] & key_mask_1[None, :],
            other=0.0,
        )
        value_gradient = tl.dot(
            key_block_1,
            state_gradient_1.to(key_block_1.dtype),
        )
        if K > 64:
            key_pointer_2 = (
                k + token_offset[:, None] * (H * K) + key_offset_2[None, :]
            )
            key_block_2 = tl.load(
                key_pointer_2,
                mask=token_mask[:, None] & key_mask_2[None, :],
                other=0.0,
            )
            value_gradient += tl.dot(
                key_block_2,
                state_gradient_2.to(key_block_2.dtype),
            )
        if K > 128:
            key_pointer_3 = (
                k + token_offset[:, None] * (H * K) + key_offset_3[None, :]
            )
            key_block_3 = tl.load(
                key_pointer_3,
                mask=token_mask[:, None] & key_mask_3[None, :],
                other=0.0,
            )
            value_gradient += tl.dot(
                key_block_3,
                state_gradient_3.to(key_block_3.dtype),
            )
        if K > 192:
            key_pointer_4 = (
                k + token_offset[:, None] * (H * K) + key_offset_4[None, :]
            )
            key_block_4 = tl.load(
                key_pointer_4,
                mask=token_mask[:, None] & key_mask_4[None, :],
                other=0.0,
            )
            value_gradient += tl.dot(
                key_block_4,
                state_gradient_4.to(key_block_4.dtype),
            )

        value_gradient *= tl.where(
            token_mask,
            exp2(gate_last - gate),
            0.0,
        )[:, None]
        local_value_gradient_pointer = (
            dv + token_offset[:, None] * (HV * V) + value_offset[None, :]
        )
        value_gradient += tl.load(
            local_value_gradient_pointer,
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        value_gradient_pointer = (
            dv2 + token_offset[:, None] * (HV * V) + value_offset[None, :]
        )
        tl.store(
            value_gradient_pointer,
            value_gradient.to(value_gradient_pointer.dtype.element_ty),
            mask=token_mask[:, None] & value_mask[None, :],
        )

        output_gradient = tl.load(
            do + token_offset[:, None] * (HV * V) + value_offset[None, :],
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        )

        state_gradient_1 *= gate_last_exp
        query_pointer_1 = (
            q + key_offset_1[:, None] + token_offset[None, :] * (H * K)
        )
        write_pointer_1 = (
            w + key_offset_1[:, None] + token_offset[None, :] * (HV * K)
        )
        query_block_1 = tl.load(
            query_pointer_1,
            mask=key_mask_1[:, None] & token_mask[None, :],
            other=0.0,
        )
        write_block_1 = tl.load(
            write_pointer_1,
            mask=key_mask_1[:, None] & token_mask[None, :],
            other=0.0,
        )
        query_block_1 *= gate_exp[None, :]
        state_gradient_1 += (
            tl.dot(query_block_1, output_gradient.to(query_block_1.dtype))
            * scale
            - tl.dot(write_block_1, value_gradient.to(write_block_1.dtype))
        )

        if K > 64:
            state_gradient_2 *= gate_last_exp
            query_pointer_2 = (
                q + key_offset_2[:, None] + token_offset[None, :] * (H * K)
            )
            write_pointer_2 = (
                w + key_offset_2[:, None] + token_offset[None, :] * (HV * K)
            )
            query_block_2 = tl.load(
                query_pointer_2,
                mask=key_mask_2[:, None] & token_mask[None, :],
                other=0.0,
            )
            write_block_2 = tl.load(
                write_pointer_2,
                mask=key_mask_2[:, None] & token_mask[None, :],
                other=0.0,
            )
            query_block_2 *= gate_exp[None, :]
            state_gradient_2 += (
                tl.dot(query_block_2, output_gradient.to(query_block_2.dtype))
                * scale
                - tl.dot(write_block_2, value_gradient.to(write_block_2.dtype))
            )
        if K > 128:
            state_gradient_3 *= gate_last_exp
            query_pointer_3 = (
                q + key_offset_3[:, None] + token_offset[None, :] * (H * K)
            )
            write_pointer_3 = (
                w + key_offset_3[:, None] + token_offset[None, :] * (HV * K)
            )
            query_block_3 = tl.load(
                query_pointer_3,
                mask=key_mask_3[:, None] & token_mask[None, :],
                other=0.0,
            )
            write_block_3 = tl.load(
                write_pointer_3,
                mask=key_mask_3[:, None] & token_mask[None, :],
                other=0.0,
            )
            query_block_3 *= gate_exp[None, :]
            state_gradient_3 += (
                tl.dot(query_block_3, output_gradient.to(query_block_3.dtype))
                * scale
                - tl.dot(write_block_3, value_gradient.to(write_block_3.dtype))
            )
        if K > 192:
            state_gradient_4 *= gate_last_exp
            query_pointer_4 = (
                q + key_offset_4[:, None] + token_offset[None, :] * (H * K)
            )
            write_pointer_4 = (
                w + key_offset_4[:, None] + token_offset[None, :] * (HV * K)
            )
            query_block_4 = tl.load(
                query_pointer_4,
                mask=key_mask_4[:, None] & token_mask[None, :],
                other=0.0,
            )
            write_block_4 = tl.load(
                write_pointer_4,
                mask=key_mask_4[:, None] & token_mask[None, :],
                other=0.0,
            )
            query_block_4 *= gate_exp[None, :]
            state_gradient_4 += (
                tl.dot(query_block_4, output_gradient.to(query_block_4.dtype))
                * scale
                - tl.dot(write_block_4, value_gradient.to(write_block_4.dtype))
            )

        # The reverse transition above produces dL/dH_chunk. Add the
        # independent VJP for that exposed chunk-start state only now: it must
        # flow through earlier chunks, never through this chunk or later ones.
        injection_base = chunk.to(tl.int64) * HV * K * V
        injection_pointer_1 = (
            state_injections
            + injection_base
            + key_offset_1[:, None] * V
            + value_offset[None, :]
        )
        state_gradient_1 += tl.load(
            injection_pointer_1,
            mask=key_mask_1[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if K > 64:
            injection_pointer_2 = (
                state_injections
                + injection_base
                + key_offset_2[:, None] * V
                + value_offset[None, :]
            )
            state_gradient_2 += tl.load(
                injection_pointer_2,
                mask=key_mask_2[:, None] & value_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        if K > 128:
            injection_pointer_3 = (
                state_injections
                + injection_base
                + key_offset_3[:, None] * V
                + value_offset[None, :]
            )
            state_gradient_3 += tl.load(
                injection_pointer_3,
                mask=key_mask_3[:, None] & value_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        if K > 192:
            injection_pointer_4 = (
                state_injections
                + injection_base
                + key_offset_4[:, None] * V
                + value_offset[None, :]
            )
            state_gradient_4 += tl.load(
                injection_pointer_4,
                mask=key_mask_4[:, None] & value_mask[None, :],
                other=0.0,
            ).to(tl.float32)

    if STORE_INITIAL_STATE_GRADIENT:
        initial_gradient_pointer_1 = (
            dh0 + key_offset_1[:, None] * V + value_offset[None, :]
        )
        tl.store(
            initial_gradient_pointer_1,
            state_gradient_1,
            mask=key_mask_1[:, None] & value_mask[None, :],
        )
        if K > 64:
            initial_gradient_pointer_2 = (
                dh0 + key_offset_2[:, None] * V + value_offset[None, :]
            )
            tl.store(
                initial_gradient_pointer_2,
                state_gradient_2,
                mask=key_mask_2[:, None] & value_mask[None, :],
            )
        if K > 128:
            initial_gradient_pointer_3 = (
                dh0 + key_offset_3[:, None] * V + value_offset[None, :]
            )
            tl.store(
                initial_gradient_pointer_3,
                state_gradient_3,
                mask=key_mask_3[:, None] & value_mask[None, :],
            )
        if K > 192:
            initial_gradient_pointer_4 = (
                dh0 + key_offset_4[:, None] * V + value_offset[None, :]
            )
            tl.store(
                initial_gradient_pointer_4,
                state_gradient_4,
                mask=key_mask_4[:, None] & value_mask[None, :],
            )


def injected_chunk_state_backward(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    state_injections: torch.Tensor,
    final_state_gradient: torch.Tensor,
    initial_state: torch.Tensor | None,
    scale: float,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    batch_size, token_count, query_heads, key_size = q.shape
    value_heads, value_size = do.shape[2:]
    document_count = cu_seqlens.numel() - 1
    chunk_count = chunk_indices.shape[0]
    expected_states = (
        batch_size,
        chunk_count,
        value_heads,
        key_size,
        value_size,
    )
    if state_injections.shape != expected_states:
        raise ValueError(f"state_injections must have shape {expected_states}")
    expected_final_state = (
        document_count,
        value_heads,
        key_size,
        value_size,
    )
    if final_state_gradient.shape != expected_final_state:
        raise ValueError(
            f"final_state_gradient must have shape {expected_final_state}"
        )
    if final_state_gradient.dtype != torch.float32:
        raise ValueError("final_state_gradient must use FP32 precision")
    if not final_state_gradient.is_contiguous():
        raise ValueError("final_state_gradient must be contiguous")

    dh = q.new_empty(expected_states)
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32)
        if initial_state is not None
        else None
    )
    dv2 = torch.empty_like(dv)

    def grid(meta):
        return (
            triton.cdiv(value_size, meta["BV"])
            * document_count
            * value_heads,
        )

    _injected_chunk_state_backward_kernel[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        state_injections=state_injections,
        final_state_gradient=final_state_gradient,
        dh0=dh0,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_cu_seqlens,
        scale=scale,
        T=token_count,
        H=query_heads,
        HV=value_heads,
        K=key_size,
        V=value_size,
        BT=_CHUNK_SIZE,
    )
    return dh, dh0, dv2


__all__ = ["forward_chunk_states", "injected_chunk_state_backward"]
