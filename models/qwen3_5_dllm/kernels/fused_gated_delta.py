# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Portions of the Triton tiling and pointer layout are adapted from Flash
# Linear Attention at revision b9afc14acc1545ba4149f16895e945962ddaf9a9.
# FLA is distributed under the MIT license; see THIRD_PARTY_NOTICES.

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..backends import LinearAttentionCapabilityError
from ..constants import FLA_CHUNK_SIZE


_CHUNK_SIZE = FLA_CHUNK_SIZE
_BLOCK_VALUE = 8


try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR: ModuleNotFoundError | None = error
else:
    _TRITON_IMPORT_ERROR = None


if triton is not None:

    @triton.jit
    def _gated_delta_step(state, key, value, log_decay, beta):
        decayed_state = state * tl.exp(log_decay)
        prediction = tl.sum(decayed_state * key[:, None], axis=0)
        delta = beta * (value - prediction)
        return decayed_state + key[:, None] * delta[None, :]

    @triton.jit
    def _gated_delta_step_vjp(
        state,
        key,
        value,
        log_decay,
        beta,
        state_gradient,
    ):
        decay = tl.exp(log_decay)
        decayed_state = state * decay
        prediction = tl.sum(decayed_state * key[:, None], axis=0)
        residual = value - prediction
        delta = beta * residual
        delta_gradient = tl.sum(state_gradient * key[:, None], axis=0)
        value_gradient = beta * delta_gradient
        beta_gradient = tl.sum(delta_gradient * residual, axis=0)
        key_gradient = tl.sum(state_gradient * delta[None, :], axis=1)
        key_gradient -= beta * tl.sum(
            decayed_state * delta_gradient[None, :],
            axis=1,
        )
        decayed_state_gradient = (
            state_gradient - beta * key[:, None] * delta_gradient[None, :]
        )
        log_decay_gradient = tl.sum(
            tl.sum(
                decayed_state_gradient * decayed_state,
                axis=1,
            ),
            axis=0,
        )
        return (
            decay * decayed_state_gradient,
            key_gradient,
            value_gradient,
            log_decay_gradient,
            beta_gradient,
        )

    @triton.jit
    def _fused_gated_delta_forward_kernel(
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        noisy_output,
        checkpoints,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCKS_PER_CHUNK: tl.constexpr,
        CHECKPOINT_STRIDE: tl.constexpr,
        CHECKPOINT_COUNT: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        program = tl.program_id(0).to(tl.int64)
        value_tiles = tl.cdiv(V, BV)
        value_tile = program % value_tiles
        chunk_head = program // value_tiles
        chunk = chunk_head // HV
        value_head = chunk_head % HV
        query_head = value_head // (HV // H)

        key_offset = tl.arange(0, BK)
        value_offset = value_tile * BV + tl.arange(0, BV)
        key_mask = key_offset < K
        value_mask = value_offset < V
        state_mask = key_mask[:, None] & value_mask[None, :]

        state_pointer = (
            clean_states
            + ((chunk * HV + value_head) * K + key_offset[:, None]) * V
            + value_offset[None, :]
        )
        clean_state = tl.load(
            state_pointer,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        chunk_start = tl.load(clean_chunk_offsets + chunk).to(tl.int64)
        chunk_length = tl.load(clean_chunk_lengths + chunk).to(tl.int64)

        block_slot = tl.arange(0, BLOCKS_PER_CHUNK)
        chunk_block_valid = tl.load(
            fla_chunk_block_valid + chunk * BLOCKS_PER_CHUNK + block_slot
        )
        last_block = tl.max(
            tl.where(chunk_block_valid, block_slot + 1, 0),
            axis=0,
        )

        for slot in tl.range(0, last_block):
            block_pointer = chunk * BLOCKS_PER_CHUNK + slot
            block = tl.load(fla_chunk_block_index + block_pointer).to(tl.int64)
            has_noisy_block = tl.load(fla_chunk_block_valid + block_pointer)
            noisy_state = clean_state

            for position in tl.range(0, BLOCK_SIZE):
                padded = block * BLOCK_SIZE + position
                noisy_index = tl.load(block_padded_noisy_index + padded).to(tl.int64)
                token_valid = has_noisy_block & tl.load(
                    block_padded_noisy_valid + padded
                )
                noisy_key_pointer = (
                    noisy_key + (noisy_index * H + query_head) * K + key_offset
                )
                noisy_value_pointer = (
                    noisy_value + (noisy_index * HV + value_head) * V + value_offset
                )
                key = tl.load(
                    noisy_key_pointer,
                    mask=token_valid & key_mask,
                    other=0.0,
                ).to(tl.float32)
                value = tl.load(
                    noisy_value_pointer,
                    mask=token_valid & value_mask,
                    other=0.0,
                ).to(tl.float32)
                log_decay = tl.load(
                    noisy_log_decay + noisy_index * HV + value_head,
                    mask=token_valid,
                    other=0.0,
                ).to(tl.float32)
                beta = tl.load(
                    noisy_beta + noisy_index * HV + value_head,
                    mask=token_valid,
                    other=0.0,
                ).to(tl.float32)
                noisy_state = _gated_delta_step(
                    noisy_state,
                    key,
                    value,
                    log_decay,
                    beta,
                )

            for position in tl.range(0, BLOCK_SIZE):
                padded = block * BLOCK_SIZE + position
                noisy_index = tl.load(block_padded_noisy_index + padded).to(tl.int64)
                token_valid = has_noisy_block & tl.load(
                    block_padded_noisy_valid + padded
                )
                query = tl.load(
                    noisy_query + (noisy_index * H + query_head) * K + key_offset,
                    mask=token_valid & key_mask,
                    other=0.0,
                ).to(tl.float32)
                output = tl.sum(noisy_state * query[:, None], axis=0) * SCALE
                tl.store(
                    noisy_output + (noisy_index * HV + value_head) * V + value_offset,
                    output,
                    mask=token_valid & value_mask,
                )

            for position in tl.range(0, BLOCK_SIZE):
                local_index = slot * BLOCK_SIZE + position
                clean_index = chunk_start + local_index
                token_valid = local_index < chunk_length
                key = tl.load(
                    clean_key + (clean_index * H + query_head) * K + key_offset,
                    mask=token_valid & key_mask,
                    other=0.0,
                ).to(tl.float32)
                value = tl.load(
                    clean_value + (clean_index * HV + value_head) * V + value_offset,
                    mask=token_valid & value_mask,
                    other=0.0,
                ).to(tl.float32)
                log_decay = tl.load(
                    clean_log_decay + clean_index * HV + value_head,
                    mask=token_valid,
                    other=0.0,
                ).to(tl.float32)
                beta = tl.load(
                    clean_beta + clean_index * HV + value_head,
                    mask=token_valid,
                    other=0.0,
                ).to(tl.float32)
                clean_state = _gated_delta_step(
                    clean_state,
                    key,
                    value,
                    log_decay,
                    beta,
                )

            if CHECKPOINT_COUNT > 0:
                boundary = slot + 1
                checkpoint_valid = (boundary < BLOCKS_PER_CHUNK) & (
                    boundary % CHECKPOINT_STRIDE == 0
                )
                checkpoint = tl.maximum(
                    boundary // CHECKPOINT_STRIDE - 1,
                    0,
                ).to(tl.int64)
                checkpoint_pointer = (
                    checkpoints
                    + (
                        ((chunk * CHECKPOINT_COUNT + checkpoint) * HV + value_head) * K
                        + key_offset[:, None]
                    )
                    * V
                    + value_offset[None, :]
                )
                tl.store(
                    checkpoint_pointer,
                    clean_state,
                    mask=checkpoint_valid & state_mask,
                )

    @triton.jit
    def _clean_state_at_block(
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        clean_states,
        checkpoints,
        clean_chunk_offsets,
        clean_chunk_lengths,
        chunk,
        query_head,
        value_head,
        block_slot,
        key_offset,
        value_offset,
        key_mask,
        value_mask,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        CHECKPOINT_STRIDE: tl.constexpr,
        CHECKPOINT_COUNT: tl.constexpr,
    ):
        state_mask = key_mask[:, None] & value_mask[None, :]
        base_pointer = (
            clean_states
            + ((chunk * HV + value_head) * K + key_offset[:, None]) * V
            + value_offset[None, :]
        )
        state = tl.load(
            base_pointer,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        checkpoint_boundary = (block_slot // CHECKPOINT_STRIDE) * CHECKPOINT_STRIDE

        if CHECKPOINT_COUNT > 0:
            checkpoint_index = tl.maximum(
                checkpoint_boundary // CHECKPOINT_STRIDE - 1,
                0,
            ).to(tl.int64)
            checkpoint_pointer = (
                checkpoints
                + (
                    ((chunk * CHECKPOINT_COUNT + checkpoint_index) * HV + value_head)
                    * K
                    + key_offset[:, None]
                )
                * V
                + value_offset[None, :]
            )
            checkpoint_state = tl.load(
                checkpoint_pointer,
                mask=(checkpoint_boundary > 0) & state_mask,
                other=0.0,
            ).to(tl.float32)
            state = tl.where(
                checkpoint_boundary > 0,
                checkpoint_state,
                state,
            )

        chunk_start = tl.load(clean_chunk_offsets + chunk).to(tl.int64)
        chunk_length = tl.load(clean_chunk_lengths + chunk).to(tl.int64)
        for replay_block in tl.range(checkpoint_boundary, block_slot):
            for position in tl.range(0, BLOCK_SIZE):
                local_index = replay_block * BLOCK_SIZE + position
                clean_index = chunk_start + local_index
                token_valid = local_index < chunk_length
                key = tl.load(
                    clean_key + (clean_index * H + query_head) * K + key_offset,
                    mask=token_valid & key_mask,
                    other=0.0,
                ).to(tl.float32)
                value = tl.load(
                    clean_value + (clean_index * HV + value_head) * V + value_offset,
                    mask=token_valid & value_mask,
                    other=0.0,
                ).to(tl.float32)
                log_decay = tl.load(
                    clean_log_decay + clean_index * HV + value_head,
                    mask=token_valid,
                    other=0.0,
                ).to(tl.float32)
                beta = tl.load(
                    clean_beta + clean_index * HV + value_head,
                    mask=token_valid,
                    other=0.0,
                ).to(tl.float32)
                state = _gated_delta_step(
                    state,
                    key,
                    value,
                    log_decay,
                    beta,
                )
        return state

    @triton.jit
    def _clean_state_at_position(
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        clean_chunk_offsets,
        clean_chunk_lengths,
        block_state,
        chunk,
        query_head,
        value_head,
        block_slot,
        target_position,
        key_offset,
        value_offset,
        key_mask,
        value_mask,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        state = block_state
        chunk_start = tl.load(clean_chunk_offsets + chunk).to(tl.int64)
        chunk_length = tl.load(clean_chunk_lengths + chunk).to(tl.int64)
        for position in tl.range(0, target_position):
            local_index = block_slot * BLOCK_SIZE + position
            clean_index = chunk_start + local_index
            token_valid = local_index < chunk_length
            key = tl.load(
                clean_key + (clean_index * H + query_head) * K + key_offset,
                mask=token_valid & key_mask,
                other=0.0,
            ).to(tl.float32)
            value = tl.load(
                clean_value + (clean_index * HV + value_head) * V + value_offset,
                mask=token_valid & value_mask,
                other=0.0,
            ).to(tl.float32)
            log_decay = tl.load(
                clean_log_decay + clean_index * HV + value_head,
                mask=token_valid,
                other=0.0,
            ).to(tl.float32)
            beta = tl.load(
                clean_beta + clean_index * HV + value_head,
                mask=token_valid,
                other=0.0,
            ).to(tl.float32)
            state = _gated_delta_step(
                state,
                key,
                value,
                log_decay,
                beta,
            )
        return state

    @triton.jit
    def _noisy_state_at_position(
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        block_state,
        block,
        has_noisy_block,
        query_head,
        value_head,
        target_position,
        key_offset,
        value_offset,
        key_mask,
        value_mask,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        state = block_state
        for position in tl.range(0, target_position):
            padded = block * BLOCK_SIZE + position
            noisy_index = tl.load(block_padded_noisy_index + padded).to(tl.int64)
            token_valid = has_noisy_block & tl.load(block_padded_noisy_valid + padded)
            key = tl.load(
                noisy_key + (noisy_index * H + query_head) * K + key_offset,
                mask=token_valid & key_mask,
                other=0.0,
            ).to(tl.float32)
            value = tl.load(
                noisy_value + (noisy_index * HV + value_head) * V + value_offset,
                mask=token_valid & value_mask,
                other=0.0,
            ).to(tl.float32)
            log_decay = tl.load(
                noisy_log_decay + noisy_index * HV + value_head,
                mask=token_valid,
                other=0.0,
            ).to(tl.float32)
            beta = tl.load(
                noisy_beta + noisy_index * HV + value_head,
                mask=token_valid,
                other=0.0,
            ).to(tl.float32)
            state = _gated_delta_step(
                state,
                key,
                value,
                log_decay,
                beta,
            )
        return state

    @triton.jit
    def _fused_gated_delta_backward_kernel(
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        checkpoints,
        noisy_output_gradient,
        clean_key_gradient,
        clean_value_gradient,
        clean_log_decay_gradient,
        clean_beta_gradient,
        noisy_query_gradient,
        noisy_key_gradient,
        noisy_value_gradient,
        noisy_log_decay_gradient,
        noisy_beta_gradient,
        state_injections,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCKS_PER_CHUNK: tl.constexpr,
        CHECKPOINT_STRIDE: tl.constexpr,
        CHECKPOINT_COUNT: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        program = tl.program_id(0).to(tl.int64)
        chunk = program // H
        query_head = program % H
        group_size = HV // H
        value_tiles = tl.cdiv(V, BV)
        key_offset = tl.arange(0, BK)
        key_mask = key_offset < K

        block_slot = tl.arange(0, BLOCKS_PER_CHUNK)
        chunk_block_valid = tl.load(
            fla_chunk_block_valid + chunk * BLOCKS_PER_CHUNK + block_slot
        )
        last_block = tl.max(
            tl.where(chunk_block_valid, block_slot + 1, 0),
            axis=0,
        )
        chunk_start = tl.load(clean_chunk_offsets + chunk).to(tl.int64)
        chunk_length = tl.load(clean_chunk_lengths + chunk).to(tl.int64)

        for group_offset in tl.range(0, group_size):
            value_head = query_head * group_size + group_offset
            for value_tile in tl.range(0, value_tiles):
                value_offset = value_tile * BV + tl.arange(0, BV)
                value_mask = value_offset < V
                state_mask = key_mask[:, None] & value_mask[None, :]
                clean_state_gradient = tl.zeros(
                    (BK, BV),
                    dtype=tl.float32,
                )

                for reverse_block in tl.range(0, last_block):
                    slot = last_block - 1 - reverse_block
                    clean_block_state = _clean_state_at_block(
                        clean_key,
                        clean_value,
                        clean_log_decay,
                        clean_beta,
                        clean_states,
                        checkpoints,
                        clean_chunk_offsets,
                        clean_chunk_lengths,
                        chunk,
                        query_head,
                        value_head,
                        slot,
                        key_offset,
                        value_offset,
                        key_mask,
                        value_mask,
                        H,
                        HV,
                        K,
                        V,
                        BLOCK_SIZE,
                        CHECKPOINT_STRIDE,
                        CHECKPOINT_COUNT,
                    )

                    # Reverse the clean block before adding the independent
                    # noisy seed VJP at this block's start state.
                    for reverse_position in tl.range(0, BLOCK_SIZE):
                        position = BLOCK_SIZE - 1 - reverse_position
                        local_index = slot * BLOCK_SIZE + position
                        clean_index = chunk_start + local_index
                        token_valid = local_index < chunk_length
                        token_state = _clean_state_at_position(
                            clean_key,
                            clean_value,
                            clean_log_decay,
                            clean_beta,
                            clean_chunk_offsets,
                            clean_chunk_lengths,
                            clean_block_state,
                            chunk,
                            query_head,
                            value_head,
                            slot,
                            position,
                            key_offset,
                            value_offset,
                            key_mask,
                            value_mask,
                            H,
                            HV,
                            K,
                            V,
                            BLOCK_SIZE,
                        )
                        key_pointer = (
                            clean_key + (clean_index * H + query_head) * K + key_offset
                        )
                        value_pointer = (
                            clean_value
                            + (clean_index * HV + value_head) * V
                            + value_offset
                        )
                        key = tl.load(
                            key_pointer,
                            mask=token_valid & key_mask,
                            other=0.0,
                        ).to(tl.float32)
                        value = tl.load(
                            value_pointer,
                            mask=token_valid & value_mask,
                            other=0.0,
                        ).to(tl.float32)
                        log_decay_pointer = (
                            clean_log_decay + clean_index * HV + value_head
                        )
                        beta_pointer = clean_beta + clean_index * HV + value_head
                        log_decay = tl.load(
                            log_decay_pointer,
                            mask=token_valid,
                            other=0.0,
                        ).to(tl.float32)
                        beta = tl.load(
                            beta_pointer,
                            mask=token_valid,
                            other=0.0,
                        ).to(tl.float32)
                        (
                            clean_state_gradient,
                            key_gradient,
                            value_gradient,
                            log_decay_gradient,
                            beta_gradient,
                        ) = _gated_delta_step_vjp(
                            token_state,
                            key,
                            value,
                            log_decay,
                            beta,
                            clean_state_gradient,
                        )

                        key_gradient_pointer = (
                            clean_key_gradient
                            + (clean_index * H + query_head) * K
                            + key_offset
                        )
                        prior_key_gradient = tl.load(
                            key_gradient_pointer,
                            mask=token_valid & key_mask,
                            other=0.0,
                        )
                        tl.store(
                            key_gradient_pointer,
                            prior_key_gradient + key_gradient,
                            mask=token_valid & key_mask,
                        )
                        tl.store(
                            clean_value_gradient
                            + (clean_index * HV + value_head) * V
                            + value_offset,
                            value_gradient,
                            mask=token_valid & value_mask,
                        )
                        prior_log_decay_gradient = tl.load(
                            clean_log_decay_gradient + clean_index * HV + value_head,
                            mask=token_valid,
                            other=0.0,
                        )
                        tl.store(
                            clean_log_decay_gradient + clean_index * HV + value_head,
                            prior_log_decay_gradient + log_decay_gradient,
                            mask=token_valid,
                        )
                        prior_beta_gradient = tl.load(
                            clean_beta_gradient + clean_index * HV + value_head,
                            mask=token_valid,
                            other=0.0,
                        )
                        tl.store(
                            clean_beta_gradient + clean_index * HV + value_head,
                            prior_beta_gradient + beta_gradient,
                            mask=token_valid,
                        )

                    block_pointer = chunk * BLOCKS_PER_CHUNK + slot
                    block = tl.load(fla_chunk_block_index + block_pointer).to(tl.int64)
                    has_noisy_block = tl.load(fla_chunk_block_valid + block_pointer)
                    noisy_final_state = _noisy_state_at_position(
                        noisy_key,
                        noisy_value,
                        noisy_log_decay,
                        noisy_beta,
                        block_padded_noisy_index,
                        block_padded_noisy_valid,
                        clean_block_state,
                        block,
                        has_noisy_block,
                        query_head,
                        value_head,
                        BLOCK_SIZE,
                        key_offset,
                        value_offset,
                        key_mask,
                        value_mask,
                        H,
                        HV,
                        K,
                        V,
                        BLOCK_SIZE,
                    )
                    noisy_state_gradient = tl.zeros(
                        (BK, BV),
                        dtype=tl.float32,
                    )
                    for position in tl.range(0, BLOCK_SIZE):
                        padded = block * BLOCK_SIZE + position
                        noisy_index = tl.load(block_padded_noisy_index + padded).to(
                            tl.int64
                        )
                        token_valid = has_noisy_block & tl.load(
                            block_padded_noisy_valid + padded
                        )
                        query = tl.load(
                            noisy_query
                            + (noisy_index * H + query_head) * K
                            + key_offset,
                            mask=token_valid & key_mask,
                            other=0.0,
                        ).to(tl.float32)
                        output_gradient = tl.load(
                            noisy_output_gradient
                            + (noisy_index * HV + value_head) * V
                            + value_offset,
                            mask=token_valid & value_mask,
                            other=0.0,
                        ).to(tl.float32)
                        noisy_state_gradient += (
                            query[:, None] * output_gradient[None, :] * SCALE
                        )
                        query_gradient = (
                            tl.sum(
                                noisy_final_state * output_gradient[None, :],
                                axis=1,
                            )
                            * SCALE
                        )
                        query_gradient_pointer = (
                            noisy_query_gradient
                            + (noisy_index * H + query_head) * K
                            + key_offset
                        )
                        prior_query_gradient = tl.load(
                            query_gradient_pointer,
                            mask=token_valid & key_mask,
                            other=0.0,
                        )
                        tl.store(
                            query_gradient_pointer,
                            prior_query_gradient + query_gradient,
                            mask=token_valid & key_mask,
                        )

                    for reverse_position in tl.range(0, BLOCK_SIZE):
                        position = BLOCK_SIZE - 1 - reverse_position
                        padded = block * BLOCK_SIZE + position
                        noisy_index = tl.load(block_padded_noisy_index + padded).to(
                            tl.int64
                        )
                        token_valid = has_noisy_block & tl.load(
                            block_padded_noisy_valid + padded
                        )
                        token_state = _noisy_state_at_position(
                            noisy_key,
                            noisy_value,
                            noisy_log_decay,
                            noisy_beta,
                            block_padded_noisy_index,
                            block_padded_noisy_valid,
                            clean_block_state,
                            block,
                            has_noisy_block,
                            query_head,
                            value_head,
                            position,
                            key_offset,
                            value_offset,
                            key_mask,
                            value_mask,
                            H,
                            HV,
                            K,
                            V,
                            BLOCK_SIZE,
                        )
                        key_pointer = (
                            noisy_key + (noisy_index * H + query_head) * K + key_offset
                        )
                        value_pointer = (
                            noisy_value
                            + (noisy_index * HV + value_head) * V
                            + value_offset
                        )
                        key = tl.load(
                            key_pointer,
                            mask=token_valid & key_mask,
                            other=0.0,
                        ).to(tl.float32)
                        value = tl.load(
                            value_pointer,
                            mask=token_valid & value_mask,
                            other=0.0,
                        ).to(tl.float32)
                        log_decay_pointer = (
                            noisy_log_decay + noisy_index * HV + value_head
                        )
                        beta_pointer = noisy_beta + noisy_index * HV + value_head
                        log_decay = tl.load(
                            log_decay_pointer,
                            mask=token_valid,
                            other=0.0,
                        ).to(tl.float32)
                        beta = tl.load(
                            beta_pointer,
                            mask=token_valid,
                            other=0.0,
                        ).to(tl.float32)
                        (
                            noisy_state_gradient,
                            key_gradient,
                            value_gradient,
                            log_decay_gradient,
                            beta_gradient,
                        ) = _gated_delta_step_vjp(
                            token_state,
                            key,
                            value,
                            log_decay,
                            beta,
                            noisy_state_gradient,
                        )

                        key_gradient_pointer = (
                            noisy_key_gradient
                            + (noisy_index * H + query_head) * K
                            + key_offset
                        )
                        prior_key_gradient = tl.load(
                            key_gradient_pointer,
                            mask=token_valid & key_mask,
                            other=0.0,
                        )
                        tl.store(
                            key_gradient_pointer,
                            prior_key_gradient + key_gradient,
                            mask=token_valid & key_mask,
                        )
                        tl.store(
                            noisy_value_gradient
                            + (noisy_index * HV + value_head) * V
                            + value_offset,
                            value_gradient,
                            mask=token_valid & value_mask,
                        )
                        prior_log_decay_gradient = tl.load(
                            noisy_log_decay_gradient + noisy_index * HV + value_head,
                            mask=token_valid,
                            other=0.0,
                        )
                        tl.store(
                            noisy_log_decay_gradient + noisy_index * HV + value_head,
                            prior_log_decay_gradient + log_decay_gradient,
                            mask=token_valid,
                        )
                        prior_beta_gradient = tl.load(
                            noisy_beta_gradient + noisy_index * HV + value_head,
                            mask=token_valid,
                            other=0.0,
                        )
                        tl.store(
                            noisy_beta_gradient + noisy_index * HV + value_head,
                            prior_beta_gradient + beta_gradient,
                            mask=token_valid,
                        )

                    clean_state_gradient += noisy_state_gradient

                tl.store(
                    state_injections
                    + ((chunk * HV + value_head) * K + key_offset[:, None]) * V
                    + value_offset[None, :],
                    clean_state_gradient,
                    mask=state_mask,
                )


@dataclass(frozen=True, slots=True)
class FusedGatedDeltaGradients:
    clean_key: torch.Tensor
    clean_value: torch.Tensor
    clean_log_decay: torch.Tensor
    clean_beta: torch.Tensor
    noisy_query: torch.Tensor
    noisy_key: torch.Tensor
    noisy_value: torch.Tensor
    noisy_log_decay: torch.Tensor
    noisy_beta: torch.Tensor
    state_injections: torch.Tensor


def fused_gated_delta_forward(
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    clean_log_decay: torch.Tensor,
    clean_beta: torch.Tensor,
    noisy_query: torch.Tensor,
    noisy_key: torch.Tensor,
    noisy_value: torch.Tensor,
    noisy_log_decay: torch.Tensor,
    noisy_beta: torch.Tensor,
    clean_states: torch.Tensor,
    clean_cu_seqlens: torch.Tensor,
    clean_fla_chunk_indices: torch.Tensor,
    clean_chunk_cu_seqlens: torch.Tensor,
    clean_chunk_offsets: torch.Tensor,
    clean_chunk_lengths: torch.Tensor,
    fla_chunk_block_index: torch.Tensor,
    fla_chunk_block_valid: torch.Tensor,
    block_padded_noisy_index: torch.Tensor,
    block_padded_noisy_valid: torch.Tensor,
    *,
    block_size: int,
    checkpoint_stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run block-final noisy GDR and retain strided clean-state checkpoints."""
    _validate_inputs(
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        clean_cu_seqlens,
        clean_fla_chunk_indices,
        clean_chunk_cu_seqlens,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        block_size,
        checkpoint_stride,
    )
    _require_triton(clean_key)

    chunk_count = clean_chunk_offsets.numel()
    value_heads = clean_value.shape[2]
    key_size = clean_key.shape[-1]
    value_size = clean_value.shape[-1]
    checkpoint_count = _checkpoint_count(block_size, checkpoint_stride)
    checkpoints = torch.empty(
        1,
        chunk_count,
        checkpoint_count,
        value_heads,
        key_size,
        value_size,
        dtype=torch.bfloat16,
        device=clean_key.device,
    )
    output = torch.empty_like(noisy_value)
    if chunk_count == 0 or noisy_value.shape[1] == 0:
        return output, checkpoints

    key_block = triton.next_power_of_2(key_size)
    value_tiles = triton.cdiv(value_size, _BLOCK_VALUE)
    grid = (chunk_count * value_heads * value_tiles,)
    _fused_gated_delta_forward_kernel[grid](
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        output,
        checkpoints,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        H=clean_key.shape[2],
        HV=value_heads,
        K=key_size,
        V=value_size,
        BK=key_block,
        BV=_BLOCK_VALUE,
        BLOCK_SIZE=block_size,
        BLOCKS_PER_CHUNK=_CHUNK_SIZE // block_size,
        CHECKPOINT_STRIDE=checkpoint_stride,
        CHECKPOINT_COUNT=checkpoint_count,
        SCALE=key_size**-0.5,
        num_warps=1,
        num_stages=3,
    )
    return output, checkpoints


def fused_gated_delta_backward(
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    clean_log_decay: torch.Tensor,
    clean_beta: torch.Tensor,
    noisy_query: torch.Tensor,
    noisy_key: torch.Tensor,
    noisy_value: torch.Tensor,
    noisy_log_decay: torch.Tensor,
    noisy_beta: torch.Tensor,
    clean_states: torch.Tensor,
    noisy_output_gradient: torch.Tensor,
    checkpoints: torch.Tensor,
    clean_cu_seqlens: torch.Tensor,
    clean_fla_chunk_indices: torch.Tensor,
    clean_chunk_cu_seqlens: torch.Tensor,
    clean_chunk_offsets: torch.Tensor,
    clean_chunk_lengths: torch.Tensor,
    fla_chunk_block_index: torch.Tensor,
    fla_chunk_block_valid: torch.Tensor,
    block_padded_noisy_index: torch.Tensor,
    block_padded_noisy_valid: torch.Tensor,
    *,
    block_size: int,
    checkpoint_stride: int,
) -> FusedGatedDeltaGradients:
    """Differentiate the fused block-final recurrence in normalized Q/K space."""
    _validate_inputs(
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        clean_cu_seqlens,
        clean_fla_chunk_indices,
        clean_chunk_cu_seqlens,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        block_size,
        checkpoint_stride,
    )
    _validate_backward_inputs(
        noisy_value,
        noisy_output_gradient,
        clean_states,
        checkpoints,
        block_size,
        checkpoint_stride,
    )
    _require_triton(clean_key)

    gradients = FusedGatedDeltaGradients(
        clean_key=torch.zeros_like(clean_key, dtype=torch.float32),
        clean_value=torch.zeros_like(clean_value, dtype=torch.float32),
        clean_log_decay=torch.zeros_like(clean_log_decay, dtype=torch.float32),
        clean_beta=torch.zeros_like(clean_beta, dtype=torch.float32),
        noisy_query=torch.zeros_like(noisy_query, dtype=torch.float32),
        noisy_key=torch.zeros_like(noisy_key, dtype=torch.float32),
        noisy_value=torch.zeros_like(noisy_value, dtype=torch.float32),
        noisy_log_decay=torch.zeros_like(noisy_log_decay, dtype=torch.float32),
        noisy_beta=torch.zeros_like(noisy_beta, dtype=torch.float32),
        state_injections=torch.zeros_like(clean_states, dtype=torch.float32),
    )
    chunk_count = clean_chunk_offsets.numel()
    if chunk_count == 0 or noisy_value.shape[1] == 0:
        return gradients

    key_size = clean_key.shape[-1]
    value_size = clean_value.shape[-1]
    key_block = triton.next_power_of_2(key_size)
    checkpoint_count = _checkpoint_count(block_size, checkpoint_stride)
    grid = (chunk_count * clean_key.shape[2],)
    _fused_gated_delta_backward_kernel[grid](
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        checkpoints,
        noisy_output_gradient,
        gradients.clean_key,
        gradients.clean_value,
        gradients.clean_log_decay,
        gradients.clean_beta,
        gradients.noisy_query,
        gradients.noisy_key,
        gradients.noisy_value,
        gradients.noisy_log_decay,
        gradients.noisy_beta,
        gradients.state_injections,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
        H=clean_key.shape[2],
        HV=clean_value.shape[2],
        K=key_size,
        V=value_size,
        BK=key_block,
        BV=_BLOCK_VALUE,
        BLOCK_SIZE=block_size,
        BLOCKS_PER_CHUNK=_CHUNK_SIZE // block_size,
        CHECKPOINT_STRIDE=checkpoint_stride,
        CHECKPOINT_COUNT=checkpoint_count,
        SCALE=key_size**-0.5,
        num_warps=1,
        num_stages=1,
    )
    return gradients


def _checkpoint_count(block_size: int, checkpoint_stride: int) -> int:
    return (_CHUNK_SIZE // block_size - 1) // checkpoint_stride


def _validate_backward_inputs(
    noisy_value: torch.Tensor,
    noisy_output_gradient: torch.Tensor,
    clean_states: torch.Tensor,
    checkpoints: torch.Tensor,
    block_size: int,
    checkpoint_stride: int,
) -> None:
    if noisy_output_gradient.shape != noisy_value.shape:
        raise ValueError("noisy output gradient must match noisy value shape")
    if noisy_output_gradient.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("noisy output gradient must use BF16 or FP32 precision")
    checkpoint_shape = (
        clean_states.shape[0],
        clean_states.shape[1],
        _checkpoint_count(block_size, checkpoint_stride),
        *clean_states.shape[2:],
    )
    if checkpoints.shape != checkpoint_shape:
        raise ValueError(f"checkpoints must have shape {checkpoint_shape}")
    if checkpoints.dtype != torch.bfloat16:
        raise ValueError("checkpoints must use BF16 precision")
    if noisy_output_gradient.device != noisy_value.device:
        raise ValueError("noisy output gradient must be on the input device")
    if checkpoints.device != clean_states.device:
        raise ValueError("checkpoints must be on the input device")
    if not noisy_output_gradient.is_contiguous() or not checkpoints.is_contiguous():
        raise ValueError("output gradient and checkpoints must be contiguous")


def _require_triton(tensor: torch.Tensor) -> None:
    if _TRITON_IMPORT_ERROR is not None:
        raise LinearAttentionCapabilityError(
            "fused GDR requires Triton"
        ) from _TRITON_IMPORT_ERROR
    if tensor.device.type != "cuda":
        raise LinearAttentionCapabilityError("fused GDR requires CUDA")


def _validate_inputs(
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    clean_log_decay: torch.Tensor,
    clean_beta: torch.Tensor,
    noisy_query: torch.Tensor,
    noisy_key: torch.Tensor,
    noisy_value: torch.Tensor,
    noisy_log_decay: torch.Tensor,
    noisy_beta: torch.Tensor,
    clean_states: torch.Tensor,
    clean_cu_seqlens: torch.Tensor,
    clean_fla_chunk_indices: torch.Tensor,
    clean_chunk_cu_seqlens: torch.Tensor,
    clean_chunk_offsets: torch.Tensor,
    clean_chunk_lengths: torch.Tensor,
    fla_chunk_block_index: torch.Tensor,
    fla_chunk_block_valid: torch.Tensor,
    block_padded_noisy_index: torch.Tensor,
    block_padded_noisy_valid: torch.Tensor,
    block_size: int,
    checkpoint_stride: int,
) -> None:
    if block_size <= 0 or _CHUNK_SIZE % block_size:
        raise ValueError("block_size must be a positive divisor of 64")
    blocks_per_chunk = _CHUNK_SIZE // block_size
    if checkpoint_stride <= 0 or blocks_per_chunk % checkpoint_stride:
        raise ValueError("checkpoint stride must divide blocks per chunk")
    if clean_key.ndim != 4 or clean_key.shape[0] != 1:
        raise ValueError("clean key must have shape [1, tokens, heads, K]")
    if noisy_query.ndim != 4 or noisy_query.shape[0] != 1:
        raise ValueError("noisy query must have shape [1, tokens, heads, K]")
    if noisy_key.shape != noisy_query.shape:
        raise ValueError("noisy query and key must have identical shapes")
    if clean_key.shape[2:] != noisy_key.shape[2:]:
        raise ValueError("clean and noisy key topology must match")
    if clean_value.ndim != 4 or noisy_value.ndim != 4:
        raise ValueError("clean and noisy value tensors must have rank four")
    if clean_value.shape[0] != 1 or noisy_value.shape[0] != 1:
        raise ValueError("value tensors must have physical batch size one")
    if clean_value.shape[2:] != noisy_value.shape[2:]:
        raise ValueError("clean and noisy value topology must match")
    if clean_key.shape[:2] != clean_value.shape[:2]:
        raise ValueError("clean key and value token dimensions must match")
    if noisy_key.shape[:2] != noisy_value.shape[:2]:
        raise ValueError("noisy key and value token dimensions must match")
    query_heads = clean_key.shape[2]
    value_heads = clean_value.shape[2]
    if query_heads == 0 or value_heads % query_heads:
        raise ValueError("value heads must be divisible by query heads")
    if clean_key.shape[-1] == 0 or clean_key.shape[-1] > 256:
        raise ValueError("key size must be in [1, 256]")
    if clean_value.shape[-1] == 0:
        raise ValueError("value size must be positive")

    clean_tokens = clean_key.shape[1]
    noisy_tokens = noisy_key.shape[1]
    if clean_log_decay.shape != (1, clean_tokens, value_heads):
        raise ValueError("clean log decay must match the clean value topology")
    if noisy_log_decay.shape != (1, noisy_tokens, value_heads):
        raise ValueError("noisy log decay must match the noisy value topology")
    if clean_beta.shape != clean_log_decay.shape:
        raise ValueError("clean beta must match clean log decay")
    if noisy_beta.shape != noisy_log_decay.shape:
        raise ValueError("noisy beta must match noisy log decay")
    if any(
        tensor.dtype != torch.bfloat16
        for tensor in (
            clean_key,
            clean_value,
            clean_beta,
            noisy_query,
            noisy_key,
            noisy_value,
            noisy_beta,
            clean_states,
        )
    ):
        raise ValueError("Q/K/V/beta and clean states must use BF16 precision")
    if clean_log_decay.dtype != torch.float32 or noisy_log_decay.dtype != torch.float32:
        raise ValueError("log decay must use FP32 precision")

    chunk_count = clean_chunk_offsets.numel()
    expected_states = (
        1,
        chunk_count,
        value_heads,
        clean_key.shape[-1],
        clean_value.shape[-1],
    )
    if clean_states.shape != expected_states:
        raise ValueError(f"clean states must have shape {expected_states}")
    if clean_cu_seqlens.ndim != 1 or clean_cu_seqlens.numel() < 1:
        raise ValueError("clean cumulative lengths must have rank one")
    if clean_fla_chunk_indices.shape != (chunk_count, 2):
        raise ValueError("clean FLA chunk indices must have shape [chunks, 2]")
    if clean_chunk_cu_seqlens.shape != clean_cu_seqlens.shape:
        raise ValueError("clean chunk offsets must align with clean documents")
    if clean_chunk_offsets.shape != (chunk_count,):
        raise ValueError("clean chunk offsets must describe every clean chunk")
    if clean_chunk_lengths.shape != (chunk_count,):
        raise ValueError("clean chunk lengths must match clean chunk offsets")
    dense_shape = (chunk_count, blocks_per_chunk)
    if fla_chunk_block_index.shape != dense_shape:
        raise ValueError(f"FLA chunk block index must have shape {dense_shape}")
    if fla_chunk_block_valid.shape != dense_shape:
        raise ValueError(f"FLA chunk block validity must have shape {dense_shape}")
    block_count = block_padded_noisy_index.shape[0]
    if block_padded_noisy_index.shape != (block_count, block_size):
        raise ValueError("padded noisy index must have one row per diffusion block")
    if block_padded_noisy_valid.shape != (block_count, block_size):
        raise ValueError("padded noisy validity must match padded noisy index")
    if fla_chunk_block_index.dtype != torch.long:
        raise ValueError("FLA chunk block index must use torch.long")
    if block_padded_noisy_index.dtype != torch.long:
        raise ValueError("padded noisy index must use torch.long")
    if fla_chunk_block_valid.dtype != torch.bool:
        raise ValueError("FLA chunk block validity must use torch.bool")
    if block_padded_noisy_valid.dtype != torch.bool:
        raise ValueError("padded noisy validity must use torch.bool")
    integer_tensors = (
        clean_cu_seqlens,
        clean_fla_chunk_indices,
        clean_chunk_cu_seqlens,
        clean_chunk_offsets,
        clean_chunk_lengths,
    )
    if any(
        tensor.dtype not in (torch.int32, torch.int64) for tensor in integer_tensors
    ):
        raise ValueError("clean schedule offsets must use integer precision")

    tensors = (
        clean_key,
        clean_value,
        clean_log_decay,
        clean_beta,
        noisy_query,
        noisy_key,
        noisy_value,
        noisy_log_decay,
        noisy_beta,
        clean_states,
        clean_cu_seqlens,
        clean_fla_chunk_indices,
        clean_chunk_cu_seqlens,
        clean_chunk_offsets,
        clean_chunk_lengths,
        fla_chunk_block_index,
        fla_chunk_block_valid,
        block_padded_noisy_index,
        block_padded_noisy_valid,
    )
    if any(tensor.device != clean_key.device for tensor in tensors):
        raise ValueError("data and schedule tensors must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("data and schedule tensors must be contiguous")


__all__ = [
    "FusedGatedDeltaGradients",
    "fused_gated_delta_backward",
    "fused_gated_delta_forward",
]
