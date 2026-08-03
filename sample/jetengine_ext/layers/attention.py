from __future__ import annotations

import torch
from torch import nn

from jetengine_ext.engine.sequence import RunType
from jetengine_ext.utils.context import get_context

try:  # Optional in the CPU-only correctness environment.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised indirectly by CPU tests
    triton = None
    tl = None

try:  # These kernels remain the legacy SDAR CUDA fast path.
    from jetengine_ext.kernels.triton.attention import sparse_attn_varlen
except (ImportError, RuntimeError):  # pragma: no cover - platform dependent
    sparse_attn_varlen = None

try:
    from flash_attn import flash_attn_with_kvcache
except (ImportError, RuntimeError):  # pragma: no cover - platform dependent
    flash_attn_with_kvcache = None


if triton is not None:

    @triton.jit
    def store_kvcache_kernel(
        key_ptr,
        key_stride,
        value_ptr,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D: tl.constexpr,
    ):
        idx = tl.program_id(0)
        key_offsets = idx * key_stride + tl.arange(0, D)
        value_offsets = idx * value_stride + tl.arange(0, D)
        key = tl.load(key_ptr + key_offsets)
        value = tl.load(value_ptr + value_offsets)
        slot = tl.load(slot_mapping_ptr + idx)
        cache_offsets = slot * D + tl.arange(0, D)
        tl.store(k_cache_ptr + cache_offsets, key)
        tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Store flattened token K/V, using Triton on CUDA and indexing on CPU."""

    if slot_mapping.numel() != key.shape[0]:
        raise ValueError("slot_mapping must contain one entry per token")
    flat_k = k_cache.view(-1, *k_cache.shape[-2:])
    flat_v = v_cache.view(-1, *v_cache.shape[-2:])
    if triton is not None and key.is_cuda:
        num_tokens, num_heads, head_dim = key.shape
        width = num_heads * head_dim
        store_kvcache_kernel[(num_tokens,)](
            key,
            key.stride(0),
            value,
            value.stride(0),
            k_cache,
            v_cache,
            slot_mapping,
            width,
        )
        return
    indices = slot_mapping.to(device=flat_k.device, dtype=torch.long)
    with torch.no_grad():
        flat_k.index_copy_(0, indices, key.detach().to(flat_k.dtype))
        flat_v.index_copy_(0, indices, value.detach().to(flat_v.dtype))


class Attention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        raise NotImplementedError


def _eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    causal_current: bool,
    prefix_length: int,
) -> torch.Tensor:
    if query.shape[1] % key.shape[1]:
        raise ValueError("query heads must be divisible by KV heads")
    repeats = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(repeats, dim=1)
    value = value.repeat_interleave(repeats, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query.float(), key.float()) * scale
    if causal_current:
        query_index = torch.arange(query.shape[0], device=query.device)[:, None]
        key_index = torch.arange(key.shape[0], device=query.device)[None, :]
        allowed = key_index <= prefix_length + query_index
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, value.float()).to(
        query.dtype
    )


class Qwen35PagedAttention(Attention):
    """Correctness-first Qwen3.5 paged attention with explicit store modes."""

    def _prefix(
        self, batch_index: int, prefix_length: int, block_tables: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prefix_length == 0:
            shape = (0, self.num_kv_heads, self.head_dim)
            return self.k_cache.new_empty(shape), self.v_cache.new_empty(shape)
        if not self.k_cache.numel() or not self.v_cache.numel():
            raise RuntimeError("Qwen3.5 attention cache is not allocated")
        page_size = self.k_cache.shape[1]
        positions = torch.arange(prefix_length, device=self.k_cache.device)
        page_offsets = positions.div(page_size, rounding_mode="floor")
        token_offsets = positions.remainder(page_size)
        page_ids = block_tables[batch_index, page_offsets].to(
            device=self.k_cache.device, dtype=torch.long
        )
        return (
            self.k_cache[page_ids, token_offsets],
            self.v_cache[page_ids, token_offsets],
        )

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        query = query.view(-1, self.num_heads, self.head_dim)
        key = key.view(-1, self.num_kv_heads, self.head_dim)
        value = value.view(-1, self.num_kv_heads, self.head_dim)
        context = get_context()
        if context.run_type not in (RunType.PREFILL, RunType.DENOISE, RunType.COMMIT):
            raise RuntimeError("Qwen3.5 attention requires an explicit execution mode")
        if context.valid_lengths is None:
            if context.context_lens is not None and context.context_lens.numel() > 1:
                batch_size = int(context.context_lens.numel())
                if query.shape[0] % batch_size:
                    raise ValueError("flattened token count must divide the batch size")
                lengths = [query.shape[0] // batch_size] * batch_size
            else:
                lengths = [query.shape[0]]
        else:
            lengths = [int(length) for length in context.valid_lengths.tolist()]
        if sum(lengths) != query.shape[0]:
            raise ValueError("valid_lengths must sum to the flattened token count")

        outputs = []
        offset = 0
        for batch_index, length in enumerate(lengths):
            q_part = query[offset : offset + length]
            k_part = key[offset : offset + length]
            v_part = value[offset : offset + length]
            if context.run_type is RunType.PREFILL:
                prefix_length = 0
                all_key, all_value = k_part, v_part
            else:
                if context.context_lens is None or context.block_tables is None:
                    raise RuntimeError("DENOISE/COMMIT attention requires prefix cache metadata")
                prefix_length = int(context.context_lens[batch_index])
                prefix_key, prefix_value = self._prefix(
                    batch_index, prefix_length, context.block_tables
                )
                all_key = torch.cat((prefix_key.to(k_part.dtype), k_part), dim=0)
                all_value = torch.cat((prefix_value.to(v_part.dtype), v_part), dim=0)
            outputs.append(
                _eager_attention(
                    q_part,
                    all_key,
                    all_value,
                    scale=self.scale,
                    causal_current=context.run_type is not RunType.DENOISE,
                    prefix_length=prefix_length,
                )
            )
            offset += length

        if context.run_type in (RunType.PREFILL, RunType.COMMIT):
            if context.slot_mapping is None:
                raise RuntimeError("PREFILL/COMMIT attention requires slot_mapping")
            if self.k_cache.numel() and self.v_cache.numel():
                store_kvcache(
                    key,
                    value,
                    self.k_cache,
                    self.v_cache,
                    context.slot_mapping,
                )
        return torch.cat(outputs, dim=0)


class BlockAttention(Attention):
    """Legacy SDAR attention. CUDA kernels remain unchanged when installed."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        if context.run_type is RunType.PREFILL:
            if k_cache.numel() and v_cache.numel():
                store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
            if sparse_attn_varlen is not None and q.is_cuda:
                output = sparse_attn_varlen(
                    q,
                    k,
                    v,
                    cu_seqlens_q=context.cu_seqlens_q,
                    cu_seqlens_k=context.cu_seqlens_k,
                    staircase_size=context.block_length,
                )
            else:
                boundaries = context.cu_seqlens_q.tolist()
                output = torch.cat(
                    [
                        _eager_attention(
                            q[start:end],
                            k[start:end],
                            v[start:end],
                            scale=self.scale,
                            causal_current=True,
                            prefix_length=0,
                        )
                        for start, end in zip(boundaries, boundaries[1:], strict=True)
                    ],
                    dim=0,
                )
        else:
            # The prior flash-attn call passed current K/V in both modes, which
            # mutates its cache even during DENOISE. Reuse the explicit eager
            # lifecycle implementation so DENOISE is read-only and COMMIT is
            # causal, variable-length, and persistent.
            paged = Qwen35PagedAttention(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                scale=self.scale,
                num_kv_heads=self.num_kv_heads,
            )
            paged.k_cache = k_cache
            paged.v_cache = v_cache
            output = paged(q, k, v)
        return output.view(-1, self.num_heads * self.head_dim)


__all__ = ["Attention", "BlockAttention", "Qwen35PagedAttention", "store_kvcache"]
