from __future__ import annotations

import logging

import numpy as np
import torch
from torch.nn import functional as F

from jetengine_ext.config import Config
from jetengine_ext.engine.block_manager import BlockManager
from jetengine_ext.engine.sequence import RunType, Sequence, SequenceStatus
from jetengine_ext.engine.state_manager import StateManager
from jetengine_ext.layers.sampler import top_k_logits, top_p_logits


def _compute_probs(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Return the sampling distribution and unfiltered confidence values."""

    if not torch.isfinite(logits).all():
        num_bad = (~torch.isfinite(logits)).sum().item()
        logging.getLogger(__name__).warning(
            "[_compute_probs] non-finite logits: %s entries; clamping to finite",
            num_bad,
        )
        logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
    probs_raw = F.softmax(logits, dim=-1)
    sampling_logits = logits
    if temperature == 0.0:
        sampling_logits = torch.where(
            sampling_logits >= sampling_logits.max(dim=-1, keepdim=True).values,
            sampling_logits,
            torch.full_like(sampling_logits, float("-inf")),
        )
    elif temperature != 1.0:
        sampling_logits = sampling_logits / temperature
    if top_k > 0:
        sampling_logits = top_k_logits(sampling_logits, top_k)
    if top_p < 1.0:
        sampling_logits = top_p_logits(sampling_logits, top_p)
    return F.softmax(sampling_logits, dim=-1), probs_raw


class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.mask_token_id = config.mask_token_id
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )
        self.state_manager = StateManager(self.max_num_seqs)
        self.consistent_sampling_params = False
        self.running: list[Sequence] = []

    def add(self, seq: Sequence) -> None:
        self.state_manager.allocate(seq)
        self.running.append(seq)

    def is_finished(self) -> bool:
        return not self.running

    def schedule(self) -> tuple[list[Sequence], RunType] | tuple[None, None]:
        prefill_candidates = [
            seq for seq in self.running if seq.status is SequenceStatus.WAITING
        ]
        if prefill_candidates:
            prefill_batch: list[Sequence] = []
            for seq in prefill_candidates:
                if (
                    len(prefill_batch) < self.max_num_seqs
                    and self.block_manager.can_allocate(seq)
                ):
                    try:
                        self.block_manager.allocate(seq)
                    except Exception:
                        self.abort([seq])
                        raise
                    seq.status = SequenceStatus.PREFILLING
                    prefill_batch.append(seq)
            if prefill_batch:
                return prefill_batch, RunType.PREFILL

        commit_batch = [
            seq
            for seq in self.running
            if seq.status is SequenceStatus.COMMITTING
        ][: self.max_num_seqs]
        if commit_batch:
            return commit_batch, RunType.COMMIT

        denoise_candidates = [
            seq for seq in self.running if seq.status is SequenceStatus.DENOISING
        ]
        if denoise_candidates:
            denoise_batch: list[Sequence] = []
            for seq in denoise_candidates:
                num_new_blocks = seq.num_new_blocks_needed(
                    self.block_manager.block_size
                )
                if (
                    len(denoise_batch) < self.max_num_seqs
                    and self.block_manager.can_append_blocks(num_new_blocks)
                ):
                    try:
                        self.block_manager.append_blocks(seq, num_new_blocks)
                    except Exception:
                        self.abort([seq])
                        raise
                    denoise_batch.append(seq)
            if denoise_batch:
                return denoise_batch, RunType.DENOISE

        return None, None

    def postprocess(
        self,
        seqs: list[Sequence],
        logits: torch.Tensor | None,
        run_type: RunType,
    ) -> None:
        try:
            if run_type is RunType.PREFILL:
                for seq in seqs:
                    seq.num_cached_tokens = len(seq)
                    seq.status = SequenceStatus.DENOISING
            elif run_type is RunType.DENOISE:
                if logits is None:
                    raise TypeError("DENOISE requires logits")
                self._postprocess_denoise(seqs, logits)
            elif run_type is RunType.COMMIT:
                for seq in seqs:
                    if seq.status is not SequenceStatus.COMMITTING:
                        raise RuntimeError("COMMIT requires pending commit tokens")
                    seq.commit_pending()
                    seq.num_cached_tokens = len(seq)
                    seq.num_to_transfer = 0
            else:
                raise ValueError(f"unsupported run type: {run_type}")
        except Exception:
            self.abort(seqs)
            raise

        self._release_finished()

    def _postprocess_denoise(
        self, seqs: list[Sequence], logits: torch.Tensor
    ) -> None:
        start_idx = 0
        shared_probs = None
        if self.consistent_sampling_params:
            shared_probs = _compute_probs(
                logits,
                temperature=seqs[0].temperature,
                top_k=seqs[0].top_k,
                top_p=seqs[0].top_p,
            )

        for seq in seqs:
            if seq.status is not SequenceStatus.DENOISING:
                raise RuntimeError("DENOISE batch contains a non-denoising sequence")
            block_len = seq.block_length
            block_slice = slice(start_idx, start_idx + block_len)
            if shared_probs is None:
                probs, probs_raw = _compute_probs(
                    logits[block_slice],
                    temperature=seq.temperature,
                    top_k=seq.top_k,
                    top_p=seq.top_p,
                )
            else:
                probs, probs_raw = shared_probs
                probs = probs[block_slice]
                probs_raw = probs_raw[block_slice]

            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
            confidence = torch.gather(
                probs_raw, -1, sampled.unsqueeze(-1)
            ).squeeze(-1)
            self._update_intermediate_block(seq, sampled, confidence, probs)
            start_idx += block_len

    def _update_intermediate_block(
        self,
        seq: Sequence,
        sampled: torch.Tensor,
        sampled_confidence: torch.Tensor,
        block_probs: torch.Tensor,
    ) -> None:
        current = torch.tensor(
            seq.intermediate_block_tokens, device=sampled.device
        )
        mask_index = current == self.mask_token_id
        remaining_masks = int(mask_index.sum().item())
        num_to_transfer = min(
            seq.num_transfer_tokens_per_step[seq.current_denoising_step],
            remaining_masks,
        )
        transfer_index = torch.zeros_like(sampled, dtype=torch.bool)

        if seq.remasking_strategy == "sequential":
            if mask_index.any():
                first = mask_index.nonzero(as_tuple=True)[0].min().item()
                transfer_index[first : min(first + num_to_transfer, seq.block_length)] = True
        elif "low_confidence_static" in seq.remasking_strategy:
            confidence = torch.where(mask_index, sampled_confidence, -np.inf)
            _, top_indices = torch.topk(confidence, num_to_transfer)
            transfer_index[top_indices] = True
        elif "low_confidence_dynamic" in seq.remasking_strategy:
            confidence = torch.where(mask_index, sampled_confidence, -np.inf)
            transfer_index = confidence > seq.dynamic_threshold
            if transfer_index.sum().item() < num_to_transfer:
                _, top_indices = torch.topk(confidence, num_to_transfer)
                transfer_index[top_indices] = True
            num_to_transfer = max(
                num_to_transfer, int(transfer_index.sum().item())
            )
        elif "entropy_bounded" in seq.remasking_strategy:
            masked_probs = block_probs[mask_index]
            eps = 1e-12
            entropies = -(
                masked_probs.clamp_min(eps) * masked_probs.clamp_min(eps).log()
            ).sum(dim=-1)
            entropies, order = torch.sort(entropies)
            cumulative = torch.cumsum(entropies, dim=0)
            count = torch.searchsorted(
                cumulative,
                torch.tensor(seq.eb_threshold, device=masked_probs.device),
                right=False,
            ).item()
            count = max(1, count)
            selected = mask_index.nonzero(as_tuple=True)[0][order[:count]]
            transfer_index[selected] = True
            num_to_transfer = count
        else:
            raise ValueError(f"unknown remasking strategy: {seq.remasking_strategy}")

        transfer_index &= mask_index
        num_to_transfer = int(transfer_index.sum().item())
        accepted_tokens = sampled[transfer_index].tolist()
        accepted_indices = transfer_index.nonzero(as_tuple=True)[0].tolist()
        if (
            seq.block_first_unmask_steps is None
            or len(seq.block_first_unmask_steps) != seq.block_length
        ):
            seq.block_first_unmask_steps = [0] * seq.block_length
        first_time_global = seq.global_denoising_step + 1
        for index in accepted_indices:
            if seq.block_first_unmask_steps[index] == 0:
                seq.block_first_unmask_steps[index] = first_time_global
        for index, token in zip(accepted_indices, accepted_tokens):
            seq.intermediate_block_tokens[index] = token

        seq.current_denoising_step += 1
        seq.global_denoising_step += 1
        seq.num_to_transfer = num_to_transfer
        finalized = (
            self.mask_token_id not in seq.intermediate_block_tokens
            or seq.current_denoising_step >= seq.denoising_steps
        )
        if finalized:
            seq.prepare_commit()

    def abort(self, seqs: list[Sequence]) -> None:
        """Release all scheduler-owned resources after a request error."""

        abort_ids = {seq.seq_id for seq in seqs}
        for seq in seqs:
            if seq.block_table:
                self.block_manager.deallocate(seq)
            self.state_manager.release(seq)
            seq.pending_commit_tokens = None
            seq.status = SequenceStatus.FINISHED
        self.running = [seq for seq in self.running if seq.seq_id not in abort_ids]

    def _release_finished(self) -> None:
        finished = [seq for seq in self.running if seq.is_finished]
        if not finished:
            return
        finished_ids = {seq.seq_id for seq in finished}
        self.running = [
            seq for seq in self.running if seq.seq_id not in finished_ids
        ]
        for seq in finished:
            if seq.block_table:
                self.block_manager.deallocate(seq)
            self.state_manager.release(seq)
