from __future__ import annotations

from enum import Enum, auto
from itertools import count
from typing import Any

from jetengine_ext.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    PREFILLING = auto()
    DENOISING = auto()
    COMMITTING = auto()
    SAVING = COMMITTING  # Backward-compatible name for old callers and pickles.
    FINISHED = auto()


class RunType(Enum):
    PREFILL = auto()
    DENOISE = auto()
    COMMIT = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(
        self,
        prompt_token_ids: list[int],
        mask_token_id: int,
        sampling_params: SamplingParams | None = None,
        *,
        multimodal_payload: dict[str, Any] | None = None,
        position_ids: Any | None = None,
        rope_delta: Any | None = None,
    ) -> None:
        sampling_params = sampling_params or SamplingParams()
        self.seq_id = next(Sequence.counter)
        self.block_length = sampling_params.block_length
        self.prompt_token_ids = list(prompt_token_ids)
        self.token_ids = list(prompt_token_ids)
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = self.num_tokens
        self.num_prefill_tokens = self.num_prompt_tokens

        # The prompt is always clean causal context. Denoising starts with a new
        # response block rather than the old prompt-floor split.
        self.intermediate_block_tokens = [mask_token_id] * self.block_length
        self.pending_commit_tokens: list[int] | None = None
        self._finish_after_commit = False
        self.num_to_transfer = 0
        self.current_denoising_step = 0

        self.first_unmask_steps: list[int] = []
        self.block_first_unmask_steps: list[int] | None = [0] * self.block_length
        self.global_denoising_step = 0

        self.status = (
            SequenceStatus.WAITING
            if self.num_prompt_tokens > 0
            else SequenceStatus.DENOISING
        )

        self.temperature = sampling_params.temperature
        self.stop_words = (
            list(sampling_params.stop_words)
            if sampling_params.stop_words is not None
            else []
        )
        self.top_k = sampling_params.topk
        self.top_p = sampling_params.topp
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.denoising_steps = sampling_params.denoising_steps
        self.remasking_strategy = sampling_params.remasking_strategy
        self.dynamic_threshold = sampling_params.dynamic_threshold
        self.eb_threshold = sampling_params.eb_threshold
        self.mask_token_id = mask_token_id
        self.num_transfer_tokens_per_step = self._get_num_transfer_tokens()

        # KV pages and recurrent-state slots intentionally have separate
        # lifecycles. The scheduler assigns a stable state slot on admission.
        self.num_cached_tokens = 0
        self.block_table: list[int] = []
        self.state_slot: int | None = None

        # Kept on the request so PREFILL, DENOISE, and COMMIT use one position
        # and modality contract. Task 11 fills these from AutoProcessor output.
        self.multimodal_payload = multimodal_payload
        self.position_ids = position_ids
        self.rope_delta = rope_delta

    def __len__(self) -> int:
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    def _get_num_transfer_tokens(self) -> list[int]:
        base = self.block_length // self.denoising_steps
        remainder = self.block_length % self.denoising_steps
        num_tokens = [base] * self.denoising_steps
        for index in range(remainder):
            num_tokens[index] += 1
        return num_tokens

    def start_new_block(self) -> None:
        if self.pending_commit_tokens is not None:
            raise RuntimeError("cannot start a block before its pending commit succeeds")
        self.current_denoising_step = 0
        self.intermediate_block_tokens = [self.mask_token_id] * self.block_length
        self.block_first_unmask_steps = [0] * self.block_length
        self.status = SequenceStatus.DENOISING

    def prepare_commit(self, block_tokens: list[int] | None = None) -> list[int]:
        """Freeze the finalized block without extending persistent tokens yet."""

        if self.pending_commit_tokens is not None:
            raise RuntimeError("sequence already has pending commit tokens")

        remaining = max(0, self.max_tokens - self.num_completion_tokens)
        final_block: list[int] = []
        finish_after_commit = remaining == 0
        eos_token_id = getattr(self, "eos_token_id", None)

        for token_id in list(block_tokens or self.intermediate_block_tokens):
            if len(final_block) >= remaining:
                finish_after_commit = True
                break
            final_block.append(token_id)
            if (
                not self.ignore_eos
                and (token_id == eos_token_id or token_id in self.stop_words)
            ):
                finish_after_commit = True
                break

        if len(final_block) >= remaining:
            finish_after_commit = True

        self.pending_commit_tokens = final_block
        self._finish_after_commit = finish_after_commit
        self.status = SequenceStatus.COMMITTING
        return list(final_block)

    def commit_pending(self) -> list[int]:
        """Publish tokens only after their causal COMMIT model run succeeds."""

        if self.pending_commit_tokens is None:
            raise RuntimeError("sequence has no pending commit")

        committed = self.pending_commit_tokens
        self.token_ids.extend(committed)
        self.num_tokens = len(self.token_ids)

        if self.block_first_unmask_steps is not None:
            self.first_unmask_steps.extend(
                self.block_first_unmask_steps[: len(committed)]
            )

        self.pending_commit_tokens = None
        self.intermediate_block_tokens = []
        self.block_first_unmask_steps = None
        should_finish = (
            self._finish_after_commit
            or self.num_completion_tokens >= self.max_tokens
        )
        self._finish_after_commit = False

        if should_finish:
            self.status = SequenceStatus.FINISHED
        else:
            self.start_new_block()
        return list(committed)

    def commit_block(self, block_tokens: list[int]) -> None:
        """Compatibility helper for callers that do not split model COMMIT yet."""

        self.prepare_commit(block_tokens)
        self.commit_pending()

    def get_len_for_next_step(self) -> int:
        pending = (
            len(self.pending_commit_tokens)
            if self.pending_commit_tokens is not None
            else self.block_length
        )
        return self.num_tokens + pending

    def num_new_blocks_needed(self, block_size: int) -> int:
        required_tokens = self.get_len_for_next_step()
        required_blocks = (required_tokens + block_size - 1) // block_size
        return max(0, required_blocks - len(self.block_table))

    @property
    def is_finished(self) -> bool:
        return self.status is SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_cached_blocks(self) -> int:
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, index: int) -> list[int]:
        assert 0 <= index < self.num_blocks
        return self.token_ids[index * self.block_size : (index + 1) * self.block_size]

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self) -> dict[str, Any]:
        return self.__dict__.copy()

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
