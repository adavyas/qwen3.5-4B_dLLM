from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


_ROOT = Path(__file__).resolve().parents[2]
_JETENGINE_ROOT = _ROOT / "sample" / "jetengine_ext"

# Import the real JetEngine modules without executing its CUDA-heavy package
# initializer. The lifecycle itself is deliberately CPU-testable.
if "jetengine_ext" not in sys.modules:
    package = ModuleType("jetengine_ext")
    package.__path__ = [str(_JETENGINE_ROOT)]
    sys.modules["jetengine_ext"] = package

if "xxhash" not in sys.modules and importlib.util.find_spec("xxhash") is None:
    xxhash = ModuleType("xxhash")

    class _XXH64:
        def __init__(self) -> None:
            self._hash = hashlib.blake2b(digest_size=8)

        def update(self, value: bytes) -> None:
            self._hash.update(value)

        def intdigest(self) -> int:
            return int.from_bytes(self._hash.digest(), "little")

    xxhash.xxh64 = _XXH64
    sys.modules["xxhash"] = xxhash

from jetengine_ext.engine.scheduler import Scheduler  # noqa: E402
from jetengine_ext.engine.sequence import (  # noqa: E402
    RunType,
    Sequence,
    SequenceStatus,
)
from jetengine_ext.sampling_params import SamplingParams  # noqa: E402
from jetengine_ext.utils.context import get_context, reset_context  # noqa: E402


def _scheduler_config(*, max_num_seqs: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=64,
        eos=2,
        mask_token_id=99,
        num_kvcache_blocks=8,
        kvcache_block_size=256,
    )


def _sequence(
    *,
    denoising_steps: int = 2,
    max_tokens: int = 8,
    ignore_eos: bool = False,
) -> Sequence:
    params = SamplingParams(
        block_length=4,
        denoising_steps=denoising_steps,
        max_tokens=max_tokens,
        ignore_eos=ignore_eos,
        remasking_strategy="sequential",
        temperature=0.0,
    )
    seq = Sequence([41, 42, 43], 99, params)
    seq.eos_token_id = 2
    return seq


def _logits(tokens: list[int], vocab_size: int = 128) -> torch.Tensor:
    logits = torch.full((len(tokens), vocab_size), -1000.0)
    for row, token in enumerate(tokens):
        logits[row, token] = 1000.0
    return logits


def _advance_prefill(scheduler: Scheduler, seq: Sequence) -> None:
    scheduled, run_type = scheduler.schedule()
    assert scheduled == [seq]
    assert run_type is RunType.PREFILL
    scheduler.postprocess(scheduled, torch.empty(0), run_type)


def test_sequence_prefills_the_entire_prompt_and_declares_explicit_state() -> None:
    payload = {"pixel_values": torch.ones(1, 2)}
    position_ids = torch.arange(3).repeat(4, 1)

    seq = Sequence(
        [41, 42, 43],
        99,
        SamplingParams(block_length=4),
        multimodal_payload=payload,
        position_ids=position_ids,
        rope_delta=torch.tensor([1, 2, 3, 4]),
    )

    assert RunType.COMMIT.name == "COMMIT"
    assert seq.token_ids == [41, 42, 43]
    assert seq.num_prefill_tokens == 3
    assert seq.intermediate_block_tokens == [99, 99, 99, 99]
    assert seq.status is SequenceStatus.WAITING
    assert seq.state_slot is None
    assert seq.pending_commit_tokens is None
    assert seq.multimodal_payload is payload
    assert seq.position_ids is position_ids


def test_state_manager_returns_scratch_clones_and_recycles_stable_slots() -> None:
    from jetengine_ext.engine.state_manager import StateManager

    manager = StateManager(capacity=2)
    slot = manager.allocate(101, {"gdn": torch.tensor([1.0])})

    assert manager.allocate(101) == slot
    scratch = manager.scratch(slot)
    scratch["gdn"].add_(10)
    torch.testing.assert_close(manager.snapshot(slot)["gdn"], torch.tensor([1.0]))

    manager.commit(slot, scratch)
    torch.testing.assert_close(manager.snapshot(slot)["gdn"], torch.tensor([11.0]))
    manager.release(101)

    assert manager.available_slots == 2
    assert manager.allocate(202) == slot


def test_scheduler_runs_prefill_denoise_commit_and_trims_at_earliest_eos() -> None:
    scheduler = Scheduler(_scheduler_config())
    seq = _sequence(denoising_steps=1)
    scheduler.add(seq)
    allocated_slot = seq.state_slot

    _advance_prefill(scheduler, seq)
    scheduled, run_type = scheduler.schedule()
    assert scheduled == [seq]
    assert run_type is RunType.DENOISE

    scheduler.postprocess(scheduled, _logits([10, 2, 11, 12]), run_type)

    assert seq.token_ids == [41, 42, 43]
    assert seq.pending_commit_tokens == [10, 2]
    assert seq.status is SequenceStatus.COMMITTING
    assert seq.state_slot == allocated_slot

    scheduled, run_type = scheduler.schedule()
    assert scheduled == [seq]
    assert run_type is RunType.COMMIT
    scheduler.postprocess(scheduled, torch.empty(0), run_type)

    assert seq.token_ids == [41, 42, 43, 10, 2]
    assert seq.status is SequenceStatus.FINISHED
    assert seq.state_slot is None
    assert scheduler.state_manager.available_slots == scheduler.max_num_seqs
    assert scheduler.is_finished()


def test_denoise_only_changes_guesses_and_commit_starts_the_next_block() -> None:
    scheduler = Scheduler(_scheduler_config())
    seq = _sequence(ignore_eos=True)
    scheduler.add(seq)
    slot = seq.state_slot
    scheduler.state_manager.commit(slot, {"gdn": torch.tensor([5.0])})
    _advance_prefill(scheduler, seq)

    scheduled, run_type = scheduler.schedule()
    scheduler.postprocess(scheduled, _logits([10, 11, 12, 13]), run_type)

    assert run_type is RunType.DENOISE
    assert seq.token_ids == [41, 42, 43]
    assert seq.intermediate_block_tokens == [10, 11, 99, 99]
    torch.testing.assert_close(
        scheduler.state_manager.snapshot(slot)["gdn"], torch.tensor([5.0])
    )

    scheduled, run_type = scheduler.schedule()
    scheduler.postprocess(scheduled, _logits([10, 11, 12, 13]), run_type)
    assert seq.pending_commit_tokens == [10, 11, 12, 13]
    assert seq.token_ids == [41, 42, 43]

    scheduled, run_type = scheduler.schedule()
    assert run_type is RunType.COMMIT
    scheduler.postprocess(scheduled, torch.empty(0), run_type)

    assert seq.token_ids == [41, 42, 43, 10, 11, 12, 13]
    assert seq.intermediate_block_tokens == [99, 99, 99, 99]
    assert seq.pending_commit_tokens is None
    assert seq.status is SequenceStatus.DENOISING
    assert seq.state_slot == slot


def _partially_finalize_block(
    scheduler: Scheduler,
    seq: Sequence,
    *,
    sampled: list[int],
    confidence: list[float],
    probabilities: torch.Tensor,
) -> dict[int, int]:
    scheduler._update_intermediate_block(
        seq,
        torch.tensor(sampled),
        torch.tensor(confidence),
        probabilities,
    )
    return {
        index: token
        for index, token in enumerate(seq.intermediate_block_tokens)
        if token != seq.mask_token_id
    }


def test_dynamic_schedule_never_rewrites_tokens_accepted_early() -> None:
    scheduler = Scheduler(_scheduler_config())
    seq = Sequence(
        [],
        99,
        SamplingParams(
            block_length=5,
            denoising_steps=3,
            dynamic_threshold=0.5,
            remasking_strategy="low_confidence_dynamic",
        ),
    )
    probabilities = torch.full((5, 2), 0.5)

    accepted = _partially_finalize_block(
        scheduler,
        seq,
        sampled=[10, 11, 12, 13, 14],
        confidence=[0.9, 0.8, 0.7, 0.6, 0.1],
        probabilities=probabilities,
    )
    assert len(accepted) == 4

    scheduler._update_intermediate_block(
        seq,
        torch.tensor([20, 21, 22, 23, 24]),
        torch.tensor([0.1, 0.1, 0.1, 0.1, 0.9]),
        probabilities,
    )

    assert all(
        seq.intermediate_block_tokens[index] == token
        for index, token in accepted.items()
    )
    assert seq.pending_commit_tokens == [10, 11, 12, 13, 24]
    assert seq.num_to_transfer == 1


def test_entropy_schedule_never_rewrites_tokens_accepted_early() -> None:
    scheduler = Scheduler(_scheduler_config())
    seq = Sequence(
        [],
        99,
        SamplingParams(
            block_length=5,
            denoising_steps=3,
            eb_threshold=3.0,
            remasking_strategy="entropy_bounded",
        ),
    )
    probabilities = torch.full((5, 2), 0.5)

    accepted = _partially_finalize_block(
        scheduler,
        seq,
        sampled=[10, 11, 12, 13, 14],
        confidence=[0.5] * 5,
        probabilities=probabilities,
    )
    assert len(accepted) == 4

    scheduler._update_intermediate_block(
        seq,
        torch.tensor([20, 21, 22, 23, 24]),
        torch.tensor([0.5] * 5),
        probabilities,
    )

    assert all(
        seq.intermediate_block_tokens[index] == token
        for index, token in accepted.items()
    )
    assert seq.pending_commit_tokens == [10, 11, 12, 13, 24]
    assert seq.num_to_transfer == 1


def test_scheduler_releases_state_slot_when_postprocessing_errors() -> None:
    scheduler = Scheduler(_scheduler_config(max_num_seqs=1))
    seq = _sequence()
    scheduler.add(seq)
    _advance_prefill(scheduler, seq)

    with pytest.raises(TypeError):
        scheduler.postprocess([seq], None, RunType.DENOISE)

    assert seq.status is SequenceStatus.FINISHED
    assert seq.state_slot is None
    assert scheduler.state_manager.available_slots == 1
    assert scheduler.is_finished()


def _load_model_runner_module(monkeypatch: pytest.MonkeyPatch):
    for module_name, class_name in (
        ("jetengine_ext.models.sdar", "SDARForCausalLM"),
        ("jetengine_ext.models.sdar_moe", "SDARMoeForCausalLM"),
    ):
        module = ModuleType(module_name)
        setattr(module, class_name, type(class_name, (), {}))
        monkeypatch.setitem(sys.modules, module_name, module)

    loader = ModuleType("jetengine_ext.utils.loader")
    loader.load_model = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "jetengine_ext.utils.loader", loader)

    spec = importlib.util.spec_from_file_location(
        "task9_model_runner", _JETENGINE_ROOT / "engine" / "model_runner.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_runner_prepares_explicit_prefill_denoise_and_commit_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_model_runner_module(monkeypatch)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    runner = module.ModelRunner.__new__(module.ModelRunner)
    runner.block_size = 256
    runner.config = SimpleNamespace(block_length=4)

    position_ids = torch.arange(3).repeat(4, 1)
    payload = {"pixel_values": torch.ones(1, 2)}
    seq = Sequence(
        [41, 42, 43],
        99,
        SamplingParams(block_length=4),
        multimodal_payload=payload,
        position_ids=position_ids,
        rope_delta=torch.tensor([10, 20, 30, 40]),
    )
    seq.state_slot = 7
    seq.block_table = [3]

    runner.prepare_prefill([seq])
    context = get_context()
    assert context.run_type is RunType.PREFILL
    assert context.state_slots.tolist() == [7]
    assert context.valid_lengths.tolist() == [3]
    torch.testing.assert_close(context.position_ids, position_ids)
    assert context.multimodal_payloads == (payload,)

    runner.prepare_denoise([seq])
    context = get_context()
    assert context.run_type is RunType.DENOISE
    assert context.state_slots.tolist() == [7]
    assert context.valid_lengths.tolist() == [4]
    assert context.position_ids.shape == (4, 4)
    assert context.multimodal_payloads == (None,)

    seq.pending_commit_tokens = [8, 9]
    runner.prepare_commit([seq])
    context = get_context()
    assert context.run_type is RunType.COMMIT
    assert context.state_slots.tolist() == [7]
    assert context.valid_lengths.tolist() == [2]
    assert context.context_lens.tolist() == [3]
    assert context.position_ids.tolist() == [
        [13, 14],
        [23, 24],
        [33, 34],
        [43, 44],
    ]
    assert context.multimodal_payloads == (None,)
    reset_context()


def test_model_runner_allows_cacheless_prefill_during_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_model_runner_module(monkeypatch)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    runner = module.ModelRunner.__new__(module.ModelRunner)
    runner.block_size = 256
    runner.config = SimpleNamespace(block_length=4)
    seq = Sequence([1, 2], 99, SamplingParams(block_length=4))
    seq.state_slot = 0

    runner.prepare_prefill([seq])

    assert get_context().slot_mapping.numel() == 0
    reset_context()
