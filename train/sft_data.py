from __future__ import annotations

import copy
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


JsonObject = dict[str, Any]


@dataclass(frozen=True, slots=True)
class SFTMixSummary:
    alpha: float
    total: int
    teacher: int

    @property
    def student(self) -> int:
        return self.total - self.teacher


def scheduled_sft_alpha(
    alpha: float,
    *,
    schedule: str,
    step: int,
    end_step: int | None = None,
) -> float:
    """Return the SFT sampling probability for a one-indexed training step."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"sft_alpha must be in [0, 1], got {alpha}")
    if step < 1:
        raise ValueError(f"training step must be positive, got {step}")
    if schedule == "constant":
        return alpha
    if schedule not in {"linear_decay", "cosine"}:
        raise ValueError(f"unknown sft_alpha_schedule: {schedule!r}")
    if end_step is None or end_step < 1:
        raise ValueError(f"{schedule} requires a positive end_step")

    if end_step == 1:
        progress = 1.0
    else:
        progress = min(max((step - 1) / (end_step - 1), 0.0), 1.0)
    if schedule == "linear_decay":
        return alpha * (1.0 - progress)
    return alpha * 0.5 * (1.0 + math.cos(math.pi * progress))


def load_sft_examples(path: str | Path) -> list[JsonObject]:
    examples = _load_json_array(path, label="SFT data")
    if not examples:
        raise ValueError("SFT data must contain at least one example")
    return [
        _normalize_sft_example(example, index) for index, example in enumerate(examples)
    ]


def build_training_examples(
    on_policy: Sequence[JsonObject],
    sft: Sequence[JsonObject],
    *,
    alpha: float,
    pure_sft_size: int | None = None,
    rng: random.Random,
) -> list[JsonObject]:
    """Replace on-policy slots with SFT rows using probability ``alpha``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"sft_alpha must be in [0, 1], got {alpha}")
    if alpha > 0.0 and not sft:
        raise ValueError("SFT examples are required when sft_alpha is nonzero")

    if alpha == 1.0:
        if pure_sft_size is None or pure_sft_size <= 0:
            raise ValueError("pure_sft_size must be positive for pure SFT")
        return [_draw_sft(sft, rng) for _ in range(pure_sft_size)]
    if not on_policy:
        raise ValueError("on-policy examples are required when sft_alpha is below 1")

    mixed = []
    for example in on_policy:
        if alpha > 0.0 and rng.random() < alpha:
            mixed.append(_draw_sft(sft, rng))
            continue
        student = copy.deepcopy(example)
        student["source"] = "student"
        mixed.append(student)
    return mixed


def prepare_optimization_data(
    path: str | Path,
    sft: Sequence[JsonObject],
    *,
    alpha: float,
    pure_sft_size: int,
    seed: int,
) -> SFTMixSummary:
    """Build and atomically publish one optimization batch for all ranks."""
    output_path = Path(path)
    on_policy = (
        []
        if alpha == 1.0
        else _load_json_array(
            output_path,
            label="on-policy optimization data",
        )
    )
    examples = build_training_examples(
        on_policy,
        sft,
        alpha=alpha,
        pure_sft_size=pure_sft_size,
        rng=random.Random(seed),
    )
    _write_json_array(output_path, examples)
    teacher = sum(example["source"] == "teacher" for example in examples)
    return SFTMixSummary(alpha=alpha, total=len(examples), teacher=teacher)


def prepare_pure_sft_epoch_data(
    path: str | Path,
    sft: Sequence[JsonObject],
    *,
    batch_size: int,
    step: int,
    seed: int,
) -> SFTMixSummary:
    """Publish one deterministic, without-replacement batch for a finite epoch."""

    if not sft:
        raise ValueError("SFT examples are required for pure SFT")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError("batch_size must be a positive integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")

    steps_per_epoch = math.ceil(len(sft) / batch_size)
    epoch_index, batch_index = divmod(step - 1, steps_per_epoch)
    order = list(range(len(sft)))
    random.Random(seed + epoch_index).shuffle(order)
    batch_start = batch_index * batch_size
    batch_indices = order[batch_start : batch_start + batch_size]
    examples = [_teacher_copy(sft[index]) for index in batch_indices]

    _write_json_array(Path(path), examples)
    return SFTMixSummary(alpha=1.0, total=len(examples), teacher=len(examples))


def _normalize_sft_example(example: JsonObject, index: int) -> JsonObject:
    if not isinstance(example, dict):
        raise TypeError(f"SFT example {index} must be an object")
    for field in ("prompt", "response"):
        if not isinstance(example.get(field), str):
            raise TypeError(f"SFT example {index} requires a string {field!r}")

    normalized = copy.deepcopy(example)
    normalized["reward"] = 1.0
    normalized["source"] = "teacher"
    normalized["step_map"] = []
    return normalized


def _draw_sft(sft: Sequence[JsonObject], rng: random.Random) -> JsonObject:
    return _teacher_copy(sft[rng.randrange(len(sft))])


def _teacher_copy(example: JsonObject) -> JsonObject:
    example = copy.deepcopy(example)
    example["source"] = "teacher"
    return example


def _load_json_array(path: str | Path, *, label: str) -> list[JsonObject]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{label} does not exist: {source}") from error
    if not isinstance(payload, list):
        raise TypeError(f"{label} must be a JSON array: {source}")
    return payload


def _write_json_array(path: Path, examples: Sequence[JsonObject]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(examples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)
