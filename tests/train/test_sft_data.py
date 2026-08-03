import json
import random

import pytest

from train.sft_data import (
    build_training_examples,
    load_sft_examples,
    prepare_optimization_data,
    prepare_pure_sft_epoch_data,
    scheduled_sft_alpha,
)


def test_sft_schedule_has_exact_endpoints() -> None:
    assert scheduled_sft_alpha(0.8, schedule="constant", step=10) == 0.8
    assert scheduled_sft_alpha(0.8, schedule="linear_decay", step=1, end_step=5) == 0.8
    assert scheduled_sft_alpha(0.8, schedule="linear_decay", step=5, end_step=5) == 0.0
    assert scheduled_sft_alpha(
        0.8, schedule="cosine", step=3, end_step=5
    ) == pytest.approx(0.4)
    assert scheduled_sft_alpha(0.8, schedule="cosine", step=99, end_step=5) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": -0.1, "schedule": "constant", "step": 1},
        {"alpha": 1.1, "schedule": "constant", "step": 1},
        {"alpha": 0.5, "schedule": "constant", "step": 0},
        {"alpha": 0.5, "schedule": "mystery", "step": 1},
        {"alpha": 0.5, "schedule": "cosine", "step": 1, "end_step": 0},
    ],
)
def test_sft_schedule_rejects_invalid_contract(kwargs) -> None:
    with pytest.raises(ValueError):
        scheduled_sft_alpha(**kwargs)


def test_load_sft_examples_normalizes_training_fields_and_keeps_media(tmp_path) -> None:
    path = tmp_path / "sft.json"
    path.write_text(
        json.dumps(
            [
                {
                    "prompt": "look",
                    "response": "a cat",
                    "images": ["cat.png"],
                    "messages": [{"role": "user", "content": "look"}],
                    "reward": -5,
                    "source": "student",
                    "step_map": [9],
                }
            ]
        )
    )

    assert load_sft_examples(path) == [
        {
            "prompt": "look",
            "response": "a cat",
            "images": ["cat.png"],
            "messages": [{"role": "user", "content": "look"}],
            "reward": 1.0,
            "source": "teacher",
            "step_map": [],
        }
    ]


def test_build_training_examples_supports_pure_and_mixed_sft() -> None:
    student = [{"prompt": str(index), "response": "student"} for index in range(8)]
    teacher = [{"prompt": "sft", "response": "teacher", "source": "teacher"}]

    pure = build_training_examples(
        student,
        teacher,
        alpha=1.0,
        pure_sft_size=3,
        rng=random.Random(1),
    )
    assert len(pure) == 3
    assert {row["source"] for row in pure} == {"teacher"}

    mixed = build_training_examples(
        student,
        teacher,
        alpha=0.5,
        rng=random.Random(4),
    )
    assert len(mixed) == len(student)
    assert {row["source"] for row in mixed} == {"student", "teacher"}
    assert student[0].get("source") is None


def test_prepare_optimization_data_is_deterministic_and_atomic(tmp_path) -> None:
    path = tmp_path / "run" / "optimization.json"
    path.parent.mkdir()
    path.write_text(json.dumps([{"prompt": "p", "response": "r", "reward": 0.0}]))
    sft = [{"prompt": "s", "response": "t", "source": "teacher"}]

    summary = prepare_optimization_data(
        path,
        sft,
        alpha=1.0,
        pure_sft_size=2,
        seed=7,
    )

    assert summary.alpha == 1.0
    assert summary.total == summary.teacher == 2
    assert summary.student == 0
    assert [row["source"] for row in json.loads(path.read_text())] == [
        "teacher",
        "teacher",
    ]
    assert list(path.parent.glob("*.tmp")) == []


def test_finite_pure_sft_epoch_batches_are_shuffled_without_replacement(
    tmp_path,
) -> None:
    path = tmp_path / "optimization.json"
    examples = [
        {
            "prompt": str(index),
            "response": "teacher",
            "source": "teacher",
        }
        for index in range(5)
    ]

    first_epoch = []
    batch_sizes = []
    second_batch = None
    for step in range(1, 4):
        summary = prepare_pure_sft_epoch_data(
            path,
            examples,
            batch_size=2,
            step=step,
            seed=17,
        )
        batch = json.loads(path.read_text())
        first_epoch.extend(row["prompt"] for row in batch)
        batch_sizes.append(summary.total)
        if step == 2:
            second_batch = batch

    assert batch_sizes == [2, 2, 1]
    assert sorted(first_epoch) == ["0", "1", "2", "3", "4"]
    assert len(first_epoch) == len(set(first_epoch))

    resumed_path = tmp_path / "resumed.json"
    prepare_pure_sft_epoch_data(
        resumed_path,
        examples,
        batch_size=2,
        step=2,
        seed=17,
    )
    assert json.loads(resumed_path.read_text()) == second_batch


def test_finite_pure_sft_reshuffles_each_complete_epoch(tmp_path) -> None:
    path = tmp_path / "optimization.json"
    examples = [
        {
            "prompt": str(index),
            "response": "teacher",
            "source": "teacher",
        }
        for index in range(6)
    ]

    orders = []
    for epoch_start in (1, 4):
        order = []
        for step in range(epoch_start, epoch_start + 3):
            prepare_pure_sft_epoch_data(
                path,
                examples,
                batch_size=2,
                step=step,
                seed=9,
            )
            order.extend(row["prompt"] for row in json.loads(path.read_text()))
        orders.append(order)

    assert (
        sorted(orders[0])
        == sorted(orders[1])
        == [
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
        ]
    )
    assert orders[0] != orders[1]


def test_load_sft_examples_rejects_missing_training_schema(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"messages": [], "response": 4}]))

    with pytest.raises(TypeError, match="string 'prompt'"):
        load_sft_examples(path)
