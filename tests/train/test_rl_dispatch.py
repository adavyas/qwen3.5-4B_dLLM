import pytest

from train.evaluation_dispatch import block_evaluation_variants


def test_qwen35_pretraining_eval_scalarizes_block_sampling_lists() -> None:
    variants = block_evaluation_variants(
        "qwen3_5_dllm",
        block_size=4,
        top_k=[1],
        remasking_strategy=["low_confidence_dynamic"],
    )

    assert variants == ((4, 1, "low_confidence_dynamic"),)
    assert isinstance(variants[0][1], int)
    assert isinstance(variants[0][2], str)


def test_causal_model_uses_generic_evaluation_path() -> None:
    assert (
        block_evaluation_variants(
            "causal_lm",
            block_size=4,
            top_k=[1],
            remasking_strategy=["random"],
        )
        is None
    )


def test_block_eval_rejects_misaligned_sampling_lists() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        block_evaluation_variants(
            "qwen3_5_dllm",
            block_size=4,
            top_k=[1, 2],
            remasking_strategy=["random"],
        )
