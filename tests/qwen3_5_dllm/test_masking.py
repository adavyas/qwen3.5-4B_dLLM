from dataclasses import replace

import pytest
import torch

from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.masking import (
    build_full_attention_visibility,
    build_noisy_visibility,
    visibility_to_bias,
)


def make_layout(
    *,
    clean_attention_mask,
    noisy_attention_mask,
    response_start,
    block_size,
    document_ids=None,
    modality_mask=None,
):
    clean_attention_mask = torch.as_tensor(clean_attention_mask)
    noisy_attention_mask = torch.as_tensor(noisy_attention_mask)
    if modality_mask is None:
        modality_mask = torch.zeros_like(clean_attention_mask)
    else:
        modality_mask = torch.as_tensor(modality_mask)
    return DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_attention_mask,
        noisy_attention_mask=noisy_attention_mask,
        loss_mask=noisy_attention_mask.clone(),
        modality_mask=modality_mask,
        document_ids=document_ids,
        response_start=response_start,
        block_size=block_size,
    )


def test_exact_two_block_noisy_query_visibility():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 1, 1]],
        noisy_attention_mask=[[1, 1, 1, 1]],
        modality_mask=[[0, 1, 0, 0, 0, 0]],
        response_start=2,
        block_size=2,
    )
    expected = torch.tensor(
        [
            [
                [1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
                [1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
                [1, 1, 1, 1, 0, 0, 0, 0, 1, 1],
                [1, 1, 1, 1, 0, 0, 0, 0, 1, 1],
            ]
        ],
        dtype=torch.bool,
    )

    noisy_visibility = build_noisy_visibility(layout)
    full_visibility = build_full_attention_visibility(layout)
    expected_clean = torch.cat(
        (
            torch.tril(torch.ones(6, 6, dtype=torch.bool)),
            torch.zeros(6, 4, dtype=torch.bool),
        ),
        dim=1,
    ).unsqueeze(0)
    expected_full = torch.cat((expected_clean, expected), dim=1)

    assert noisy_visibility.shape == (1, 4, 10)
    assert torch.equal(noisy_visibility, expected)
    assert full_visibility.shape == (1, 10, 10)
    assert torch.equal(full_visibility, expected_full)
    assert torch.equal(full_visibility[:, 6:], noisy_visibility)


def test_full_visibility_hides_padding_and_isolates_packed_clean_documents():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 0, 0]],
        noisy_attention_mask=[[1, 1]],
        document_ids=torch.tensor([[7, 7, 8, 8, -1, -1]]),
        response_start=2,
        block_size=2,
    )
    expected_clean = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    ).unsqueeze(0)

    noisy_visibility = build_noisy_visibility(layout)
    full_visibility = build_full_attention_visibility(layout)

    assert full_visibility.shape == (1, 8, 8)
    assert torch.equal(full_visibility[:, :6], expected_clean)
    assert torch.equal(full_visibility[:, 6:], noisy_visibility)
    assert not full_visibility[:, :6, 6:].any()


def test_packed_documents_cannot_see_each_other():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 1, 1]],
        noisy_attention_mask=[[1, 1, 1, 1]],
        document_ids=torch.tensor([[7, 7, 7, 7, 8, 8]]),
        response_start=2,
        block_size=4,
    )
    visibility = build_noisy_visibility(layout)

    assert torch.equal(
        visibility[0, :2, :6],
        torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]),
    )
    assert not visibility[0, 2:, :6].any()
    assert visibility[0, :2, 6:8].all()
    assert not visibility[0, :2, 8:].any()
    assert visibility[0, 2:, 8:].all()
    assert not visibility[0, 2:, 6:8].any()


def test_padding_keys_and_invalid_noisy_query_rows_are_hidden():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 0, 0]],
        noisy_attention_mask=[[1, 1, 0, 0]],
        response_start=2,
        block_size=2,
    )

    visibility = build_noisy_visibility(layout)

    assert visibility.shape == (1, 4, 10)
    assert visibility[0, :2, :2].all()
    assert not visibility[0, :2, 2:6].any()
    assert visibility[0, :2, 6:8].all()
    assert not visibility[0, :2, 8:].any()
    assert not visibility[0, 2:].any()


def test_zero_valid_noisy_tokens_create_no_blocks_or_visibility():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1]],
        noisy_attention_mask=[[0, 0]],
        response_start=3,
        block_size=2,
    )

    visibility = build_noisy_visibility(layout)

    assert layout.blocks == ((),)
    assert visibility.shape == (1, 2, 5)
    assert not visibility.any()


def test_visibility_to_bias_uses_exact_hidden_sentinel_and_preserves_device():
    visibility = torch.tensor(
        [[[True, False, True], [False, False, True]]],
        dtype=torch.bool,
    )

    bias = visibility_to_bias(visibility, dtype=torch.float16)

    hidden = torch.finfo(torch.float16).min
    expected = torch.tensor(
        [[[[0.0, hidden, 0.0], [hidden, hidden, 0.0]]]],
        dtype=torch.float16,
    )
    assert bias.shape == (1, 1, 2, 3)
    assert bias.dtype == torch.float16
    assert bias.device == visibility.device
    assert torch.equal(bias, expected)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.int64])
def test_visibility_to_bias_rejects_non_floating_dtype(dtype):
    visibility = torch.ones(1, 2, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="floating"):
        visibility_to_bias(visibility, dtype=dtype)


@pytest.mark.parametrize(
    ("visibility", "message"),
    [
        (torch.ones(1, 2, 3), "bool"),
        (torch.ones(2, 3, dtype=torch.bool), "rank 3"),
    ],
)
def test_visibility_to_bias_rejects_invalid_visibility(visibility, message):
    with pytest.raises(ValueError, match=message):
        visibility_to_bias(visibility, dtype=torch.float32)


def test_visibility_builder_validates_layout_before_use():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1]],
        noisy_attention_mask=[[1, 1]],
        response_start=2,
        block_size=2,
    )
    layout = replace(
        layout,
        clean_attention_mask=layout.clean_attention_mask.to(torch.int64),
    )

    with pytest.raises(ValueError, match="dtype"):
        build_full_attention_visibility(layout)
