from __future__ import annotations

import pytest
import torch

from train.opd_batch import OPDTrainingBatch


def _extended_batch_inputs() -> dict[str, object]:
    clean_input_ids = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, 16],
            [20, 21, 22, 23, 24, 0, 0],
        ],
        dtype=torch.long,
    )
    noisy_input_ids = torch.tensor(
        [
            [90, 90, 90, 33, 90],
            [90, 41, 90, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = clean_input_ids.clone()
    selected_mask = torch.tensor(
        [
            [False, False, True, False, True, False, True],
            [False, False, True, False, True, False, False],
        ]
    )
    clean_attention_mask = torch.tensor(
        [
            [True, True, True, True, True, True, True],
            [True, True, True, True, True, False, False],
        ]
    )
    noisy_attention_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ]
    )
    modality_mask = torch.tensor(
        [
            [False, True, False, False, False, False, False],
            [False, True, False, False, False, False, False],
        ]
    )
    document_ids = torch.tensor(
        [
            [7, 7, 7, 7, 7, 7, 7],
            [8, 8, 8, 8, 8, -1, -1],
        ],
        dtype=torch.long,
    )
    pixel_values = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    image_grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)
    return {
        "extended_input_ids": torch.cat([clean_input_ids, noisy_input_ids], dim=1),
        "labels": labels,
        "selected_mask": selected_mask,
        "clean_attention_mask": clean_attention_mask,
        "noisy_attention_mask": noisy_attention_mask,
        "modality_mask": modality_mask,
        "document_ids": document_ids,
        "block_size": 4,
        "multimodal": {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        },
    }


def test_from_extended_slices_canonical_rows_and_preserves_layout() -> None:
    inputs = _extended_batch_inputs()

    batch = OPDTrainingBatch.from_extended(**inputs)

    extended = inputs["extended_input_ids"]
    labels = inputs["labels"]
    selected = inputs["selected_mask"]
    assert isinstance(extended, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    assert isinstance(selected, torch.Tensor)
    torch.testing.assert_close(batch.clean_input_ids, extended[:, :7])
    torch.testing.assert_close(batch.noisy_input_ids, extended[:, 7:])
    torch.testing.assert_close(batch.labels, labels[:, 2:])
    torch.testing.assert_close(batch.selected_mask, selected[:, 2:])
    assert batch.noisy_input_ids[0, 1].item() == 90
    assert not bool(batch.selected_mask[0, 1])

    torch.testing.assert_close(
        batch.layout.clean_attention_mask, inputs["clean_attention_mask"]
    )
    torch.testing.assert_close(
        batch.layout.noisy_attention_mask, inputs["noisy_attention_mask"]
    )
    torch.testing.assert_close(batch.layout.loss_mask, selected[:, 2:])
    torch.testing.assert_close(batch.layout.modality_mask, inputs["modality_mask"])
    torch.testing.assert_close(batch.layout.document_ids, inputs["document_ids"])

    assert [
        (block.noisy_start, block.noisy_end) for block in batch.layout.blocks[0]
    ] == [
        (0, 4),
        (4, 5),
    ]
    assert [
        (block.clean_start, block.clean_end) for block in batch.layout.blocks[0]
    ] == [
        (2, 6),
        (6, 7),
    ]
    assert [
        (block.noisy_start, block.noisy_end) for block in batch.layout.blocks[1]
    ] == [(0, 3)]

    multimodal = inputs["multimodal"]
    assert isinstance(multimodal, dict)
    assert batch.multimodal["pixel_values"] is multimodal["pixel_values"]
    assert batch.multimodal["image_grid_thw"] is multimodal["image_grid_thw"]


def test_from_extended_never_infers_padding_from_eos_token_values() -> None:
    eos_and_pad_id = 0
    clean = torch.tensor(
        [[50, 51, 1, 2, 3, eos_and_pad_id, 5, 6, 7, eos_and_pad_id]],
        dtype=torch.long,
    )
    noisy = torch.tensor([[90, 90, 90, 90, 90, 90, 90, 90]], dtype=torch.long)
    selected = torch.zeros_like(clean, dtype=torch.bool)
    selected[:, 2:] = True

    batch = OPDTrainingBatch.from_extended(
        extended_input_ids=torch.cat([clean, noisy], dim=1),
        labels=clean,
        selected_mask=selected,
        clean_attention_mask=torch.ones_like(clean, dtype=torch.bool),
        noisy_attention_mask=torch.ones_like(noisy, dtype=torch.bool),
        modality_mask=torch.zeros_like(clean, dtype=torch.bool),
        block_size=4,
    )

    assert batch.labels[0, 3].item() == eos_and_pad_id
    assert batch.labels[0, 7].item() == eos_and_pad_id
    assert bool(batch.layout.noisy_attention_mask[0, 3])
    assert bool(batch.layout.noisy_attention_mask[0, 7])
    assert bool(batch.selected_mask[0, 3])
    assert bool(batch.selected_mask[0, 7])


def test_from_extended_rejects_malformed_or_non_response_diffusion() -> None:
    inputs = _extended_batch_inputs()

    malformed = dict(inputs)
    malformed["extended_input_ids"] = inputs["extended_input_ids"][:, :-1]
    with pytest.raises(ValueError, match="extended length"):
        OPDTrainingBatch.from_extended(**malformed)

    prompt_selected = dict(inputs)
    prompt_selected["selected_mask"] = inputs["selected_mask"].clone()
    prompt_selected["selected_mask"][0, 0] = True
    with pytest.raises(ValueError, match="outside the response"):
        OPDTrainingBatch.from_extended(**prompt_selected)

    padded_selected = dict(inputs)
    padded_selected["selected_mask"] = inputs["selected_mask"].clone()
    padded_selected["selected_mask"][1, 6] = True
    with pytest.raises(ValueError, match="valid noisy tokens"):
        OPDTrainingBatch.from_extended(**padded_selected)

    response_modality = dict(inputs)
    response_modality["modality_mask"] = inputs["modality_mask"].clone()
    response_modality["modality_mask"][0, 3] = True
    with pytest.raises(ValueError, match="modality positions"):
        OPDTrainingBatch.from_extended(**response_modality)
