from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from models.qwen3_5_dllm.layout import DiffusionBatchLayout, DiffusionBlock


def make_constructor_inputs():
    return {
        "clean_attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1]]),
        "noisy_attention_mask": torch.tensor([[1, 1, 1, 1]]),
        "loss_mask": torch.tensor([[1, 0, 1, 0]]),
        "modality_mask": torch.zeros(1, 6, dtype=torch.int64),
        "response_start": 2,
        "block_size": 2,
    }


def make_manual_layout():
    return DiffusionBatchLayout(
        clean_attention_mask=torch.ones(1, 6, dtype=torch.bool),
        noisy_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        loss_mask=torch.tensor([[1, 0, 1, 0]], dtype=torch.bool),
        modality_mask=torch.zeros(1, 6, dtype=torch.bool),
        document_ids=torch.zeros(1, 6, dtype=torch.long),
        block_size=2,
        blocks=(
            (
                DiffusionBlock(0, 0, 0, 2, 4, 0, 2),
                DiffusionBlock(0, 0, 1, 4, 6, 2, 4),
            ),
        ),
    )


def test_constructs_batched_full_and_partial_blocks_and_normalizes_dtypes():
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.tensor(
            [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]],
            dtype=torch.int32,
        ),
        noisy_attention_mask=torch.tensor(
            [[1, 1, 1, 1], [1, 1, 1, 0]],
            dtype=torch.int64,
        ),
        loss_mask=torch.tensor(
            [[0, 1, 0, 1], [1, 0, 1, 0]],
            dtype=torch.int16,
        ),
        modality_mask=torch.zeros(2, 6, dtype=torch.uint8),
        response_start=torch.tensor([2, 1], dtype=torch.int32),
        block_size=2,
    )

    assert layout.blocks == (
        (
            DiffusionBlock(
                sample_index=0,
                document_id=0,
                block_index=0,
                clean_start=2,
                clean_end=4,
                noisy_start=0,
                noisy_end=2,
            ),
            DiffusionBlock(0, 0, 1, 4, 6, 2, 4),
        ),
        (
            DiffusionBlock(1, 1, 0, 1, 3, 0, 2),
            DiffusionBlock(1, 1, 1, 3, 4, 2, 3),
        ),
    )
    for mask in (
        layout.clean_attention_mask,
        layout.noisy_attention_mask,
        layout.loss_mask,
        layout.modality_mask,
    ):
        assert mask.dtype == torch.bool
    assert layout.document_ids.dtype == torch.long
    assert layout.block_size == 2
    assert torch.equal(layout.document_ids[0], torch.zeros(6, dtype=torch.long))
    assert torch.equal(layout.document_ids[1], torch.ones(6, dtype=torch.long))

    block = layout.blocks[0][0]
    assert not hasattr(block, "__dict__")
    assert not hasattr(layout, "__dict__")
    with pytest.raises(FrozenInstanceError):
        block.clean_start = 0
    with pytest.raises(FrozenInstanceError):
        layout.blocks = ()


def test_construction_does_not_alias_caller_owned_tensors():
    clean_attention_mask = torch.ones(1, 6, dtype=torch.bool)
    noisy_attention_mask = torch.ones(1, 4, dtype=torch.bool)
    loss_mask = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
    modality_mask = torch.tensor([[0, 1, 0, 0, 0, 0]], dtype=torch.bool)
    document_ids = torch.zeros(1, 6, dtype=torch.long)

    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_attention_mask,
        noisy_attention_mask=noisy_attention_mask,
        loss_mask=loss_mask,
        modality_mask=modality_mask,
        document_ids=document_ids,
        response_start=2,
        block_size=2,
    )

    clean_attention_mask.zero_()
    noisy_attention_mask.zero_()
    loss_mask.zero_()
    modality_mask.zero_()
    document_ids.fill_(99)

    assert torch.equal(
        layout.clean_attention_mask,
        torch.ones(1, 6, dtype=torch.bool),
    )
    assert torch.equal(
        layout.noisy_attention_mask,
        torch.ones(1, 4, dtype=torch.bool),
    )
    assert torch.equal(
        layout.loss_mask,
        torch.tensor([[1, 0, 1, 0]], dtype=torch.bool),
    )
    assert torch.equal(
        layout.modality_mask,
        torch.tensor([[0, 1, 0, 0, 0, 0]], dtype=torch.bool),
    )
    assert torch.equal(
        layout.document_ids,
        torch.zeros(1, 6, dtype=torch.long),
    )
    layout.validate()


@pytest.mark.parametrize("field", ["noisy_attention_mask", "document_ids"])
def test_construction_rejects_mixed_devices_before_tensor_data_access(field):
    inputs = make_constructor_inputs()
    if field == "noisy_attention_mask":
        inputs[field] = torch.ones(1, 4, dtype=torch.bool, device="meta")
    else:
        inputs[field] = torch.zeros(1, 6, dtype=torch.long, device="meta")

    with pytest.raises(ValueError, match="same device"):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_splits_a_partial_block_at_a_packed_document_boundary():
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]]),
        noisy_attention_mask=torch.tensor([[1, 1, 1, 1, 1]]),
        loss_mask=torch.tensor([[1, 1, 1, 1, 1]]),
        modality_mask=torch.zeros(1, 8),
        document_ids=torch.tensor([[10, 10, 10, 10, 20, 20, 20, -1]]),
        response_start=2,
        block_size=4,
    )

    assert layout.blocks == (
        (
            DiffusionBlock(0, 10, 0, 2, 4, 0, 2),
            DiffusionBlock(0, 20, 1, 4, 7, 2, 5),
        ),
    )
    layout.validate()


@pytest.mark.parametrize("block_size", [True, 0, -3, 2.5, "2"])
def test_rejects_invalid_block_size(block_size):
    inputs = make_constructor_inputs()
    inputs["block_size"] = block_size

    with pytest.raises(ValueError, match="block_size"):
        DiffusionBatchLayout.from_tensors(**inputs)


@pytest.mark.parametrize("block_size", [True, 0, -1, 2.5, "2"])
def test_manual_layout_rejects_invalid_block_size(block_size):
    layout = replace(make_manual_layout(), block_size=block_size)

    with pytest.raises(ValueError, match="block_size"):
        layout.validate()


def test_manual_layout_rejects_block_longer_than_block_size():
    layout = replace(
        make_manual_layout(),
        blocks=((DiffusionBlock(0, 0, 0, 2, 6, 0, 4),),),
    )

    with pytest.raises(ValueError, match="exceed block_size"):
        layout.validate()


def test_manual_layout_rejects_non_final_partial_block_within_a_document():
    layout = replace(
        make_manual_layout(),
        block_size=3,
        blocks=(
            (
                DiffusionBlock(0, 0, 0, 2, 4, 0, 2),
                DiffusionBlock(0, 0, 1, 4, 6, 2, 4),
            ),
        ),
    )

    with pytest.raises(ValueError, match="non-final.*full"):
        layout.validate()


def test_manual_layout_allows_non_final_partial_block_at_document_boundary():
    layout = replace(
        make_manual_layout(),
        block_size=3,
        document_ids=torch.tensor([[0, 0, 0, 0, 1, 1]], dtype=torch.long),
        blocks=(
            (
                DiffusionBlock(0, 0, 0, 2, 4, 0, 2),
                DiffusionBlock(0, 1, 1, 4, 6, 2, 4),
            ),
        ),
    )

    layout.validate()


@pytest.mark.parametrize("response_start", [-1, 7, [2, 3], torch.tensor([[2]])])
def test_rejects_invalid_response_start(response_start):
    inputs = make_constructor_inputs()
    inputs["response_start"] = response_start

    with pytest.raises(ValueError, match="response_start"):
        DiffusionBatchLayout.from_tensors(**inputs)


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        (
            "clean_attention_mask",
            torch.ones(1, 1, 6),
            "clean_attention_mask.*rank 2",
        ),
        (
            "noisy_attention_mask",
            torch.ones(4),
            "noisy_attention_mask.*rank 2",
        ),
        ("loss_mask", torch.ones(1, 3), "loss_mask.*shape"),
        ("modality_mask", torch.zeros(2, 6), "modality_mask.*shape"),
        ("document_ids", torch.zeros(1, 5), "document_ids.*shape"),
    ],
)
def test_rejects_invalid_input_ranks_and_shapes(field, bad_value, message):
    inputs = make_constructor_inputs()
    inputs[field] = bad_value

    with pytest.raises(ValueError, match=message):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_rejects_holey_noisy_attention_mask():
    inputs = make_constructor_inputs()
    inputs["noisy_attention_mask"] = torch.tensor([[1, 0, 1, 0]])
    inputs["loss_mask"] = torch.zeros(1, 4)

    with pytest.raises(ValueError, match="left-aligned contiguous prefix"):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_rejects_loss_outside_valid_noisy_tokens():
    inputs = make_constructor_inputs()
    inputs["noisy_attention_mask"] = torch.tensor([[1, 1, 0, 0]])
    inputs["loss_mask"] = torch.tensor([[1, 0, 1, 0]])

    with pytest.raises(ValueError, match="loss_mask.*valid noisy"):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_rejects_noisy_alignment_to_clean_padding():
    inputs = make_constructor_inputs()
    inputs["clean_attention_mask"] = torch.tensor([[1, 1, 1, 0, 1, 1]])

    with pytest.raises(ValueError, match="clean padding"):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_rejects_noisy_alignment_to_modality_position():
    inputs = make_constructor_inputs()
    inputs["modality_mask"] = torch.tensor([[0, 0, 1, 0, 0, 0]])

    with pytest.raises(ValueError, match="modality"):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_rejects_a_document_id_that_reappears_after_another_document():
    inputs = make_constructor_inputs()
    inputs["document_ids"] = torch.tensor([[0, 0, 1, 1, 0, 0]])

    with pytest.raises(ValueError, match="one contiguous span"):
        DiffusionBatchLayout.from_tensors(**inputs)


def test_manual_layout_rejects_overlapping_blocks():
    layout = make_manual_layout()
    second = DiffusionBlock(0, 0, 1, 3, 5, 1, 3)
    layout = replace(layout, blocks=((layout.blocks[0][0], second),))

    with pytest.raises(ValueError, match="overlap"):
        layout.validate()


def test_manual_layout_rejects_gaps_between_blocks():
    layout = make_manual_layout()
    second = DiffusionBlock(0, 0, 1, 5, 6, 3, 4)
    layout = replace(layout, blocks=((layout.blocks[0][0], second),))

    with pytest.raises(ValueError, match="gap"):
        layout.validate()


@pytest.mark.parametrize(
    "bad_block",
    [
        DiffusionBlock(1, 0, 0, 2, 4, 0, 2),
        DiffusionBlock(0, 0, 1, 2, 4, 0, 2),
    ],
)
def test_manual_layout_rejects_wrong_sample_or_block_index(bad_block):
    layout = make_manual_layout()
    layout = replace(layout, blocks=((bad_block, layout.blocks[0][1]),))

    with pytest.raises(ValueError, match="index"):
        layout.validate()


def test_manual_layout_rejects_unequal_clean_and_noisy_lengths():
    layout = make_manual_layout()
    second = DiffusionBlock(0, 0, 1, 4, 6, 2, 3)
    layout = replace(layout, blocks=((layout.blocks[0][0], second),))

    with pytest.raises(ValueError, match="equal length"):
        layout.validate()


def test_manual_layout_rejects_clean_padding_coverage():
    layout = make_manual_layout()
    clean_mask = layout.clean_attention_mask.clone()
    clean_mask[0, 5] = False
    layout = replace(layout, clean_attention_mask=clean_mask)

    with pytest.raises(ValueError, match="clean padding"):
        layout.validate()


def test_manual_layout_rejects_modality_coverage():
    layout = make_manual_layout()
    modality_mask = layout.modality_mask.clone()
    modality_mask[0, 4] = True
    layout = replace(layout, modality_mask=modality_mask)

    with pytest.raises(ValueError, match="modality"):
        layout.validate()


def test_manual_layout_rejects_inconsistent_coordinate_offset():
    layout = make_manual_layout()
    clean_mask = torch.ones(1, 7, dtype=torch.bool)
    modality_mask = torch.zeros(1, 7, dtype=torch.bool)
    document_ids = torch.zeros(1, 7, dtype=torch.long)
    second = DiffusionBlock(0, 0, 1, 5, 7, 2, 4)
    layout = replace(
        layout,
        clean_attention_mask=clean_mask,
        modality_mask=modality_mask,
        document_ids=document_ids,
        blocks=((layout.blocks[0][0], second),),
    )

    with pytest.raises(ValueError, match="offset"):
        layout.validate()


def test_manual_layout_rejects_document_crossing():
    layout = make_manual_layout()
    document_ids = torch.tensor([[0, 0, 0, 1, 1, 1]])
    layout = replace(layout, document_ids=document_ids)

    with pytest.raises(ValueError, match="document"):
        layout.validate()


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("clean_attention_mask", torch.ones(1, 6), "dtype"),
        ("loss_mask", torch.ones(1, 1, 4, dtype=torch.bool), "rank 2"),
        ("document_ids", torch.zeros(1, 6, dtype=torch.int32), "torch.long"),
        ("blocks", [[DiffusionBlock(0, 0, 0, 2, 6, 0, 4)]], "tuple"),
    ],
)
def test_manual_layout_rejects_invalid_data_contract(field, bad_value, message):
    layout = replace(make_manual_layout(), **{field: bad_value})

    with pytest.raises(ValueError, match=message):
        layout.validate()
