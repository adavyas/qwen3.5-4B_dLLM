import inspect
from dataclasses import FrozenInstanceError, fields

import pytest
import torch

from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.schedule import TwoStreamSchedule


def make_layout(
    *,
    clean_attention_mask,
    noisy_attention_mask,
    document_ids,
    response_start,
    block_size,
):
    noisy_attention_mask = torch.as_tensor(noisy_attention_mask)
    clean_attention_mask = torch.as_tensor(clean_attention_mask)
    return DiffusionBatchLayout.from_tensors(
        clean_attention_mask=clean_attention_mask,
        noisy_attention_mask=noisy_attention_mask,
        loss_mask=noisy_attention_mask,
        modality_mask=torch.zeros_like(clean_attention_mask),
        document_ids=torch.as_tensor(document_ids),
        response_start=response_start,
        block_size=block_size,
    )


def test_lowers_unequal_rows_and_packed_documents_to_dense_metadata():
    layout = make_layout(
        clean_attention_mask=[
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 0, 0],
        ],
        noisy_attention_mask=[
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0],
        ],
        document_ids=[
            [10, 10, 10, 10, 20, 20, 20, 20],
            [10, 10, 30, 30, 30, 30, -1, -1],
        ],
        response_start=[2, 2],
        block_size=2,
    )

    schedule = TwoStreamSchedule.from_layout(
        layout,
        chunk_size=4,
        enforce_production_constraints=False,
    )

    assert schedule.clean_shape == (2, 8)
    assert schedule.noisy_shape == (2, 6)
    assert schedule.block_size == 2
    assert schedule.chunk_size == 4
    assert schedule.conv_width == 4
    assert schedule.clean_gather_index.tolist() == list(range(14))
    assert schedule.noisy_gather_index.tolist() == list(range(10))
    assert schedule.clean_valid.tolist() == [
        [True] * 8,
        [True] * 6 + [False] * 2,
    ]
    assert schedule.noisy_valid.tolist() == [
        [True] * 6,
        [True] * 4 + [False] * 2,
    ]
    assert schedule.clean_cu_seqlens.tolist() == [0, 4, 8, 10, 14]
    assert schedule.clean_chunk_cu_seqlens.dtype == torch.int32
    assert schedule.clean_chunk_cu_seqlens.tolist() == [0, 1, 2, 3, 4]
    assert schedule.clean_conv_chunk_indices.dtype == torch.int32
    assert schedule.clean_conv_chunk_indices.tolist() == [
        [0, 0],
        [1, 0],
        [2, 0],
        [3, 0],
    ]
    assert schedule.clean_fla_chunk_indices is schedule.clean_conv_chunk_indices
    assert schedule.clean_document_index.tolist() == (
        [0] * 4 + [1] * 4 + [2] * 2 + [3] * 4
    )
    assert schedule.noisy_document_index.tolist() == (
        [0] * 2 + [1] * 4 + [3] * 4
    )
    assert schedule.document_row_index.tolist() == [0, 0, 1, 1]
    assert schedule.document_clean_offsets.tolist() == [0, 4, 8, 10]
    assert schedule.document_padded_starts.tolist() == [0, 4, 0, 2]
    assert schedule.document_lengths.tolist() == [4, 4, 2, 4]
    assert schedule.clean_chunk_offsets.tolist() == [0, 4, 8, 10]
    assert schedule.clean_chunk_lengths.tolist() == [4, 4, 2, 4]
    assert schedule.clean_chunk_document_index.tolist() == [0, 1, 2, 3]
    assert schedule.block_noisy_offsets.tolist() == [0, 2, 4, 6, 8]
    assert schedule.block_lengths.tolist() == [2, 2, 2, 2, 2]
    assert schedule.block_clean_seed_offsets.tolist() == [2, 4, 6, 10, 12]
    assert schedule.block_document_index.tolist() == [0, 1, 1, 3, 3]
    assert schedule.block_to_clean_chunk.tolist() == [0, 1, 1, 3, 3]
    assert schedule.noisy_block_cu_seqlens.dtype == torch.int32
    assert schedule.noisy_block_cu_seqlens.tolist() == [0, 2, 4, 6, 8, 10]
    assert schedule.noisy_conv_chunk_indices.dtype == torch.int32
    assert schedule.noisy_conv_chunk_indices.tolist() == [
        [0, 0],
        [1, 0],
        [2, 0],
        [3, 0],
        [4, 0],
    ]


def test_schedule_is_structurally_frozen_and_detached_from_layout():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1]],
        noisy_attention_mask=[[1, 1]],
        document_ids=[[7, 7, 7, 7]],
        response_start=2,
        block_size=2,
    )
    schedule = TwoStreamSchedule.from_layout(layout)

    layout.clean_attention_mask.zero_()
    layout.noisy_attention_mask.zero_()

    with pytest.raises(FrozenInstanceError):
        schedule.block_size = 4
    assert not hasattr(schedule, "__dict__")
    assert schedule.clean_valid.tolist() == [[True, True, True, True]]
    assert schedule.noisy_valid.tolist() == [[True, True]]
    for field in fields(schedule):
        value = getattr(schedule, field.name)
        if isinstance(value, torch.Tensor):
            assert value.device == layout.clean_attention_mask.device
            assert value.is_contiguous(), field.name


def test_schedule_derives_its_block_size_only_from_the_layout():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1]],
        noisy_attention_mask=[[1, 1]],
        document_ids=[[7, 7, 7, 7]],
        response_start=2,
        block_size=2,
    )

    schedule = TwoStreamSchedule.from_layout(layout)

    assert schedule.block_size == layout.block_size
    parameters = inspect.signature(TwoStreamSchedule.from_layout).parameters
    assert "block_size" not in parameters


def test_reference_schedule_accepts_an_arbitrary_positive_block_size():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 1, 1]],
        noisy_attention_mask=[[1, 1, 1]],
        document_ids=[[7, 7, 7, 7, 7, 7]],
        response_start=3,
        block_size=3,
    )

    schedule = TwoStreamSchedule.from_layout(
        layout,
        enforce_production_constraints=False,
    )

    assert schedule.block_size == 3
    assert schedule.block_lengths.tolist() == [3]
    assert schedule.production_constraints_validated is False


def test_reference_schedule_accepts_document_boundary_partial_blocks():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 1, 1, 1, 0]],
        noisy_attention_mask=[[1, 1, 1, 1, 1]],
        document_ids=[[10, 10, 10, 10, 20, 20, 20, -1]],
        response_start=2,
        block_size=4,
    )

    schedule = TwoStreamSchedule.from_layout(
        layout,
        enforce_production_constraints=False,
    )

    assert schedule.block_clean_seed_offsets.tolist() == [2, 4]
    assert schedule.block_lengths.tolist() == [2, 3]
    assert schedule.block_to_clean_chunk.tolist() == [0, 1]
    assert schedule.production_constraints_validated is False


def test_production_schedule_still_rejects_document_boundary_partial_blocks():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1, 1, 1, 1, 0]],
        noisy_attention_mask=[[1, 1, 1, 1, 1]],
        document_ids=[[10, 10, 10, 10, 20, 20, 20, -1]],
        response_start=2,
        block_size=4,
    )

    with pytest.raises(ValueError, match="block-aligned"):
        TwoStreamSchedule.from_layout(layout)


def test_chunks_each_document_independently_at_inside_and_exact_global_boundaries():
    layout = make_layout(
        clean_attention_mask=[[1] * 128],
        noisy_attention_mask=[[]],
        document_ids=[[1] * 32 + [2] * 32 + [3] * 64],
        response_start=128,
        block_size=8,
    )

    schedule = TwoStreamSchedule.from_layout(layout)

    assert schedule.clean_cu_seqlens.tolist() == [0, 32, 64, 128]
    assert schedule.clean_chunk_cu_seqlens.tolist() == [0, 1, 2, 3]
    assert schedule.clean_chunk_offsets.tolist() == [0, 32, 64]
    assert schedule.clean_chunk_lengths.tolist() == [32, 32, 64]
    assert schedule.clean_chunk_document_index.tolist() == [0, 1, 2]
    assert schedule.block_lengths.numel() == 0
    assert schedule.noisy_block_cu_seqlens.tolist() == [0]
    assert schedule.noisy_conv_chunk_indices.shape == (0, 2)


def test_shortconv_chunk_indices_are_fixed_at_64_independent_of_gdn_chunks():
    layout = make_layout(
        clean_attention_mask=[[1] * 166],
        noisy_attention_mask=[[]],
        document_ids=[[1] * 96 + [2] * 70],
        response_start=166,
        block_size=8,
    )

    schedule = TwoStreamSchedule.from_layout(
        layout,
        chunk_size=32,
        enforce_production_constraints=False,
    )

    assert schedule.clean_chunk_lengths.tolist() == [32, 32, 32, 32, 32, 6]
    assert schedule.clean_conv_chunk_indices.tolist() == [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
    assert schedule.clean_chunk_cu_seqlens.tolist() == [0, 2, 4]


def test_production_schedule_requires_the_fixed_fla_chunk_size():
    layout = make_layout(
        clean_attention_mask=[[1] * 64],
        noisy_attention_mask=[[]],
        document_ids=[[1] * 64],
        response_start=64,
        block_size=8,
    )

    with pytest.raises(ValueError, match="chunk_size must be 64"):
        TwoStreamSchedule.from_layout(layout, chunk_size=32)


def test_represents_padding_and_the_terminal_partial_block_without_fake_steps():
    layout = make_layout(
        clean_attention_mask=[[1] * 10 + [0, 0]],
        noisy_attention_mask=[[1, 1, 0, 0]],
        document_ids=[[5] * 10 + [-1, -1]],
        response_start=8,
        block_size=4,
    )

    schedule = TwoStreamSchedule.from_layout(
        layout,
        chunk_size=8,
        enforce_production_constraints=False,
    )

    assert schedule.clean_gather_index.tolist() == list(range(10))
    assert schedule.noisy_gather_index.tolist() == [0, 1]
    assert schedule.clean_chunk_offsets.tolist() == [0, 8]
    assert schedule.clean_chunk_lengths.tolist() == [8, 2]
    assert schedule.block_noisy_offsets.tolist() == [0]
    assert schedule.block_clean_seed_offsets.tolist() == [8]
    assert schedule.block_lengths.tolist() == [2]
    assert schedule.block_to_clean_chunk.tolist() == [1]
    assert schedule.block_token_valid.tolist() == [[True, True, False, False]]


def test_supports_a_batch_row_with_no_valid_noisy_tokens():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1, 1], [1, 1, 1, 1]],
        noisy_attention_mask=[[0, 0], [1, 1]],
        document_ids=[[4, 4, 4, 4], [4, 4, 4, 4]],
        response_start=[4, 2],
        block_size=2,
    )

    schedule = TwoStreamSchedule.from_layout(layout)

    assert schedule.noisy_gather_index.tolist() == [2, 3]
    assert schedule.noisy_document_index.tolist() == [1, 1]
    assert schedule.block_noisy_offsets.tolist() == [0]
    assert schedule.block_document_index.tolist() == [1]


def test_gather_scatter_round_trip_supports_trailing_dimensions_and_gradients():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 1], [1, 1, 0]],
        noisy_attention_mask=[[1], [0]],
        document_ids=[[0, 0, 0], [0, 0, -1]],
        response_start=[2, 2],
        block_size=1,
    )
    schedule = TwoStreamSchedule.from_layout(layout)
    padded = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2)
    padded.requires_grad_()

    flat = schedule.gather_clean(padded)
    scattered = schedule.scatter_clean(flat)

    assert flat.shape == (5, 2, 2)
    torch.testing.assert_close(scattered[layout.clean_attention_mask], flat)
    assert torch.count_nonzero(scattered[~layout.clean_attention_mask]) == 0
    scattered.sum().backward()
    assert torch.count_nonzero(padded.grad[~layout.clean_attention_mask]) == 0
    assert torch.equal(
        padded.grad[layout.clean_attention_mask],
        torch.ones_like(padded.grad[layout.clean_attention_mask]),
    )

    noisy = torch.arange(2, dtype=torch.float32).reshape(2, 1, 1)
    noisy_flat = schedule.gather_noisy(noisy)
    assert noisy_flat.tolist() == [[0.0]]
    assert schedule.scatter_noisy(noisy_flat).tolist() == [
        [[0.0]],
        [[0.0]],
    ]


def test_shortconv_lags_use_noisy_values_inside_a_block_and_clean_history_before_it():
    layout = make_layout(
        clean_attention_mask=[[1] * 8],
        noisy_attention_mask=[[1] * 6],
        document_ids=[[10] * 4 + [20] * 4],
        response_start=2,
        block_size=2,
    )
    schedule = TwoStreamSchedule.from_layout(
        layout,
        chunk_size=4,
        conv_width=4,
        enforce_production_constraints=False,
    )

    # Filter order is oldest to newest. Invalid entries are ignored by guards.
    assert schedule.clean_conv_source_index.tolist()[:5] == [
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 2],
        [0, 1, 2, 3],
        [0, 0, 0, 4],
    ]
    assert schedule.clean_conv_source_valid.tolist()[:5] == [
        [False, False, False, True],
        [False, False, True, True],
        [False, True, True, True],
        [True, True, True, True],
        [False, False, False, True],
    ]
    # Combined address space: clean [0, 8), noisy [8, 14).
    assert schedule.noisy_conv_source_index.tolist() == [
        [0, 0, 1, 8],
        [0, 1, 8, 9],
        [0, 0, 0, 10],
        [0, 0, 10, 11],
        [0, 4, 5, 12],
        [4, 5, 12, 13],
    ]
    assert schedule.noisy_conv_source_valid.tolist() == [
        [False, True, True, True],
        [True, True, True, True],
        [False, False, False, True],
        [False, False, True, True],
        [False, True, True, True],
        [True, True, True, True],
    ]


@pytest.mark.parametrize(
    ("block_size", "chunk_size", "message"),
    [
        (3, 64, "supported block sizes"),
        (4, 0, "chunk_size"),
        (8, 60, "chunk_size must be 64"),
    ],
)
def test_rejects_invalid_production_block_chunk_relationships(
    block_size,
    chunk_size,
    message,
):
    layout = make_layout(
        clean_attention_mask=[[1] * 8],
        noisy_attention_mask=[[]],
        document_ids=[[0] * 8],
        response_start=8,
        block_size=block_size,
    )

    with pytest.raises(ValueError, match=message):
        TwoStreamSchedule.from_layout(
            layout,
            chunk_size=chunk_size,
        )


def test_rejects_non_prefix_clean_padding():
    layout = make_layout(
        clean_attention_mask=[[1, 1, 0, 1]],
        noisy_attention_mask=[[]],
        document_ids=[[0, 0, -1, 1]],
        response_start=4,
        block_size=1,
    )

    with pytest.raises(ValueError, match="clean_attention_mask.*contiguous prefix"):
        TwoStreamSchedule.from_layout(layout)


def test_rejects_misaligned_packed_document_start_and_nonfinal_length():
    layout = make_layout(
        clean_attention_mask=[[1] * 8],
        noisy_attention_mask=[[]],
        document_ids=[[0] * 3 + [1] * 5],
        response_start=8,
        block_size=4,
    )

    with pytest.raises(ValueError, match="document start.*non-final document length"):
        TwoStreamSchedule.from_layout(layout)


def test_rejects_a_misaligned_diffusion_block_start():
    layout = make_layout(
        clean_attention_mask=[[1] * 8],
        noisy_attention_mask=[[1] * 6],
        document_ids=[[0] * 8],
        response_start=2,
        block_size=4,
    )

    with pytest.raises(ValueError, match="diffusion block start.*block-aligned"):
        TwoStreamSchedule.from_layout(layout)


def test_rejects_a_partial_block_before_the_terminal_row_tail():
    layout = make_layout(
        clean_attention_mask=[[1] * 12],
        noisy_attention_mask=[[1, 1]],
        document_ids=[[0] * 12],
        response_start=8,
        block_size=4,
    )

    with pytest.raises(ValueError, match="partial diffusion block.*terminal tail"):
        TwoStreamSchedule.from_layout(layout)


@pytest.mark.parametrize("block_size", [8, 16, 32])
def test_lowers_fixed_64_chunk_refinement_metadata(block_size):
    clean_length = 128
    noisy_length = clean_length - block_size
    layout = make_layout(
        clean_attention_mask=[[1] * clean_length],
        noisy_attention_mask=[[1] * noisy_length],
        document_ids=[[0] * clean_length],
        response_start=block_size,
        block_size=block_size,
    )

    schedule = TwoStreamSchedule.from_layout(
        layout,
        chunk_size=block_size,
        enforce_production_constraints=False,
    )

    block_seeds = list(range(block_size, clean_length, block_size))
    expected_fla_chunks = [seed // 64 for seed in block_seeds]
    expected_direct = [seed % 64 == 0 for seed in block_seeds]
    expected_fill_gather = []
    expected_fill_blocks = []
    expected_fill_chunks = []
    expected_fill_lengths = []
    for block, (seed, clean_chunk) in enumerate(
        zip(block_seeds, expected_fla_chunks, strict=True)
    ):
        chunk_start = clean_chunk * 64
        if seed == chunk_start:
            continue
        expected_fill_gather.extend(range(chunk_start, seed))
        expected_fill_blocks.append(block)
        expected_fill_chunks.append(clean_chunk)
        expected_fill_lengths.append(seed - chunk_start)

    expected_fill_cu_seqlens = [0]
    for length in expected_fill_lengths:
        expected_fill_cu_seqlens.append(expected_fill_cu_seqlens[-1] + length)

    assert schedule.block_to_fla_chunk.tolist() == expected_fla_chunks
    assert schedule.block_seed_is_fla_chunk_start.tolist() == expected_direct
    assert schedule.fill_gather_index.tolist() == expected_fill_gather
    assert schedule.fill_gather_index.dtype == torch.long
    assert schedule.fill_cu_seqlens.tolist() == expected_fill_cu_seqlens
    assert schedule.fill_cu_seqlens.dtype == torch.int32
    assert schedule.fill_block_index.tolist() == expected_fill_blocks
    assert schedule.fill_clean_chunk_index.tolist() == expected_fill_chunks
    assert schedule.fill_chunk_indices.tolist() == [
        [sequence, 0] for sequence in range(len(expected_fill_lengths))
    ]
    assert schedule.fill_chunk_cu_seqlens.tolist() == list(
        range(len(expected_fill_lengths) + 1)
    )

    block_count = len(block_seeds)
    assert schedule.block_padded_noisy_index.tolist() == torch.arange(
        noisy_length
    ).reshape(block_count, block_size).tolist()
    assert schedule.block_padded_noisy_valid is schedule.block_token_valid
    assert schedule.noisy_to_block_padded_index.tolist() == list(
        range(noisy_length)
    )
    assert schedule.noisy_gdr_chunk_indices.tolist() == [
        [block, 0] for block in range(block_count)
    ]
    assert schedule.noisy_gdr_chunk_indices.dtype == torch.int32
    assert schedule.noisy_gdr_chunk_cu_seqlens.tolist() == list(
        range(block_count + 1)
    )

    # Configurable clean chunks remain available to older paths, but the
    # chunk-then-refine mapping is always tied to FLA's fixed 64-token chunks.
    assert schedule.chunk_size == block_size
    assert schedule.block_to_clean_chunk.tolist() != expected_fla_chunks


def test_fill_ranges_reset_at_packed_boundaries_inside_and_exactly_at_64():
    layout = make_layout(
        clean_attention_mask=[[1] * 128],
        noisy_attention_mask=[[1] * 104],
        document_ids=[[0] * 32 + [1] * 32 + [2] * 64],
        response_start=24,
        block_size=8,
    )

    schedule = TwoStreamSchedule.from_layout(layout)

    assert schedule.clean_cu_seqlens.tolist() == [0, 32, 64, 128]
    assert schedule.block_clean_seed_offsets.tolist() == list(range(24, 128, 8))
    assert schedule.block_to_fla_chunk.tolist() == [0] + [1] * 4 + [2] * 8
    assert schedule.block_seed_is_fla_chunk_start.tolist() == [
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert schedule.fill_block_index.tolist() == [0, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]
    assert schedule.fill_clean_chunk_index.tolist() == [0] + [1] * 3 + [2] * 7
    assert torch.all(schedule.fill_cu_seqlens[1:] > schedule.fill_cu_seqlens[:-1])

    fill_cu_seqlens = schedule.fill_cu_seqlens.tolist()
    fill_ranges = zip(
        fill_cu_seqlens[:-1],
        fill_cu_seqlens[1:],
        schedule.fill_block_index.tolist(),
        strict=True,
    )
    gather = schedule.fill_gather_index.tolist()
    block_documents = schedule.block_document_index.tolist()
    clean_documents = schedule.clean_document_index.tolist()
    for begin, end, block in fill_ranges:
        assert begin < end
        assert all(
            clean_documents[token] == block_documents[block]
            for token in gather[begin:end]
        )


def test_padded_noisy_metadata_round_trips_unequal_rows_and_partial_tails():
    layout = make_layout(
        clean_attention_mask=[[1] * 100, [1] * 75 + [0] * 25],
        noisy_attention_mask=[[1] * 20 + [0] * 7, [1] * 27],
        document_ids=[[10] * 100, [20] * 75 + [-1] * 25],
        response_start=[80, 48],
        block_size=16,
    )

    schedule = TwoStreamSchedule.from_layout(layout)

    assert schedule.block_lengths.tolist() == [16, 4, 16, 11]
    assert schedule.block_padded_noisy_index.tolist() == [
        list(range(16)),
        list(range(16, 20)) + [0] * 12,
        list(range(20, 36)),
        list(range(36, 47)) + [0] * 5,
    ]
    assert schedule.block_padded_noisy_valid.tolist() == [
        [True] * 16,
        [True] * 4 + [False] * 12,
        [True] * 16,
        [True] * 11 + [False] * 5,
    ]
    assert schedule.noisy_to_block_padded_index.tolist() == (
        list(range(20)) + list(range(32, 48)) + list(range(48, 59))
    )

    flat = torch.arange(1, 48)
    padded = flat.index_select(0, schedule.block_padded_noisy_index.flatten())
    padded = padded.reshape(4, 16).masked_fill(
        ~schedule.block_padded_noisy_valid,
        0,
    )
    recovered = padded.flatten().index_select(
        0,
        schedule.noisy_to_block_padded_index,
    )
    torch.testing.assert_close(recovered, flat)


def test_empty_noisy_stream_has_canonical_empty_refinement_metadata():
    layout = make_layout(
        clean_attention_mask=[[1] * 96],
        noisy_attention_mask=[[]],
        document_ids=[[0] * 32 + [1] * 64],
        response_start=96,
        block_size=16,
    )

    schedule = TwoStreamSchedule.from_layout(layout)

    assert schedule.fill_gather_index.shape == (0,)
    assert schedule.fill_cu_seqlens.tolist() == [0]
    assert schedule.fill_chunk_indices.shape == (0, 2)
    assert schedule.fill_chunk_cu_seqlens.tolist() == [0]
    assert schedule.fill_block_index.shape == (0,)
    assert schedule.fill_clean_chunk_index.shape == (0,)
    assert schedule.block_to_fla_chunk.shape == (0,)
    assert schedule.block_seed_is_fla_chunk_start.shape == (0,)
    assert schedule.block_padded_noisy_index.shape == (0, 16)
    assert schedule.block_padded_noisy_valid.shape == (0, 16)
    assert schedule.noisy_to_block_padded_index.shape == (0,)
    assert schedule.noisy_gdr_chunk_indices.shape == (0, 2)
    assert schedule.noisy_gdr_chunk_cu_seqlens.tolist() == [0]
