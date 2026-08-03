from __future__ import annotations

from dataclasses import dataclass

import torch

from .backends import SUPPORTED_BLOCK_SIZES
from .constants import FLA_CHUNK_SIZE
from .layout import DiffusionBatchLayout


@dataclass(frozen=True, slots=True)
class _Document:
    index: int
    row: int
    padded_start: int
    length: int
    flat_offset: int


@dataclass(frozen=True, slots=True)
class _ChunkRefinementMetadata:
    fill_gather_index: list[int]
    fill_lengths: list[int]
    fill_block_index: list[int]
    fill_clean_chunk_index: list[int]
    block_to_fla_chunk: list[int]
    block_seed_is_fla_chunk_start: list[bool]
    block_padded_noisy_index: list[list[int]]
    noisy_to_block_padded_index: list[int]
    fla_chunk_block_index: list[list[int]]
    fla_chunk_block_valid: list[list[bool]]


@dataclass(frozen=True, slots=True)
class TwoStreamSchedule:
    """Device-local launch metadata shared by every linear-attention layer.

    The structure and its tensor references are immutable. Tensor values are
    read-only by convention. ``production_constraints_validated`` records that
    strict validation ran; compatibility is not inferred when validation is
    disabled for the reference backend.
    """

    block_size: int
    chunk_size: int
    conv_width: int
    # True only when production-only constraints were requested and validated.
    production_constraints_validated: bool
    clean_shape: tuple[int, int]
    noisy_shape: tuple[int, int]

    clean_valid: torch.Tensor
    noisy_valid: torch.Tensor
    clean_gather_index: torch.Tensor
    noisy_gather_index: torch.Tensor

    clean_cu_seqlens: torch.Tensor
    clean_chunk_cu_seqlens: torch.Tensor
    clean_conv_chunk_indices: torch.Tensor
    clean_document_index: torch.Tensor
    noisy_document_index: torch.Tensor
    document_row_index: torch.Tensor
    document_padded_starts: torch.Tensor
    document_clean_offsets: torch.Tensor
    document_lengths: torch.Tensor

    clean_chunk_offsets: torch.Tensor
    clean_chunk_lengths: torch.Tensor
    clean_chunk_document_index: torch.Tensor

    block_noisy_offsets: torch.Tensor
    block_lengths: torch.Tensor
    block_clean_seed_offsets: torch.Tensor
    block_document_index: torch.Tensor
    block_to_clean_chunk: torch.Tensor
    block_token_valid: torch.Tensor
    block_to_fla_chunk: torch.Tensor
    block_seed_is_fla_chunk_start: torch.Tensor
    fla_chunk_block_index: torch.Tensor
    fla_chunk_block_valid: torch.Tensor
    block_padded_noisy_index: torch.Tensor
    noisy_to_block_padded_index: torch.Tensor
    noisy_block_cu_seqlens: torch.Tensor
    noisy_conv_chunk_indices: torch.Tensor
    noisy_gdr_chunk_indices: torch.Tensor
    noisy_gdr_chunk_cu_seqlens: torch.Tensor

    fill_gather_index: torch.Tensor
    fill_cu_seqlens: torch.Tensor
    fill_chunk_indices: torch.Tensor
    fill_chunk_cu_seqlens: torch.Tensor
    fill_block_index: torch.Tensor
    fill_clean_chunk_index: torch.Tensor

    clean_conv_source_index: torch.Tensor
    noisy_conv_source_index: torch.Tensor
    clean_conv_source_valid: torch.Tensor
    noisy_conv_source_valid: torch.Tensor

    @classmethod
    def from_layout(
        cls,
        layout: DiffusionBatchLayout,
        *,
        chunk_size: int = FLA_CHUNK_SIZE,
        conv_width: int = 4,
        enforce_production_constraints: bool = True,
    ) -> TwoStreamSchedule:
        layout.validate()
        block_size = layout.block_size
        _validate_sizes(
            block_size,
            chunk_size,
            conv_width,
            enforce_production_constraints=enforce_production_constraints,
        )

        device = layout.clean_attention_mask.device
        clean_valid = layout.clean_attention_mask.clone().contiguous()
        noisy_valid = layout.noisy_attention_mask.clone().contiguous()
        clean_shape = tuple(clean_valid.shape)
        noisy_shape = tuple(noisy_valid.shape)

        clean_rows = clean_valid.tolist()
        noisy_rows = noisy_valid.tolist()
        document_rows = layout.document_ids.tolist()
        clean_lengths = _prefix_lengths(clean_rows, "clean_attention_mask")
        noisy_lengths = _prefix_lengths(noisy_rows, "noisy_attention_mask")
        documents, clean_token_documents = _lower_documents(
            clean_lengths,
            document_rows,
            block_size,
            enforce_production_constraints=enforce_production_constraints,
        )

        clean_gather = _valid_padded_indices(clean_lengths, clean_shape[1])
        noisy_gather = _valid_padded_indices(noisy_lengths, noisy_shape[1])
        clean_document_index = [
            document.index for document in documents for _ in range(document.length)
        ]

        (
            chunk_offsets,
            chunk_lengths,
            chunk_documents,
            chunk_lookup,
        ) = _lower_chunks(documents, chunk_size)
        (
            noisy_document_index,
            block_noisy_offsets,
            block_clean_seed_offsets,
            block_lengths,
            block_documents,
            block_chunks,
        ) = _lower_blocks(
            layout,
            block_size=block_size,
            chunk_size=chunk_size,
            clean_lengths=clean_lengths,
            noisy_lengths=noisy_lengths,
            clean_token_documents=clean_token_documents,
            chunk_lookup=chunk_lookup,
            enforce_production_constraints=enforce_production_constraints,
        )
        clean_conv_index, clean_conv_valid = _lower_clean_convolution(
            documents,
            conv_width,
        )
        noisy_conv_index, noisy_conv_valid = _lower_noisy_convolution(
            layout,
            conv_width=conv_width,
            clean_token_count=len(clean_gather),
            clean_lengths=clean_lengths,
            noisy_lengths=noisy_lengths,
            clean_token_documents=clean_token_documents,
        )

        clean_cu_seqlens = [0]
        for document in documents:
            clean_cu_seqlens.append(clean_cu_seqlens[-1] + document.length)
        (
            clean_conv_chunk_indices,
            clean_chunk_cu_seqlens,
            fla_chunk_lookup,
        ) = _lower_fla_chunks(documents)
        refinement = _lower_chunk_refinement_metadata(
            documents=documents,
            block_size=block_size,
            block_noisy_offsets=block_noisy_offsets,
            block_clean_seed_offsets=block_clean_seed_offsets,
            block_lengths=block_lengths,
            block_documents=block_documents,
            fla_chunk_lookup=fla_chunk_lookup,
        )
        (
            fill_cu_seqlens,
            fill_chunk_indices,
            fill_chunk_cu_seqlens,
        ) = _lower_fla_sequences(refinement.fill_lengths)
        (
            noisy_block_cu_seqlens,
            noisy_gdr_chunk_indices,
            noisy_gdr_chunk_cu_seqlens,
        ) = _lower_fla_sequences(block_lengths)
        noisy_conv_chunk_indices = [
            [block_index, 0] for block_index in range(len(block_lengths))
        ]

        return cls(
            block_size=block_size,
            chunk_size=chunk_size,
            conv_width=conv_width,
            production_constraints_validated=enforce_production_constraints,
            clean_shape=clean_shape,
            noisy_shape=noisy_shape,
            clean_valid=clean_valid,
            noisy_valid=noisy_valid,
            clean_gather_index=_device_tensor(clean_gather, torch.long, device),
            noisy_gather_index=_device_tensor(noisy_gather, torch.long, device),
            clean_cu_seqlens=_device_tensor(
                clean_cu_seqlens,
                torch.int32,
                device,
            ),
            clean_chunk_cu_seqlens=_device_tensor(
                clean_chunk_cu_seqlens,
                torch.int32,
                device,
            ),
            clean_conv_chunk_indices=_matrix_tensor(
                clean_conv_chunk_indices,
                width=2,
                dtype=torch.int32,
                device=device,
            ),
            clean_document_index=_device_tensor(
                clean_document_index,
                torch.long,
                device,
            ),
            noisy_document_index=_device_tensor(
                noisy_document_index,
                torch.long,
                device,
            ),
            document_row_index=_device_tensor(
                [document.row for document in documents],
                torch.long,
                device,
            ),
            document_padded_starts=_device_tensor(
                [document.padded_start for document in documents],
                torch.long,
                device,
            ),
            document_clean_offsets=_device_tensor(
                [document.flat_offset for document in documents],
                torch.long,
                device,
            ),
            document_lengths=_device_tensor(
                [document.length for document in documents],
                torch.long,
                device,
            ),
            clean_chunk_offsets=_device_tensor(chunk_offsets, torch.long, device),
            clean_chunk_lengths=_device_tensor(chunk_lengths, torch.long, device),
            clean_chunk_document_index=_device_tensor(
                chunk_documents,
                torch.long,
                device,
            ),
            block_noisy_offsets=_device_tensor(
                block_noisy_offsets,
                torch.long,
                device,
            ),
            block_lengths=_device_tensor(block_lengths, torch.long, device),
            block_clean_seed_offsets=_device_tensor(
                block_clean_seed_offsets,
                torch.long,
                device,
            ),
            block_document_index=_device_tensor(
                block_documents,
                torch.long,
                device,
            ),
            block_to_clean_chunk=_device_tensor(
                block_chunks,
                torch.long,
                device,
            ),
            block_token_valid=_matrix_tensor(
                [
                    [position < length for position in range(block_size)]
                    for length in block_lengths
                ],
                width=block_size,
                dtype=torch.bool,
                device=device,
            ),
            block_to_fla_chunk=_device_tensor(
                refinement.block_to_fla_chunk,
                torch.long,
                device,
            ),
            block_seed_is_fla_chunk_start=_device_tensor(
                refinement.block_seed_is_fla_chunk_start,
                torch.bool,
                device,
            ),
            fla_chunk_block_index=_matrix_tensor(
                refinement.fla_chunk_block_index,
                width=(FLA_CHUNK_SIZE + block_size - 1) // block_size,
                dtype=torch.long,
                device=device,
            ),
            fla_chunk_block_valid=_matrix_tensor(
                refinement.fla_chunk_block_valid,
                width=(FLA_CHUNK_SIZE + block_size - 1) // block_size,
                dtype=torch.bool,
                device=device,
            ),
            block_padded_noisy_index=_matrix_tensor(
                refinement.block_padded_noisy_index,
                width=block_size,
                dtype=torch.long,
                device=device,
            ),
            noisy_to_block_padded_index=_device_tensor(
                refinement.noisy_to_block_padded_index,
                torch.long,
                device,
            ),
            noisy_block_cu_seqlens=_device_tensor(
                noisy_block_cu_seqlens,
                torch.int32,
                device,
            ),
            noisy_conv_chunk_indices=_matrix_tensor(
                noisy_conv_chunk_indices,
                width=2,
                dtype=torch.int32,
                device=device,
            ),
            noisy_gdr_chunk_indices=_matrix_tensor(
                noisy_gdr_chunk_indices,
                width=2,
                dtype=torch.int32,
                device=device,
            ),
            noisy_gdr_chunk_cu_seqlens=_device_tensor(
                noisy_gdr_chunk_cu_seqlens,
                torch.int32,
                device,
            ),
            fill_gather_index=_device_tensor(
                refinement.fill_gather_index,
                torch.long,
                device,
            ),
            fill_cu_seqlens=_device_tensor(
                fill_cu_seqlens,
                torch.int32,
                device,
            ),
            fill_chunk_indices=_matrix_tensor(
                fill_chunk_indices,
                width=2,
                dtype=torch.int32,
                device=device,
            ),
            fill_chunk_cu_seqlens=_device_tensor(
                fill_chunk_cu_seqlens,
                torch.int32,
                device,
            ),
            fill_block_index=_device_tensor(
                refinement.fill_block_index,
                torch.long,
                device,
            ),
            fill_clean_chunk_index=_device_tensor(
                refinement.fill_clean_chunk_index,
                torch.long,
                device,
            ),
            clean_conv_source_index=_matrix_tensor(
                clean_conv_index,
                width=conv_width,
                dtype=torch.long,
                device=device,
            ),
            noisy_conv_source_index=_matrix_tensor(
                noisy_conv_index,
                width=conv_width,
                dtype=torch.long,
                device=device,
            ),
            clean_conv_source_valid=_matrix_tensor(
                clean_conv_valid,
                width=conv_width,
                dtype=torch.bool,
                device=device,
            ),
            noisy_conv_source_valid=_matrix_tensor(
                noisy_conv_valid,
                width=conv_width,
                dtype=torch.bool,
                device=device,
            ),
        )

    def gather_clean(self, tensor: torch.Tensor) -> torch.Tensor:
        return _gather_padded(tensor, self.clean_shape, self.clean_gather_index)

    @property
    def clean_fla_chunk_indices(self) -> torch.Tensor:
        return self.clean_conv_chunk_indices

    @property
    def block_padded_noisy_valid(self) -> torch.Tensor:
        return self.block_token_valid

    def gather_noisy(self, tensor: torch.Tensor) -> torch.Tensor:
        return _gather_padded(tensor, self.noisy_shape, self.noisy_gather_index)

    def scatter_clean(self, tensor: torch.Tensor) -> torch.Tensor:
        return _scatter_padded(tensor, self.clean_shape, self.clean_gather_index)

    def scatter_noisy(self, tensor: torch.Tensor) -> torch.Tensor:
        return _scatter_padded(tensor, self.noisy_shape, self.noisy_gather_index)


def _validate_sizes(
    block_size: int,
    chunk_size: int,
    conv_width: int,
    *,
    enforce_production_constraints: bool,
) -> None:
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise ValueError("block_size must be a positive integer")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size must be a positive integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if isinstance(conv_width, bool) or not isinstance(conv_width, int):
        raise ValueError("conv_width must be a positive integer")
    if conv_width <= 0:
        raise ValueError("conv_width must be positive")
    if not isinstance(enforce_production_constraints, bool):
        raise ValueError("enforce_production_constraints must be a bool")
    if not enforce_production_constraints:
        return
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(
            f"block_size must be one of the supported block sizes "
            f"{SUPPORTED_BLOCK_SIZES}; got {block_size!r}"
        )
    if chunk_size != FLA_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be {FLA_CHUNK_SIZE} in production")


def _prefix_lengths(rows: list[list[bool]], name: str) -> list[int]:
    lengths: list[int] = []
    for row_index, row in enumerate(rows):
        length = sum(row)
        if not all(row[:length]) or any(row[length:]):
            raise ValueError(
                f"{name} must be a left-aligned contiguous prefix for row "
                f"{row_index}"
            )
        lengths.append(length)
    return lengths


def _lower_documents(
    clean_lengths: list[int],
    document_rows: list[list[int]],
    block_size: int,
    *,
    enforce_production_constraints: bool,
) -> tuple[list[_Document], list[list[int]]]:
    documents: list[_Document] = []
    token_documents = [[-1] * length for length in clean_lengths]
    flat_offset = 0

    for row, valid_length in enumerate(clean_lengths):
        spans = _document_spans(document_rows[row][:valid_length])
        for span_index, (start, end) in enumerate(spans):
            length = end - start
            is_final = span_index == len(spans) - 1
            if enforce_production_constraints and (
                start % block_size or (not is_final and length % block_size)
            ):
                raise ValueError(
                    "every packed document start and preceding non-final document "
                    "length must be block-aligned"
                )
            document = _Document(
                index=len(documents),
                row=row,
                padded_start=start,
                length=length,
                flat_offset=flat_offset + start,
            )
            documents.append(document)
            token_documents[row][start:end] = [document.index] * length
        flat_offset += valid_length

    return documents, token_documents


def _document_spans(document_ids: list[int]) -> list[tuple[int, int]]:
    if not document_ids:
        return []
    starts = [0]
    starts.extend(
        index
        for index in range(1, len(document_ids))
        if document_ids[index] != document_ids[index - 1]
    )
    ends = starts[1:] + [len(document_ids)]
    return list(zip(starts, ends, strict=True))


def _valid_padded_indices(lengths: list[int], padded_length: int) -> list[int]:
    return [
        row * padded_length + position
        for row, length in enumerate(lengths)
        for position in range(length)
    ]


def _lower_chunks(
    documents: list[_Document],
    chunk_size: int,
) -> tuple[list[int], list[int], list[int], dict[tuple[int, int], int]]:
    offsets: list[int] = []
    lengths: list[int] = []
    document_indices: list[int] = []
    lookup: dict[tuple[int, int], int] = {}

    for document in documents:
        for local_start in range(0, document.length, chunk_size):
            lookup[(document.index, local_start // chunk_size)] = len(offsets)
            offsets.append(document.flat_offset + local_start)
            lengths.append(min(chunk_size, document.length - local_start))
            document_indices.append(document.index)
    return offsets, lengths, document_indices, lookup


def _lower_fla_chunks(
    documents: list[_Document],
) -> tuple[list[list[int]], list[int], dict[tuple[int, int], int]]:
    chunk_indices: list[list[int]] = []
    chunk_cu_seqlens = [0]
    lookup: dict[tuple[int, int], int] = {}

    for document in documents:
        chunk_count = (
            document.length + FLA_CHUNK_SIZE - 1
        ) // FLA_CHUNK_SIZE
        for local_chunk in range(chunk_count):
            lookup[(document.index, local_chunk)] = len(chunk_indices)
            chunk_indices.append([document.index, local_chunk])
        chunk_cu_seqlens.append(len(chunk_indices))
    return chunk_indices, chunk_cu_seqlens, lookup


def _lower_fla_sequences(
    lengths: list[int],
) -> tuple[list[int], list[list[int]], list[int]]:
    token_cu_seqlens = [0]
    chunk_indices: list[list[int]] = []
    chunk_cu_seqlens = [0]

    for sequence, length in enumerate(lengths):
        if length <= 0:
            raise ValueError("FLA sequences must be nonempty")
        token_cu_seqlens.append(token_cu_seqlens[-1] + length)
        for local_chunk in range(
            (length + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE
        ):
            chunk_indices.append([sequence, local_chunk])
        chunk_cu_seqlens.append(len(chunk_indices))
    return token_cu_seqlens, chunk_indices, chunk_cu_seqlens


def _lower_chunk_refinement_metadata(
    *,
    documents: list[_Document],
    block_size: int,
    block_noisy_offsets: list[int],
    block_clean_seed_offsets: list[int],
    block_lengths: list[int],
    block_documents: list[int],
    fla_chunk_lookup: dict[tuple[int, int], int],
) -> _ChunkRefinementMetadata:
    fill_gather_index: list[int] = []
    fill_lengths: list[int] = []
    fill_block_index: list[int] = []
    fill_clean_chunk_index: list[int] = []
    block_to_fla_chunk: list[int] = []
    block_seed_is_fla_chunk_start: list[bool] = []
    block_padded_noisy_index: list[list[int]] = []
    noisy_to_block_padded_index = [-1] * sum(block_lengths)
    slots_per_fla_chunk = (FLA_CHUNK_SIZE + block_size - 1) // block_size
    fla_chunk_block_index = [
        [0] * slots_per_fla_chunk for _ in range(len(fla_chunk_lookup))
    ]
    fla_chunk_block_valid = [
        [False] * slots_per_fla_chunk for _ in range(len(fla_chunk_lookup))
    ]

    block_metadata = zip(
        block_noisy_offsets,
        block_clean_seed_offsets,
        block_lengths,
        block_documents,
        strict=True,
    )
    for block, (noisy_start, clean_seed, length, document_index) in enumerate(
        block_metadata
    ):
        document = documents[document_index]
        local_seed = clean_seed - document.flat_offset
        local_fla_chunk = local_seed // FLA_CHUNK_SIZE
        fla_chunk_start = (
            document.flat_offset + local_fla_chunk * FLA_CHUNK_SIZE
        )
        fla_chunk = fla_chunk_lookup[(document_index, local_fla_chunk)]
        starts_at_chunk = clean_seed == fla_chunk_start

        block_to_fla_chunk.append(fla_chunk)
        block_seed_is_fla_chunk_start.append(starts_at_chunk)
        slot = (clean_seed - fla_chunk_start) // block_size
        if fla_chunk_block_valid[fla_chunk][slot]:
            raise ValueError("a clean chunk slot cannot own multiple noisy blocks")
        fla_chunk_block_index[fla_chunk][slot] = block
        fla_chunk_block_valid[fla_chunk][slot] = True
        if not starts_at_chunk:
            fill_gather_index.extend(range(fla_chunk_start, clean_seed))
            fill_lengths.append(clean_seed - fla_chunk_start)
            fill_block_index.append(block)
            fill_clean_chunk_index.append(fla_chunk)

        # Invalid padded slots use index zero and are always masked by
        # block_token_valid. A padded row exists only when noisy index zero does.
        padded_indices = [0] * block_size
        for position in range(length):
            noisy_index = noisy_start + position
            padded_index = block * block_size + position
            padded_indices[position] = noisy_index
            noisy_to_block_padded_index[noisy_index] = padded_index
        block_padded_noisy_index.append(padded_indices)

    if any(index < 0 for index in noisy_to_block_padded_index):
        raise ValueError("every noisy token must map to one padded block position")
    return _ChunkRefinementMetadata(
        fill_gather_index=fill_gather_index,
        fill_lengths=fill_lengths,
        fill_block_index=fill_block_index,
        fill_clean_chunk_index=fill_clean_chunk_index,
        block_to_fla_chunk=block_to_fla_chunk,
        block_seed_is_fla_chunk_start=block_seed_is_fla_chunk_start,
        block_padded_noisy_index=block_padded_noisy_index,
        noisy_to_block_padded_index=noisy_to_block_padded_index,
        fla_chunk_block_index=fla_chunk_block_index,
        fla_chunk_block_valid=fla_chunk_block_valid,
    )


def _lower_blocks(
    layout: DiffusionBatchLayout,
    *,
    block_size: int,
    chunk_size: int,
    clean_lengths: list[int],
    noisy_lengths: list[int],
    clean_token_documents: list[list[int]],
    chunk_lookup: dict[tuple[int, int], int],
    enforce_production_constraints: bool,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    noisy_document_index = [-1] * sum(noisy_lengths)
    noisy_offsets: list[int] = []
    clean_seed_offsets: list[int] = []
    lengths: list[int] = []
    documents: list[int] = []
    chunks: list[int] = []
    clean_row_offset = 0
    noisy_row_offset = 0

    for row, row_blocks in enumerate(layout.blocks):
        for block_index, block in enumerate(row_blocks):
            length = block.clean_end - block.clean_start
            document = clean_token_documents[row][block.clean_start]
            document_start = _document_start(clean_token_documents[row], document)
            local_start = block.clean_start - document_start
            local_end = local_start + length

            if enforce_production_constraints:
                if local_start // chunk_size != (local_end - 1) // chunk_size:
                    raise ValueError(
                        "a diffusion block may not cross a clean-chunk boundary"
                    )
                if local_start % block_size:
                    raise ValueError(
                        "every diffusion block start must be block-aligned in its "
                        "document"
                    )
            if length > block_size:
                raise ValueError("a diffusion block may not exceed block_size")
            if enforce_production_constraints and length < block_size and not (
                block_index == len(row_blocks) - 1
                and block.clean_end == clean_lengths[row]
                and block.noisy_end == noisy_lengths[row]
            ):
                raise ValueError(
                    "a partial diffusion block is allowed only at the terminal tail "
                    "of a batch row"
                )

            flat_noisy_start = noisy_row_offset + block.noisy_start
            flat_clean_start = clean_row_offset + block.clean_start
            noisy_offsets.append(flat_noisy_start)
            clean_seed_offsets.append(flat_clean_start)
            lengths.append(length)
            documents.append(document)
            chunks.append(chunk_lookup[(document, local_start // chunk_size)])
            noisy_document_index[
                flat_noisy_start : flat_noisy_start + length
            ] = [document] * length

        clean_row_offset += clean_lengths[row]
        noisy_row_offset += noisy_lengths[row]

    if any(document < 0 for document in noisy_document_index):
        raise ValueError("every valid noisy token must belong to one diffusion block")
    return (
        noisy_document_index,
        noisy_offsets,
        clean_seed_offsets,
        lengths,
        documents,
        chunks,
    )


def _document_start(token_documents: list[int], document: int) -> int:
    return token_documents.index(document)


def _lower_clean_convolution(
    documents: list[_Document],
    width: int,
) -> tuple[list[list[int]], list[list[bool]]]:
    indices: list[list[int]] = []
    guards: list[list[bool]] = []
    for document in documents:
        for local_output in range(document.length):
            output_indices: list[int] = []
            output_guards: list[bool] = []
            for lag in range(width - 1, -1, -1):
                local_source = local_output - lag
                valid = local_source >= 0
                output_indices.append(
                    document.flat_offset + local_source if valid else 0
                )
                output_guards.append(valid)
            indices.append(output_indices)
            guards.append(output_guards)
    return indices, guards


def _lower_noisy_convolution(
    layout: DiffusionBatchLayout,
    *,
    conv_width: int,
    clean_token_count: int,
    clean_lengths: list[int],
    noisy_lengths: list[int],
    clean_token_documents: list[list[int]],
) -> tuple[list[list[int]], list[list[bool]]]:
    indices = [[0] * conv_width for _ in range(sum(noisy_lengths))]
    guards = [[False] * conv_width for _ in range(sum(noisy_lengths))]
    clean_row_offset = 0
    noisy_row_offset = 0

    for row, row_blocks in enumerate(layout.blocks):
        for block in row_blocks:
            document = clean_token_documents[row][block.clean_start]
            document_start = _document_start(clean_token_documents[row], document)
            for block_position in range(block.noisy_end - block.noisy_start):
                clean_output = block.clean_start + block_position
                noisy_output = noisy_row_offset + block.noisy_start + block_position
                for tap, lag in enumerate(range(conv_width - 1, -1, -1)):
                    clean_source = clean_output - lag
                    if clean_source < document_start:
                        continue
                    guards[noisy_output][tap] = True
                    if clean_source >= block.clean_start:
                        noisy_source = (
                            noisy_row_offset
                            + block.noisy_start
                            + clean_source
                            - block.clean_start
                        )
                        indices[noisy_output][tap] = clean_token_count + noisy_source
                    else:
                        indices[noisy_output][tap] = clean_row_offset + clean_source

        clean_row_offset += clean_lengths[row]
        noisy_row_offset += noisy_lengths[row]
    return indices, guards


def _device_tensor(values, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device=device).contiguous()


def _matrix_tensor(
    values,
    *,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return _device_tensor(values, dtype, device).reshape(-1, width)


def _gather_padded(
    tensor: torch.Tensor,
    shape: tuple[int, int],
    index: torch.Tensor,
) -> torch.Tensor:
    _validate_padded_tensor(tensor, shape)
    flattened = tensor.flatten(0, 1)
    return flattened.index_select(0, index)


def _scatter_padded(
    tensor: torch.Tensor,
    shape: tuple[int, int],
    index: torch.Tensor,
) -> torch.Tensor:
    if tensor.ndim == 0 or tensor.shape[0] != index.numel():
        raise ValueError(
            f"flattened tensor must have {index.numel()} leading entries; "
            f"got shape {tuple(tensor.shape)}"
        )
    output_shape = (*shape, *tensor.shape[1:])
    flattened_shape = (shape[0] * shape[1], *tensor.shape[1:])
    output = tensor.new_zeros(flattened_shape).index_copy(0, index, tensor)
    return output.reshape(output_shape)


def _validate_padded_tensor(tensor: torch.Tensor, shape: tuple[int, int]) -> None:
    if tensor.ndim < 2 or tuple(tensor.shape[:2]) != shape:
        raise ValueError(
            f"padded tensor must start with shape {shape}; got {tuple(tensor.shape)}"
        )


__all__ = ["TwoStreamSchedule"]
