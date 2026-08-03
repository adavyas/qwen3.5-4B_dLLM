from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class DiffusionBlock:
    sample_index: int
    document_id: int
    block_index: int
    clean_start: int
    clean_end: int
    noisy_start: int
    noisy_end: int


@dataclass(frozen=True, slots=True)
class DiffusionBatchLayout:
    clean_attention_mask: torch.BoolTensor
    noisy_attention_mask: torch.BoolTensor
    loss_mask: torch.BoolTensor
    modality_mask: torch.BoolTensor
    document_ids: torch.LongTensor
    block_size: int
    blocks: tuple[tuple[DiffusionBlock, ...], ...]

    @classmethod
    def from_tensors(
        cls,
        *,
        clean_attention_mask,
        noisy_attention_mask,
        loss_mask,
        modality_mask,
        response_start: int | Sequence[int] | torch.Tensor,
        block_size: int,
        document_ids: torch.Tensor | None = None,
    ) -> DiffusionBatchLayout:
        masks = {
            "clean_attention_mask": clean_attention_mask,
            "noisy_attention_mask": noisy_attention_mask,
            "loss_mask": loss_mask,
            "modality_mask": modality_mask,
        }
        for name, tensor in masks.items():
            _require_rank_two_tensor(name, tensor)

        batch_size, clean_length = clean_attention_mask.shape
        noisy_shape = noisy_attention_mask.shape
        if noisy_shape[0] != batch_size:
            raise ValueError("clean and noisy masks must have the same batch size")
        if loss_mask.shape != noisy_shape:
            raise ValueError("loss_mask shape must match noisy_attention_mask")
        if modality_mask.shape != (batch_size, clean_length):
            raise ValueError("modality_mask shape must match clean_attention_mask")
        if document_ids is not None:
            _require_rank_two_tensor("document_ids", document_ids)
            if document_ids.shape != (batch_size, clean_length):
                raise ValueError("document_ids shape must match clean_attention_mask")

        supplied_tensors = list(masks.values())
        if document_ids is not None:
            supplied_tensors.append(document_ids)
        if len({tensor.device for tensor in supplied_tensors}) != 1:
            raise ValueError("layout tensors must be on the same device")

        if isinstance(block_size, bool) or not isinstance(block_size, int):
            raise ValueError("block_size must be a positive integer")
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        clean_attention_mask = clean_attention_mask.to(dtype=torch.bool).clone()
        noisy_attention_mask = noisy_attention_mask.to(dtype=torch.bool).clone()
        loss_mask = loss_mask.to(dtype=torch.bool).clone()
        modality_mask = modality_mask.to(dtype=torch.bool).clone()

        if document_ids is None:
            document_ids = (
                torch.arange(
                    batch_size,
                    dtype=torch.long,
                    device=clean_attention_mask.device,
                )[:, None]
                .expand(batch_size, clean_length)
                .clone()
            )
        else:
            document_ids = document_ids.to(dtype=torch.long).clone()

        starts = _normalize_response_starts(response_start, batch_size)
        for start in starts:
            if start < 0 or start > clean_length:
                raise ValueError(
                    f"response_start must be in [0, {clean_length}], got {start}"
                )

        prefix_lengths = _validate_noisy_prefixes(noisy_attention_mask)
        if torch.any(loss_mask & ~noisy_attention_mask):
            raise ValueError("loss_mask must be a subset of valid noisy tokens")
        if torch.any(modality_mask & ~clean_attention_mask):
            raise ValueError("modality_mask must be a subset of valid clean positions")

        sample_blocks: list[tuple[DiffusionBlock, ...]] = []
        for sample_index, (start, valid_noisy_length) in enumerate(
            zip(starts, prefix_lengths, strict=True)
        ):
            clean_end = start + valid_noisy_length
            if clean_end > clean_length:
                raise ValueError(
                    f"response_start for sample {sample_index} does not leave room "
                    "for every valid noisy token"
                )

            aligned_clean = clean_attention_mask[sample_index, start:clean_end]
            if not bool(aligned_clean.all()):
                raise ValueError(
                    f"valid noisy tokens for sample {sample_index} align to clean padding"
                )
            aligned_modality = modality_mask[sample_index, start:clean_end]
            if bool(aligned_modality.any()):
                raise ValueError(
                    f"valid noisy tokens for sample {sample_index} align to modality positions"
                )

            blocks: list[DiffusionBlock] = []
            noisy_start = 0
            while noisy_start < valid_noisy_length:
                clean_start = start + noisy_start
                document_id = int(document_ids[sample_index, clean_start].item())
                noisy_end = min(noisy_start + block_size, valid_noisy_length)
                candidate_documents = document_ids[
                    sample_index, clean_start : start + noisy_end
                ]
                changes = torch.nonzero(
                    candidate_documents != document_id, as_tuple=False
                )
                if changes.numel():
                    noisy_end = noisy_start + int(changes[0, 0].item())

                if noisy_end <= noisy_start:
                    raise ValueError(
                        f"could not assign valid noisy token {noisy_start} "
                        f"for sample {sample_index}"
                    )
                blocks.append(
                    DiffusionBlock(
                        sample_index=sample_index,
                        document_id=document_id,
                        block_index=len(blocks),
                        clean_start=clean_start,
                        clean_end=start + noisy_end,
                        noisy_start=noisy_start,
                        noisy_end=noisy_end,
                    )
                )
                noisy_start = noisy_end

            sample_blocks.append(tuple(blocks))

        layout = cls(
            clean_attention_mask=clean_attention_mask,
            noisy_attention_mask=noisy_attention_mask,
            loss_mask=loss_mask,
            modality_mask=modality_mask,
            document_ids=document_ids,
            block_size=block_size,
            blocks=tuple(sample_blocks),
        )
        layout.validate()
        return layout

    def validate(self) -> None:
        masks = {
            "clean_attention_mask": self.clean_attention_mask,
            "noisy_attention_mask": self.noisy_attention_mask,
            "loss_mask": self.loss_mask,
            "modality_mask": self.modality_mask,
        }
        for name, tensor in masks.items():
            _require_rank_two_tensor(name, tensor)
            if tensor.dtype != torch.bool:
                raise ValueError(f"{name} must have dtype torch.bool")

        batch_size, clean_length = self.clean_attention_mask.shape
        _, noisy_length = self.noisy_attention_mask.shape
        if self.noisy_attention_mask.shape[0] != batch_size:
            raise ValueError("clean and noisy masks must have the same batch size")
        if self.loss_mask.shape != self.noisy_attention_mask.shape:
            raise ValueError("loss_mask shape must match noisy_attention_mask")
        if self.modality_mask.shape != self.clean_attention_mask.shape:
            raise ValueError("modality_mask shape must match clean_attention_mask")

        _require_rank_two_tensor("document_ids", self.document_ids)
        if self.document_ids.dtype != torch.long:
            raise ValueError("document_ids must have dtype torch.long")
        if self.document_ids.shape != self.clean_attention_mask.shape:
            raise ValueError("document_ids shape must match clean_attention_mask")

        devices = {
            self.clean_attention_mask.device,
            self.noisy_attention_mask.device,
            self.loss_mask.device,
            self.modality_mask.device,
            self.document_ids.device,
        }
        if len(devices) != 1:
            raise ValueError("layout tensors must be on the same device")

        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int):
            raise ValueError("block_size must be a positive integer")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")

        if torch.any(self.modality_mask & ~self.clean_attention_mask):
            raise ValueError("modality_mask must be a subset of valid clean positions")
        if torch.any(self.loss_mask & ~self.noisy_attention_mask):
            raise ValueError("loss_mask must be a subset of valid noisy tokens")
        if torch.any(self.document_ids[self.clean_attention_mask] < 0):
            raise ValueError(
                "valid clean positions must have non-negative document IDs"
            )
        _validate_contiguous_document_ids(
            self.clean_attention_mask,
            self.document_ids,
        )

        prefix_lengths = _validate_noisy_prefixes(self.noisy_attention_mask)
        if not isinstance(self.blocks, tuple):
            raise ValueError("blocks must be a tuple with one block tuple per sample")
        if len(self.blocks) != batch_size:
            raise ValueError("blocks must contain one block tuple per batch row")

        for sample_index, (blocks, valid_noisy_length) in enumerate(
            zip(self.blocks, prefix_lengths, strict=True)
        ):
            if not isinstance(blocks, tuple):
                raise ValueError(f"blocks[{sample_index}] must be a tuple")

            expected_noisy_start = 0
            expected_clean_start: int | None = None
            coordinate_offset: int | None = None
            for expected_block_index, block in enumerate(blocks):
                if not isinstance(block, DiffusionBlock):
                    raise ValueError("every block must be a DiffusionBlock")
                _validate_block_field_types(block)
                if block.sample_index != sample_index:
                    raise ValueError(
                        f"block sample index {block.sample_index} does not match "
                        f"row {sample_index}"
                    )
                if block.block_index != expected_block_index:
                    raise ValueError(
                        f"block index {block.block_index} does not match expected "
                        f"index {expected_block_index}"
                    )
                if not (
                    0 <= block.clean_start < block.clean_end <= clean_length
                    and 0 <= block.noisy_start < block.noisy_end <= noisy_length
                ):
                    raise ValueError("block ranges must be non-empty and in bounds")

                clean_block_length = block.clean_end - block.clean_start
                noisy_block_length = block.noisy_end - block.noisy_start
                if clean_block_length != noisy_block_length:
                    raise ValueError(
                        "clean and noisy block ranges must have equal length"
                    )
                if clean_block_length > self.block_size:
                    raise ValueError("a block may not exceed block_size")

                block_offset = block.clean_start - block.noisy_start
                if coordinate_offset is None:
                    coordinate_offset = block_offset
                elif block_offset != coordinate_offset:
                    raise ValueError(
                        f"sample {sample_index} has an inconsistent clean/noisy "
                        "coordinate offset"
                    )

                if block.noisy_start < expected_noisy_start:
                    raise ValueError("noisy block ranges overlap")
                if block.noisy_start > expected_noisy_start:
                    raise ValueError("noisy block ranges contain a gap")
                if expected_clean_start is not None:
                    if block.clean_start < expected_clean_start:
                        raise ValueError("clean block ranges overlap")
                    if block.clean_start > expected_clean_start:
                        raise ValueError("clean block ranges contain a gap")

                if not bool(
                    self.noisy_attention_mask[
                        sample_index, block.noisy_start : block.noisy_end
                    ].all()
                ):
                    raise ValueError("a block covers noisy padding")
                if not bool(
                    self.clean_attention_mask[
                        sample_index, block.clean_start : block.clean_end
                    ].all()
                ):
                    raise ValueError("a block covers clean padding")
                if bool(
                    self.modality_mask[
                        sample_index, block.clean_start : block.clean_end
                    ].any()
                ):
                    raise ValueError("a block covers a modality position")

                block_documents = self.document_ids[
                    sample_index, block.clean_start : block.clean_end
                ]
                if not bool((block_documents == block_documents[0]).all()):
                    raise ValueError("a block crosses a document boundary")
                actual_document_id = int(block_documents[0].item())
                if block.document_id != actual_document_id:
                    raise ValueError(
                        "block document_id does not match its clean positions"
                    )
                is_non_final = expected_block_index < len(blocks) - 1
                next_token_starts_new_document = (
                    block.clean_end < clean_length
                    and bool(self.clean_attention_mask[sample_index, block.clean_end])
                    and int(
                        self.document_ids[sample_index, block.clean_end].item()
                    )
                    != actual_document_id
                )
                if (
                    is_non_final
                    and clean_block_length < self.block_size
                    and not next_token_starts_new_document
                ):
                    raise ValueError(
                        "every non-final block must be full unless it ends at a "
                        "document boundary"
                    )

                expected_noisy_start = block.noisy_end
                expected_clean_start = block.clean_end

            if expected_noisy_start != valid_noisy_length:
                raise ValueError(
                    f"blocks for sample {sample_index} must cover every valid "
                    "noisy token exactly once"
                )


def _require_rank_two_tensor(name: str, tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must have rank 2")


def _normalize_response_starts(
    response_start: int | Sequence[int] | torch.Tensor,
    batch_size: int,
) -> tuple[int, ...]:
    if isinstance(response_start, torch.Tensor):
        if response_start.ndim == 0:
            values = [response_start.item()] * batch_size
        elif response_start.ndim == 1 and response_start.numel() == batch_size:
            values = response_start.tolist()
        else:
            raise ValueError(
                "response_start tensor must be scalar or have one value per batch row"
            )
    elif isinstance(response_start, Sequence) and not isinstance(
        response_start, (str, bytes)
    ):
        if len(response_start) != batch_size:
            raise ValueError("response_start must have one value per batch row")
        values = list(response_start)
    else:
        values = [response_start] * batch_size

    starts: list[int] = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError("response_start values must be integers")
        try:
            starts.append(operator.index(value))
        except TypeError as error:
            raise ValueError("response_start values must be integers") from error
    return tuple(starts)


def _validate_noisy_prefixes(noisy_attention_mask: torch.Tensor) -> tuple[int, ...]:
    prefix_lengths: list[int] = []
    for sample_index, row in enumerate(noisy_attention_mask):
        valid_length = int(row.sum().item())
        if not bool(row[:valid_length].all()) or bool(row[valid_length:].any()):
            raise ValueError(
                "noisy_attention_mask must be a left-aligned contiguous prefix "
                f"for sample {sample_index}"
            )
        prefix_lengths.append(valid_length)
    return tuple(prefix_lengths)


def _validate_contiguous_document_ids(
    attention_mask: torch.BoolTensor,
    document_ids: torch.LongTensor,
) -> None:
    for sample_index, (valid_row, document_row) in enumerate(
        zip(attention_mask, document_ids, strict=True)
    ):
        closed: set[int] = set()
        active: int | None = None
        for is_valid, document_id in zip(valid_row, document_row, strict=True):
            if not bool(is_valid):
                if active is not None:
                    closed.add(active)
                    active = None
                continue

            current = int(document_id.item())
            if current == active:
                continue
            if active is not None:
                closed.add(active)
            if current in closed:
                raise ValueError(
                    f"document id {current} in sample {sample_index} must occupy "
                    "one contiguous span"
                )
            active = current


def _validate_block_field_types(block: DiffusionBlock) -> None:
    for field_name in (
        "sample_index",
        "document_id",
        "block_index",
        "clean_start",
        "clean_end",
        "noisy_start",
        "noisy_end",
    ):
        value = getattr(block, field_name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"block {field_name} must be an integer")


__all__ = ["DiffusionBatchLayout", "DiffusionBlock"]
