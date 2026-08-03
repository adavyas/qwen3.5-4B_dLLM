from __future__ import annotations

import itertools
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


VISUAL_TENSOR_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
)


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    token_ids: list[int]
    multimodal_payload: dict[str, torch.Tensor] | None
    position_ids: torch.LongTensor | None
    rope_delta: int


def build_rollout_request(
    row: Mapping[str, Any],
    rendered_text: str,
) -> str | dict[str, Any]:
    """Keep dataset-owned multimodal fields attached to a rollout prompt."""

    media = {key: row[key] for key in ("images", "videos") if row.get(key) is not None}
    messages = row.get("messages")
    if messages is not None:
        return {"messages": messages, **media}
    if media:
        return {"text": rendered_text, **media}
    return rendered_text


def prepare_request(
    processor: Any,
    request: Mapping[str, Any],
    config: Any,
) -> PreparedRequest:
    """Convert one structured or preprocessed Qwen3.5 request on CPU."""

    encoded = _encode_request(processor, request)
    input_ids = _single_row(encoded, "input_ids", dtype=torch.long)
    attention_mask = _optional_single_row(
        encoded,
        "attention_mask",
        dtype=torch.bool,
        default=torch.ones_like(input_ids, dtype=torch.bool),
    )
    mm_types = _optional_single_row(
        encoded,
        "mm_token_type_ids",
        dtype=torch.int32,
        default=torch.zeros_like(input_ids, dtype=torch.int32),
    )
    if input_ids.shape != attention_mask.shape or input_ids.shape != mm_types.shape:
        raise ValueError("processor sequence tensors must have matching shapes")
    if not attention_mask.any():
        raise ValueError("processor output contains no prompt tokens")

    _validate_multimodal_inputs(
        encoded=encoded,
        input_ids=input_ids[attention_mask],
        mm_types=mm_types[attention_mask],
        config=config,
    )

    payload = {
        key: torch.as_tensor(encoded[key]).detach().cpu().clone()
        for key in VISUAL_TENSOR_KEYS
        if encoded.get(key) is not None
    }
    has_vision = bool(payload)

    position_ids, rope_delta = _resolve_positions(
        encoded=encoded,
        input_ids=input_ids,
        attention_mask=attention_mask,
        mm_types=mm_types,
        config=config,
        has_vision=has_vision,
    )
    active = attention_mask.bool()
    return PreparedRequest(
        token_ids=input_ids[active].tolist(),
        multimodal_payload=payload or None,
        position_ids=(
            position_ids[:, active].clone() if position_ids is not None else None
        ),
        rope_delta=rope_delta,
    )


def _encode_request(
    processor: Any,
    request: Mapping[str, Any],
) -> Mapping[str, Any]:
    if "input_ids" in request:
        return request

    media = {
        key: request[key]
        for key in ("images", "videos")
        if request.get(key) is not None
    }
    if "messages" in request:
        messages = deepcopy(request["messages"])
        if media:
            text = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            return processor(
                text=[text],
                **media,
                padding=False,
                return_tensors="pt",
                return_mm_token_type_ids=True,
            )
        return processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    if "text" in request:
        return processor(
            text=[request["text"]],
            **media,
            padding=False,
            return_tensors="pt",
            return_mm_token_type_ids=True,
        )
    raise ValueError("structured Qwen3.5 requests require messages, text, or input_ids")


def _single_row(
    values: Mapping[str, Any],
    key: str,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    if key not in values:
        raise ValueError(f"processor output requires {key}")
    tensor = torch.as_tensor(values[key], dtype=dtype).detach().cpu()
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 1:
        raise ValueError(f"{key} must describe exactly one sequence")
    return tensor


def _optional_single_row(
    values: Mapping[str, Any],
    key: str,
    *,
    dtype: torch.dtype,
    default: torch.Tensor,
) -> torch.Tensor:
    if values.get(key) is None:
        return default
    return _single_row(values, key, dtype=dtype)


def _validate_multimodal_inputs(
    *,
    encoded: Mapping[str, Any],
    input_ids: torch.LongTensor,
    mm_types: torch.IntTensor,
    config: Any,
) -> None:
    if ((mm_types < 0) | (mm_types > 2)).any():
        raise ValueError("mm_token_type_ids may only contain text, image, or video")

    _validate_modality(
        encoded=encoded,
        input_ids=input_ids,
        mm_types=mm_types,
        name="image",
        token_type=1,
        placeholder_id=int(config.image_token_id),
        pixel_key="pixel_values",
        grid_key="image_grid_thw",
    )
    _validate_modality(
        encoded=encoded,
        input_ids=input_ids,
        mm_types=mm_types,
        name="video",
        token_type=2,
        placeholder_id=int(config.video_token_id),
        pixel_key="pixel_values_videos",
        grid_key="video_grid_thw",
    )


def _validate_modality(
    *,
    encoded: Mapping[str, Any],
    input_ids: torch.LongTensor,
    mm_types: torch.IntTensor,
    name: str,
    token_type: int,
    placeholder_id: int,
    pixel_key: str,
    grid_key: str,
) -> None:
    has_pixels = encoded.get(pixel_key) is not None
    has_grid = encoded.get(grid_key) is not None
    if has_pixels != has_grid:
        raise ValueError(f"{name} inputs require both pixel values and grid metadata")

    token_mask = mm_types == token_type
    placeholder_mask = input_ids == placeholder_id
    if not torch.equal(token_mask, placeholder_mask):
        raise ValueError(f"{name} token types must exactly mark {name} placeholders")

    has_tokens = bool(token_mask.any())
    if has_tokens and not has_pixels:
        raise ValueError(f"{name} tokens require both pixel values and grid metadata")
    if has_pixels and not has_tokens:
        raise ValueError(f"{name} payload requires matching placeholder tokens")


def _resolve_positions(
    *,
    encoded: Mapping[str, Any],
    input_ids: torch.LongTensor,
    attention_mask: torch.BoolTensor,
    mm_types: torch.IntTensor,
    config: Any,
    has_vision: bool,
) -> tuple[torch.LongTensor | None, int]:
    provided = encoded.get("position_ids")
    provided_delta = encoded.get("rope_delta", encoded.get("rope_deltas"))
    if provided is not None:
        position_ids = _normalize_position_ids(provided, input_ids, attention_mask)
        if provided_delta is None and has_vision:
            active_positions = position_ids[1:, attention_mask]
            provided_delta = active_positions.max() + 1 - int(attention_mask.sum())
        return position_ids, _scalar_delta(provided_delta, default=0)
    if not has_vision:
        return None, _scalar_delta(provided_delta, default=0)

    vision_positions, computed_delta = qwen35_rope_index(
        input_ids=input_ids.unsqueeze(0),
        mm_token_type_ids=mm_types.unsqueeze(0),
        image_grid_thw=encoded.get("image_grid_thw"),
        video_grid_thw=encoded.get("video_grid_thw"),
        attention_mask=attention_mask.unsqueeze(0),
        spatial_merge_size=int(config.vision_config.spatial_merge_size),
    )
    text_positions = attention_mask.long().cumsum(0) - 1
    text_positions.masked_fill_(~attention_mask, 0)
    position_ids = torch.cat(
        (text_positions.view(1, 1, -1), vision_positions),
        dim=0,
    )[:, 0]
    return position_ids, int(computed_delta.item())


def _normalize_position_ids(
    values: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.LongTensor:
    positions = torch.as_tensor(values, dtype=torch.long).detach().cpu()
    if positions.ndim == 3 and positions.shape[1] == 1:
        positions = positions[:, 0]
    if positions.ndim != 2 or positions.shape[1] != input_ids.numel():
        raise ValueError("position_ids must have shape [3|4, sequence_length]")
    if positions.shape[0] == 3:
        text = attention_mask.long().cumsum(0) - 1
        text.masked_fill_(~attention_mask, 0)
        positions = torch.cat((text.unsqueeze(0), positions), dim=0)
    if positions.shape[0] != 4:
        raise ValueError("position_ids must have three or four axes")
    return positions


def _scalar_delta(value: Any, *, default: int) -> int:
    if value is None:
        return default
    values = torch.as_tensor(value, dtype=torch.long).reshape(-1)
    if values.numel() != 1:
        raise ValueError("Qwen3.5 rope_delta must be scalar per request")
    return int(values.item())


def qwen35_rope_index(
    *,
    input_ids: torch.LongTensor,
    mm_token_type_ids: torch.IntTensor,
    spatial_merge_size: int,
    image_grid_thw: Any | None = None,
    video_grid_thw: Any | None = None,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """CPU implementation of Qwen3.5's prompt M-RoPE indexing contract."""

    if input_ids.ndim != 2 or mm_token_type_ids.shape != input_ids.shape:
        raise ValueError(
            "input_ids and mm_token_type_ids must share shape [batch, tokens]"
        )
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    image_grids = _grid_rows(image_grid_thw)
    video_grids = _grid_rows(video_grid_thw)
    if video_grids is not None:
        video_grids = torch.repeat_interleave(video_grids, video_grids[:, 0], dim=0)
        video_grids[:, 0] = 1

    positions = torch.zeros(
        3,
        *input_ids.shape,
        dtype=torch.long,
        device=input_ids.device,
    )
    deltas = []
    grid_rows = {
        1: image_grids,
        2: video_grids,
    }
    grid_offsets = {1: 0, 2: 0}
    for batch_index in range(input_ids.shape[0]):
        active = (
            torch.ones(input_ids.shape[1], dtype=torch.bool, device=input_ids.device)
            if attention_mask is None
            else attention_mask[batch_index].bool()
        )
        token_types = mm_token_type_ids[batch_index, active]
        current_position = 0
        chunks = []
        for modality, group in itertools.groupby(token_types.tolist()):
            length = sum(1 for _ in group)
            if modality == 0:
                chunk = torch.arange(length, device=input_ids.device).expand(3, -1)
                chunks.append(chunk + current_position)
                current_position += length
                continue
            if modality not in (1, 2) or grid_rows[modality] is None:
                raise ValueError(f"missing grid metadata for modality type {modality}")
            rows = grid_rows[modality]
            offset = grid_offsets[modality]
            if offset >= len(rows):
                raise ValueError(
                    f"insufficient grid metadata for modality type {modality}"
                )
            grid = rows[offset]
            grid_offsets[modality] += 1
            chunk = _vision_positions(
                current_position,
                grid,
                spatial_merge_size=spatial_merge_size,
                device=input_ids.device,
            )
            if chunk.shape[1] != length:
                raise ValueError(
                    f"modality type {modality} has {length} placeholder tokens "
                    f"but grid requires {chunk.shape[1]}"
                )
            chunks.append(chunk)
            current_position += int(max(grid[1], grid[2])) // spatial_merge_size
        sample_positions = torch.cat(chunks, dim=1)
        positions[:, batch_index, active] = sample_positions
        deltas.append(sample_positions.max() + 1 - int(active.sum()))

    for modality, name in ((1, "image"), (2, "video")):
        rows = grid_rows[modality]
        if rows is not None and grid_offsets[modality] != len(rows):
            raise ValueError(f"unused {name} grid metadata")
    return positions, torch.stack(deltas).unsqueeze(1)


def _grid_rows(value: Any | None) -> torch.LongTensor | None:
    if value is None:
        return None
    grid = torch.as_tensor(value, dtype=torch.long).detach().cpu().clone()
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError("vision grid metadata must have shape [items, 3]")
    return grid


def _vision_positions(
    start: int,
    grid: torch.LongTensor,
    *,
    spatial_merge_size: int,
    device: torch.device,
) -> torch.LongTensor:
    temporal = int(grid[0])
    height = int(grid[1]) // spatial_merge_size
    width = int(grid[2]) // spatial_merge_size
    temporal_positions = torch.arange(temporal, device=device)
    height_positions = torch.arange(height, device=device) + start
    width_positions = torch.arange(width, device=device) + start
    t_grid, h_grid, w_grid = torch.meshgrid(
        temporal_positions,
        height_positions,
        width_positions,
        indexing="ij",
    )
    chunk = torch.stack((t_grid, h_grid, w_grid), dim=0).reshape(3, -1)
    chunk[0] += start
    return chunk


__all__ = [
    "PreparedRequest",
    "VISUAL_TENSOR_KEYS",
    "build_rollout_request",
    "prepare_request",
    "qwen35_rope_index",
]
