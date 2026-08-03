from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import torch.utils.checkpoint
from transformers import Qwen3_5ForConditionalGeneration
from transformers.utils import ModelOutput

from .backends import LinearAttentionBackend, resolve_linear_attention_backend
from .layout import DiffusionBatchLayout
from .linear_attention import run_linear_attention
from .masking import build_full_attention_visibility, visibility_to_bias
from .schedule import TwoStreamSchedule


_INDEX_DTYPES = (torch.int32, torch.int64)


@dataclass
class Qwen3_5DiffusionOutput(ModelOutput):
    logits: torch.FloatTensor
    clean_logits: torch.FloatTensor | None = None


class Qwen3_5DiffusionForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        *,
        diffusion_mode: bool = False,
        clean_input_ids: torch.LongTensor | None = None,
        noisy_input_ids: torch.LongTensor | None = None,
        layout: DiffusionBatchLayout | None = None,
        return_clean_logits: bool = False,
        linear_attention_backend: LinearAttentionBackend = "auto",
        **kwargs,
    ):
        """Run the stock causal model or the explicit diffusion training path."""

        if diffusion_mode:
            if any(
                value is not None
                for value in (
                    input_ids,
                    attention_mask,
                    past_key_values,
                    inputs_embeds,
                    labels,
                )
            ):
                raise ValueError("causal-only inputs cannot be used in diffusion mode")
            if kwargs:
                names = ", ".join(sorted(kwargs))
                raise ValueError(f"unsupported diffusion arguments: {names}")
            return self.forward_diffusion(
                clean_input_ids=clean_input_ids,
                noisy_input_ids=noisy_input_ids,
                layout=layout,
                position_ids=position_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                return_clean_logits=return_clean_logits,
                linear_attention_backend=linear_attention_backend,
            )

        if (
            clean_input_ids is not None
            or noisy_input_ids is not None
            or layout is not None
        ):
            raise ValueError("diffusion inputs require diffusion_mode=True")
        if return_clean_logits:
            raise ValueError("return_clean_logits requires diffusion_mode=True")
        if linear_attention_backend != "auto":
            raise ValueError(
                "linear_attention_backend is only meaningful in diffusion mode"
            )
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    def forward_diffusion(
        self,
        *,
        clean_input_ids: torch.LongTensor,
        noisy_input_ids: torch.LongTensor,
        layout: DiffusionBatchLayout,
        position_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        return_clean_logits: bool = False,
        linear_attention_backend: LinearAttentionBackend = "auto",
    ) -> Qwen3_5DiffusionOutput:
        _validate_diffusion_inputs(
            self,
            clean_input_ids=clean_input_ids,
            noisy_input_ids=noisy_input_ids,
            layout=layout,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )
        resolved_backend = resolve_linear_attention_backend(
            linear_attention_backend,
            block_size=layout.block_size,
            device=clean_input_ids.device,
        )

        clean_hidden, noisy_hidden, position_embeddings = _prepare_inputs(
            self,
            clean_input_ids=clean_input_ids,
            noisy_input_ids=noisy_input_ids,
            layout=layout,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )
        schedule = TwoStreamSchedule.from_layout(
            layout,
            enforce_production_constraints=resolved_backend != "reference",
        )
        full_visibility = build_full_attention_visibility(layout)
        full_attention_bias = visibility_to_bias(
            full_visibility,
            dtype=clean_hidden.dtype,
        )
        clean_length = clean_hidden.shape[1]

        language_model = self.model.language_model
        checkpoint_layers = self.training and language_model.gradient_checkpointing
        for layer in language_model.layers[: language_model.config.num_hidden_layers]:
            layer_forward = partial(
                _forward_diffusion_layer,
                layer,
                schedule=schedule,
                backend=resolved_backend,
                position_embeddings=position_embeddings,
                full_attention_bias=full_attention_bias,
                clean_length=clean_length,
            )
            if checkpoint_layers:
                clean_hidden, noisy_hidden = torch.utils.checkpoint.checkpoint(
                    layer_forward,
                    clean_hidden,
                    noisy_hidden,
                    use_reentrant=False,
                )
            else:
                clean_hidden, noisy_hidden = layer_forward(
                    clean_hidden,
                    noisy_hidden,
                )

        clean_hidden = self.model.language_model.norm(clean_hidden)
        noisy_hidden = self.model.language_model.norm(noisy_hidden)
        noisy_logits = self.lm_head(noisy_hidden)
        clean_logits = self.lm_head(clean_hidden) if return_clean_logits else None
        return Qwen3_5DiffusionOutput(
            logits=noisy_logits,
            clean_logits=clean_logits,
        )


def _forward_diffusion_layer(
    layer: torch.nn.Module,
    clean_hidden: torch.Tensor,
    noisy_hidden: torch.Tensor,
    *,
    schedule: TwoStreamSchedule,
    backend: LinearAttentionBackend,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    full_attention_bias: torch.Tensor,
    clean_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_residual = clean_hidden
    noisy_residual = noisy_hidden
    normalized_clean = layer.input_layernorm(clean_hidden)
    normalized_noisy = layer.input_layernorm(noisy_hidden)

    if layer.block_type == "linear_attention":
        clean_mixed, noisy_mixed = run_linear_attention(
            layer.linear_attn,
            normalized_clean,
            normalized_noisy,
            schedule,
            backend=backend,
        )
    elif layer.block_type == "full_attention":
        normalized_combined = torch.cat(
            (normalized_clean, normalized_noisy),
            dim=1,
        )
        mixed_combined, _ = layer.self_attn(
            hidden_states=normalized_combined,
            position_embeddings=position_embeddings,
            attention_mask=full_attention_bias,
            past_key_values=None,
        )
        clean_mixed = mixed_combined[:, :clean_length]
        noisy_mixed = mixed_combined[:, clean_length:]
    else:
        raise ValueError(
            f"unsupported Qwen3.5 decoder layer type {layer.block_type!r}"
        )

    clean_hidden = clean_residual + clean_mixed
    noisy_hidden = noisy_residual + noisy_mixed

    clean_residual = clean_hidden
    noisy_residual = noisy_hidden
    clean_hidden = layer.post_attention_layernorm(clean_hidden)
    noisy_hidden = layer.post_attention_layernorm(noisy_hidden)
    clean_hidden = clean_residual + layer.mlp(clean_hidden)
    noisy_hidden = noisy_residual + layer.mlp(noisy_hidden)
    return clean_hidden, noisy_hidden


def _validate_diffusion_inputs(
    model: Qwen3_5DiffusionForConditionalGeneration,
    *,
    clean_input_ids: torch.Tensor,
    noisy_input_ids: torch.Tensor,
    layout: DiffusionBatchLayout,
    position_ids: torch.Tensor | None,
    pixel_values: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None,
) -> None:
    if not isinstance(layout, DiffusionBatchLayout):
        raise ValueError("layout must be a DiffusionBatchLayout")
    layout.validate()
    clean_shape = tuple(layout.clean_attention_mask.shape)
    noisy_shape = tuple(layout.noisy_attention_mask.shape)
    _validate_token_ids("clean_input_ids", clean_input_ids, clean_shape, "[B, C]")
    _validate_token_ids("noisy_input_ids", noisy_input_ids, noisy_shape, "[B, N]")
    if position_ids is not None:
        _validate_position_ids(position_ids, clean_shape)
    _validate_grid("image_grid_thw", image_grid_thw)
    _validate_grid("video_grid_thw", video_grid_thw)
    _validate_pixel_values("pixel_values", pixel_values)
    _validate_pixel_values("pixel_values_videos", pixel_values_videos)
    if mm_token_type_ids is not None and not isinstance(
        mm_token_type_ids, torch.Tensor
    ):
        raise ValueError("mm_token_type_ids must be a torch.Tensor")

    optional_tensors = {
        "position_ids": position_ids,
        "pixel_values": pixel_values,
        "pixel_values_videos": pixel_values_videos,
        "image_grid_thw": image_grid_thw,
        "video_grid_thw": video_grid_thw,
        "mm_token_type_ids": mm_token_type_ids,
    }
    devices = {
        layout.clean_attention_mask.device,
        clean_input_ids.device,
        noisy_input_ids.device,
        *(tensor.device for tensor in optional_tensors.values() if tensor is not None),
    }
    if len(devices) != 1:
        raise ValueError(
            "diffusion inputs and layout tensors must be on the same device"
        )

    if pixel_values is not None and image_grid_thw is None:
        raise ValueError("pixel_values requires image_grid_thw")
    if pixel_values_videos is not None and video_grid_thw is None:
        raise ValueError("pixel_values_videos requires video_grid_thw")
    if (pixel_values is not None or pixel_values_videos is not None) and (
        mm_token_type_ids is None
    ):
        raise ValueError("visual inputs require mm_token_type_ids")

    if mm_token_type_ids is not None:
        if tuple(mm_token_type_ids.shape) != clean_shape:
            raise ValueError(f"mm_token_type_ids must have shape {clean_shape}")
        if mm_token_type_ids.dtype not in _INDEX_DTYPES:
            raise ValueError("mm_token_type_ids must have integer dtype")
        if bool(((mm_token_type_ids < 0) | (mm_token_type_ids > 2)).any()):
            raise ValueError("mm_token_type_ids values must be 0, 1, or 2")
        expected_modality_mask = layout.clean_attention_mask & (mm_token_type_ids != 0)
    else:
        expected_modality_mask = torch.zeros_like(layout.modality_mask)
    if not torch.equal(layout.modality_mask, expected_modality_mask):
        raise ValueError(
            "layout.modality_mask must match valid non-text mm_token_type_ids positions"
        )


def _validate_token_ids(
    name: str,
    token_ids: torch.Tensor,
    expected_shape: tuple[int, int],
    logical_shape: str,
) -> None:
    if not isinstance(token_ids, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tuple(token_ids.shape) != expected_shape:
        raise ValueError(
            f"{name} must have exact {logical_shape} shape {expected_shape}"
        )
    if token_ids.dtype not in _INDEX_DTYPES:
        raise ValueError(f"{name} must have integer dtype")


def _validate_position_ids(
    position_ids: torch.Tensor,
    clean_shape: tuple[int, int],
) -> None:
    if not isinstance(position_ids, torch.Tensor):
        raise ValueError("position_ids must be a torch.Tensor")
    valid_shape = tuple(position_ids.shape) == clean_shape or (
        position_ids.ndim == 3
        and position_ids.shape[0] in (3, 4)
        and tuple(position_ids.shape[1:]) == clean_shape
    )
    if not valid_shape:
        raise ValueError("position_ids shape must be [B, C], [3, B, C], or [4, B, C]")
    if position_ids.dtype not in _INDEX_DTYPES:
        raise ValueError("position_ids must have integer dtype")


def _validate_grid(name: str, grid: torch.Tensor | None) -> None:
    if grid is None:
        return
    if not isinstance(grid, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(f"{name} must have shape [num_items, 3]")
    if grid.dtype not in _INDEX_DTYPES:
        raise ValueError(f"{name} must have integer dtype")


def _validate_pixel_values(name: str, values: torch.Tensor | None) -> None:
    if values is None:
        return
    if not isinstance(values, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if not values.dtype.is_floating_point:
        raise ValueError(f"{name} must have floating-point dtype")


def _prepare_inputs(
    model: Qwen3_5DiffusionForConditionalGeneration,
    *,
    clean_input_ids: torch.Tensor,
    noisy_input_ids: torch.Tensor,
    layout: DiffusionBatchLayout,
    position_ids: torch.Tensor | None,
    pixel_values: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    embed_tokens = model.model.language_model.embed_tokens
    clean_embeddings = embed_tokens(clean_input_ids)
    noisy_embeddings = embed_tokens(noisy_input_ids)

    if pixel_values is not None:
        image_outputs = model.model.get_image_features(
            pixel_values,
            image_grid_thw,
            return_dict=True,
        )
        image_embeddings = torch.cat(image_outputs.pooler_output, dim=0).to(
            device=clean_embeddings.device,
            dtype=clean_embeddings.dtype,
        )
        image_mask, _ = model.model.get_placeholder_mask(
            clean_input_ids,
            inputs_embeds=clean_embeddings,
            image_features=image_embeddings,
        )
        clean_embeddings = clean_embeddings.masked_scatter(
            image_mask,
            image_embeddings,
        )

    if pixel_values_videos is not None:
        video_outputs = model.model.get_video_features(
            pixel_values_videos,
            video_grid_thw,
            return_dict=True,
        )
        video_embeddings = torch.cat(video_outputs.pooler_output, dim=0).to(
            device=clean_embeddings.device,
            dtype=clean_embeddings.dtype,
        )
        _, video_mask = model.model.get_placeholder_mask(
            clean_input_ids,
            inputs_embeds=clean_embeddings,
            video_features=video_embeddings,
        )
        clean_embeddings = clean_embeddings.masked_scatter(
            video_mask,
            video_embeddings,
        )

    if position_ids is None:
        position_ids = model.model.compute_3d_position_ids(
            input_ids=clean_input_ids,
            inputs_embeds=clean_embeddings,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=layout.clean_attention_mask,
            past_key_values=None,
            mm_token_type_ids=mm_token_type_ids,
        )
    clean_rotary_ids = _clean_rotary_position_ids(
        position_ids,
        batch_size=clean_input_ids.shape[0],
        clean_length=clean_input_ids.shape[1],
        device=clean_input_ids.device,
    )
    noisy_rotary_ids = _gather_noisy_position_ids(clean_rotary_ids, layout)
    combined_rotary_ids = torch.cat(
        (clean_rotary_ids, noisy_rotary_ids),
        dim=-1,
    )
    combined_embeddings = torch.cat((clean_embeddings, noisy_embeddings), dim=1)
    position_embeddings = model.model.language_model.rotary_emb(
        combined_embeddings,
        combined_rotary_ids,
    )
    return clean_embeddings, noisy_embeddings, position_embeddings


def _clean_rotary_position_ids(
    position_ids: torch.Tensor | None,
    *,
    batch_size: int,
    clean_length: int,
    device: torch.device,
) -> torch.Tensor:
    if position_ids is None:
        sequential = torch.arange(clean_length, dtype=torch.long, device=device)
        return sequential.view(1, 1, -1).expand(3, batch_size, -1)
    if position_ids.ndim == 2:
        return position_ids.unsqueeze(0).expand(3, -1, -1)
    if position_ids.shape[0] == 4:
        return position_ids[1:]
    return position_ids


def _gather_noisy_position_ids(
    clean_position_ids: torch.Tensor,
    layout: DiffusionBatchLayout,
) -> torch.Tensor:
    batch_size, noisy_length = layout.noisy_attention_mask.shape
    noisy_position_ids = torch.zeros(
        3,
        batch_size,
        noisy_length,
        dtype=clean_position_ids.dtype,
        device=clean_position_ids.device,
    )
    for blocks in layout.blocks:
        for block in blocks:
            noisy_position_ids[
                :,
                block.sample_index,
                block.noisy_start : block.noisy_end,
            ] = clean_position_ids[
                :,
                block.sample_index,
                block.clean_start : block.clean_end,
            ]
    return noisy_position_ids


__all__ = [
    "Qwen3_5DiffusionForConditionalGeneration",
    "Qwen3_5DiffusionOutput",
]
