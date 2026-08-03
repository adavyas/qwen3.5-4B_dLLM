import torch

from .layout import DiffusionBatchLayout


def build_noisy_visibility(layout: DiffusionBatchLayout) -> torch.BoolTensor:
    """Return noisy-query visibility with shape [B, N, C + N]."""
    layout.validate()
    batch_size, clean_length = layout.clean_attention_mask.shape
    noisy_length = layout.noisy_attention_mask.shape[1]
    visibility = torch.zeros(
        (batch_size, noisy_length, clean_length + noisy_length),
        dtype=torch.bool,
        device=layout.clean_attention_mask.device,
    )

    for sample_index, blocks in enumerate(layout.blocks):
        for block in blocks:
            clean_keys = layout.clean_attention_mask[sample_index] & (
                layout.document_ids[sample_index] == block.document_id
            )
            clean_keys = clean_keys.clone()
            clean_keys[block.clean_start :] = False
            visibility[
                sample_index, block.noisy_start : block.noisy_end, :clean_length
            ] = clean_keys
            visibility[
                sample_index,
                block.noisy_start : block.noisy_end,
                clean_length + block.noisy_start : clean_length + block.noisy_end,
            ] = True

    return visibility


def build_full_attention_visibility(
    layout: DiffusionBatchLayout,
) -> torch.BoolTensor:
    """Return clean and noisy visibility with shape [B, C + N, C + N]."""
    noisy_visibility = build_noisy_visibility(layout)
    batch_size, clean_length = layout.clean_attention_mask.shape
    noisy_length = layout.noisy_attention_mask.shape[1]

    clean_to_clean = (
        layout.clean_attention_mask[:, :, None]
        & layout.clean_attention_mask[:, None, :]
        & (layout.document_ids[:, :, None] == layout.document_ids[:, None, :])
        & torch.ones(
            (clean_length, clean_length),
            dtype=torch.bool,
            device=layout.clean_attention_mask.device,
        ).tril()
    )
    clean_visibility = torch.zeros(
        (batch_size, clean_length, clean_length + noisy_length),
        dtype=torch.bool,
        device=layout.clean_attention_mask.device,
    )
    clean_visibility[:, :, :clean_length] = clean_to_clean
    return torch.cat((clean_visibility, noisy_visibility), dim=1)


def visibility_to_bias(
    visibility: torch.BoolTensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert boolean visibility to a broadcastable additive attention bias."""
    if not isinstance(visibility, torch.Tensor):
        raise ValueError("visibility must be a torch.Tensor")
    if visibility.ndim != 3:
        raise ValueError("visibility must have rank 3")
    if visibility.dtype != torch.bool:
        raise ValueError("visibility must have dtype torch.bool")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("bias dtype must be floating")

    bias = torch.zeros(
        (visibility.shape[0], 1, visibility.shape[1], visibility.shape[2]),
        dtype=dtype,
        device=visibility.device,
    )
    return bias.masked_fill(
        ~visibility.unsqueeze(1),
        torch.finfo(dtype).min,
    )


__all__ = [
    "build_full_attention_visibility",
    "build_noisy_visibility",
    "visibility_to_bias",
]
