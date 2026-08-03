from __future__ import annotations

from pathlib import Path

import torch
import transformers
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoProcessor,
    Qwen3_5ForConditionalGeneration,
)
from transformers.cache_utils import DynamicCache
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
from transformers.modeling_outputs import BaseModelOutputWithPast

from models.qwen3_5_dllm.config import validate_qwen35_4b
from models.qwen3_5_dllm.conversion import (
    METADATA_FILENAME,
    resolve_checkpoint_path,
    restore_intentional_fp32_parameters,
    validate_checkpoint_keys,
    validate_converted_checkpoint_keys,
    validate_mask_token_assignment,
    validate_qwen35_parameter_dtypes,
)
from models.qwen3_5_dllm.modeling import (
    Qwen3_5DiffusionForConditionalGeneration,
)


QWEN35_MODEL_BASE = "qwen3_5_dllm"


class _A2DQwen3Config(transformers.Qwen3Config):
    model_type = "a2d-qwen3"


class _A2DQwen3Model(transformers.Qwen3Model):
    """Legacy BD3LM Qwen3 model that accepts its existing 4D masks."""

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if cache_position is None:
            past_length = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_length,
                past_length + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if isinstance(attention_mask, dict):
            mask_by_type = attention_mask
        else:
            if not (
                isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4
            ):
                if attention_mask is None:
                    attention_mask = torch.ones(
                        inputs_embeds.shape[:2],
                        device=inputs_embeds.device,
                        dtype=torch.long,
                    )
                attention_mask = _prepare_4d_attention_mask(
                    attention_mask,
                    self.dtype,
                )
            mask_by_type = {"full_attention": attention_mask}
            if getattr(self, "has_sliding_layers", False):
                mask_by_type["sliding_attention"] = attention_mask

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers[: self.config.num_hidden_layers]:
            layer_mask = mask_by_type.get(
                getattr(layer, "attention_type", "full_attention"),
                attention_mask,
            )
            output = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = output[0] if isinstance(output, tuple) else output
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class _A2DQwen3LMHeadModel(transformers.Qwen3ForCausalLM):
    config_class = _A2DQwen3Config

    def __init__(self, config):
        transformers.Qwen3PreTrainedModel.__init__(self, config)
        self.model = _A2DQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


def _register_legacy_bd3lm() -> None:
    transformers.AutoConfig.register(
        "a2d-qwen3",
        _A2DQwen3Config,
        exist_ok=True,
    )
    transformers.AutoModel.register(
        _A2DQwen3Config,
        _A2DQwen3LMHeadModel,
        exist_ok=True,
    )
    transformers.AutoModelForMaskedLM.register(
        _A2DQwen3Config,
        _A2DQwen3LMHeadModel,
        exist_ok=True,
    )


def load_processor(
    checkpoint: str | Path,
    *,
    model_base: str = QWEN35_MODEL_BASE,
):
    return AutoProcessor.from_pretrained(
        checkpoint,
        trust_remote_code=model_base != QWEN35_MODEL_BASE,
    )


def load_student(
    checkpoint: str | Path,
    *,
    model_base: str,
    block_size: int,
):
    if model_base == QWEN35_MODEL_BASE:
        model = _load_qwen35_checkpoint(
            Qwen3_5DiffusionForConditionalGeneration,
            checkpoint,
            validation_block_size=block_size,
        )
        _validate_qwen35_model_metadata(model, block_size=block_size)
        return model

    if model_base == "sdar":
        from models import SDARForCausalLM

        return SDARForCausalLM.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            torch_dtype="auto",
        )
    if model_base == "bd3lm":
        _register_legacy_bd3lm()
        return AutoModelForMaskedLM.from_pretrained(
            checkpoint,
            trust_remote_code=False,
            torch_dtype="auto",
        )
    return AutoModelForCausalLM.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        torch_dtype="auto",
    )


def load_teacher(checkpoint: str | Path, *, model_base: str):
    if model_base == QWEN35_MODEL_BASE:
        return _load_qwen35_checkpoint(
            Qwen3_5ForConditionalGeneration,
            checkpoint,
            validation_block_size=1,
        )
    return AutoModelForCausalLM.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        torch_dtype="auto",
    )


def validate_qwen35_training_setup(
    model,
    processor,
    *,
    block_size: int,
) -> None:
    _validate_qwen35_model_metadata(model, block_size=block_size)
    tokenizer = getattr(processor, "tokenizer", None)
    tokenizer_mask_id = getattr(tokenizer, "mask_token_id", None)
    model_mask_id = getattr(model.config, "mask_token_id", None)
    if tokenizer_mask_id is None or int(tokenizer_mask_id) != int(model_mask_id):
        raise ValueError(
            "processor mask token must match the converted student mask token"
        )
    validate_mask_token_assignment(model, tokenizer)


def _validate_qwen35_model_metadata(model, *, block_size: int) -> None:
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        raise ValueError("diffusion block size must be a positive integer")
    configured_block_size = getattr(model.config, "diffusion_block_size", None)
    if configured_block_size != block_size:
        raise ValueError(
            "configured diffusion block size does not match the converted checkpoint: "
            f"config={block_size}, checkpoint={configured_block_size}"
        )
    mask_token_id = getattr(model.config, "mask_token_id", None)
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int):
        raise ValueError(
            "converted Qwen3.5 checkpoint requires an integer mask token id"
        )
    if mask_token_id < 0:
        raise ValueError("converted Qwen3.5 checkpoint has a negative mask token id")


def _load_qwen35_checkpoint(
    model_class,
    checkpoint: str | Path,
    *,
    validation_block_size: int,
):
    checkpoint_path = resolve_checkpoint_path(checkpoint)
    model = model_class.from_pretrained(
        checkpoint_path,
        attn_implementation="sdpa",
        dtype="auto",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    validate_qwen35_4b(model.config, block_size=validation_block_size)
    if (checkpoint_path / METADATA_FILENAME).is_file():
        validate_converted_checkpoint_keys(model, checkpoint_path)
    else:
        validate_checkpoint_keys(model, checkpoint_path)
    restore_intentional_fp32_parameters(model, checkpoint_path)
    validate_qwen35_parameter_dtypes(model)
    return model
