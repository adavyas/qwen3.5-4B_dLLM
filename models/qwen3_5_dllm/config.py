from .backends import validate_linear_attention_backend


LINEAR = "linear_attention"
FULL = "full_attention"
EXPECTED_LAYER_TYPES = tuple([LINEAR, LINEAR, LINEAR, FULL] * 8)

EXPECTED_TEXT_FIELDS = {
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "vocab_size": 248320,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "full_attention_interval": 4,
    "mamba_ssm_dtype": "float32",
    "tie_word_embeddings": True,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "dtype": "bfloat16",
}

EXPECTED_VISION_FIELDS = {
    "depth": 24,
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_heads": 16,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 2560,
    "num_position_embeddings": 2304,
    "deepstack_visual_indexes": [],
    "hidden_act": "gelu_pytorch_tanh",
}

EXPECTED_ROPE_FIELDS = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000,
    "rope_type": "default",
}

EXPECTED_TOKEN_FIELDS = {
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "tie_word_embeddings": True,
}


def _dtype_name(value):
    return str(value).removeprefix("torch.")


def _record_mismatches(errors, prefix, owner, expected):
    for field, wanted in expected.items():
        actual = getattr(owner, field, None)
        if field in {"dtype", "mamba_ssm_dtype"}:
            actual = _dtype_name(actual)
        if actual != wanted:
            errors.append(f"{prefix}{field}={actual!r}")


def _record_rope_mismatches(errors, rope_parameters):
    for field, wanted in EXPECTED_ROPE_FIELDS.items():
        if isinstance(rope_parameters, dict):
            actual = rope_parameters.get(field)
        else:
            actual = getattr(rope_parameters, field, None)
        if actual != wanted:
            errors.append(f"rope_parameters.{field}={actual!r}")


def validate_qwen35_4b(config, *, block_size, linear_attention_backend="auto"):
    """Reject checkpoints that do not match the supported Qwen3.5-4B contract."""
    errors = []

    if getattr(config, "model_type", None) != "qwen3_5":
        errors.append(f"model_type={getattr(config, 'model_type', None)!r}")

    text = getattr(config, "text_config", None)
    if text is None:
        errors.append("text_config is missing")
    else:
        _record_mismatches(errors, "text_config.", text, EXPECTED_TEXT_FIELDS)
        if tuple(getattr(text, "layer_types", ())) != EXPECTED_LAYER_TYPES:
            errors.append("layer pattern is not 8 x [linear, linear, linear, full]")
        _record_rope_mismatches(errors, getattr(text, "rope_parameters", None))

    vision = getattr(config, "vision_config", None)
    if vision is None:
        errors.append("vision_config is missing")
    else:
        _record_mismatches(errors, "vision_config.", vision, EXPECTED_VISION_FIELDS)

    _record_mismatches(errors, "", config, EXPECTED_TOKEN_FIELDS)

    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        errors.append(f"block_size={block_size!r}")

    try:
        validate_linear_attention_backend(linear_attention_backend)
    except ValueError as error:
        errors.append(str(error))

    if errors:
        raise ValueError("Invalid Qwen3.5-4B configuration: " + "; ".join(errors))
