import pytest
from transformers import Qwen3_5Config

from models.qwen3_5_dllm.config import EXPECTED_LAYER_TYPES, validate_qwen35_4b


def make_config():
    config = Qwen3_5Config()
    text = config.text_config
    text.hidden_size = 2560
    text.intermediate_size = 9216
    text.num_hidden_layers = 32
    text.num_attention_heads = 16
    text.num_key_value_heads = 4
    text.head_dim = 256
    text.vocab_size = 248320
    text.layer_types = list(EXPECTED_LAYER_TYPES)
    text.linear_num_key_heads = 16
    text.linear_num_value_heads = 32
    text.linear_key_head_dim = 128
    text.linear_value_head_dim = 128
    text.linear_conv_kernel_dim = 4
    text.max_position_embeddings = 262144
    text.rms_norm_eps = 1e-6
    text.hidden_act = "silu"
    text.attention_bias = False
    text.attention_dropout = 0.0
    text.full_attention_interval = 4
    text.mamba_ssm_dtype = "float32"
    text.tie_word_embeddings = True
    text.mtp_num_hidden_layers = 1
    text.mtp_use_dedicated_embeddings = False
    text.dtype = "bfloat16"
    text.rope_parameters = {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000,
        "rope_type": "default",
    }

    vision = config.vision_config
    vision.depth = 24
    vision.hidden_size = 1024
    vision.intermediate_size = 4096
    vision.num_heads = 16
    vision.in_channels = 3
    vision.patch_size = 16
    vision.spatial_merge_size = 2
    vision.temporal_patch_size = 2
    vision.out_hidden_size = 2560
    vision.num_position_embeddings = 2304
    vision.deepstack_visual_indexes = []
    vision.hidden_act = "gelu_pytorch_tanh"

    config.image_token_id = 248056
    config.video_token_id = 248057
    config.vision_start_token_id = 248053
    config.vision_end_token_id = 248054
    config.tie_word_embeddings = True
    return config


def test_accepts_official_qwen35_4b_shape():
    validate_qwen35_4b(make_config(), block_size=4)


@pytest.mark.parametrize("backend", ["auto", "fused", "chunked", "reference"])
def test_accepts_supported_linear_attention_backend(backend):
    validate_qwen35_4b(
        make_config(),
        block_size=4,
        linear_attention_backend=backend,
    )


def test_rejects_unknown_linear_attention_backend():
    with pytest.raises(ValueError, match="linear_attention_backend"):
        validate_qwen35_4b(
            make_config(),
            block_size=4,
            linear_attention_backend="eager",
        )


def test_rejects_changed_layer_pattern():
    config = make_config()
    config.text_config.layer_types[3] = "linear_attention"

    with pytest.raises(ValueError, match="layer pattern"):
        validate_qwen35_4b(config, block_size=4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("intermediate_size", 8192),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 8),
        ("head_dim", 128),
        ("linear_num_key_heads", 8),
        ("linear_num_value_heads", 16),
        ("linear_key_head_dim", 64),
        ("linear_value_head_dim", 64),
        ("linear_conv_kernel_dim", 3),
        ("max_position_embeddings", 32768),
    ],
)
def test_rejects_changed_text_architecture(field, value):
    config = make_config()
    setattr(config.text_config, field, value)

    with pytest.raises(ValueError, match=field):
        validate_qwen35_4b(config, block_size=4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("depth", 27),
        ("hidden_size", 1152),
        ("intermediate_size", 4304),
        ("num_heads", 8),
        ("patch_size", 14),
        ("spatial_merge_size", 1),
        ("temporal_patch_size", 1),
        ("out_hidden_size", 3584),
    ],
)
def test_rejects_changed_vision_architecture(field, value):
    config = make_config()
    setattr(config.vision_config, field, value)

    with pytest.raises(ValueError, match=f"vision_config.{field}"):
        validate_qwen35_4b(config, block_size=4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rope_theta", 10_000),
        ("partial_rotary_factor", 0.5),
        ("mrope_section", [16, 16]),
        ("mrope_interleaved", False),
    ],
)
def test_rejects_changed_rope_contract(field, value):
    config = make_config()
    config.text_config.rope_parameters[field] = value

    with pytest.raises(ValueError, match=f"rope_parameters.{field}"):
        validate_qwen35_4b(config, block_size=4)


def test_rejects_missing_or_wrong_multimodal_contract():
    config = make_config()
    config.image_token_id = 42
    config.text_config.tie_word_embeddings = False
    config.vision_config = None

    with pytest.raises(ValueError) as exc_info:
        validate_qwen35_4b(config, block_size=4)

    message = str(exc_info.value)
    assert "image_token_id=42" in message
    assert "text_config.tie_word_embeddings=False" in message
    assert "vision_config is missing" in message


@pytest.mark.parametrize("block_size", [0, -1])
def test_aggregates_invalid_configuration_diagnostics(block_size):
    config = make_config()
    config.model_type = "qwen3"
    config.text_config.hidden_size = 1024
    config.text_config.num_hidden_layers = 24
    config.text_config.vocab_size = 151936
    config.text_config.mamba_ssm_dtype = "float16"

    with pytest.raises(ValueError) as exc_info:
        validate_qwen35_4b(config, block_size=block_size)

    message = str(exc_info.value)
    assert message.startswith("Invalid Qwen3.5-4B configuration:")
    for diagnostic in (
        "model_type='qwen3'",
        "hidden_size=1024",
        "num_hidden_layers=24",
        "vocab_size=151936",
        "mamba_ssm_dtype='float16'",
        f"block_size={block_size}",
    ):
        assert diagnostic in message
