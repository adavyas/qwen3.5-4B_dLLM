from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.utils.checkpoint
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

import models.qwen3_5_dllm.modeling as diffusion_modeling
from models.qwen3_5_dllm.backends import (
    LinearAttentionBackend,
    LinearAttentionCapabilityError,
    resolve_linear_attention_backend,
)
from models.qwen3_5_dllm.conversion import validate_qwen35_parameter_dtypes
from models.qwen3_5_dllm.layout import DiffusionBatchLayout
from models.qwen3_5_dllm.modeling import (
    Qwen3_5DiffusionForConditionalGeneration,
)
from models.qwen3_5_dllm.schedule import TwoStreamSchedule


def _tiny_config(attn_implementation: str = "sdpa") -> Qwen3_5Config:
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "attention_dropout": 0.0,
            "use_cache": False,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    config.text_config._attn_implementation = attn_implementation
    config.vision_config._attn_implementation = attn_implementation
    return config


def _make_model() -> Qwen3_5DiffusionForConditionalGeneration:
    torch.manual_seed(1234)
    model = Qwen3_5DiffusionForConditionalGeneration(_tiny_config())
    model.eval()
    return model


def _to_production_bf16(
    model: Qwen3_5DiffusionForConditionalGeneration,
    *,
    device: torch.device,
) -> Qwen3_5DiffusionForConditionalGeneration:
    model.to(device=device, dtype=torch.bfloat16)
    for name, parameter in model.named_parameters():
        if name.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
            parameter.data = parameter.data.float()
    validate_qwen35_parameter_dtypes(model)
    return model


def _make_layout(
    *,
    clean_length: int = 8,
    noisy_length: int = 4,
    response_start: int = 4,
    block_size: int = 2,
    modality_positions: tuple[int, ...] = (),
    document_ids: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> DiffusionBatchLayout:
    modality_mask = torch.zeros(
        1,
        clean_length,
        dtype=torch.bool,
        device=device,
    )
    if modality_positions:
        modality_mask[0, list(modality_positions)] = True
    if document_ids is None:
        document_ids = torch.zeros(
            1,
            clean_length,
            dtype=torch.long,
            device=device,
        )
    else:
        document_ids = document_ids.to(device=device)
    return DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.ones(
            1,
            clean_length,
            dtype=torch.bool,
            device=device,
        ),
        noisy_attention_mask=torch.ones(
            1,
            noisy_length,
            dtype=torch.bool,
            device=device,
        ),
        loss_mask=torch.ones(
            1,
            noisy_length,
            dtype=torch.bool,
            device=device,
        ),
        modality_mask=modality_mask,
        response_start=response_start,
        block_size=block_size,
        document_ids=document_ids,
    )


def _text_inputs(
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.LongTensor, torch.LongTensor]:
    clean = torch.tensor(
        [[3, 5, 7, 9, 11, 13, 15, 17]],
        dtype=torch.long,
        device=device,
    )
    noisy = torch.tensor(
        [[21, 23, 25, 27]],
        dtype=torch.long,
        device=device,
    )
    return clean, noisy


def _assert_finite_nonzero_gradient(parameter: torch.nn.Parameter) -> None:
    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all()
    assert torch.count_nonzero(parameter.grad) > 0


def _diffusion_loss_and_gradients(
    model: Qwen3_5DiffusionForConditionalGeneration,
    *,
    linear_attention_backend: LinearAttentionBackend = "reference",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    device = next(model.parameters()).device
    clean, noisy = _text_inputs(device=device)
    model.zero_grad(set_to_none=True)
    output = model.forward_diffusion(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        layout=_make_layout(device=device),
        linear_attention_backend=linear_attention_backend,
    )
    loss = output.logits.float().square().mean()
    loss.backward()
    gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return loss.detach(), gradients


def _image_diffusion_loss_and_gradients(
    model: Qwen3_5DiffusionForConditionalGeneration,
    pixel_values: torch.Tensor,
    *,
    block_size: int = 2,
    include_clean_loss: bool = True,
    linear_attention_backend: LinearAttentionBackend = "reference",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    device = next(model.parameters()).device
    model.zero_grad(set_to_none=True)
    output = model.forward_diffusion(
        clean_input_ids=torch.tensor(
            [[62, 60, 63, 5, 7, 9]],
            device=device,
        ),
        noisy_input_ids=torch.tensor([[11, 13]], device=device),
        layout=_make_layout(
            clean_length=6,
            noisy_length=2,
            response_start=4,
            block_size=block_size,
            modality_positions=(1,),
            device=device,
        ),
        pixel_values=pixel_values,
        image_grid_thw=torch.tensor([[1, 2, 2]], device=device),
        mm_token_type_ids=torch.tensor(
            [[0, 1, 0, 0, 0, 0]],
            dtype=torch.int32,
            device=device,
        ),
        return_clean_logits=include_clean_loss,
        linear_attention_backend=linear_attention_backend,
    )
    loss = output.logits.float().square().mean()
    if include_clean_loss:
        assert output.clean_logits is not None
        loss = loss + output.clean_logits.float().square().mean()
    else:
        assert output.clean_logits is None
    loss.backward()
    gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return loss.detach(), gradients


def test_custom_model_is_parameter_and_state_dict_compatible_with_stock():
    config = _tiny_config()
    torch.manual_seed(10)
    stock = Qwen3_5ForConditionalGeneration(config)
    torch.manual_seed(11)
    custom = Qwen3_5DiffusionForConditionalGeneration(config)

    stock_state = stock.state_dict()
    custom_state = custom.state_dict()

    assert stock_state.keys() == custom_state.keys()
    assert {key: tensor.shape for key, tensor in stock_state.items()} == {
        key: tensor.shape for key, tensor in custom_state.items()
    }
    assert (
        dict(stock.named_parameters()).keys() == dict(custom.named_parameters()).keys()
    )
    assert dict(stock.named_buffers()).keys() == dict(custom.named_buffers()).keys()
    assert dict(stock.named_modules()).keys() == dict(custom.named_modules()).keys()
    assert "__init__" not in Qwen3_5DiffusionForConditionalGeneration.__dict__
    assert "forward" in Qwen3_5DiffusionForConditionalGeneration.__dict__

    incompatible = custom.load_state_dict(stock_state, strict=True)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


def test_inherited_causal_forward_exactly_matches_stock_after_strict_load():
    config = _tiny_config()
    torch.manual_seed(20)
    stock = Qwen3_5ForConditionalGeneration(config).eval()
    custom = Qwen3_5DiffusionForConditionalGeneration(config).eval()
    custom.load_state_dict(stock.state_dict(), strict=True)
    clean, _ = _text_inputs()
    attention_mask = torch.ones_like(clean, dtype=torch.bool)

    with torch.inference_mode():
        expected = stock(input_ids=clean, attention_mask=attention_mask).logits
        actual = custom(input_ids=clean, attention_mask=attention_mask).logits

    assert torch.equal(actual, expected)


def test_explicit_diffusion_forward_mode_dispatches_without_changing_causal_api():
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout()

    with patch.object(
        model,
        "forward_diffusion",
        wraps=model.forward_diffusion,
    ) as forward_diffusion:
        output = model(
            diffusion_mode=True,
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        )

    assert output.logits.shape[:2] == noisy.shape
    forward_diffusion.assert_called_once_with(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        layout=layout,
        position_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        return_clean_logits=False,
        linear_attention_backend="reference",
    )


def test_causal_forward_rejects_a_diffusion_backend_override():
    model = _make_model()
    clean, _ = _text_inputs()

    with pytest.raises(ValueError, match="linear_attention_backend.*diffusion"):
        model(input_ids=clean, linear_attention_backend="reference")


def test_auto_cpu_backend_fails_before_input_preparation():
    model = _make_model()
    clean, noisy = _text_inputs()

    with patch.object(
        diffusion_modeling,
        "_prepare_inputs",
        side_effect=AssertionError("input preparation must not run"),
    ) as prepare_inputs:
        with pytest.raises(LinearAttentionCapabilityError, match="requires CUDA"):
            model.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=_make_layout(),
            )

    prepare_inputs.assert_not_called()


def test_diffusion_clean_traversal_matches_stock_causal_logits():
    config = _tiny_config()
    torch.manual_seed(30)
    stock = Qwen3_5ForConditionalGeneration(config).eval()
    custom = Qwen3_5DiffusionForConditionalGeneration(config).eval()
    custom.load_state_dict(stock.state_dict(), strict=True)
    clean, noisy = _text_inputs()
    layout = _make_layout()

    with torch.inference_mode():
        expected = stock(
            input_ids=clean,
            attention_mask=layout.clean_attention_mask,
        ).logits
        with patch.object(
            Qwen3_5ForConditionalGeneration,
            "forward",
            side_effect=AssertionError("forward_diffusion called inherited forward"),
        ):
            actual = custom.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=layout,
                return_clean_logits=True,
                linear_attention_backend="reference",
            ).clean_logits

    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_later_noisy_token_changes_an_earlier_logit_in_the_same_block():
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout(block_size=4)
    changed = noisy.clone()
    changed[0, 3] = 29

    with torch.inference_mode():
        before = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        ).logits
        after = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=changed,
            layout=layout,
            linear_attention_backend="reference",
        ).logits

    assert not torch.allclose(before[:, 0], after[:, 0])


def test_later_block_cannot_change_earlier_block_logits():
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout(block_size=2)
    changed = noisy.clone()
    changed[0, 2:] = torch.tensor([31, 33])

    with torch.inference_mode():
        before = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        ).logits
        after = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=changed,
            layout=layout,
            linear_attention_backend="reference",
        ).logits

    torch.testing.assert_close(before[:, :2], after[:, :2], rtol=0, atol=0)


def test_full_attention_bias_is_built_once_for_multiple_full_layers():
    config = _tiny_config()
    layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ] * 2
    config.text_config.num_hidden_layers = len(layer_types)
    config.text_config.layer_types = layer_types
    torch.manual_seed(1234)
    model = Qwen3_5DiffusionForConditionalGeneration(config).eval()
    clean, noisy = _text_inputs()

    with patch.object(
        diffusion_modeling,
        "visibility_to_bias",
        wraps=diffusion_modeling.visibility_to_bias,
    ) as bias_spy:
        with torch.inference_mode():
            model.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=_make_layout(),
                linear_attention_backend="reference",
            )

    assert bias_spy.call_count == 1


def test_one_schedule_is_shared_by_every_linear_attention_layer():
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout()

    with (
        patch.object(
            TwoStreamSchedule,
            "from_layout",
            wraps=TwoStreamSchedule.from_layout,
        ) as schedule_factory,
        patch.object(
            diffusion_modeling,
            "run_linear_attention",
            wraps=diffusion_modeling.run_linear_attention,
        ) as operator,
        torch.inference_mode(),
    ):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        )

    schedule_factory.assert_called_once_with(
        layout,
        enforce_production_constraints=False,
    )
    assert operator.call_count == 3
    schedules = [call.args[3] for call in operator.call_args_list]
    assert all(schedule is schedules[0] for schedule in schedules)
    assert all(
        call.kwargs == {"backend": "reference"}
        for call in operator.call_args_list
    )


def test_explicit_reference_accepts_document_boundary_partial_blocks():
    model = _make_model()
    clean = torch.tensor([[3, 5, 7, 9, 11, 13, 15, 0]], dtype=torch.long)
    noisy = torch.tensor([[21, 23, 25, 27, 29]], dtype=torch.long)
    layout = DiffusionBatchLayout.from_tensors(
        clean_attention_mask=torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool
        ),
        noisy_attention_mask=torch.ones(1, 5, dtype=torch.bool),
        loss_mask=torch.ones(1, 5, dtype=torch.bool),
        modality_mask=torch.zeros(1, 8, dtype=torch.bool),
        document_ids=torch.tensor(
            [[10, 10, 10, 10, 20, 20, 20, -1]], dtype=torch.long
        ),
        response_start=2,
        block_size=4,
    )

    with torch.inference_mode():
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        )

    assert output.logits.shape == (1, 5, 64)


def test_full_attention_preserves_internal_runtime_errors():
    model = _make_model()
    clean, noisy = _text_inputs()
    full_attention = model.model.language_model.layers[3].self_attn
    sentinel = "sentinel projection failure"

    with patch.object(
        full_attention,
        "forward",
        side_effect=RuntimeError(sentinel),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            model.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=_make_layout(),
                linear_attention_backend="reference",
            )

    assert str(exc_info.value) == sentinel


def test_diffusion_backward_reaches_clean_boundary_gdn_full_attention_and_head():
    model = _make_model()
    model.train()
    clean, noisy = _text_inputs()
    layout = _make_layout(block_size=4)
    clean_projection_outputs: list[torch.Tensor] = []

    def retain_projection_output(_module, _args, output):
        output.retain_grad()
        clean_projection_outputs.append(output)

    handle = model.model.language_model.layers[
        0
    ].linear_attn.in_proj_qkv.register_forward_hook(retain_projection_output)
    try:
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        )
        output.logits.float().square().mean().backward()
    finally:
        handle.remove()

    first_gdn = model.model.language_model.layers[0].linear_attn
    full_attention = model.model.language_model.layers[3].self_attn
    _assert_finite_nonzero_gradient(first_gdn.in_proj_qkv.weight)
    _assert_finite_nonzero_gradient(full_attention.q_proj.weight)
    _assert_finite_nonzero_gradient(model.lm_head.weight)
    assert len(clean_projection_outputs) == 2
    clean_projection_grad = clean_projection_outputs[0].grad
    assert clean_projection_grad is not None
    assert torch.isfinite(clean_projection_grad).all()
    assert torch.count_nonzero(clean_projection_grad[:, :4]) > 0


def test_sdpa_full_attention_matches_eager_outputs_and_gradients() -> None:
    torch.manual_seed(1234)
    eager = Qwen3_5DiffusionForConditionalGeneration(_tiny_config("eager"))
    sdpa = Qwen3_5DiffusionForConditionalGeneration(_tiny_config("sdpa"))
    sdpa.load_state_dict(eager.state_dict(), strict=True)
    eager.train()
    sdpa.train()
    clean, noisy = _text_inputs()
    layout = _make_layout(block_size=4)

    eager_logits = eager.forward_diffusion(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        layout=layout,
        linear_attention_backend="reference",
    ).logits
    sdpa_logits = sdpa.forward_diffusion(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        layout=layout,
        linear_attention_backend="reference",
    ).logits
    eager_logits.float().square().mean().backward()
    sdpa_logits.float().square().mean().backward()

    torch.testing.assert_close(sdpa_logits, eager_logits, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        sdpa.model.language_model.layers[3].self_attn.q_proj.weight.grad,
        eager.model.language_model.layers[3].self_attn.q_proj.weight.grad,
        rtol=1e-5,
        atol=1e-5,
    )


def test_output_shapes_defaults_and_current_position_alignment():
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout()
    normalized_streams: list[torch.Tensor] = []

    def capture_norm_output(_module, _args, output):
        normalized_streams.append(output.detach())

    handle = model.model.language_model.norm.register_forward_hook(capture_norm_output)
    try:
        with torch.inference_mode():
            default_output = model.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=layout,
                linear_attention_backend="reference",
            )
            full_output = model.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=layout,
                return_clean_logits=True,
                linear_attention_backend="reference",
            )
            expected_current_position_logits = model.lm_head(normalized_streams[-1])
    finally:
        handle.remove()

    assert default_output.logits.shape == (1, 4, 64)
    assert default_output.clean_logits is None
    assert full_output.logits.shape == (1, 4, 64)
    assert full_output.clean_logits is not None
    assert full_output.clean_logits.shape == (1, 8, 64)
    assert len(normalized_streams) == 4
    torch.testing.assert_close(
        full_output.logits,
        expected_current_position_logits,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("axes", [2, 3, 4])
def test_accepts_supported_position_id_shapes(axes):
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout()
    base = torch.arange(clean.shape[1]).expand(clean.shape[0], -1)
    if axes == 2:
        position_ids = base
    elif axes == 3:
        position_ids = base.unsqueeze(0).expand(3, -1, -1).clone()
    else:
        position_ids = base.unsqueeze(0).expand(4, -1, -1).clone()
        position_ids[0] += 100

    with torch.inference_mode():
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            position_ids=position_ids,
            linear_attention_backend="reference",
        )

    assert output.logits.shape == (1, 4, 64)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "clean_input_ids",
            torch.ones(1, 8, 1, dtype=torch.long),
            r"clean_input_ids.*\[B, C\]",
        ),
        (
            "noisy_input_ids",
            torch.ones(1, 5, dtype=torch.long),
            r"noisy_input_ids.*\[B, N\]",
        ),
        ("clean_input_ids", torch.ones(1, 8), "clean_input_ids.*integer"),
        ("noisy_input_ids", torch.ones(1, 4), "noisy_input_ids.*integer"),
    ],
)
def test_rejects_invalid_token_inputs(field, value, message):
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = _make_layout()
    arguments = {
        "clean_input_ids": clean,
        "noisy_input_ids": noisy,
        "layout": layout,
        "linear_attention_backend": "reference",
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=message):
        model.forward_diffusion(**arguments)


def test_rejects_input_and_layout_on_different_devices():
    model = _make_model()
    _, noisy = _text_inputs()
    layout = _make_layout()
    clean_on_meta = torch.empty(1, 8, dtype=torch.long, device="meta")

    with pytest.raises(ValueError, match="same device"):
        model.forward_diffusion(
            clean_input_ids=clean_on_meta,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        )


def test_rejects_an_invalid_layout_before_execution():
    model = _make_model()
    clean, noisy = _text_inputs()
    layout = replace(
        _make_layout(),
        loss_mask=torch.ones(1, 4, dtype=torch.int64),
    )

    with pytest.raises(ValueError, match="loss_mask.*dtype"):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            linear_attention_backend="reference",
        )


@pytest.mark.parametrize(
    ("position_ids", "message"),
    [
        ([[0] * 8], "position_ids.*torch.Tensor"),
        (torch.ones(2, 1, 8, dtype=torch.long), "position_ids.*shape"),
        (torch.ones(1, 8), "position_ids.*integer"),
        (torch.ones(3, 1, 7, dtype=torch.long), "position_ids.*shape"),
    ],
)
def test_rejects_invalid_position_ids(position_ids, message):
    model = _make_model()
    clean, noisy = _text_inputs()

    with pytest.raises(ValueError, match=message):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            position_ids=position_ids,
            linear_attention_backend="reference",
        )


def test_training_gradient_checkpointing_matches_loss_and_gradients():
    uncheckpointed = _make_model().train()
    checkpointed = _make_model().train()
    checkpointed.load_state_dict(uncheckpointed.state_dict(), strict=True)
    checkpointed.model.language_model.gradient_checkpointing = True

    expected_loss, expected_gradients = _diffusion_loss_and_gradients(uncheckpointed)
    actual_loss, actual_gradients = _diffusion_loss_and_gradients(checkpointed)

    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    assert actual_gradients.keys() == expected_gradients.keys()
    for name, expected_gradient in expected_gradients.items():
        torch.testing.assert_close(
            actual_gradients[name],
            expected_gradient,
            rtol=1e-5,
            atol=1e-6,
        )


def test_public_gradient_checkpointing_matches_multimodal_gradients():
    uncheckpointed = _make_model().train()
    checkpointed = _make_model().train()
    checkpointed.load_state_dict(uncheckpointed.state_dict(), strict=True)
    checkpointed.gradient_checkpointing_enable()
    pixels = torch.linspace(-1.0, 1.0, 48).reshape(4, 12)

    expected_loss, expected_gradients = _image_diffusion_loss_and_gradients(
        uncheckpointed,
        pixels,
    )
    actual_loss, actual_gradients = _image_diffusion_loss_and_gradients(
        checkpointed,
        pixels,
    )

    assert checkpointed.model.language_model.gradient_checkpointing
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    assert actual_gradients.keys() == expected_gradients.keys()
    for name, expected_gradient in expected_gradients.items():
        torch.testing.assert_close(
            actual_gradients[name],
            expected_gradient,
            rtol=1e-5,
            atol=1e-6,
        )
    vision_gradient = actual_gradients["model.visual.patch_embed.proj.weight"]
    assert torch.count_nonzero(vision_gradient) > 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="requires a BF16 CUDA device",
)
def test_bf16_auto_fused_checkpointing_matches_multimodal_gradients():
    device = torch.device("cuda")
    assert (
        resolve_linear_attention_backend(
            "auto",
            block_size=4,
            device=device,
        )
        == "fused"
    )

    uncheckpointed = _to_production_bf16(_make_model(), device=device).train()
    checkpointed = _to_production_bf16(_make_model(), device=device).train()
    checkpointed.load_state_dict(uncheckpointed.state_dict(), strict=True)
    checkpointed.gradient_checkpointing_enable()
    pixels = torch.linspace(
        -1.0,
        1.0,
        48,
        device=device,
        dtype=torch.bfloat16,
    ).reshape(4, 12)

    expected_loss, expected_gradients = _image_diffusion_loss_and_gradients(
        uncheckpointed,
        pixels,
        block_size=4,
        include_clean_loss=False,
        linear_attention_backend="auto",
    )
    with patch.object(
        torch.utils.checkpoint,
        "checkpoint",
        wraps=torch.utils.checkpoint.checkpoint,
    ) as checkpoint_call:
        actual_loss, actual_gradients = _image_diffusion_loss_and_gradients(
            checkpointed,
            pixels,
            block_size=4,
            include_clean_loss=False,
            linear_attention_backend="auto",
        )

    assert checkpointed.model.language_model.gradient_checkpointing
    assert checkpoint_call.call_count == checkpointed.config.text_config.num_hidden_layers
    assert all(
        call.kwargs["use_reentrant"] is False
        for call in checkpoint_call.call_args_list
    )
    torch.testing.assert_close(actual_loss, expected_loss, rtol=2e-2, atol=2e-3)
    assert actual_gradients.keys() == expected_gradients.keys()
    for name, expected_gradient in expected_gradients.items():
        torch.testing.assert_close(
            actual_gradients[name],
            expected_gradient,
            rtol=2e-2,
            atol=2e-3,
        )
    for name in (
        "model.visual.patch_embed.proj.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
    ):
        assert torch.isfinite(actual_gradients[name]).all()
        assert torch.count_nonzero(actual_gradients[name]) > 0


def test_training_gradient_checkpointing_builds_one_schedule_through_backward():
    model = _make_model().train()
    clean, noisy = _text_inputs()
    model.model.language_model.gradient_checkpointing = True

    with patch.object(
        TwoStreamSchedule,
        "from_layout",
        wraps=TwoStreamSchedule.from_layout,
    ) as schedule_factory:
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            linear_attention_backend="reference",
        )
        output.logits.float().square().mean().backward()

    assert schedule_factory.call_count == 1


def test_training_gradient_checkpointing_recomputes_the_matching_layer():
    model = _make_model().train()
    clean, noisy = _text_inputs()
    language_model = model.model.language_model
    language_model.gradient_checkpointing = True
    layer_visits = [0] * language_model.config.num_hidden_layers

    def count_visit(index):
        def hook(_module, _args):
            layer_visits[index] += 1

        return hook

    handles = [
        layer.input_layernorm.register_forward_pre_hook(count_visit(index))
        for index, layer in enumerate(
            language_model.layers[: language_model.config.num_hidden_layers]
        )
    ]
    try:
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            linear_attention_backend="reference",
        )
        output.logits.float().square().mean().backward()
    finally:
        for handle in handles:
            handle.remove()

    assert layer_visits == [4] * language_model.config.num_hidden_layers


def test_training_gradient_checkpointing_is_non_reentrant():
    model = _make_model().train()
    clean, noisy = _text_inputs()
    language_model = model.model.language_model
    language_model.gradient_checkpointing = True

    with patch.object(
        torch.utils.checkpoint,
        "checkpoint",
        wraps=torch.utils.checkpoint.checkpoint,
    ) as checkpoint_call:
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            linear_attention_backend="reference",
        )
        output.logits.float().square().mean().backward()

    assert checkpoint_call.call_count == language_model.config.num_hidden_layers
    assert all(
        call.kwargs["use_reentrant"] is False
        for call in checkpoint_call.call_args_list
    )


def test_eval_does_not_checkpoint_diffusion_layers():
    model = _make_model()
    clean, noisy = _text_inputs()
    model.model.language_model.gradient_checkpointing = True

    with (
        patch.object(
            torch.utils.checkpoint,
            "checkpoint",
            side_effect=AssertionError("eval must not checkpoint"),
        ) as checkpoint_call,
        torch.inference_mode(),
    ):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            linear_attention_backend="reference",
        )

    checkpoint_call.assert_not_called()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"pixel_values": torch.randn(4, 12)}, "image_grid_thw"),
        (
            {
                "pixel_values": torch.randn(4, 12),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            "mm_token_type_ids",
        ),
        ({"pixel_values_videos": torch.randn(4, 12)}, "video_grid_thw"),
        (
            {
                "pixel_values_videos": torch.randn(4, 12),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            "mm_token_type_ids",
        ),
    ],
)
def test_visual_inputs_require_grid_and_token_type_metadata(arguments, message):
    model = _make_model()
    clean, noisy = _text_inputs()

    with pytest.raises(ValueError, match=message):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            linear_attention_backend="reference",
            **arguments,
        )


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (
            {"mm_token_type_ids": torch.zeros(1, 7, dtype=torch.int32)},
            "mm_token_type_ids.*shape",
        ),
        ({"mm_token_type_ids": torch.zeros(1, 8)}, "mm_token_type_ids.*integer"),
        ({"mm_token_type_ids": torch.full((1, 8), 3, dtype=torch.int32)}, "0, 1, or 2"),
        (
            {"image_grid_thw": torch.ones(1, 2, dtype=torch.long)},
            "image_grid_thw.*shape",
        ),
        ({"video_grid_thw": torch.ones(1, 3)}, "video_grid_thw.*integer"),
    ],
)
def test_rejects_invalid_multimodal_metadata(metadata, message):
    model = _make_model()
    clean, noisy = _text_inputs()

    with pytest.raises(ValueError, match=message):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=_make_layout(),
            linear_attention_backend="reference",
            **metadata,
        )


@pytest.mark.parametrize(
    ("layout", "mm_token_type_ids"),
    [
        (_make_layout(), torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)),
        (_make_layout(modality_positions=(1,)), None),
    ],
)
def test_layout_modality_mask_must_match_valid_non_text_positions(
    layout,
    mm_token_type_ids,
):
    model = _make_model()
    clean, noisy = _text_inputs()

    with pytest.raises(ValueError, match="modality_mask"):
        model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            mm_token_type_ids=mm_token_type_ids,
            linear_attention_backend="reference",
        )


def test_tiny_image_text_diffusion_uses_stock_vision_once_and_aligned_rope():
    model = _make_model()
    model.train()
    clean = torch.tensor([[62, 60, 63, 5, 7, 9]], dtype=torch.long)
    noisy = torch.tensor([[11, 13]], dtype=torch.long)
    layout = _make_layout(
        clean_length=6,
        noisy_length=2,
        response_start=4,
        block_size=2,
        modality_positions=(1,),
    )
    pixel_values = torch.randn(4, 12)
    image_grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)
    mm_token_type_ids = torch.tensor([[0, 1, 0, 0, 0, 0]], dtype=torch.int32)
    visual_calls: list[torch.Tensor] = []
    captured_position_ids: list[torch.Tensor] = []
    visual_state_keys_before = {
        key for key in model.state_dict() if key.startswith("model.visual.")
    }

    def capture_visual(_module, _args, output):
        visual_calls.append(output.pooler_output)

    def capture_rotary_inputs(_module, args):
        captured_position_ids.append(args[1].detach().clone())

    visual_handle = model.model.visual.register_forward_hook(capture_visual)
    rotary_handle = model.model.language_model.rotary_emb.register_forward_pre_hook(
        capture_rotary_inputs
    )
    try:
        output = model.forward_diffusion(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            layout=layout,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            return_clean_logits=True,
            linear_attention_backend="reference",
        )
        loss = (
            output.logits.float().square().mean()
            + output.clean_logits.float().square().mean()
        )
        loss.backward()
    finally:
        visual_handle.remove()
        rotary_handle.remove()

    assert len(visual_calls) == 1
    assert output.logits.shape == (1, 2, 64)
    assert output.clean_logits is not None
    assert output.clean_logits.shape == (1, 6, 64)
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.clean_logits).all()
    assert len(captured_position_ids) == 1
    combined_positions = captured_position_ids[0]
    assert combined_positions.shape == (3, 1, 8)
    torch.testing.assert_close(combined_positions[:, :, 6], combined_positions[:, :, 4])
    torch.testing.assert_close(combined_positions[:, :, 7], combined_positions[:, :, 5])
    visual_state_keys_after = {
        key for key in model.state_dict() if key.startswith("model.visual.")
    }
    assert visual_state_keys_before
    assert visual_state_keys_after == visual_state_keys_before
    assert any(parameter.requires_grad for parameter in model.model.visual.parameters())
    _assert_finite_nonzero_gradient(model.model.visual.patch_embed.proj.weight)


def test_tiny_video_text_diffusion_uses_stock_vision_once():
    model = _make_model()
    clean = torch.tensor([[62, 61, 63, 5, 7, 9]], dtype=torch.long)
    noisy = torch.tensor([[11, 13]], dtype=torch.long)
    layout = _make_layout(
        clean_length=6,
        noisy_length=2,
        response_start=4,
        block_size=2,
        modality_positions=(1,),
    )
    pixel_values_videos = torch.randn(4, 12)
    video_grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)
    mm_token_type_ids = torch.tensor([[0, 2, 0, 0, 0, 0]], dtype=torch.int32)
    visual_calls: list[torch.Tensor] = []

    def capture_visual(_module, _args, output):
        visual_calls.append(output.pooler_output)

    handle = model.model.visual.register_forward_hook(capture_visual)
    try:
        with torch.inference_mode():
            output = model.forward_diffusion(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                layout=layout,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                linear_attention_backend="reference",
            )
    finally:
        handle.remove()

    assert len(visual_calls) == 1
    assert output.logits.shape == (1, 2, 64)
    assert torch.isfinite(output.logits).all()
