from __future__ import annotations

import importlib.util
from importlib.machinery import ModuleSpec
import inspect
import logging
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW

importlib.import_module("transformers")

if importlib.util.find_spec("omegaconf") is None:
    omegaconf = types.ModuleType("omegaconf")
    omegaconf.__spec__ = ModuleSpec("omegaconf", loader=None)
    omegaconf.DictConfig = type("DictConfig", (), {})
    omegaconf.ListConfig = type("ListConfig", (), {})
    omegaconf.OmegaConf = SimpleNamespace()
    sys.modules["omegaconf"] = omegaconf
if importlib.util.find_spec("wandb") is None:
    wandb = types.ModuleType("wandb")
    wandb.__spec__ = ModuleSpec("wandb", loader=None)
    wandb.define_metric = lambda *_args, **_kwargs: None
    sys.modules["wandb"] = wandb
if "accelerate" not in sys.modules and importlib.util.find_spec("accelerate") is None:
    accelerate = types.ModuleType("accelerate")
    accelerate.__spec__ = ModuleSpec("accelerate", loader=None)
    accelerate.Accelerator = type("Accelerator", (), {})
    accelerate_logging = types.ModuleType("accelerate.logging")
    accelerate_logging.__spec__ = ModuleSpec("accelerate.logging", loader=None)
    accelerate_logging.get_logger = lambda name, **_kwargs: logging.getLogger(name)
    accelerate_utils = types.ModuleType("accelerate.utils")
    accelerate_utils.__spec__ = ModuleSpec("accelerate.utils", loader=None)
    accelerate_utils.DeepSpeedPlugin = type("DeepSpeedPlugin", (), {})
    accelerate_utils.DistributedDataParallelKwargs = type(
        "DistributedDataParallelKwargs", (), {}
    )
    accelerate_utils.DistributedType = type("DistributedType", (), {})
    accelerate_utils.set_seed = lambda _seed: None
    sys.modules["accelerate"] = accelerate
    sys.modules["accelerate.logging"] = accelerate_logging
    sys.modules["accelerate.utils"] = accelerate_utils

import train.rl_sdar as rl_sdar  # noqa: E402
from train.model_loading import QWEN35_MODEL_BASE  # noqa: E402


_MASK_TOKEN_ID = 7


class _ToyDiffusionStudent(nn.Module):
    """Small model that exposes the same two forward modes as Qwen3.5."""

    def __init__(self) -> None:
        super().__init__()
        self.token_logits = nn.Parameter(torch.zeros(4))
        self.unused_vision_weight = nn.Parameter(torch.ones(4))

    def forward(self, *, diffusion_mode: bool = False, **kwargs):
        if not diffusion_mode:
            raise AssertionError("this test only exercises diffusion training")
        return self.forward_diffusion(**kwargs)

    def forward_diffusion(self, *, noisy_input_ids, **_kwargs):
        batch_size, noisy_length = noisy_input_ids.shape
        logits = self.token_logits.expand(batch_size, noisy_length, -1)
        return _ToyDiffusionOutput(logits)


class _ToyDiffusionOutput(dict):
    """Mapping output mirrors Hugging Face ModelOutput traversal under DDP."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__(logits=logits)

    @property
    def logits(self) -> torch.Tensor:
        return self["logits"]


class _DeepSpeedLikeWrapper(nn.Module):
    """Minimal engine wrapper with DeepSpeed's public ``module`` shape."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        self.forward_calls = 0

    def forward(self, *args, **kwargs):
        self.forward_calls += 1
        return self.module(*args, **kwargs)


def _opd_rows(rank: int = 0) -> dict[str, torch.Tensor]:
    labels = torch.tensor([[2, 3, rank, rank]], dtype=torch.long)
    noisy = torch.full((1, 2), _MASK_TOKEN_ID, dtype=torch.long)
    return {
        "extended_input_ids": torch.cat((labels, noisy), dim=1),
        "labels": labels,
        "clean_attention_mask": torch.ones_like(labels, dtype=torch.bool),
        "noisy_attention_mask": torch.ones_like(noisy, dtype=torch.bool),
        "modality_mask": torch.zeros_like(labels, dtype=torch.bool),
    }


def _run_nll_step(student, rank: int = 0):
    return rl_sdar.qwen35_opd_step(
        student=student,
        teacher=None,
        mask_token_id=_MASK_TOKEN_ID,
        block_size=2,
        teacher_fill="clean_fill",
        loss_type="nll",
        **_opd_rows(rank),
    )[0]


def test_qwen35_opd_step_calls_the_deepspeed_like_wrapper() -> None:
    wrapper = _DeepSpeedLikeWrapper(_ToyDiffusionStudent())

    loss = _run_nll_step(wrapper)
    loss.backward()

    assert wrapper.forward_calls == 1
    assert wrapper.module.token_logits.grad is not None


def _ddp_worker(rank: int, init_file: str, result_file: str) -> None:
    torch.set_num_threads(1)
    loopback = "lo0" if sys.platform == "darwin" else "lo"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", loopback)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        model = DistributedDataParallel(
            _ToyDiffusionStudent(),
            find_unused_parameters=True,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
        gradient = None
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = _run_nll_step(model, rank)
            loss.backward()
            assert model.module.unused_vision_weight.grad is None
            gradient = model.module.token_logits.grad.detach().clone()
            optimizer.step()
        assert gradient is not None
        updated = model.module.token_logits.detach().clone()
        gathered_gradients = [torch.empty_like(gradient) for _ in range(2)]
        gathered_updates = [torch.empty_like(updated) for _ in range(2)]
        dist.all_gather(gathered_gradients, gradient)
        dist.all_gather(gathered_updates, updated)
        if rank == 0:
            torch.save(
                {
                    "gradients": torch.stack(gathered_gradients),
                    "updates": torch.stack(gathered_updates),
                },
                result_file,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_available(),
    reason="the file-store CPU DDP smoke requires Gloo on POSIX",
)
def test_two_rank_cpu_ddp_synchronizes_diffusion_gradients_and_updates(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "ddp-init"
    result_file = tmp_path / "ddp-result.pt"

    mp.spawn(
        _ddp_worker,
        args=(str(init_file), str(result_file)),
        nprocs=2,
        join=True,
    )

    result = torch.load(result_file, weights_only=True)
    gradients = result["gradients"]
    updates = result["updates"]
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    torch.testing.assert_close(updates[0], updates[1], rtol=0, atol=0)
    assert torch.count_nonzero(gradients[0]) > 0


def test_qwen35_dataset_omits_legacy_positions_and_old_log_probs() -> None:
    rows = _opd_rows()
    dataset = rl_sdar.TrainDataset(
        rows["extended_input_ids"],
        torch.tensor([[False, False, True, True]]),
        None,
        rows["labels"],
        [1.0],
        clean_attention_mask=rows["clean_attention_mask"],
        modality_mask=rows["modality_mask"],
        multimodal=[{"mm_token_type_ids": torch.zeros_like(rows["labels"][0])}],
    )

    batch = rl_sdar.collate_training_batch([dataset[0]])

    assert dataset.logp_old_tok is None
    assert "tok_idx_ext" not in batch


def test_qwen35_skips_legacy_dense_attention_and_position_builders() -> None:
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)

    with (
        patch.object(
            rl_sdar,
            "_make_legacy_block_attention",
            side_effect=AssertionError("allocated a dense legacy mask"),
        ),
        patch.object(
            rl_sdar,
            "_make_legacy_position_ids",
            side_effect=AssertionError("built legacy position ids"),
        ),
    ):
        attention = rl_sdar._legacy_block_attention_for_model(
            model_base=QWEN35_MODEL_BASE,
            sequence_length=6,
            start_pos=2,
            block_size=2,
        )
        positions = rl_sdar._legacy_position_ids_for_model(
            model_base=QWEN35_MODEL_BASE,
            input_ids=input_ids,
            clean_length=4,
            start_pos=2,
            pad_token_id=0,
        )

    assert attention is None
    assert positions is None


def test_standalone_main_routes_qwen35_to_the_active_training_loop() -> None:
    config = SimpleNamespace(
        model=SimpleNamespace(model_base=QWEN35_MODEL_BASE),
    )
    state = object()

    with (
        patch.object(rl_sdar, "get_config", return_value=config),
        patch.object(rl_sdar, "init_training", return_value=state) as initialize,
        patch.object(rl_sdar, "train_one_step") as train,
        patch.object(
            rl_sdar,
            "_make_legacy_block_attention",
            side_effect=AssertionError("entered the legacy data path"),
        ),
    ):
        rl_sdar.main()

    initialize.assert_called_once_with(config)
    train.assert_called_once_with(state, config)


@pytest.mark.parametrize(
    ("model_base", "configured", "expected"),
    [
        (QWEN35_MODEL_BASE, "no", "no"),
        ("sdar", "bf16", "bf16"),
    ],
)
def test_accelerator_precision_preserves_checkpoint_dtypes(
    model_base: str,
    configured: str,
    expected: str,
) -> None:
    assert (
        rl_sdar._resolve_accelerator_mixed_precision(model_base, configured) == expected
    )


def test_qwen35_rejects_global_accelerator_bf16_casting() -> None:
    with pytest.raises(ValueError, match="mixed_precision.*no"):
        rl_sdar._resolve_accelerator_mixed_precision(
            QWEN35_MODEL_BASE,
            "bf16",
        )


@pytest.mark.parametrize(
    ("zero_stage", "optimizer_offload", "parameter_offload"),
    [
        (1, "none", "none"),
        (2, "none", "none"),
        (3, "none", "none"),
        (0, "cpu", "none"),
        (0, "none", "cpu"),
    ],
)
def test_qwen35_rejects_zero_stages_and_offload_that_flatten_mixed_dtypes(
    zero_stage: int,
    optimizer_offload: str,
    parameter_offload: str,
) -> None:
    with pytest.raises(ValueError, match="ZeRO stage 0.*offload.*none"):
        rl_sdar._validate_qwen35_deepspeed_config(
            model_base=QWEN35_MODEL_BASE,
            zero_stage=zero_stage,
            optimizer_offload=optimizer_offload,
            parameter_offload=parameter_offload,
        )


def test_qwen35_accepts_unsharded_deepspeed_without_offload() -> None:
    rl_sdar._validate_qwen35_deepspeed_config(
        model_base=QWEN35_MODEL_BASE,
        zero_stage=0,
        optimizer_offload="none",
        parameter_offload="none",
    )


def test_qwen35_student_and_teacher_plugins_both_use_zero_stage_zero() -> None:
    student, teacher = rl_sdar._deepspeed_plugin_kwargs(
        model_base=QWEN35_MODEL_BASE,
        gradient_accumulation_steps=2,
        gradient_clipping=1.0,
        zero_stage=0,
        optimizer_offload="none",
        parameter_offload="none",
    )

    assert student == {
        "gradient_accumulation_steps": 2,
        "gradient_clipping": 1.0,
        "zero_stage": 0,
        "offload_optimizer_device": "none",
    }
    assert teacher == {"zero_stage": 0}


def test_qwen35_ddp_marks_unused_multimodal_parameters() -> None:
    handler = object()
    with patch.object(
        rl_sdar,
        "DistributedDataParallelKwargs",
        return_value=handler,
    ) as make_handler:
        handlers = rl_sdar._distributed_kwargs_handlers(QWEN35_MODEL_BASE)

    make_handler.assert_called_once_with(find_unused_parameters=True)
    assert handlers == [handler]


def _toy_multimodal_model() -> nn.Module:
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = nn.Linear(2, 2)
    model.model.language_model = nn.Linear(2, 2)
    model.lm_head = nn.Linear(2, 2)
    return model


def test_qwen35_vision_is_frozen_without_freezing_language_parameters() -> None:
    model = _toy_multimodal_model()

    rl_sdar._configure_qwen35_vision_training(
        model,
        model_base=QWEN35_MODEL_BASE,
        freeze_vision=True,
    )

    assert all(
        not parameter.requires_grad for parameter in model.model.visual.parameters()
    )
    assert all(
        parameter.requires_grad for parameter in model.model.language_model.parameters()
    )
    assert all(parameter.requires_grad for parameter in model.lm_head.parameters())


@pytest.mark.parametrize(
    ("model_base", "freeze_vision"),
    [(QWEN35_MODEL_BASE, False), ("sdar", True)],
)
def test_vision_freeze_opt_out_and_legacy_paths_leave_parameters_unchanged(
    model_base: str,
    freeze_vision: bool,
) -> None:
    model = _toy_multimodal_model()

    rl_sdar._configure_qwen35_vision_training(
        model,
        model_base=model_base,
        freeze_vision=freeze_vision,
    )

    assert all(parameter.requires_grad for parameter in model.parameters())


def test_both_training_entries_freeze_vision_before_optimizer_grouping() -> None:
    for entry_point in (rl_sdar.main, rl_sdar.init_training):
        source = inspect.getsource(entry_point)
        assert source.index("_configure_qwen35_vision_training(") < source.index(
            "optimizer_grouped_parameters"
        )


@pytest.mark.parametrize(
    ("pure_sft", "sft_samples", "expected"),
    [
        (True, 128, 128),
        (True, None, 32),
        (False, 128, 64),
    ],
)
def test_training_row_estimate_uses_the_actual_pure_sft_batch_size(
    pure_sft: bool,
    sft_samples: int | None,
    expected: int,
) -> None:
    rows = rl_sdar._estimate_training_rows_per_step(
        block_size=8,
        one_state_per_block=False,
        pure_sft=pure_sft,
        rollout_tasks=8,
        responses_per_task=4,
        sft_samples_per_step=sft_samples,
    )

    assert rows == expected


def test_finite_sft_horizon_counts_the_short_final_outer_batch_exactly() -> None:
    assert (
        rl_sdar._estimate_finite_sft_optimizer_steps(
            rows_per_epoch=5,
            rows_per_outer_step=2,
            global_batch_size=1,
            data_epochs=1,
            inner_epochs=1,
        )
        == 5
    )
    assert (
        rl_sdar._estimate_finite_sft_optimizer_steps(
            rows_per_epoch=5,
            rows_per_outer_step=2,
            global_batch_size=3,
            data_epochs=2,
            inner_epochs=3,
        )
        == 18
    )


def test_scheduler_resume_restores_lr_against_the_full_finite_horizon(
    tmp_path: Path,
) -> None:
    horizon = 5
    parameter = nn.Parameter(torch.ones(1))
    optimizer = AdamW([parameter], lr=1.0)
    scheduler = rl_sdar.get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=horizon,
    )
    for _ in range(2):
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        scheduler.step()

    saved_lr = scheduler.get_last_lr()[0]
    training_state = tmp_path / "training_state" / "latest"
    training_state.mkdir(parents=True)
    torch.save(scheduler.state_dict(), training_state / "lr_scheduler.pt")

    resumed_parameter = nn.Parameter(parameter.detach().clone())
    resumed_optimizer = AdamW([resumed_parameter], lr=1.0)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed_scheduler = rl_sdar.get_scheduler(
        "cosine",
        optimizer=resumed_optimizer,
        num_warmup_steps=0,
        num_training_steps=horizon,
    )
    config = SimpleNamespace(experiment=SimpleNamespace(project=str(tmp_path)))

    assert rl_sdar.load_lr_scheduler_state(resumed_scheduler, config, "latest")
    assert resumed_scheduler.last_epoch == 2
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(saved_lr)

    for _ in range(horizon - resumed_scheduler.last_epoch):
        resumed_parameter.grad = torch.zeros_like(resumed_parameter)
        resumed_optimizer.step()
        resumed_scheduler.step()

    assert resumed_scheduler.last_epoch == horizon
    assert resumed_scheduler.get_last_lr()[0] == pytest.approx(0.0, abs=1e-12)


def _optimizer_config() -> SimpleNamespace:
    return SimpleNamespace(
        learning_rate=2e-4,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.1,
        epsilon=1e-8,
    )


def test_optimizer_groups_exclude_qwen_state_norm_embedding_and_conv_parameters():
    parameters = {
        "model.layers.0.linear_attn.in_proj_qkv.weight": nn.Parameter(
            torch.ones(4, 4)
        ),
        "model.layers.0.linear_attn.A_log": nn.Parameter(torch.ones(4)),
        "model.layers.0.linear_attn.dt_bias": nn.Parameter(torch.ones(4)),
        "model.layers.0.linear_attn.norm.weight": nn.Parameter(torch.ones(4)),
        "model.layers.0.input_layernorm.weight": nn.Parameter(torch.ones(4)),
        "model.layers.0.linear_attn.conv1d.weight": nn.Parameter(
            torch.ones(4, 1, 4)
        ),
        "model.embed_tokens.weight": nn.Parameter(torch.ones(8, 4)),
    }
    model = SimpleNamespace(named_parameters=lambda: parameters.items())

    groups = rl_sdar._optimizer_parameter_groups(
        model,
        model_base=QWEN35_MODEL_BASE,
        weight_decay=0.1,
    )

    assert groups[0]["weight_decay"] == 0.1
    assert groups[0]["params"] == [
        parameters["model.layers.0.linear_attn.in_proj_qkv.weight"]
    ]
    assert groups[1]["weight_decay"] == 0.0
    assert {id(parameter) for parameter in groups[1]["params"]} == {
        id(parameter)
        for name, parameter in parameters.items()
        if name != "model.layers.0.linear_attn.in_proj_qkv.weight"
    }


def test_optimizer_groups_preserve_the_legacy_name_based_policy() -> None:
    parameters = {
        "legacy.matrix": nn.Parameter(torch.ones(4)),
        "legacy.norm.weight": nn.Parameter(torch.ones(4)),
        "legacy.attention.bias": nn.Parameter(torch.ones(4, 4)),
        "legacy.embeddings.weight": nn.Parameter(torch.ones(8, 4)),
    }
    model = SimpleNamespace(named_parameters=lambda: parameters.items())

    groups = rl_sdar._optimizer_parameter_groups(
        model,
        model_base="sdar",
        weight_decay=0.1,
    )

    assert groups[0]["params"] == [
        parameters["legacy.matrix"],
        parameters["legacy.norm.weight"],
    ]
    assert groups[1]["params"] == [
        parameters["legacy.attention.bias"],
        parameters["legacy.embeddings.weight"],
    ]


def test_qwen35_optimizer_uses_fp32_master_adamw() -> None:
    parameter = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    optimizer = rl_sdar._create_optimizer(
        "adamw",
        [{"params": [parameter]}],
        _optimizer_config(),
        model_base=QWEN35_MODEL_BASE,
    )

    assert isinstance(optimizer, rl_sdar.FP32MasterAdamW)
    assert not optimizer.state
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    state = optimizer.state[parameter]
    assert state["master"].dtype == torch.float32
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].dtype == torch.float32


def test_legacy_optimizer_keeps_torch_adamw() -> None:
    parameter_groups = [{"params": [nn.Parameter(torch.ones(1))]}]

    optimizer = rl_sdar._create_optimizer(
        "adamw",
        parameter_groups,
        _optimizer_config(),
        model_base="sdar",
    )

    assert isinstance(optimizer, AdamW)


def test_accumulation_context_encloses_forward_backward_and_update() -> None:
    events: list[str] = []

    class _Context:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *_args):
            events.append("exit")

    accelerator = SimpleNamespace(
        sync_gradients=True,
        accumulate=lambda _model: _Context(),
        backward=lambda _loss: events.append("backward"),
        clip_grad_norm_=lambda _parameters, _limit: events.append("clip") or 2.0,
    )
    optimizer = SimpleNamespace(
        step=lambda: events.append("optimizer"),
        zero_grad=lambda **_kwargs: events.append("zero_grad"),
    )
    scheduler = SimpleNamespace(step=lambda: events.append("scheduler"))
    model = nn.Linear(1, 1)

    def forward():
        events.append("forward")
        return torch.ones((), requires_grad=True), "metrics"

    result, stepped, grad_norm = rl_sdar._run_accumulated_optimizer_step(
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        max_grad_norm=1.0,
        forward=forward,
    )

    assert result[1] == "metrics"
    assert stepped is True
    assert grad_norm == 2.0
    assert events == [
        "enter",
        "forward",
        "backward",
        "clip",
        "optimizer",
        "scheduler",
        "zero_grad",
        "exit",
    ]


def test_accumulation_defers_the_update_until_gradients_synchronize() -> None:
    events: list[str] = []

    class _Context:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *_args):
            events.append("exit")

    accelerator = SimpleNamespace(
        sync_gradients=False,
        accumulate=lambda _model: _Context(),
        backward=lambda _loss: events.append("backward"),
        clip_grad_norm_=Mock(side_effect=AssertionError("clipped too early")),
    )
    optimizer = SimpleNamespace(
        step=Mock(side_effect=AssertionError("stepped too early")),
        zero_grad=Mock(side_effect=AssertionError("cleared gradients too early")),
    )
    scheduler = SimpleNamespace(
        step=Mock(side_effect=AssertionError("advanced schedule too early"))
    )

    def forward():
        events.append("forward")
        return torch.ones((), requires_grad=True), "metrics"

    result, stepped, grad_norm = rl_sdar._run_accumulated_optimizer_step(
        accelerator=accelerator,
        model=nn.Linear(1, 1),
        optimizer=optimizer,
        lr_scheduler=scheduler,
        max_grad_norm=1.0,
        forward=forward,
    )

    assert result[1] == "metrics"
    assert stepped is False
    assert grad_norm is None
    assert events == ["enter", "forward", "backward", "exit"]


def test_active_loop_uses_accumulated_forward_and_backward_helper() -> None:
    source = inspect.getsource(rl_sdar.train_one_step)

    assert "_run_accumulated_optimizer_step(" in source


def test_persistent_scheduler_is_not_wrapped_for_extra_per_rank_steps() -> None:
    source = inspect.getsource(rl_sdar.init_training)

    assert "accelerator.prepare(lr_scheduler)" not in source


def test_qwen35_training_config_disables_global_mixed_precision() -> None:
    config = yaml.safe_load(Path("configs/rl_bd3lm.yaml").read_text())

    assert config["training"]["mixed_precision"] == "no"
    assert config["training"]["zero_stage"] == 0
    assert config["training"]["offload_optimizer_device"] == "none"
    assert config["training"]["offload_param_device"] == "none"
    assert config["training"]["freeze_vision"] is True


def test_prepared_qwen35_dtype_validation_unwraps_without_forward_bypass() -> None:
    prepared = object()
    unwrapped = object()
    accelerator = SimpleNamespace(unwrap_model=Mock(return_value=unwrapped))

    with patch.object(rl_sdar, "validate_qwen35_parameter_dtypes") as validate:
        rl_sdar._validate_prepared_qwen35_dtypes(
            accelerator,
            prepared,
            model_base=QWEN35_MODEL_BASE,
        )

    accelerator.unwrap_model.assert_called_once_with(prepared)
    validate.assert_called_once_with(unwrapped)


def test_prepared_qwen35_dtype_validation_peels_lora_for_base_dtype_check() -> None:
    prepared = object()
    base_model = object()
    adapter = SimpleNamespace(get_base_model=Mock(return_value=base_model))
    accelerator = SimpleNamespace(unwrap_model=Mock(return_value=adapter))

    with patch.object(rl_sdar, "validate_qwen35_parameter_dtypes") as validate:
        rl_sdar._validate_prepared_qwen35_dtypes(
            accelerator,
            prepared,
            model_base=QWEN35_MODEL_BASE,
        )

    adapter.get_base_model.assert_called_once_with()
    validate.assert_called_once_with(base_model)
