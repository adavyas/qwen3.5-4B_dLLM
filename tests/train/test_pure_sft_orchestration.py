from __future__ import annotations

import builtins
from pathlib import Path
import sys
import types
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl


def test_pure_sft_defaults_to_training_only() -> None:
    plan = rl._runtime_service_plan(
        pure_sft=True,
        evaluate_pure_sft=False,
    )

    assert not plan.rollout
    assert not plan.reward
    assert not plan.evaluation


def test_pure_sft_evaluation_opt_in_enables_inference_services() -> None:
    plan = rl._runtime_service_plan(
        pure_sft=True,
        evaluate_pure_sft=True,
    )

    assert plan.rollout
    assert plan.reward
    assert plan.evaluation


def test_opd_keeps_rollout_reward_and_evaluation_enabled() -> None:
    plan = rl._runtime_service_plan(
        pure_sft=False,
        evaluate_pure_sft=False,
    )

    assert plan.rollout
    assert plan.reward
    assert plan.evaluation


def test_disabled_runtime_does_not_import_optional_inference_services(
    monkeypatch,
) -> None:
    real_import = builtins.__import__

    def reject_optional_import(name, *args, **kwargs):
        if name in {"bd3lm_rl_rollout", "rl_reward"}:
            raise AssertionError(f"unexpected optional import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_optional_import)

    services = rl._initialize_inference_services(
        enabled=False,
        pretrained_model=None,
        config=None,
    )

    assert services is None


def test_disabled_runtime_does_not_sleep_or_reload() -> None:
    rl._sleep_inference_services(None)
    rl._reload_inference_services(None, "/unused/checkpoint")


def test_enabled_runtime_preserves_rollout_reward_and_reload(
    monkeypatch,
) -> None:
    model = object()
    tokenizer = object()
    init_jetengine = Mock(return_value=(model, tokenizer))
    run_rollout = Mock()
    sleep_jetengine = Mock()
    reload_weights = Mock()
    compute_rewards = Mock()

    rollout_module = types.ModuleType("bd3lm_rl_rollout")
    rollout_module.init_jetengine = init_jetengine
    rollout_module.run_rollout = run_rollout
    rollout_module.sleep_jetengine = sleep_jetengine
    rollout_module.reload_jetengine_weights = reload_weights
    reward_module = types.ModuleType("rl_reward")
    reward_module.compute_rewards = compute_rewards
    monkeypatch.setitem(sys.modules, "bd3lm_rl_rollout", rollout_module)
    monkeypatch.setitem(sys.modules, "rl_reward", reward_module)

    config = object()
    services = rl._initialize_inference_services(
        enabled=True,
        pretrained_model="checkpoint",
        config=config,
    )

    assert services is not None
    init_jetengine.assert_called_once_with("checkpoint", config)
    assert services.run_rollout is run_rollout
    assert services.compute_rewards is compute_rewards

    rl._sleep_inference_services(services)
    rl._reload_inference_services(services, "/new/checkpoint")

    sleep_jetengine.assert_called_once_with(model)
    reload_weights.assert_called_once_with(model, "/new/checkpoint")
