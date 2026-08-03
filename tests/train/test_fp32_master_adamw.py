from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from train.fp32_master_adamw import FP32MasterAdamW


def _parameter(values: list[float], *, dtype: torch.dtype) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.tensor(values, dtype=dtype))


def _set_gradients(
    parameters: list[torch.nn.Parameter],
    *,
    step: int,
) -> None:
    for index, parameter in enumerate(parameters):
        values = torch.arange(
            1,
            parameter.numel() + 1,
            dtype=parameter.dtype,
        ).reshape_as(parameter)
        parameter.grad = values.mul((step + 1) * (index + 1) / 10)


def test_fp32_updates_match_torch_adamw_across_groups_and_schedules() -> None:
    actual_parameters = [
        _parameter([0.5, -1.0], dtype=torch.float32),
        _parameter([1.5, -0.25, 0.75], dtype=torch.float32),
    ]
    expected_parameters = [
        torch.nn.Parameter(parameter.detach().clone())
        for parameter in actual_parameters
    ]
    actual = FP32MasterAdamW(
        [
            {
                "params": [actual_parameters[0]],
                "lr": 3e-3,
                "weight_decay": 0.2,
            },
            {
                "params": [actual_parameters[1]],
                "lr": 7e-4,
                "betas": (0.7, 0.93),
                "eps": 2e-7,
            },
        ]
    )
    expected = torch.optim.AdamW(
        [
            {
                "params": [expected_parameters[0]],
                "lr": 3e-3,
                "weight_decay": 0.2,
            },
            {
                "params": [expected_parameters[1]],
                "lr": 7e-4,
                "betas": (0.7, 0.93),
                "eps": 2e-7,
            },
        ]
    )
    actual_scheduler = torch.optim.lr_scheduler.StepLR(actual, step_size=2, gamma=0.4)
    expected_scheduler = torch.optim.lr_scheduler.StepLR(
        expected,
        step_size=2,
        gamma=0.4,
    )

    for step in range(6):
        _set_gradients(actual_parameters, step=step)
        _set_gradients(expected_parameters, step=step)
        actual.step()
        expected.step()
        actual_scheduler.step()
        expected_scheduler.step()

    for actual_parameter, expected_parameter in zip(
        actual_parameters,
        expected_parameters,
        strict=True,
    ):
        torch.testing.assert_close(
            actual_parameter, expected_parameter, rtol=1e-6, atol=1e-7
        )
        torch.testing.assert_close(
            actual.state[actual_parameter]["exp_avg"],
            expected.state[expected_parameter]["exp_avg"],
            rtol=1e-6,
            atol=1e-7,
        )
        torch.testing.assert_close(
            actual.state[actual_parameter]["exp_avg_sq"],
            expected.state[expected_parameter]["exp_avg_sq"],
            rtol=1e-6,
            atol=1e-7,
        )


def test_bf16_master_accumulates_updates_below_parameter_resolution() -> None:
    parameter = _parameter([1.0], dtype=torch.bfloat16)
    optimizer = FP32MasterAdamW(
        [parameter],
        lr=1e-4,
        betas=(0.0, 0.0),
        eps=0.0,
        weight_decay=0.0,
    )

    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    assert parameter.item() == 1.0
    assert optimizer.state[parameter]["master"].item() < 1.0

    for _ in range(63):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()

    assert parameter.item() < 1.0
    torch.testing.assert_close(
        optimizer.state[parameter]["master"],
        torch.tensor([1.0 - 64e-4]),
        rtol=0,
        atol=2e-6,
    )


def test_state_is_created_lazily_on_each_parameters_current_device() -> None:
    parameters = [
        _parameter([1.0], dtype=torch.bfloat16),
        _parameter([2.0], dtype=torch.float32),
    ]
    optimizer = FP32MasterAdamW(parameters)

    assert not optimizer.state

    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    for actual, parameter in zip(
        optimizer.param_groups[0]["params"],
        parameters,
        strict=True,
    ):
        assert actual is parameter
        state = optimizer.state[parameter]
        assert set(state) == {"master", "exp_avg", "exp_avg_sq", "step"}
        assert all(
            isinstance(value, torch.Tensor) and value.dtype == torch.float32
            for value in state.values()
        )
        assert state["master"].device == parameter.device
        assert state["exp_avg"].device == parameter.device
        assert state["exp_avg_sq"].device == parameter.device
        assert state["master"].data_ptr() != parameter.data_ptr()


def test_step_counter_stays_on_cpu_for_non_cpu_parameters() -> None:
    parameter = torch.nn.Parameter(torch.empty(1, dtype=torch.bfloat16, device="meta"))
    optimizer = FP32MasterAdamW([parameter])

    assert not optimizer.state
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    assert optimizer.state[parameter]["master"].device.type == "meta"
    assert optimizer.state[parameter]["step"].device.type == "cpu"


def test_state_dict_round_trip_continues_from_unrounded_master_state() -> None:
    original_parameter = _parameter([1.0, -0.5], dtype=torch.bfloat16)
    original = FP32MasterAdamW(
        [original_parameter],
        lr=1e-4,
        betas=(0.8, 0.95),
        weight_decay=0.1,
    )
    for step in range(7):
        _set_gradients([original_parameter], step=step)
        original.step()

    saved_parameter = original_parameter.detach().clone()
    saved_optimizer = deepcopy(original.state_dict())
    resumed_parameter = torch.nn.Parameter(saved_parameter.clone())
    resumed = FP32MasterAdamW([resumed_parameter], lr=1.0)
    resumed.load_state_dict(saved_optimizer)

    for step in range(7, 13):
        _set_gradients([original_parameter], step=step)
        _set_gradients([resumed_parameter], step=step)
        original.step()
        resumed.step()

    torch.testing.assert_close(resumed_parameter, original_parameter, rtol=0, atol=0)
    for key in ("master", "exp_avg", "exp_avg_sq", "step"):
        resumed_value = resumed.state[resumed_parameter][key]
        original_value = original.state[original_parameter][key]
        assert resumed_value.dtype == torch.float32
        torch.testing.assert_close(resumed_value, original_value, rtol=0, atol=0)


def test_load_state_dict_allows_parameters_without_optimizer_state() -> None:
    active = _parameter([1.0], dtype=torch.bfloat16)
    inactive = _parameter([2.0], dtype=torch.bfloat16)
    original = FP32MasterAdamW([active, inactive], lr=1e-3)
    active.grad = torch.ones_like(active)
    original.step()

    resumed_active = torch.nn.Parameter(active.detach().clone())
    resumed_inactive = torch.nn.Parameter(inactive.detach().clone())
    resumed = FP32MasterAdamW([resumed_active, resumed_inactive], lr=1.0)
    resumed.load_state_dict(deepcopy(original.state_dict()))

    assert resumed_active in resumed.state
    assert resumed_inactive not in resumed.state

    resumed_inactive.grad = torch.ones_like(resumed_inactive)
    resumed.step()

    assert resumed_inactive in resumed.state
    assert resumed.state[resumed_inactive]["master"].device == resumed_inactive.device


def test_step_runs_closure_with_gradients_enabled_and_returns_its_loss() -> None:
    parameter = _parameter([2.0], dtype=torch.float32)
    optimizer = FP32MasterAdamW([parameter], lr=0.1)
    calls = 0

    def closure() -> torch.Tensor:
        nonlocal calls
        calls += 1
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)

    assert calls == 1
    assert loss is not None and loss.item() == 4.0
    assert parameter.item() < 2.0


def test_sparse_gradients_are_rejected() -> None:
    embedding = torch.nn.Embedding(8, 3, sparse=True)
    optimizer = FP32MasterAdamW(embedding.parameters())
    embedding(torch.tensor([1, 4])).sum().backward()

    with pytest.raises(RuntimeError, match="does not support sparse gradients"):
        optimizer.step()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_unsupported_parameter_dtypes_are_rejected(dtype: torch.dtype) -> None:
    parameter = _parameter([1.0], dtype=dtype)

    with pytest.raises(TypeError, match="only supports BF16 and FP32"):
        FP32MasterAdamW([parameter])


@pytest.mark.parametrize(
    "overrides",
    [
        {"lr": -1e-3},
        {"betas": (-0.1, 0.9)},
        {"betas": (0.9, 1.0)},
        {"eps": -1e-8},
        {"weight_decay": -0.1},
    ],
)
def test_invalid_hyperparameters_are_rejected(overrides: dict[str, object]) -> None:
    parameter = _parameter([1.0], dtype=torch.float32)

    with pytest.raises(ValueError):
        FP32MasterAdamW([parameter], **overrides)
