from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from numbers import Real
from typing import Any

import torch
from torch.optim import Optimizer


_STATE_KEYS = ("master", "exp_avg", "exp_avg_sq", "step")
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


class FP32MasterAdamW(Optimizer):
    """AdamW with persistent FP32 state for BF16 and FP32 parameters."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Add a group while preserving the optimizer's state invariant."""

        super().add_param_group(param_group)
        group = self.param_groups[-1]
        try:
            _validate_group(group)
            for parameter in group["params"]:
                _validate_parameter(parameter)
        except Exception:
            self.param_groups.pop()
            raise

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Apply one AdamW update on FP32 master parameters."""

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            _validate_group(group)
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])

            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError(
                        "FP32MasterAdamW does not support sparse gradients"
                    )
                _validate_parameter(parameter)
                self._initialize_state(parameter)

                state = self.state[parameter]
                master = state["master"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                step = state["step"]
                gradient_fp32 = gradient.detach().float()

                master.mul_(1.0 - lr * weight_decay)
                exp_avg.lerp_(gradient_fp32, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    gradient_fp32,
                    gradient_fp32,
                    value=1.0 - beta2,
                )
                step.add_(1.0)

                step_value = step.item()
                bias_correction1 = 1.0 - beta1**step_value
                bias_correction2 = 1.0 - beta2**step_value
                denominator = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2))
                denominator.add_(eps)
                master.addcdiv_(
                    exp_avg,
                    denominator,
                    value=-(lr / bias_correction1),
                )
                parameter.copy_(master)

        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state without casting FP32 masters to BF16."""

        super().load_state_dict(state_dict)
        saved_groups = state_dict["param_groups"]
        saved_state = state_dict["state"]

        for group in self.param_groups:
            _validate_group(group)
            for parameter in group["params"]:
                _validate_parameter(parameter)

        for saved_group, group in zip(saved_groups, self.param_groups, strict=True):
            for state_id, parameter in zip(
                saved_group["params"],
                group["params"],
                strict=True,
            ):
                if state_id not in saved_state:
                    continue
                self._restore_state(parameter, saved_state[state_id])

    def _initialize_state(self, parameter: torch.Tensor) -> None:
        state = self.state[parameter]
        if state:
            return
        state["master"] = parameter.detach().to(dtype=torch.float32, copy=True)
        state["exp_avg"] = torch.zeros_like(parameter, dtype=torch.float32)
        state["exp_avg_sq"] = torch.zeros_like(parameter, dtype=torch.float32)
        state["step"] = torch.zeros((), dtype=torch.float32)

    def _restore_state(
        self,
        parameter: torch.Tensor,
        saved_state: dict[str, Any],
    ) -> None:
        missing = set(_STATE_KEYS).difference(saved_state)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"loaded optimizer state is missing: {names}")

        restored: dict[str, torch.Tensor] = {}
        for key in _STATE_KEYS:
            value = saved_state[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"optimizer state '{key}' must be a tensor")
            expected_shape = torch.Size() if key == "step" else parameter.shape
            if value.shape != expected_shape:
                raise ValueError(
                    f"optimizer state '{key}' has shape {tuple(value.shape)}, "
                    f"expected {tuple(expected_shape)}"
                )
            device = torch.device("cpu") if key == "step" else parameter.device
            restored[key] = value.detach().to(
                device=device,
                dtype=torch.float32,
                copy=True,
            )
        self.state[parameter] = restored


def _validate_parameter(parameter: torch.Tensor) -> None:
    if parameter.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "FP32MasterAdamW only supports BF16 and FP32 parameters, "
            f"got {parameter.dtype}"
        )


def _validate_group(group: dict[str, Any]) -> None:
    _validate_nonnegative("learning rate", group["lr"])
    _validate_nonnegative("epsilon", group["eps"])
    _validate_nonnegative("weight decay", group["weight_decay"])

    betas = group["betas"]
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValueError("betas must contain exactly two values")
    for index, beta in enumerate(betas):
        if not isinstance(beta, Real) or isinstance(beta, bool):
            raise TypeError(f"beta {index} must be a real number")
        if not math.isfinite(float(beta)) or not 0.0 <= beta < 1.0:
            raise ValueError(f"beta {index} must satisfy 0 <= beta < 1")


def _validate_nonnegative(name: str, value: object) -> None:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(float(value)) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
