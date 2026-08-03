from collections.abc import Callable

import pytest
import torch


@pytest.fixture
def assert_rejects_double_backward() -> Callable:
    def assert_rejected(
        output: torch.Tensor,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        output_gradient = torch.ones_like(output, requires_grad=True)
        input_gradients = torch.autograd.grad(
            output,
            inputs,
            grad_outputs=output_gradient,
            create_graph=True,
        )
        differentiable_gradient = next(
            gradient for gradient in input_gradients if gradient.requires_grad
        )

        with pytest.raises(
            RuntimeError,
            match="marked with @once_differentiable",
        ):
            differentiable_gradient.float().sum().backward()

    return assert_rejected
