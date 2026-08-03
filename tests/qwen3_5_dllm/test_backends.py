import pytest
import torch

from models.qwen3_5_dllm.backends import (
    SUPPORTED_BLOCK_SIZES,
    LinearAttentionCapabilityError,
    resolve_linear_attention_backend,
    validate_linear_attention_backend,
)


@pytest.mark.parametrize(
    ("block_size", "expected"),
    [(1, "fused"), (8, "fused"), (16, "chunked"), (32, "chunked")],
)
def test_auto_selects_production_backend_by_block_size(block_size, expected):
    assert (
        resolve_linear_attention_backend(
            "auto",
            block_size=block_size,
            device=torch.device("cuda"),
        )
        == expected
    )


def test_explicit_reference_backend_runs_on_cpu():
    assert (
        resolve_linear_attention_backend(
            "reference",
            block_size=3,
            device=torch.device("cpu"),
        )
        == "reference"
    )


@pytest.mark.parametrize("backend", ["auto", "fused", "chunked"])
def test_production_backends_fail_fast_without_cuda(backend):
    with pytest.raises(LinearAttentionCapabilityError, match="requires CUDA"):
        resolve_linear_attention_backend(
            backend,
            block_size=8,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize("backend", ["", "eager", "flash", None])
def test_rejects_unknown_backend_names(backend):
    with pytest.raises(ValueError, match="linear_attention_backend"):
        validate_linear_attention_backend(backend)


@pytest.mark.parametrize("block_size", [True, 0, -1])
def test_rejects_invalid_block_sizes(block_size):
    with pytest.raises(ValueError, match="block_size"):
        resolve_linear_attention_backend(
            "reference",
            block_size=block_size,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize("block_size", [3, 5, 12, 65])
def test_production_backends_reject_unsupported_block_sizes(block_size):
    with pytest.raises(LinearAttentionCapabilityError, match="supported block sizes"):
        resolve_linear_attention_backend(
            "auto",
            block_size=block_size,
            device=torch.device("cuda"),
        )


def test_supported_production_block_sizes_divide_kernel_chunk_size():
    assert SUPPORTED_BLOCK_SIZES == (1, 2, 4, 8, 16, 32, 64)
    assert all(64 % block_size == 0 for block_size in SUPPORTED_BLOCK_SIZES)
