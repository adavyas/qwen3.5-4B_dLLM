from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from train.opd_objective import (
    align_teacher_response_logits,
    build_teacher_causal_inputs,
    gather_teacher_topk,
    opd_distillation_loss,
    opd_nll_loss,
    replace_teacher_boundary_logits,
    select_student_response_logits,
    shift_causal_teacher_logits,
)


def _legacy_token_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    divergence: str,
    top_k: int,
    reverse_kl_weight: float,
    jsd_alpha: float,
) -> torch.Tensor:
    student_logprobs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_logprobs = F.log_softmax(teacher_logits.float(), dim=-1)
    if top_k:
        teacher_logprobs, indices = teacher_logprobs.topk(top_k, dim=-1)
        student_logprobs = student_logprobs.gather(-1, indices)

    teacher_finite = torch.isfinite(teacher_logprobs)
    teacher_probs = teacher_logprobs.exp()
    student_probs = student_logprobs.exp()
    if divergence == "jsd":
        mixture = jsd_alpha * teacher_probs + (1.0 - jsd_alpha) * student_probs
        log_mixture = mixture.log()
        forward_terms = torch.where(
            teacher_finite,
            teacher_probs * (teacher_logprobs - log_mixture),
            torch.zeros_like(teacher_logprobs),
        )
        reverse_terms = student_probs * (student_logprobs - log_mixture)
        return jsd_alpha * forward_terms.sum(-1) + (
            1.0 - jsd_alpha
        ) * reverse_terms.sum(-1)

    forward_terms = torch.where(
        teacher_finite,
        teacher_probs * (teacher_logprobs - student_logprobs),
        torch.zeros_like(teacher_logprobs),
    )
    forward_kl = forward_terms.sum(-1)
    if reverse_kl_weight == 0.0:
        return forward_kl
    reverse_kl = (student_probs * (student_logprobs - teacher_logprobs)).sum(-1)
    return (1.0 - reverse_kl_weight) * forward_kl + reverse_kl_weight * reverse_kl


def _legacy_reduce(
    values: torch.Tensor,
    selected_mask: torch.Tensor,
) -> torch.Tensor:
    return (
        (values * selected_mask).sum(dim=1) / selected_mask.sum(dim=1).clamp_min(1.0)
    ).mean()


def test_student_response_logits_are_same_position_and_never_shifted() -> None:
    full_logits = torch.arange(1 * 12 * 2, dtype=torch.float32).reshape(1, 12, 2)

    actual = select_student_response_logits(
        full_logits,
        clean_length=7,
        response_length=5,
    )

    torch.testing.assert_close(actual, full_logits[:, 7:])
    assert not torch.equal(actual, full_logits[:, 7:].roll(1, dims=1))


def test_argmax_teacher_inputs_isolate_each_block_from_prior_predictions() -> None:
    clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    noisy = torch.tensor([[90, 90, 90, 93, 90]], dtype=torch.long)
    fill_mask = torch.tensor([[True, False, True, False, True]])
    student_logits = torch.zeros(1, 5, 100)
    student_logits[0, 0, 80] = 1
    student_logits[0, 2, 82] = 1
    student_logits[0, 4, 84] = 1

    teacher_inputs = build_teacher_causal_inputs(
        clean,
        noisy,
        fill_mask=fill_mask,
        strategy="argmax_fill",
        student_logits=student_logits,
        block_size=2,
    )

    expected = torch.tensor(
        [
            [
                [1, 2, 80, 90, 5, 6, 7],
                [1, 2, 3, 4, 82, 93, 7],
                [1, 2, 3, 4, 5, 6, 84],
            ]
        ]
    )
    torch.testing.assert_close(teacher_inputs.input_ids, expected)
    torch.testing.assert_close(teacher_inputs.flat_input_ids, expected.flatten(0, 1))
    assert teacher_inputs.is_blockwise


def test_clean_fill_uses_one_causal_row_when_it_recovers_clean_input() -> None:
    clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    noisy = torch.tensor([[90, 4, 90, 6, 90]], dtype=torch.long)
    fill_mask = torch.tensor([[True, False, True, False, True]])

    teacher_inputs = build_teacher_causal_inputs(
        clean,
        noisy,
        fill_mask=fill_mask,
        strategy="clean_fill",
        block_size=2,
    )

    torch.testing.assert_close(teacher_inputs.input_ids, clean[:, None, :])
    assert not teacher_inputs.is_blockwise

    clean_logits = torch.arange(7, dtype=torch.float32).view(1, 7, 1)
    actual = align_teacher_response_logits(
        clean_logits,
        teacher_inputs=teacher_inputs,
    )
    torch.testing.assert_close(actual, clean_logits.roll(1, dims=1)[:, 2:])


def test_teacher_alignment_replaces_block_boundary_then_shifts_exactly_once() -> None:
    clean = torch.arange(7, dtype=torch.long).view(1, 7)
    noisy = clean[:, 2:].clone()
    fill_mask = torch.tensor([[True, False, True, False, True]])
    student_logits = torch.zeros(1, 5, 10)
    teacher_inputs = build_teacher_causal_inputs(
        clean,
        noisy,
        fill_mask=fill_mask,
        strategy="argmax_fill",
        student_logits=student_logits,
        block_size=4,
    )
    block_teacher_logits = torch.arange(2 * 7, dtype=torch.float32).view(2, 7, 1)
    block_teacher_logits[0] += 100
    block_teacher_logits[1] += 300
    clean_teacher_logits = torch.arange(200, 207, dtype=torch.float32).view(1, 7, 1)

    actual = align_teacher_response_logits(
        block_teacher_logits,
        teacher_inputs=teacher_inputs,
        clean_teacher_logits=clean_teacher_logits,
    )

    # The final response token starts a partial block. Its source is the clean
    # logit at the preceding B4 boundary after one causal right shift.
    expected = torch.tensor([[[201.0], [102.0], [103.0], [104.0], [205.0]]])
    torch.testing.assert_close(actual, expected)

    single_global_row_logits = torch.zeros(1, 7, 1)
    with pytest.raises(ValueError, match="one row per response block"):
        align_teacher_response_logits(
            single_global_row_logits,
            teacher_inputs=teacher_inputs,
            clean_teacher_logits=clean_teacher_logits,
        )


def test_teacher_boundary_replacement_is_empty_before_the_first_full_block() -> None:
    noisy = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    clean = noisy + 100

    replaced = replace_teacher_boundary_logits(
        noisy,
        clean,
        response_start=2,
        block_size=4,
    )

    torch.testing.assert_close(replaced, noisy)

def test_blockwise_teacher_alignment_matches_legacy_clean_prefix_context() -> None:
    clean = torch.tensor([[10, 20, 1, 2, 3, 4, 5]], dtype=torch.long)
    noisy = torch.tensor([[90, 2, 90, 4, 90]], dtype=torch.long)
    fill_mask = torch.tensor([[True, False, True, False, True]])
    student_logits = torch.zeros(1, 5, 100)
    student_logits[0, 0, 7] = 1
    student_logits[0, 2, 8] = 1
    student_logits[0, 4, 9] = 1
    teacher_inputs = build_teacher_causal_inputs(
        clean,
        noisy,
        fill_mask=fill_mask,
        strategy="argmax_fill",
        student_logits=student_logits,
        block_size=2,
    )

    def causal_prefix_logits(input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.cumsum(dim=1).to(torch.float32).unsqueeze(-1)

    clean_logits = causal_prefix_logits(clean)
    actual = align_teacher_response_logits(
        causal_prefix_logits(teacher_inputs.flat_input_ids),
        teacher_inputs=teacher_inputs,
        clean_teacher_logits=clean_logits,
    )

    # Each block sees clean prior blocks. The clean boundary logits seed offsets
    # 2 and 4 after the one-position causal shift.
    expected = torch.tensor([[[30.0], [37.0], [33.0], [41.0], [40.0]]])
    torch.testing.assert_close(actual, expected)

    wrong_global_input = torch.tensor([[10, 20, 7, 2, 8, 4, 9]])
    wrong_global_logits = causal_prefix_logits(wrong_global_input)
    wrong_global_logits = replace_teacher_boundary_logits(
        wrong_global_logits,
        clean_logits,
        response_start=2,
        block_size=2,
    )
    wrong_global_aligned = shift_causal_teacher_logits(wrong_global_logits)[:, 2:]
    assert wrong_global_aligned[0, 3, 0].item() == 47.0
    assert actual[0, 3, 0].item() == 41.0


def test_sparse_teacher_topk_keeps_unnormalized_gathered_mass() -> None:
    student_logprobs = F.log_softmax(torch.tensor([[[0.0, 1.0, 2.0, 3.0]]]), dim=-1)
    teacher_logprobs = F.log_softmax(torch.tensor([[[4.0, 3.0, 2.0, 1.0]]]), dim=-1)

    student_topk, teacher_topk = gather_teacher_topk(
        student_logprobs,
        teacher_logprobs,
        top_k=2,
    )

    expected_teacher, indices = teacher_logprobs.topk(2, dim=-1)
    torch.testing.assert_close(teacher_topk, expected_teacher)
    torch.testing.assert_close(student_topk, student_logprobs.gather(-1, indices))
    assert teacher_topk.exp().sum().item() < 1.0
    assert student_topk.exp().sum().item() < 1.0


@pytest.mark.parametrize(
    ("divergence", "top_k"), [("kl", 0), ("kl", 2), ("jsd", 0), ("jsd", 2)]
)
def test_distillation_matches_legacy_full_and_sparse_formulas(
    divergence: str,
    top_k: int,
) -> None:
    student_logits = torch.tensor(
        [
            [[0.2, 0.3, 0.7, -0.1], [0.4, -0.2, 0.5, 0.1], [0.8, 0.0, -0.3, 0.6]],
            [[-0.3, 0.9, 0.2, 0.1], [0.5, 0.4, -0.4, 0.2], [0.1, 0.6, 0.3, -0.2]],
        ]
    )
    teacher_logits = torch.tensor(
        [
            [[0.7, 0.1, 0.0, -0.2], [0.0, 0.6, 0.2, -0.3], [0.4, -0.1, 0.8, 0.2]],
            [[0.2, 0.1, 0.9, -0.5], [0.3, 0.8, -0.2, 0.1], [0.6, -0.4, 0.0, 0.5]],
        ]
    )
    selected_mask = torch.tensor([[True, False, True], [False, True, False]])
    response_mask = torch.tensor([[True, True, True], [True, True, False]])
    reverse_kl_weight = 0.25
    jsd_alpha = 0.3

    actual, token_count = opd_distillation_loss(
        student_logits,
        teacher_logits,
        selected_mask=selected_mask,
        response_mask=response_mask,
        divergence=divergence,
        top_k=top_k,
        reverse_kl_weight=reverse_kl_weight,
        jsd_alpha=jsd_alpha,
    )
    token_values = _legacy_token_divergence(
        student_logits,
        teacher_logits,
        divergence=divergence,
        top_k=top_k,
        reverse_kl_weight=reverse_kl_weight,
        jsd_alpha=jsd_alpha,
    )
    expected = _legacy_reduce(token_values, selected_mask & response_mask)

    torch.testing.assert_close(actual, expected)
    assert token_count == 5


@pytest.mark.parametrize("jsd_alpha", [0.0, 1.0])
@pytest.mark.parametrize("selected", [False, True])
def test_jsd_endpoints_are_finite_with_filtered_teacher_support(
    jsd_alpha: float,
    selected: bool,
) -> None:
    student_logits = torch.tensor(
        [[[1.0, 0.0, -1.0]]],
        requires_grad=True,
    )
    teacher_logits = torch.tensor([[[2.0, float("-inf"), float("-inf")]]])

    loss, _ = opd_distillation_loss(
        student_logits,
        teacher_logits,
        selected_mask=torch.tensor([[selected]]),
        response_mask=torch.tensor([[True]]),
        divergence="jsd",
        jsd_alpha=jsd_alpha,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert student_logits.grad is not None
    assert bool(torch.isfinite(student_logits.grad).all())
    torch.testing.assert_close(
        student_logits.grad, torch.zeros_like(student_logits.grad)
    )


@pytest.mark.parametrize("unsupported_logit", [-1000.0, float("-inf")])
def test_jsd_is_finite_when_both_distributions_exclude_the_same_token(
    unsupported_logit: float,
):
    student_logits = torch.tensor(
        [[[0.0, unsupported_logit]]],
        requires_grad=True,
    )
    teacher_logits = student_logits.detach().clone()

    loss, token_count = opd_distillation_loss(
        student_logits,
        teacher_logits,
        selected_mask=torch.tensor([[True]]),
        response_mask=torch.tensor([[True]]),
        divergence="jsd",
        jsd_alpha=0.5,
    )
    loss.backward()

    assert token_count == 1
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert student_logits.grad is not None
    assert bool(torch.isfinite(student_logits.grad).all())
    torch.testing.assert_close(
        student_logits.grad,
        torch.zeros_like(student_logits.grad),
    )


def test_nll_is_same_position_and_matches_legacy_reduction() -> None:
    logits = torch.tensor(
        [
            [[2.0, 0.0, -1.0], [0.0, 2.0, -1.0], [-1.0, 0.0, 2.0]],
            [[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
        ]
    )
    labels = torch.tensor([[0, 1, 2], [2, 0, 1]])
    selected_mask = torch.tensor([[True, False, True], [False, True, False]])
    response_mask = torch.tensor([[True, True, True], [True, True, False]])

    actual, token_count = opd_nll_loss(
        logits,
        labels,
        selected_mask=selected_mask,
        response_mask=response_mask,
    )
    logprobs = F.log_softmax(logits.float(), dim=-1)
    token_nll = -logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    expected = _legacy_reduce(token_nll, selected_mask & response_mask)

    torch.testing.assert_close(actual, expected)
    assert token_count == 5
    shifted_loss, _ = opd_nll_loss(
        logits.roll(1, dims=1),
        labels,
        selected_mask=selected_mask,
        response_mask=response_mask,
    )
    assert not torch.isclose(actual, shifted_loss)


def test_eos_at_every_b4_boundary_trains_but_prompt_media_pad_and_unselected_do_not() -> (
    None
):
    clean_length = 11
    response_length = 9
    vocab_size = 5
    eos_and_pad_id = 0
    full_logits = torch.zeros(
        1,
        clean_length + response_length,
        vocab_size,
        requires_grad=True,
    )
    response_logits = select_student_response_logits(
        full_logits,
        clean_length=clean_length,
        response_length=response_length,
    )
    labels = torch.tensor([[1, 2, 3, eos_and_pad_id, 4, 1, 2, eos_and_pad_id, 0]])
    # Offsets 3 and 7 are the final positions in successive B4 blocks. Offset
    # 8 has the same token value but is explicit padding, and offset 4 is a
    # noisy-but-unselected position.
    selected_mask = torch.tensor(
        [[False, False, False, True, False, False, False, True, True]]
    )
    response_mask = torch.tensor(
        [[True, True, True, True, True, True, True, True, False]]
    )

    loss, token_count = opd_nll_loss(
        response_logits,
        labels,
        selected_mask=selected_mask,
        response_mask=response_mask,
    )
    loss.backward()

    assert loss.item() == pytest.approx(torch.tensor(vocab_size).log().item())
    assert token_count == 8
    assert full_logits.grad is not None
    assert bool(full_logits.grad[:, :clean_length].eq(0).all())
    response_grad = full_logits.grad[:, clean_length:]
    assert bool(response_grad[0, 3].ne(0).any())
    assert bool(response_grad[0, 7].ne(0).any())
    assert bool(response_grad[0, 4].eq(0).all())
    assert bool(response_grad[0, 8].eq(0).all())


def test_nll_ignores_invalid_targets_outside_active_selected_response_mask() -> None:
    logits = torch.tensor(
        [[[0.0, 2.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, 2.0], [2.0, 1.0, 0.0]]],
        requires_grad=True,
    )
    labels = torch.tensor([[1, -100, 99, -7]])
    selected_mask = torch.tensor([[True, False, True, False]])
    response_mask = torch.tensor([[True, True, False, False]])

    loss, token_count = opd_nll_loss(
        logits,
        labels,
        selected_mask=selected_mask,
        response_mask=response_mask,
    )
    expected = -F.log_softmax(logits.float(), dim=-1)[0, 0, 1]
    loss.backward()

    torch.testing.assert_close(loss, expected)
    assert token_count == 2
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad[:, 0]) > 0
    assert torch.count_nonzero(logits.grad[:, 1:]) == 0


@pytest.mark.parametrize("invalid_target", [-100, -1, 3, 99])
def test_nll_rejects_invalid_active_targets(invalid_target: int) -> None:
    with pytest.raises(ValueError, match="active NLL target"):
        opd_nll_loss(
            torch.zeros(1, 1, 3),
            torch.tensor([[invalid_target]]),
            selected_mask=torch.tensor([[True]]),
            response_mask=torch.tensor([[True]]),
        )
