"""Unit tests for unbiased Pass@k, Maj@k, counterfactual deltas, and error taxonomy."""

import pytest

from math_rlvr.eval.evaluator import (
    classify_error,
    compute_counterfactual_deltas,
    compute_majority_vote_correct,
    compute_pass_at_k,
)
from math_rlvr.verifiers.math_grader import GradeResult


def test_unbiased_pass_at_k_exact_values():
    assert compute_pass_at_k(n=16, c=0, k=1) == 0.0
    assert compute_pass_at_k(n=16, c=16, k=1) == 1.0
    assert compute_pass_at_k(n=16, c=4, k=1) == pytest.approx(0.25)
    # 1 - C(12, 4) / C(16, 4) = 1 - 495 / 1820
    assert compute_pass_at_k(n=16, c=4, k=4) == pytest.approx(1.0 - 495 / 1820)
    assert compute_pass_at_k(n=16, c=1, k=16) == 1.0


def test_majority_vote_picks_modal_symbolic_answer():
    comps = ["\\boxed{10}", "\\boxed{10}", "\\boxed{10}", "\\boxed{5}", "\\boxed{7}"]
    assert compute_majority_vote_correct(comps, "10") is True
    assert compute_majority_vote_correct(comps, "5") is False
    # Verify symbolically equivalent forms merge into one cluster (3 vs 2).
    equiv_comps = ["\\boxed{0.5}", "\\boxed{\\frac{1}{2}}", "\\boxed{\\frac{2}{4}}", "\\boxed{1}", "\\boxed{1}"]
    assert compute_majority_vote_correct(equiv_comps, "1/2") is True


def test_counterfactual_deltas_calculation():
    records = [
        {"pair_id": "p0", "perturbation_type": "base", "is_correct": True},
        {"pair_id": "p0", "perturbation_type": "num_swap", "is_correct": True},
        {"pair_id": "p0", "perturbation_type": "noop_distractor", "is_correct": False},
        {"pair_id": "p1", "perturbation_type": "base", "is_correct": True},
        {"pair_id": "p1", "perturbation_type": "num_swap", "is_correct": False},
        {"pair_id": "p1", "perturbation_type": "noop_distractor", "is_correct": False},
    ]
    deltas = compute_counterfactual_deltas(records)
    assert deltas["base_acc"] == 1.0
    assert deltas["num_swap_acc"] == 0.5
    assert deltas["noop_distractor_acc"] == 0.0
    assert deltas["delta_num_swap"] == -0.5
    assert deltas["delta_noop_distractor"] == -1.0


def test_error_taxonomy_buckets():
    assert classify_error(GradeResult("5", True, 1, True), hit_max_tokens=False) == "correct"
    assert classify_error(GradeResult(None, False, 0, False), hit_max_tokens=True) == "truncated_no_box"
    assert classify_error(GradeResult(None, False, 0, False), hit_max_tokens=False) == "format_no_answer"
    assert classify_error(GradeResult("7", True, 1, False), hit_max_tokens=False) == "wrong_boxed_reasoning"
