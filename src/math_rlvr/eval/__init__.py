"""Global context: Evaluation subpackage computing Pass@1, Avg@k, Maj@k, Pass@k, and counterfactual deltas."""

from math_rlvr.eval.evaluator import (
    classify_error,
    compute_counterfactual_deltas,
    compute_majority_vote_correct,
    compute_pass_at_k,
    evaluate_run,
)

__all__ = [
    "classify_error",
    "compute_counterfactual_deltas",
    "compute_majority_vote_correct",
    "compute_pass_at_k",
    "evaluate_run",
]
