"""Global context: Verifier subpackage exporting symbolic math grading and RLVR/spurious rewards."""

from math_rlvr.verifiers.math_grader import GradeResult, extract_all_boxed, grade_math_completion
from math_rlvr.verifiers.rewards import (
    build_reward_funcs,
    dapo_soft_overlong_score,
    make_spurious_format_only_reward,
    make_spurious_random_reward,
    make_verifiable_accuracy_reward,
)

__all__ = [
    "GradeResult",
    "build_reward_funcs",
    "dapo_soft_overlong_score",
    "extract_all_boxed",
    "grade_math_completion",
    "make_spurious_format_only_reward",
    "make_spurious_random_reward",
    "make_verifiable_accuracy_reward",
]
