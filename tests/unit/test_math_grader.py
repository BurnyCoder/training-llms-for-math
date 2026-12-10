"""Unit tests for symbolic math grading, anti-multi-box hacking, and reward callables."""

from math_rlvr.verifiers.math_grader import extract_all_boxed, grade_math_completion
from math_rlvr.verifiers.rewards import (
    dapo_soft_overlong_score,
    make_spurious_format_only_reward,
    make_spurious_random_reward,
    make_verifiable_accuracy_reward,
)


def test_symbolic_equivalence_and_nested_boxed():
    assert grade_math_completion("Step 1... \\boxed{\\frac{2}{4}}", "0.5").is_correct is True
    assert grade_math_completion("Answer: \\boxed{0.5}", "\\frac{1}{2}").is_correct is True
    assert grade_math_completion("Radical: \\boxed{2\\sqrt{2}}", "\\sqrt{8}").is_correct is True
    assert grade_math_completion("Poly: \\boxed{(x-1)(x+1)}", "x^2 - 1").is_correct is True
    assert grade_math_completion("So \\boxed{42}", "Explanation #### 42").is_correct is True
    assert grade_math_completion("Factor: \\boxed{2^4 * 41}", "2 × 2 × 2 × 2 × 41").is_correct is True
    assert grade_math_completion("Wrong \\boxed{99}", "42").is_correct is False
    # Lenient eval fallback (require_box=False) credits unboxed prose while strict mode requires \boxed{}.
    prose = "By Euclidean algorithm, therefore the GCD of 885 and 66 is 3."
    assert grade_math_completion(prose, "3", require_box=False).is_correct is True
    assert grade_math_completion(prose, "3", require_box=True).is_correct is False
    # Red-Team Audit #3 regression tests: unboxed prose conclusions & unit strings must credit
    # base models in lenient eval mode while remaining strictly rejected in require_box=True RLVR.
    prose_vials = "90 + 81 = 171 vials\nTherefore, Nadia packed a total of 171 glass vials."
    prose_units = "Therefore, the total is 80 crackers."
    prose_dollars = "Therefore, Carlos and Benji will pay a total of $180 for their rentals."
    prose_neg_frac = "Therefore, the exact value of the given expression is $$-\\frac{7}{36}$$."
    prose_simplest = "So we get $\\frac{7377}{218}$. Therefore, the fraction is already in its simplest form."
    for text, gold in [
        (prose_vials, "171"),
        (prose_units, "80"),
        (prose_dollars, "180"),
        (prose_neg_frac, "-7/36"),
        (prose_simplest, "7377/218"),
    ]:
        assert grade_math_completion(text, gold, require_box=False).is_correct is True
        assert grade_math_completion(text, gold, require_box=True).is_correct is False


def test_anti_multi_box_reward_hacking():
    # Model puts correct answer first then guesses a different answer last: MUST FAIL!
    shotgun = "Maybe \\boxed{42} or wait actually \\boxed{17}."
    assert extract_all_boxed(shotgun) == ["42", "17"]
    verdict = grade_math_completion(shotgun, "42", require_box=True)
    assert verdict.extracted == "17"
    assert verdict.box_count == 2
    assert verdict.is_correct is False


def test_unsolvable_gold_returns_none():
    verdict = grade_math_completion("No answer \\boxed{0}", "None")
    assert verdict.is_correct is None
    fn = make_verifiable_accuracy_reward(require_box=True)
    assert fn(["\\boxed{5}", "\\boxed{0}"], ["5", "None"]) == [1.0, None]


def test_spurious_rewards_deterministic_and_format_only():
    r1 = make_spurious_random_reward(seed=42, rate=0.5)
    r2 = make_spurious_random_reward(seed=42, rate=0.5)
    seq1 = r1(["a"] * 20)
    seq2 = r2(["a"] * 20)
    assert seq1 == seq2
    assert set(seq1).issubset({0.0, 1.0})

    fmt = make_spurious_format_only_reward()
    assert fmt(["Wrong math \\boxed{999}", "No box 42", "Empty \\boxed{   }"]) == [1.0, 0.0, 0.0]


def test_dapo_soft_overlong_score_boundary_values():
    assert dapo_soft_overlong_score(500, max_completion_length=1024, buffer_len=256) == 0.0
    assert dapo_soft_overlong_score(768, max_completion_length=1024, buffer_len=256) == 0.0
    assert dapo_soft_overlong_score(896, max_completion_length=1024, buffer_len=256) == -0.5
    assert dapo_soft_overlong_score(1024, max_completion_length=1024, buffer_len=256) == -1.0
    assert dapo_soft_overlong_score(1200, max_completion_length=1024, buffer_len=256) == -1.0


def test_audit4_truncated_unboxed_guard_and_majority_vote():
    """Red-Team Audit #4 regression test: truncated unboxed completions must never score via fallback."""
    from math_rlvr.eval.evaluator import compute_majority_vote_correct

    trunc_mid_formula = r"From \(\max(y_1, y_2) = 2\), \(\max(y_1, y_3) = 3\), \(\max(y_1, y_4) = 3"
    # Truncated (`hit_max=True` -> `require_box=True`) MUST be rejected without \boxed{}.
    assert grade_math_completion(trunc_mid_formula, "3", require_box=True).is_correct is False
    # Truncated completion that already emitted \boxed{3} before rambling STILL passes.
    assert grade_math_completion("Therefore \\boxed{3}. Let me double check with code...", "3", require_box=True).is_correct is True
    # Majority vote with hit_max_flags ignores truncated unboxed votes and picks the clean boxed vote.
    comps = [trunc_mid_formula, trunc_mid_formula, "Clean reasoning \\boxed{7}."]
    assert compute_majority_vote_correct(comps, "7", hit_max_flags=[True, True, False]) is True
    assert compute_majority_vote_correct(comps, "3", hit_max_flags=[True, True, False]) is False
