"""Unit tests verifying ProcMath determinism, SymPy exactness, and train/ID/OOD disjointness."""

from math_rlvr.data.leakage import text_sha256
from math_rlvr.data.procmath import (
    PROCMATH_OOD_RG_TASKS,
    PROCMATH_TRAIN_RG_TASKS,
    build_procmath_split,
)
from math_rlvr.verifiers.math_grader import grade_math_completion


def test_procmath_task_families_are_strictly_disjoint():
    assert set(PROCMATH_TRAIN_RG_TASKS).isdisjoint(set(PROCMATH_OOD_RG_TASKS))


def test_procmath_splits_deterministic_and_hash_disjoint():
    train_a = build_procmath_split("train", n_examples=40)
    train_b = build_procmath_split("train", n_examples=40)
    assert [x.question for x in train_a] == [x.question for x in train_b]

    id_split = build_procmath_split("id", n_examples=40)
    ood_split = build_procmath_split("ood", n_examples=40)

    train_hashes = {text_sha256(x.question) for x in train_a}
    id_hashes = {text_sha256(x.question) for x in id_split}
    ood_hashes = {text_sha256(x.question) for x in ood_split}

    assert train_hashes.isdisjoint(ood_hashes)
    assert len(train_hashes & id_hashes) == 0


def test_procmath_counterfactual_triples_invariants():
    cf = build_procmath_split("counterfactual", n_examples=30)
    assert len(cf) == 30
    by_pair: dict[str, dict[str, object]] = {}
    for ex in cf:
        assert ex.pair_id is not None
        by_pair.setdefault(ex.pair_id, {})[ex.perturbation_type] = ex

    for pair_id, group in by_pair.items():
        assert set(group.keys()) == {"base", "num_swap", "noop_distractor"}
        base = group["base"]
        swap = group["num_swap"]
        noop = group["noop_distractor"]
        # NoOp distractor must preserve exact answer while modifying problem text.
        assert base.ground_truth == noop.ground_truth
        assert base.question != noop.question
        assert base.question != swap.question
        # Gold self-grading check must pass 100%.
        assert grade_math_completion(f"Therefore \\boxed{{{base.ground_truth}}}.", base.ground_truth).is_correct is True
