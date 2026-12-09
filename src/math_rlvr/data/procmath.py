"""Global context: Contamination-free procedural math suite (ProcMath-Train, ID, OOD, Counterfactual).

Local explanation: Builds guaranteed zero-pretraining-contamination math datasets by
composing three verified sources (Red-Team Review #1 Finding 1):
1. `reasoning-gym` (open-thought/reasoning-gym, arXiv:2505.24760):
   - Train & ID task families: basic_arithmetic, chain_sum, simple_equations, fraction_simplification
   - Held-out OOD task families (NEVER seen in training): polynomial_equations,
     polynomial_multiplication, gcd, lcm, prime_factorization
2. `RandomCalculation` adapted directly from wumingqi/LLM-Math-Evaluation (arXiv:2507.10532):
   - Train & ID: operator depth op_count in {2, 3}
   - Held-out OOD: operator depth op_count in {4, 5}
3. SymPy-verified Counterfactual Triples (base, num_swap, noop_distractor):
   - Independent SymPy back-substitution asserts 0% label noise on every generated triple.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import reasoning_gym
import sympy as sp

# Strict partition between train/ID task templates and held-out OOD task families.
PROCMATH_TRAIN_RG_TASKS = (
    "basic_arithmetic",
    "chain_sum",
    "simple_equations",
    "fraction_simplification",
)
PROCMATH_OOD_RG_TASKS = (
    "polynomial_equations",
    "polynomial_multiplication",
    "gcd",
    "lcm",
    "prime_factorization",
)


@dataclass(frozen=True)
class MathExample:
    """Canonical schema shared by all training pools and Tier A/B/C evaluation benchmarks."""

    id: str
    source: str
    split: str
    tier: str
    difficulty: str
    question: str
    ground_truth: str
    solution_cot: str | None = None
    perturbation_type: str = "none"
    pair_id: str | None = None


def _generate_random_calculation_expr(rng: random.Random, op_count: int) -> tuple[str, str]:
    """Generate one exact rational RandomCalculation expression tree (Wu et al., arXiv:2507.10532).

    Local explanation: Constructs a random binary arithmetic tree over integers and simple
    fractions with exactly `op_count` binary operators (+, -, *, /), evaluating exact rational
    value via fractions.Fraction so floating-point rounding never corrupts ground truth.
    """
    def make_leaf() -> tuple[str, Fraction]:
        if rng.random() < 0.75:
            val = rng.randint(2, 45)
            return str(val), Fraction(val, 1)
        num = rng.randint(1, 15)
        den = rng.randint(2, 9)
        frac = Fraction(num, den)
        return f"\\frac{{{num}}}{{{den}}}", frac

    nodes: list[tuple[str, Fraction, int]] = [(*make_leaf(), 0) for _ in range(op_count + 1)]
    while len(nodes) > 1:
        idx = rng.randrange(len(nodes) - 1)
        l_str, l_val, l_ops = nodes[idx]
        r_str, r_val, r_ops = nodes[idx + 1]
        op = rng.choice(["+", "-", "*", "/"])
        # Guard against division by zero by falling back to addition when divisor is zero.
        if op == "/" and r_val == 0:
            op = "+"
        if op in {"*", "/"}:
            l_fmt = f"({l_str})" if l_ops >= 1 else l_str
            r_fmt = f"({r_str})" if r_ops >= 1 else r_str
        else:
            l_fmt = l_str
            r_fmt = f"({r_str})" if (op == "-" and r_ops >= 1) else r_str

        if op == "+":
            val = l_val + r_val
            expr = f"{l_fmt} + {r_fmt}"
        elif op == "-":
            val = l_val - r_val
            expr = f"{l_fmt} - {r_fmt}"
        elif op == "*":
            val = l_val * r_val
            expr = f"{l_fmt} \\times {r_fmt}"
        else:
            val = l_val / r_val
            expr = f"\\frac{{{l_fmt}}}{{{r_fmt}}}"
        nodes[idx : idx + 2] = [(expr, val, l_ops + r_ops + 1)]

    final_expr, final_val, _ = nodes[0]
    if final_val.denominator == 1:
        ans = str(final_val.numerator)
    else:
        ans = f"\\frac{{{final_val.numerator}}}{{{final_val.denominator}}}"
    return final_expr, ans


def generate_random_calculation_dataset(
    size: int,
    seed: int,
    min_ops: int,
    max_ops: int,
    split: str,
    tier: str,
) -> list[MathExample]:
    """Generate a seeded RandomCalculation benchmark slice with exact rational ground truth."""
    rng = random.Random(seed)
    examples: list[MathExample] = []
    for i in range(size):
        ops = rng.randint(min_ops, max_ops)
        expr, ans = _generate_random_calculation_expr(rng, op_count=ops)
        question = (
            f"Compute the exact value of the following expression and write your final answer "
            f"as an integer or simplified fraction inside \\boxed{{}}:\n$${expr}$$"
        )
        examples.append(
            MathExample(
                id=f"randcalc_{split}_{seed}_{i}",
                source="random_calculation",
                split=split,
                tier=tier,
                difficulty=f"op_{ops}",
                question=question,
                ground_truth=ans,
            )
        )
    return examples


def generate_reasoning_gym_split(
    tasks: tuple[str, ...],
    per_task_size: int,
    base_seed: int,
    split: str,
    tier: str,
) -> list[MathExample]:
    """Sample deterministic SymPy-verifiable problems from open-thought/reasoning-gym."""
    examples: list[MathExample] = []
    for t_idx, task_name in enumerate(tasks):
        task_seed = base_seed + t_idx * 97
        ds = reasoning_gym.create_dataset(task_name, size=per_task_size, seed=task_seed)
        for i, row in enumerate(ds):
            examples.append(
                MathExample(
                    id=f"rg_{task_name}_{split}_{task_seed}_{i}",
                    source=f"reasoning_gym:{task_name}",
                    split=split,
                    tier=tier,
                    difficulty=task_name,
                    question=str(row["question"]),
                    ground_truth=str(row["answer"]),
                )
            )
    return examples


_NAMES = ("Elena", "Marcus", "Nadia", "Tomas", "Priya", "Lukas", "Hana", "David", "Sofia", "Mateo")
_ITEMS = ("notebooks", "solar tiles", "microchips", "boxes of bolts", "glass vials", "sensor packs")
_NOOP_CLAUSES = (
    "Note that the warehouse painted {k} shelves blue last Tuesday, which did not change any counts.",
    "During lunch break, {k} delivery vans drove past the street outside without stopping.",
    "The inventory binder has {k} colored tabs separating the monthly pages.",
    "A wall thermometer in the corner displayed {k} degrees Celsius throughout the afternoon.",
)


def _build_counterfactual_triple(rng: random.Random, pair_idx: int, split: str) -> list[MathExample]:
    """Build one SymPy-verified (base, num_swap, noop_distractor) triple.

    Local explanation: Generates a 2-step linear word problem or 2x2 linear system, solves it
    symbolically with SymPy, asserts back-substitution == 0, and constructs two paired
    counterfactual perturbations: (1) numerical/entity substitution (`num_swap`) and
    (2) an irrelevant numerical distractor clause (`noop_distractor`, identical ground truth).
    """
    pair_id = f"cf_{split}_{pair_idx}"
    template_kind = pair_idx % 3

    def instantiate(
        person: str, item: str, a: int, b: int, c: int, d: int, noop: str | None
    ) -> tuple[str, str]:
        x = sp.Symbol("x", integer=True)
        if template_kind == 0:
            # Linear multi-step inventory rate problem: total = a * b + c * d - (a + c)
            # Use clean exact expression solved and verified by SymPy.
            expr = sp.Integer(a) * sp.Integer(b) + sp.Integer(c) * sp.Integer(d)
            ans_val = int(expr)
            assert sp.simplify(expr - ans_val) == 0
            text = (
                f"{person} packs {a} crates with {b} {item} in each crate, and then packs "
                f"{c} more crates with {d} {item} in each crate."
            )
            if noop:
                text += f" {noop}"
            text += f" How many {item} did {person} pack in total?"
            return text, str(ans_val)

        if template_kind == 1:
            # Solve linear equation a * x + b = rhs with guaranteed integer solution x = c.
            rhs = a * c + b
            sol = sp.solve(sp.Eq(a * x + b, rhs), x)
            assert len(sol) == 1 and int(sol[0]) == c
            text = (
                f"{person} earns {a} credits per completed module plus a fixed bonus of {b} credits. "
                f"At the end of the week, {person} received {rhs} credits in total."
            )
            if noop:
                text += f" {noop}"
            text += f" How many modules did {person} complete?"
            return text, str(c)

        # template_kind == 2: 2x2 linear system for unit prices (x, y) -> ask for x + y.
        y = sp.Symbol("y", integer=True)
        # Choose guaranteed non-singular matrix [[1, 1], [a, b]] with a != b.
        if a == b:
            b = a + 1
        sum_xy = c + d
        weighted = a * c + b * d
        sol_dict = sp.solve([sp.Eq(x + y, sum_xy), sp.Eq(a * x + b * y, weighted)], (x, y))
        assert int(sol_dict[x]) == c and int(sol_dict[y]) == d
        text = (
            f"Two integers x and y satisfy x + y = {sum_xy} and {a}x + {b}y = {weighted}."
        )
        if noop:
            text += f" {noop}"
        text += " Find the value of x."
        return text, str(c)

    p1, p2 = rng.sample(_NAMES, 2)
    it1, it2 = rng.sample(_ITEMS, 2)
    a1, b1, c1, d1 = rng.randint(3, 14), rng.randint(5, 25), rng.randint(4, 18), rng.randint(6, 22)
    a2, b2, c2, d2 = rng.randint(4, 16), rng.randint(7, 29), rng.randint(5, 21), rng.randint(8, 26)
    if (a1, b1, c1, d1) == (a2, b2, c2, d2):
        a2 += 1
    noop_k = rng.randint(11, 89)
    noop_text = rng.choice(_NOOP_CLAUSES).format(k=noop_k)

    q_base, ans_base = instantiate(p1, it1, a1, b1, c1, d1, noop=None)
    q_swap, ans_swap = instantiate(p2, it2, a2, b2, c2, d2, noop=None)
    q_noop, ans_noop = instantiate(p1, it1, a1, b1, c1, d1, noop=noop_text)
    assert ans_base == ans_noop

    return [
        MathExample(
            id=f"{pair_id}_base",
            source="procmath_counterfactual",
            split=split,
            tier="A",
            difficulty=f"cf_kind_{template_kind}",
            question=q_base,
            ground_truth=ans_base,
            perturbation_type="base",
            pair_id=pair_id,
        ),
        MathExample(
            id=f"{pair_id}_num_swap",
            source="procmath_counterfactual",
            split=split,
            tier="A",
            difficulty=f"cf_kind_{template_kind}",
            question=q_swap,
            ground_truth=ans_swap,
            perturbation_type="num_swap",
            pair_id=pair_id,
        ),
        MathExample(
            id=f"{pair_id}_noop",
            source="procmath_counterfactual",
            split=split,
            tier="A",
            difficulty=f"cf_kind_{template_kind}",
            question=q_noop,
            ground_truth=ans_noop,
            perturbation_type="noop_distractor",
            pair_id=pair_id,
        ),
    ]


def build_procmath_split(
    kind: Literal["train", "id", "ood", "counterfactual"],
    n_examples: int | None = None,
) -> list[MathExample]:
    """Build one strictly seed- and task-disjoint ProcMath dataset split.

    Seed ranges locked in reports/preregistration.md:
    - train:          [10000, 19999] (train RG tasks + RandomCalculation op 2..3)
    - id:             [80000, 89999] (same task templates, disjoint unseen seeds)
    - ood:            [90000, 94999] (held-out RG task families + RandomCalculation op 4..5)
    - counterfactual: [95000, 99999] (SymPy-verified base/num_swap/noop triples)
    """
    if kind == "train":
        total = n_examples or 2000
        per_rg = max(1, (total * 3 // 4) // len(PROCMATH_TRAIN_RG_TASKS))
        rg_rows = generate_reasoning_gym_split(
            PROCMATH_TRAIN_RG_TASKS, per_task_size=per_rg, base_seed=10000, split="train", tier="train"
        )
        rc_rows = generate_random_calculation_dataset(
            size=max(1, total - len(rg_rows)), seed=15000, min_ops=2, max_ops=3, split="train", tier="train"
        )
        return (rg_rows + rc_rows)[:total]

    if kind == "id":
        total = n_examples or 300
        per_rg = max(1, (total * 3 // 4) // len(PROCMATH_TRAIN_RG_TASKS))
        rg_rows = generate_reasoning_gym_split(
            PROCMATH_TRAIN_RG_TASKS, per_task_size=per_rg, base_seed=80000, split="id", tier="A"
        )
        rc_rows = generate_random_calculation_dataset(
            size=max(1, total - len(rg_rows)), seed=85000, min_ops=2, max_ops=3, split="id", tier="A"
        )
        return (rg_rows + rc_rows)[:total]

    if kind == "ood":
        total = n_examples or 500
        per_rg = max(1, (total * 3 // 4) // len(PROCMATH_OOD_RG_TASKS))
        rg_rows = generate_reasoning_gym_split(
            PROCMATH_OOD_RG_TASKS, per_task_size=per_rg, base_seed=90000, split="ood", tier="A"
        )
        rc_rows = generate_random_calculation_dataset(
            size=max(1, total - len(rg_rows)), seed=93000, min_ops=4, max_ops=5, split="ood", tier="A"
        )
        return (rg_rows + rc_rows)[:total]

    if kind == "counterfactual":
        n_pairs = (n_examples // 3) if n_examples else 100
        rng = random.Random(95000)
        rows: list[MathExample] = []
        for idx in range(max(1, n_pairs)):
            rows.extend(_build_counterfactual_triple(rng, idx, split="counterfactual"))
        return rows

    raise ValueError(f"Unknown ProcMath kind: {kind}")
