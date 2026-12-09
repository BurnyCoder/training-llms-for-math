"""Global context: Unified Hugging Face & procedural dataset loader with verified schemas.

Local explanation: Loads all training pools (Mix-Train, DAPO-Math-17k-Processed,
OpenR1-Math-220k filtered) and Tier A/B/C evaluation benchmarks into typed MathExample
lists using the exact column names verified against HF datasets-server API. Applies
8-gram decontamination automatically when building training pools.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

from math_rlvr.config import REPO_ROOT, RuntimeSettings
from math_rlvr.data.leakage import audit_and_decontaminate, save_leakage_report
from math_rlvr.data.procmath import MathExample, build_procmath_split
from math_rlvr.verifiers.math_grader import extract_all_boxed, extract_gsm8k_gold

# All 7 verified subject configs of EleutherAI/hendrycks_math.
HENDRYCKS_MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def _ensure_hf_env() -> None:
    """Guarantee HF_HOME points to shared D:\\AI storage before any datasets download."""
    RuntimeSettings().configure_hf_env()


def _extract_math_gold_from_solution(solution: str) -> str:
    """Pull final \\boxed{} answer from a Hendrycks MATH solution string."""
    boxes = extract_all_boxed(solution)
    return boxes[-1] if boxes else solution.strip()


def load_eval_benchmark(name: str, max_samples: int | None = None, seed: int = 42) -> list[MathExample]:
    """Load one named evaluation benchmark across Tier A, Tier B, or Tier C."""
    _ensure_hf_env()
    rows: list[MathExample] = []

    if name == "procmath_id":
        rows = build_procmath_split("id", n_examples=max_samples or 300)
    elif name == "procmath_ood":
        rows = build_procmath_split("ood", n_examples=max_samples or 500)
    elif name == "procmath_counterfactual":
        rows = build_procmath_split("counterfactual", n_examples=max_samples or 300)
    elif name in {"gsm_symbolic_main", "gsm_symbolic_p1", "gsm_symbolic_p2"}:
        cfg = name.replace("gsm_symbolic_", "")
        ds = load_dataset("apple/GSM-Symbolic", cfg, split="test")
        for i, item in enumerate(ds):
            rows.append(
                MathExample(
                    id=f"{name}_{item.get('id', i)}_{item.get('instance', 0)}",
                    source=name,
                    split="test",
                    tier="A",
                    difficulty=cfg,
                    question=str(item["question"]),
                    ground_truth=extract_gsm8k_gold(str(item["answer"])),
                    perturbation_type=cfg,
                    pair_id=str(item.get("original_id", i)),
                )
            )
    elif name == "gsm_plus_solvable":
        # Red-Team Finding 4: isolate the 7 numerically verifiable perturbation categories
        # from unsolvable 'critical_thinking' rows whose ground truth is literal 'None'.
        ds = load_dataset("qintongli/GSM-Plus", split="testmini")
        for i, item in enumerate(ds):
            ptype = str(item.get("perturbation_type", "unknown"))
            ans = str(item.get("answer", "")).strip()
            if ptype == "critical_thinking" or ans.lower() == "none":
                continue
            rows.append(
                MathExample(
                    id=f"gsm_plus_{i}",
                    source="gsm_plus_solvable",
                    split="testmini",
                    tier="A",
                    difficulty=ptype,
                    question=str(item["question"]),
                    ground_truth=ans,
                    solution_cot=str(item.get("solution", "")),
                    perturbation_type=ptype,
                )
            )
    elif name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for i, item in enumerate(ds):
            rows.append(
                MathExample(
                    id=f"gsm8k_test_{i}",
                    source="gsm8k",
                    split="test",
                    tier="B",
                    difficulty="grade_school",
                    question=str(item["question"]),
                    ground_truth=extract_gsm8k_gold(str(item["answer"])),
                    solution_cot=str(item["answer"]),
                )
            )
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for i, item in enumerate(ds):
            rows.append(
                MathExample(
                    id=str(item.get("unique_id", f"math500_{i}")),
                    source="math500",
                    split="test",
                    tier="B",
                    difficulty=f"level_{item.get('level', '?')}",
                    question=str(item["problem"]),
                    ground_truth=str(item["answer"]),
                    solution_cot=str(item.get("solution", "")),
                )
            )
    elif name == "amc23":
        ds = load_dataset("math-ai/amc23", split="test")
        for i, item in enumerate(ds):
            rows.append(
                MathExample(
                    id=f"amc23_{item.get('id', i)}",
                    source="amc23",
                    split="test",
                    tier="C",
                    difficulty="amc",
                    question=str(item["question"]),
                    ground_truth=str(item["answer"]),
                )
            )
    elif name == "aime24":
        # Audited schema catch: math-ai/aime24 stores the answer in column 'solution'.
        ds = load_dataset("math-ai/aime24", split="test")
        for i, item in enumerate(ds):
            rows.append(
                MathExample(
                    id=f"aime24_{item.get('id', i)}",
                    source="aime24",
                    split="test",
                    tier="C",
                    difficulty="aime",
                    question=str(item["problem"]),
                    ground_truth=_extract_math_gold_from_solution(str(item["solution"])),
                    solution_cot=str(item["solution"]),
                )
            )
    elif name == "aime25":
        ds = load_dataset("math-ai/aime25", split="test")
        for i, item in enumerate(ds):
            rows.append(
                MathExample(
                    id=f"aime25_{item.get('id', i)}",
                    source="aime25",
                    split="test",
                    tier="C",
                    difficulty="aime",
                    question=str(item["problem"]),
                    ground_truth=str(item["answer"]),
                )
            )
    else:
        raise ValueError(f"Unknown eval benchmark: {name}")

    # Deterministic stratified truncation only when an explicit max_samples cap is requested.
    if max_samples is not None and len(rows) > max_samples and not name.startswith("procmath"):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(rows)), max_samples))
        rows = [rows[i] for i in indices]
    return rows


TIER_BENCHMARKS: dict[str, list[str]] = {
    "A": ["procmath_id", "procmath_ood", "procmath_counterfactual", "gsm_symbolic_main", "gsm_symbolic_p2", "gsm_plus_solvable"],
    "B": ["gsm8k", "math500"],
    "C": ["amc23", "aime24", "aime25"],
}


def load_all_eval_texts() -> dict[str, list[str]]:
    """Collect all eval problem strings across Tiers A, B, C for strict 8-gram decontamination."""
    eval_texts: dict[str, list[str]] = {}
    for tier in ("A", "B", "C"):
        for bench in TIER_BENCHMARKS[tier]:
            # Load full splits for decontamination so zero test questions survive in train.
            examples = load_eval_benchmark(bench, max_samples=None)
            eval_texts[bench] = [ex.question for ex in examples]
    return eval_texts


def load_training_pool(
    pool_name: str,
    seed: int = 42,
    max_examples: int | None = None,
    decontaminate: bool = True,
    audit_output_path: Path | None = None,
    tokenizer: Any | None = None,
    max_sft_tokens: int | None = None,
) -> list[MathExample]:
    """Load and optionally 8-gram decontaminate a training pool ('mix_train', 'dapo_17k', 'openr1_sft', etc.)."""
    _ensure_hf_env()
    rows: list[MathExample] = []

    if pool_name in {"mix_train", "mix_plus_dapo"}:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        for i, item in enumerate(gsm):
            rows.append(
                MathExample(
                    id=f"gsm8k_train_{i}",
                    source="gsm8k_train",
                    split="train",
                    tier="train",
                    difficulty="grade_school",
                    question=str(item["question"]),
                    ground_truth=extract_gsm8k_gold(str(item["answer"])),
                    solution_cot=str(item["answer"]),
                )
            )
        for subj in HENDRYCKS_MATH_SUBJECTS:
            mds = load_dataset("EleutherAI/hendrycks_math", subj, split="train")
            for i, item in enumerate(mds):
                rows.append(
                    MathExample(
                        id=f"math_train_{subj}_{i}",
                        source=f"hendrycks_math:{subj}",
                        split="train",
                        tier="train",
                        difficulty=str(item.get("level", "?")),
                        question=str(item["problem"]),
                        ground_truth=_extract_math_gold_from_solution(str(item["solution"])),
                        solution_cot=str(item["solution"]),
                    )
                )
        rows.extend(build_procmath_split("train", n_examples=2000))

    if pool_name in {"dapo_17k", "mix_plus_dapo"}:
        dapo = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
        for i, item in enumerate(dapo):
            rows.append(
                MathExample(
                    id=f"dapo17k_{i}",
                    source="dapo_math_17k",
                    split="train",
                    tier="train",
                    difficulty="competition",
                    question=str(item["prompt"]),
                    ground_truth=str(item["solution"]),
                )
            )

    if pool_name == "openr1_sft":
        # Stream or slice verified complete traces from open-r1/OpenR1-Math-220k so we never
        # exhaust disk/RAM, respecting Qwen2.5-Math-1.5B's 4096 max_position_embeddings!
        stream = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
        target_cap = max_examples or 4000
        for i, item in enumerate(stream):
            if not item.get("is_reasoning_complete", False):
                continue
            verifs = item.get("correctness_math_verify") or []
            gens = item.get("generations") or []
            chosen_trace: str | None = None
            for trace, ok in zip(gens, verifs):
                if not ok:
                    continue
                if tokenizer is not None and max_sft_tokens is not None:
                    n_tok = len(tokenizer.encode(str(item["problem"]) + "\n" + str(trace), add_special_tokens=False))
                    if n_tok > max_sft_tokens:
                        continue
                elif max_sft_tokens is not None and len(str(trace)) > max_sft_tokens * 4:
                    continue
                chosen_trace = str(trace)
                break
            if chosen_trace is None:
                continue
            rows.append(
                MathExample(
                    id=f"openr1_sft_{i}",
                    source="openr1_math_220k",
                    split="train",
                    tier="train",
                    difficulty=str(item.get("problem_type", "math")),
                    question=str(item["problem"]),
                    ground_truth=str(item["answer"]),
                    solution_cot=chosen_trace,
                )
            )
            if len(rows) >= target_cap * 2:
                break

    if pool_name == "smoke_mini":
        rows = build_procmath_split("train", n_examples=32)

    if not rows:
        raise ValueError(f"Unknown or empty training pool: {pool_name}")

    if decontaminate and pool_name != "smoke_mini":
        eval_texts = load_all_eval_texts()
        kept_idx, audit_res = audit_and_decontaminate(
            [r.question for r in rows],
            eval_texts,
            train_source=pool_name,
            ngram_size=8,
        )
        rows = [rows[i] for i in kept_idx]
        save_leakage_report(
            [audit_res],
            audit_output_path or (REPO_ROOT / "results" / "audits" / f"leakage_{pool_name}.json"),
        )

    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_examples is not None and len(rows) > max_examples:
        rows = rows[:max_examples]
    return rows
