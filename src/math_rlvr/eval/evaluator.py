"""Global context: Unified batched evaluation harness across Tiers A, B, and C.

Local explanation: Implements canonical literature evaluation protocols matching
`limit-of-RLVR` (Yue et al., arXiv:2504.13837), `understand-r1-zero/evaluate_model.py`,
and `ToRL` (arXiv:2503.23383):
- Greedy Pass@1 (`temperature=0.0`) on every problem across Tiers A, B, C.
- Sampled `Avg@k`, `Maj@k` (self-consistency modal symbolic vote), and unbiased `Pass@k`
  (`temperature=0.6, top_p=0.95`, Chen et al. arXiv:2107.03374 formula) on key subsets.
- Counterfactual robustness deltas (Delta_NumSwap, Delta_NoOp) and structured failure taxonomy.
- Streams every prompt, completion, parsed answer, and grading verdict to immutable
  `results/evals/<run_id>/<benchmark>.jsonl` files read downstream by `build-reports`.
"""

from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path
from typing import Any

from math_rlvr.config import REPO_ROOT, RunConfig
from math_rlvr.data.loaders import TIER_BENCHMARKS, load_eval_benchmark
from math_rlvr.data.procmath import MathExample
from math_rlvr.data.templates import format_prompt
from math_rlvr.logging_utils import RunLogger
from math_rlvr.trainers.common import checkpoint_dir_for_run, load_model_and_tokenizer
from math_rlvr.trainers.tir_trainer import generate_tir_trajectory
from math_rlvr.verifiers.math_grader import GradeResult, grade_math_completion

# Fixed evaluation slice seed invariant across training seeds (42, 1337, 2026) so every
# model is scored on the exact same paired problems for valid McNemar & bootstrap tests.
EVAL_BENCHMARK_SEED = 42


def get_eos_token_ids(model: Any, tokenizer: Any) -> list[int]:
    """Collect all EOS token IDs from generation_config and tokenizer (handles Llama-3 & Qwen3 multi-EOS)."""
    ids: list[int] = []
    gen_cfg = getattr(model, "generation_config", None)
    raw_gen = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    for candidate in (raw_gen, getattr(tokenizer, "eos_token_id", None)):
        if isinstance(candidate, int):
            if candidate not in ids:
                ids.append(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            for item in candidate:
                if isinstance(item, int) and item not in ids:
                    ids.append(item)
    return ids


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Pass@k estimator from Chen et al. (2021, arXiv:2107.03374).

    Formula: 1 - C(n - c, k) / C(n, k) when n - c >= k, else 1.0 (if c > 0) or 0.0.
    """
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


def compute_majority_vote_correct(
    completions: list[str],
    gold: str,
    require_box: bool = False,
    hit_max_flags: list[bool] | None = None,
) -> bool:
    """Compute Maj@k by grouping symbolically equivalent answers and grading the modal cluster.

    Local explanation: When `hit_max_flags` is supplied, truncated completions (`hit_max=True`)
    must contain an explicit `\\boxed{...}` final answer (`require_box=True`) so cut-off
    intermediate equations or repetition loops never cast spurious votes (Red-Team Audit #4).
    """
    clusters: list[list[str]] = []
    reps: list[tuple[str, bool]] = []
    flags = hit_max_flags if hit_max_flags is not None else [False] * len(completions)
    for comp, hit_max in zip(completions, flags):
        req_box = require_box or bool(hit_max)
        verdict = grade_math_completion(comp, gold, require_box=req_box)
        if not verdict.extracted:
            continue
        placed = False
        for c_idx, (rep_comp, rep_req_box) in enumerate(reps):
            rep_v = grade_math_completion(rep_comp, verdict.extracted, require_box=rep_req_box)
            if rep_v.is_correct is True:
                clusters[c_idx].append(comp)
                placed = True
                break
        if not placed:
            reps.append((comp, req_box))
            clusters.append([comp])
    if not clusters:
        return False
    best_idx = max(range(len(clusters)), key=lambda i: len(clusters[i]))
    best_comp, best_req_box = reps[best_idx]
    return bool(grade_math_completion(best_comp, gold, require_box=best_req_box).is_correct)


def classify_error(verdict: GradeResult, hit_max_tokens: bool) -> str:
    """Map one completion verdict into a clean diagnostic failure taxonomy bucket."""
    if verdict.is_correct is None:
        return "unparseable_gold"
    if verdict.is_correct:
        return "correct"
    if hit_max_tokens and not verdict.has_box:
        return "truncated_no_box"
    if not verdict.has_box and verdict.extracted is None:
        return "format_no_answer"
    if not verdict.has_box:
        return "wrong_unboxed"
    return "wrong_boxed_reasoning"


def compute_counterfactual_deltas(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute paired Delta_NumSwap and Delta_NoOp across ProcMath-Counterfactual triples."""
    by_pair: dict[str, dict[str, float]] = {}
    for rec in records:
        pid = rec.get("pair_id")
        ptype = rec.get("perturbation_type")
        if pid and ptype in {"base", "num_swap", "noop_distractor"} and rec.get("is_correct") is not None:
            by_pair.setdefault(str(pid), {})[str(ptype)] = 1.0 if rec["is_correct"] else 0.0
    complete = [g for g in by_pair.values() if len(g) == 3]
    if not complete:
        return {}
    base_acc = sum(g["base"] for g in complete) / len(complete)
    swap_acc = sum(g["num_swap"] for g in complete) / len(complete)
    noop_acc = sum(g["noop_distractor"] for g in complete) / len(complete)
    return {
        "n_pairs": float(len(complete)),
        "base_acc": round(base_acc, 4),
        "num_swap_acc": round(swap_acc, 4),
        "noop_distractor_acc": round(noop_acc, 4),
        "delta_num_swap": round(swap_acc - base_acc, 4),
        "delta_noop_distractor": round(noop_acc - base_acc, 4),
    }


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    num_return_sequences: int = 1,
) -> list[tuple[str, int, bool]]:
    """Run batched GPU generation returning list of (decoded_text, gen_tok_len, hit_max_tokens)."""
    import torch

    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=min(1024, int(getattr(model.config, "max_position_embeddings", 4096)) - max_new_tokens - 16),
    ).to(model.device)
    prompt_width = enc["input_ids"].shape[1]
    do_sample = temperature > 0.0
    eos_list = get_eos_token_ids(model, tokenizer)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_return_sequences": num_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_list if len(eos_list) > 1 else (eos_list[0] if eos_list else tokenizer.eos_token_id),
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)

    results: list[tuple[str, int, bool]] = []
    eos_set = set(eos_list)
    pad_id = tokenizer.pad_token_id
    for row in out:
        comp_ids = row[prompt_width:].tolist()
        # Count generated tokens up to first EOS/PAD (including <|eot_id|>/<|im_end|>) for accurate length.
        eff_len = 0
        ended_eos = False
        for tid in comp_ids:
            if tid in eos_set:
                ended_eos = True
                break
            if tid == pad_id:
                break
            eff_len += 1
        text = tokenizer.decode(comp_ids[:eff_len] if ended_eos else comp_ids, skip_special_tokens=True)
        hit_max = (eff_len >= max_new_tokens) and not ended_eos
        results.append((text, eff_len, hit_max))
    return results


def _load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load previously completed JSONL evaluation records for safe OS-restart resumption."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _summarize_greedy_records(records: list[dict[str, Any]], bench_name: str, is_tir: bool) -> dict[str, Any]:
    """Compute aggregate Pass@1 (lenient + strict-box), length, taxonomy, and counterfactual metrics."""
    taxonomy: collections.Counter[str] = collections.Counter(
        str(r.get("error_category", "unknown")) for r in records
    )
    scorable = [r for r in records if r.get("is_correct") is not None]
    n_correct = sum(1 for r in scorable if r["is_correct"])
    n_correct_strict = sum(1 for r in scorable if r.get("is_correct_strict_box"))
    acc = n_correct / len(scorable) if scorable else 0.0
    acc_strict = n_correct_strict / len(scorable) if scorable else 0.0
    avg_tok = sum(r.get("completion_tokens", 0) for r in records) / max(1, len(records))
    trunc_rate = sum(1 for r in records if r.get("hit_max_tokens")) / max(1, len(records))
    box_rate = sum(1 for r in records if r.get("has_box")) / max(1, len(records))
    acc_per_1k = acc / max(avg_tok / 1000.0, 1e-6)

    metrics: dict[str, Any] = {
        "benchmark": bench_name,
        "n_total": len(records),
        "n_scorable": len(scorable),
        "n_correct": n_correct,
        "pass_at_1_greedy": round(acc, 4),
        "pass_at_1_strict_box": round(acc_strict, 4),
        "avg_completion_tokens": round(avg_tok, 1),
        "acc_per_1k_tokens": round(acc_per_1k, 4),
        "truncation_rate": round(trunc_rate, 4),
        "box_format_rate": round(box_rate, 4),
        "taxonomy": dict(taxonomy),
    }
    if is_tir:
        total_calls = sum(int(r.get("tool_calls", 0)) for r in records)
        total_errs = sum(int(r.get("tool_errors", 0)) for r in records)
        metrics["avg_tool_calls"] = round(total_calls / max(1, len(records)), 3)
        metrics["tool_error_rate"] = round(total_errs / max(1, total_calls), 4)
    if bench_name == "procmath_counterfactual":
        metrics["counterfactual_deltas"] = compute_counterfactual_deltas(records)
    return metrics


def _evaluate_benchmark_greedy(
    model: Any,
    tokenizer: Any,
    cfg: RunConfig,
    bench_name: str,
    examples: list[MathExample],
    run_logger: RunLogger,
    out_jsonl: Path,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate one benchmark with deterministic greedy decoding (Pass@1) and resume support."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    is_tir = cfg.template == "tir_base_0309"

    # Resume seamlessly if this benchmark already completed cleanly on disk.
    existing = _load_existing_jsonl(out_jsonl)
    if len(existing) >= len(examples):
        run_logger.info(f"[{cfg.run_id}] Reusing completed {out_jsonl.name} ({len(existing)} rows).")
        return _summarize_greedy_records(existing[: len(examples)], bench_name, is_tir)

    done_ids = {str(r["id"]) for r in existing}
    records: list[dict[str, Any]] = list(existing)
    remaining = [ex for ex in examples if ex.id not in done_ids]

    with out_jsonl.open("a" if existing else "w", encoding="utf-8") as fh:
        for b_start in range(0, len(remaining), batch_size):
            chunk = remaining[b_start : b_start + batch_size]
            prompts = [format_prompt(ex.question, cfg.template, tokenizer=tokenizer) for ex in chunk]

            if is_tir:
                outputs = []
                tir_meta = []
                for p in prompts:
                    tr = generate_tir_trajectory(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_text=p,
                        max_new_tokens=cfg.max_completion_length,
                        max_calls=cfg.tir_max_calls,
                        temperature=0.0,
                    )
                    hit_max = len(tr.completion_ids) >= cfg.max_completion_length
                    outputs.append((tr.full_completion_text, len(tr.completion_ids), hit_max))
                    tir_meta.append((tr.tool_calls, tr.tool_errors))
            else:
                outputs = _generate_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    max_new_tokens=cfg.max_completion_length,
                    temperature=0.0,
                )
                tir_meta = [(0, 0)] * len(chunk)

            for ex, prompt, (comp_text, tok_len, hit_max), (t_calls, t_errs) in zip(
                chunk, prompts, outputs, tir_meta
            ):
                # Audit #4 truncation guard: truncated completions (`hit_max=True`) must contain an
                # explicit `\boxed{...}` final answer; completed prose answers retain lenient fallback.
                verdict = grade_math_completion(comp_text, ex.ground_truth, require_box=hit_max)
                strict_correct = bool(verdict.is_correct and verdict.has_box) if verdict.is_correct is not None else None
                err_bucket = classify_error(verdict, hit_max)

                rec = {
                    "id": ex.id,
                    "benchmark": bench_name,
                    "source": ex.source,
                    "tier": ex.tier,
                    "difficulty": ex.difficulty,
                    "perturbation_type": ex.perturbation_type,
                    "pair_id": ex.pair_id,
                    "prompt": prompt,
                    "question": ex.question,
                    "completion": comp_text,
                    "ground_truth": ex.ground_truth,
                    "extracted_answer": verdict.extracted,
                    "has_box": verdict.has_box,
                    "box_count": verdict.box_count,
                    "is_correct": verdict.is_correct,
                    "is_correct_strict_box": strict_correct,
                    "error_category": err_bucket,
                    "completion_tokens": tok_len,
                    "hit_max_tokens": hit_max,
                    "tool_calls": t_calls,
                    "tool_errors": t_errs,
                }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # Stream every evaluation prompt & completion verbatim to run log.
                run_logger.log_generation(
                    phase=f"eval:{bench_name}",
                    step=len(records),
                    example_id=ex.id,
                    prompt=prompt,
                    completion=comp_text,
                    ground_truth=ex.ground_truth,
                    extracted_answer=verdict.extracted,
                    is_correct=verdict.is_correct,
                    reward=1.0 if verdict.is_correct else 0.0,
                )
            fh.flush()

    return _summarize_greedy_records(records, bench_name, is_tir)


def _evaluate_benchmark_pass_at_k(
    model: Any,
    tokenizer: Any,
    cfg: RunConfig,
    bench_name: str,
    examples: list[MathExample],
    out_jsonl: Path,
    n_samples: int = 16,
    temperature: float = 0.6,
    top_p: float = 0.95,
) -> dict[str, Any]:
    """Sample n completions per problem (T=0.6, top_p=0.95) in batched GPU passes with resume."""
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    is_tir = cfg.template == "tir_base_0309"
    ks = [k for k in (1, 4, 8, 16) if k <= n_samples]
    existing = _load_existing_jsonl(out_jsonl)
    done_ids = {str(r["id"]) for r in existing}
    all_rows: list[dict[str, Any]] = list(existing)

    # Batch up to 16 return sequences in one forward pass (~4x faster on 8 GB RTX 5070),
    # stepping down gracefully to 8 on CUDA OOM for longer-context models.
    chunk_cap = min(16, n_samples)

    with out_jsonl.open("a" if existing else "w", encoding="utf-8") as fh:
        for ex in examples:
            if ex.id in done_ids:
                continue
            prompt = format_prompt(ex.question, cfg.template, tokenizer=tokenizer)
            comps: list[str] = []
            hit_max_flags: list[bool] = []
            if is_tir:
                for _ in range(n_samples):
                    tr = generate_tir_trajectory(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_text=prompt,
                        max_new_tokens=cfg.max_completion_length,
                        max_calls=cfg.tir_max_calls,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    comps.append(tr.full_completion_text)
                    hit_max_flags.append(len(tr.completion_ids) >= cfg.max_completion_length)
            else:
                rem = n_samples
                while rem > 0:
                    sub_n = min(chunk_cap, rem)
                    try:
                        out = _generate_batch(
                            model=model,
                            tokenizer=tokenizer,
                            prompts=[prompt],
                            max_new_tokens=cfg.max_completion_length,
                            temperature=temperature,
                            top_p=top_p,
                            num_return_sequences=sub_n,
                        )
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        chunk_cap = max(4, chunk_cap // 2)
                        continue
                    comps.extend(t for t, _, _ in out)
                    hit_max_flags.extend(bool(hm) for _, _, hm in out)
                    rem -= sub_n

            verdicts = [
                grade_math_completion(c, ex.ground_truth, require_box=hm)
                for c, hm in zip(comps, hit_max_flags)
            ]
            if all(v.is_correct is None for v in verdicts):
                continue
            c_correct = sum(1 for v in verdicts if v.is_correct)
            row = {
                "id": ex.id,
                "benchmark": bench_name,
                "ground_truth": ex.ground_truth,
                "n_samples": len(verdicts),
                "n_correct": c_correct,
                "extracted_answers": [v.extracted for v in verdicts],
                "hit_max_flags": hit_max_flags,
                "completions": comps,
            }
            all_rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    pass_sums = {k: 0.0 for k in ks}
    maj8_hits = 0
    avg_hits = 0.0
    n_scorable = 0
    # Aggregate strictly over target_ids from the requested deterministic slice so leftover rows never skew n.
    target_ids = {ex.id for ex in examples}
    seen_ids: set[str] = set()
    for row in all_rows:
        rid = str(row["id"])
        if rid not in target_ids or rid in seen_ids:
            continue
        seen_ids.add(rid)
        n_s = int(row["n_samples"])
        c_ok = int(row["n_correct"])
        if n_s <= 0:
            continue
        n_scorable += 1
        avg_hits += c_ok / n_s
        for k in ks:
            pass_sums[k] += compute_pass_at_k(n_s, c_ok, k)
        comps_row = row.get("completions", [])
        hm_row = row.get("hit_max_flags")
        k_maj = min(8, len(comps_row))
        if comps_row and compute_majority_vote_correct(
            comps_row[:k_maj],
            str(row["ground_truth"]),
            hit_max_flags=hm_row[:k_maj] if isinstance(hm_row, list) else None,
        ):
            maj8_hits += 1

    denom = max(1, n_scorable)
    result = {
        "n_scorable": n_scorable,
        "n_samples": n_samples,
        "avg_at_n": round(avg_hits / denom, 4),
        "maj_at_8": round(maj8_hits / denom, 4),
    }
    for k in ks:
        result[f"pass_at_{k}"] = round(pass_sums[k] / denom, 4)
    return result


def evaluate_run(
    cfg: RunConfig,
    run_logger: RunLogger,
    benchmarks: list[str] | None = None,
    max_samples_per_bench: int | None = None,
    pass_at_k_benchmarks: list[str] | None = None,
    pass_at_k_samples: int = 16,
    pass_at_k_max_problems: int | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run full verifiable evaluation for a trained adapter or untrained base model."""
    start = time.monotonic()
    adapter_dir: Path | None = None
    if cfg.paradigm != "eval_only":
        candidate = checkpoint_dir_for_run(cfg.run_id) / "final"
        if candidate.exists():
            adapter_dir = candidate

    run_logger.info(
        f"Evaluating {cfg.run_id} | model={cfg.model_id} | adapter={adapter_dir} | template={cfg.template}"
    )
    # Merge LoRA weights into base weights for eval (mathematically identical, ~2x faster decoding!).
    model, tokenizer = load_model_and_tokenizer(
        cfg.model_id,
        adapter_path=adapter_dir,
        merge_adapter=(adapter_dir is not None),
        for_training=False,
    )
    model.eval()

    selected = benchmarks or [b for tier in cfg.eval_tiers for b in TIER_BENCHMARKS.get(tier, [])]
    eval_dir = REPO_ROOT / "results" / "evals" / cfg.run_id
    eval_dir.mkdir(parents=True, exist_ok=True)

    bench_results: dict[str, Any] = {}
    for bench_name in selected:
        examples = load_eval_benchmark(bench_name, max_samples=max_samples_per_bench, seed=EVAL_BENCHMARK_SEED)
        run_logger.info(f"[{cfg.run_id}] Greedy Pass@1 on {bench_name} (N={len(examples)})...")
        metrics = _evaluate_benchmark_greedy(
            model=model,
            tokenizer=tokenizer,
            cfg=cfg,
            bench_name=bench_name,
            examples=examples,
            run_logger=run_logger,
            out_jsonl=eval_dir / f"{bench_name}_greedy.jsonl",
            batch_size=batch_size,
        )
        bench_results[bench_name] = metrics
        run_logger.log_metrics(
            step=0,
            metrics={
                f"eval/{bench_name}/pass1": metrics["pass_at_1_greedy"],
                f"eval/{bench_name}/avg_tok": metrics["avg_completion_tokens"],
            },
        )

    # Sampled Pass@k / Maj@8 / Avg@16 evaluation for capability-boundary curves (H3 & Tier C).
    pk_benches = pass_at_k_benchmarks if pass_at_k_benchmarks is not None else ["procmath_ood", "math500", "amc23", "aime24", "aime25"]
    for bench_name in pk_benches:
        if bench_name not in selected:
            continue
        cap = pass_at_k_max_problems if bench_name not in {"amc23", "aime24", "aime25"} else None
        examples = load_eval_benchmark(bench_name, max_samples=cap or max_samples_per_bench, seed=EVAL_BENCHMARK_SEED)
        run_logger.info(
            f"[{cfg.run_id}] Sampled Pass@{pass_at_k_samples} / Maj@8 on {bench_name} (N={len(examples)})..."
        )
        pk_metrics = _evaluate_benchmark_pass_at_k(
            model=model,
            tokenizer=tokenizer,
            cfg=cfg,
            bench_name=bench_name,
            examples=examples,
            out_jsonl=eval_dir / f"{bench_name}_passk.jsonl",
            n_samples=pass_at_k_samples,
        )
        bench_results[bench_name]["sampled"] = pk_metrics

    summary = {
        "run_id": cfg.run_id,
        "run_number": cfg.run_number,
        "stage": cfg.stage,
        "category": cfg.category,
        "paradigm": cfg.paradigm,
        "model_id": cfg.model_id,
        "template": cfg.template,
        "loss_type": cfg.loss_type,
        "reward_mode": cfg.reward_mode,
        "seed": cfg.seed,
        "adapter_path": str(adapter_dir) if adapter_dir else None,
        "wall_seconds": round(time.monotonic() - start, 2),
        "benchmarks": bench_results,
    }
    summary_path = eval_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run_logger.info(f"Saved evaluation summary -> {summary_path}")
    return summary
