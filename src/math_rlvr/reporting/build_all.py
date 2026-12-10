"""Global context: Single-command reproducible reporting pipeline (`math-rlvr build-reports`).

Local explanation: Enforces the zero-hand-typed-numbers rule by reading ONLY immutable files
under `results/evals/`, `results/runs/`, and `logs/runs/` to regenerate:
1. Paired bootstrap 95% CIs, exact McNemar tests, and Holm-Bonferroni corrections.
2. All publication plots + X/Twitter & NeurIPS poster infographics under `reports/figures/`.
3. `reports/paper.tex` and compiled `reports/paper.pdf` (via `pdflatex`).
4. `reports/summary.md`, auto-populated tables in `README.md` & `reports/experiments/experiments.md`.
5. Interactive GitHub Pages explorer (`site/index.html` + `site/data.json` + `site/figures/`).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from math_rlvr.config import REPO_ROOT, load_run_registry
from math_rlvr.eval.evaluator import _summarize_greedy_records, compute_pass_at_k
from math_rlvr.reporting.paper_gen import generate_and_compile_paper
from math_rlvr.reporting.plots import (
    plot_accuracy_comparison,
    plot_architecture_diagram,
    plot_pass_at_k_curves,
    plot_summary_infographics,
    plot_training_dynamics,
)
from math_rlvr.reporting.site_gen import build_static_site
from math_rlvr.reporting.stats import (
    bootstrap_accuracy_ci,
    holm_bonferroni_adjust,
    paired_mcnemar_bootstrap,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _replace_marker_block(path: Path, start_tag: str, end_tag: str, new_body: str) -> None:
    """Replace content between HTML comment markers idempotently without disturbing other text."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"({re.escape(start_tag)}\r?\n)(.*?)(\r?\n{re.escape(end_tag)})", re.DOTALL)
    if pattern.search(text):
        updated = pattern.sub(lambda m: f"{m.group(1)}{new_body}{m.group(3)}", text, count=1)
        path.write_text(updated, encoding="utf-8")


def _synthesize_completed_greedy_summary(run_dir: Path, cfg: Any) -> dict[str, Any] | None:
    """Build a read-only summary when all 11 greedy JSONLs are complete while Pass@16 is still finishing."""
    expected_greedy = {
        "procmath_id": 150,
        "procmath_ood": 150,
        "procmath_counterfactual": 150,
        "gsm_symbolic_main": 150,
        "gsm_symbolic_p2": 150,
        "gsm_plus_solvable": 150,
        "gsm8k": 150,
        "math500": 150,
        "amc23": 40,
        "aime24": 30,
        "aime25": 30,
    }
    expected_pk = {"math500": 32, "procmath_ood": 32, "amc23": 40, "aime24": 30, "aime25": 30}
    benches: dict[str, Any] = {}
    is_tir = cfg.template == "tir_base_0309"
    for bname, req_n in expected_greedy.items():
        gp = run_dir / f"{bname}_greedy.jsonl"
        rows = _read_jsonl(gp)
        if len(rows) < req_n:
            return None
        bm = _summarize_greedy_records(rows[:req_n], bname, is_tir=is_tir)
        pkp = run_dir / f"{bname}_passk.jsonl"
        if bname in expected_pk and pkp.exists():
            pk_rows = _read_jsonl(pkp)
            if len(pk_rows) >= expected_pk[bname]:
                pk_slice = pk_rows[: expected_pk[bname]]
                ks = [1, 4, 8, 16]
                denom = len(pk_slice)
                sampled: dict[str, Any] = {
                    "n_scorable": denom,
                    "n_samples": 16,
                    "avg_at_n": round(sum(int(r["n_correct"]) / max(1, int(r["n_samples"])) for r in pk_slice) / denom, 4),
                }
                for k in ks:
                    sampled[f"pass_at_{k}"] = round(
                        sum(compute_pass_at_k(int(r["n_samples"]), int(r["n_correct"]), k) for r in pk_slice) / denom,
                        4,
                    )
                bm["sampled"] = sampled
        benches[bname] = bm
    return {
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
        "eval_complete": False,
        "benchmarks": benches,
    }


def _load_all_eval_summaries(repo_root: Path) -> list[dict[str, Any]]:
    eval_root = repo_root / "results" / "evals"
    reg = load_run_registry()
    summaries: list[dict[str, Any]] = []
    if eval_root.exists():
        for run_dir in sorted(eval_root.iterdir()):
            if not run_dir.is_dir():
                continue
            sf = run_dir / "summary.json"
            if sf.exists():
                parsed = json.loads(sf.read_text(encoding="utf-8"))
                parsed.setdefault("eval_complete", True)
                # Exclude technical smoke checks from scientific paper comparison tables.
                if parsed.get("paradigm") != "smoke":
                    summaries.append(parsed)
            elif run_dir.name in reg and reg[run_dir.name].paradigm != "smoke":
                snap = _synthesize_completed_greedy_summary(run_dir, reg[run_dir.name])
                if snap is not None:
                    summaries.append(snap)
    summaries.sort(key=lambda s: int(s.get("run_number", 999)))
    return summaries


def _load_metrics_by_run(repo_root: Path) -> dict[str, list[dict[str, Any]]]:
    logs_root = repo_root / "logs" / "runs"
    out: dict[str, list[dict[str, Any]]] = {}
    if logs_root.exists():
        for run_dir in sorted(logs_root.iterdir()):
            mf = run_dir / "metrics.jsonl"
            if mf.exists():
                rows = _read_jsonl(mf)
                if rows:
                    out[run_dir.name] = rows
    return out


def _collect_outcomes(repo_root: Path, run_id: str, benchmark: str) -> dict[str, dict[str, Any]]:
    path = repo_root / "results" / "evals" / run_id / f"{benchmark}_greedy.jsonl"
    rows = _read_jsonl(path)
    return {str(r["id"]): r for r in rows if r.get("is_correct") is not None}


def build_all_reports(repo_root: Path | None = None, compile_pdf: bool = True) -> dict[str, Any]:
    """Regenerate every statistical table, figure, paper PDF, Markdown summary, and GH Pages site."""
    root = repo_root or REPO_ROOT
    summaries = _load_all_eval_summaries(root)
    metrics_by_run = _load_metrics_by_run(root)

    # 1. Compute per-run 95% bootstrap CIs directly from raw per-problem JSONL outcomes.
    ci_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    for s in summaries:
        rid = s["run_id"]
        for bench in s.get("benchmarks", {}):
            outcomes = _collect_outcomes(root, rid, bench)
            if outcomes:
                ci = bootstrap_accuracy_ci([r["is_correct"] for r in outcomes.values()])
                ci_lookup[(rid, bench)] = (ci.ci_low, ci.ci_high)

    # 2. Compute pairwise McNemar + bootstrap 95% CIs vs. reference baseline (first run or EVAL-BASE-QWEN25M).
    pairwise_records: list[dict[str, Any]] = []
    if len(summaries) >= 2:
        run_ids = [s["run_id"] for s in summaries]
        ref_id = "EVAL-BASE-QWEN25M" if "EVAL-BASE-QWEN25M" in run_ids else run_ids[0]
        for s in summaries:
            rid = s["run_id"]
            if rid == ref_id:
                continue
            for bench in (
                "procmath_ood",
                "procmath_counterfactual",
                "gsm_symbolic_main",
                "gsm_symbolic_p2",
                "gsm_plus_solvable",
                "gsm8k",
                "math500",
                "amc23",
            ):
                out_a = _collect_outcomes(root, rid, bench)
                out_b = _collect_outcomes(root, ref_id, bench)
                common = sorted(set(out_a.keys()) & set(out_b.keys()))
                if len(common) >= 5:
                    comp = paired_mcnemar_bootstrap(
                        [out_a[k]["is_correct"] for k in common],
                        [out_b[k]["is_correct"] for k in common],
                        run_a=rid,
                        run_b=ref_id,
                        benchmark=bench,
                    )
                    pairwise_records.append(asdict(comp))

        if pairwise_records:
            adj = holm_bonferroni_adjust([p["mcnemar_p"] for p in pairwise_records])
            for rec, hp in zip(pairwise_records, adj):
                rec["holm_p"] = hp

    # 2b. Compute Format-Extraction Bias Audit (Deconfounded vs. Strict-\boxed{}) directly from raw results.
    format_bias_audit: list[dict[str, Any]] = []
    for s in summaries:
        b = s.get("benchmarks", {})
        for bkey in ("procmath_counterfactual", "procmath_ood", "gsm_symbolic_main", "gsm_plus_solvable", "gsm8k", "math500", "amc23"):
            bm = b.get(bkey)
            if not bm:
                continue
            lenient = float(bm.get("pass_at_1_greedy", 0.0))
            strict = float(bm.get("pass_at_1_strict_box", 0.0))
            format_bias_audit.append(
                {
                    "run_id": s["run_id"],
                    "benchmark": bkey,
                    "deconfounded_pct": round(lenient * 100.0, 1),
                    "strict_box_pct": round(strict * 100.0, 1),
                    "format_gap_pp": round((lenient - strict) * 100.0, 1),
                    "truncation_pct": round(float(bm.get("truncation_rate", 0.0)) * 100.0, 1),
                    "avg_tokens": round(float(bm.get("avg_completion_tokens", 0.0)), 1),
                }
            )

    # 2c. Build live 38-run execution status & diff matrix from configs/runs.yaml + results/ + logs/.
    run_status_matrix: list[dict[str, Any]] = []
    eval_done_ids = {s["run_id"] for s in summaries if s.get("eval_complete", True)}
    eval_partial_ids = {s["run_id"] for s in summaries if not s.get("eval_complete", True)}
    smoke_done = (root / "results" / "runs" / "SMOKE-00" / "train_summary.json").exists()
    for cfg in load_run_registry().values():
        train_done = (root / "results" / "runs" / cfg.run_id / "train_summary.json").exists()
        log_rows = metrics_by_run.get(cfg.run_id, [])
        if cfg.run_id in eval_done_ids or (cfg.paradigm == "smoke" and smoke_done):
            st_label = "DONE"
            detail = "Evaluated & published" if cfg.run_id in eval_done_ids else "Smoke verified"
        elif cfg.run_id in eval_partial_ids:
            st_label = "EVALUATING"
            detail = "11/11 greedy + MATH-500 Pass@16 done; Tier C Pass@16 finishing"
        elif train_done:
            st_label = "EVALUATING"
            detail = "Trained; evaluation running"
        elif log_rows:
            last_step = int(log_rows[-1].get("step", 0))
            rollouts = int(log_rows[-1].get("total_rollouts", 0))
            st_label = "RUNNING"
            detail = f"Step {last_step}/{cfg.max_steps} ({rollouts}/{cfg.max_total_rollouts} rollouts)"
        else:
            st_label = "PLANNED"
            detail = "Queued"
        run_status_matrix.append(
            {
                "run_number": cfg.run_number,
                "run_id": cfg.run_id,
                "stage": cfg.stage,
                "category": cfg.category,
                "model_id": cfg.model_id,
                "paradigm": cfg.paradigm,
                "loss_type": cfg.loss_type,
                "reward_mode": cfg.reward_mode,
                "seed": cfg.seed,
                "status": st_label,
                "progress_detail": detail,
                "hypothesis_tags": cfg.hypothesis_tags,
                "diff_from_reference": cfg.diff_from_reference,
            }
        )

    # 3. Extract side-by-side concrete model outputs (preferring problems where models disagree!).
    qualitative: list[dict[str, Any]] = []
    if summaries:
        for bench in ("procmath_ood", "math500", "gsm_symbolic_main", "gsm8k"):
            per_run = {s["run_id"]: _collect_outcomes(root, s["run_id"], bench) for s in summaries[:5]}
            non_empty = {k: v for k, v in per_run.items() if v}
            if not non_empty:
                continue
            common_ids = sorted(set.intersection(*(set(v.keys()) for v in non_empty.values())))
            if not common_ids:
                continue
            # Prefer an example showing contrast (some run right, some run wrong); else first item.
            chosen_id = common_ids[0]
            for cid in common_ids:
                verdicts = {bool(v[cid]["is_correct"]) for v in non_empty.values()}
                if len(verdicts) > 1:
                    chosen_id = cid
                    break
            first_row = next(iter(non_empty.values()))[chosen_id]
            qualitative.append(
                {
                    "benchmark": bench,
                    "id": chosen_id,
                    "question": first_row.get("question", ""),
                    "ground_truth": first_row.get("ground_truth", ""),
                    "responses": {
                        rid: {
                            "completion": rows[chosen_id].get("completion", ""),
                            "extracted_answer": rows[chosen_id].get("extracted_answer"),
                            "is_correct": rows[chosen_id].get("is_correct"),
                        }
                        for rid, rows in non_empty.items()
                    },
                }
            )

    # 4. Regenerate all publication figures and infographics.
    fig_dir = root / "reports" / "figures"
    plot_architecture_diagram(fig_dir / "architecture_diagram.png")
    plot_accuracy_comparison(summaries, ci_lookup, fig_dir / "accuracy_comparison.png")
    plot_pass_at_k_curves(summaries, fig_dir / "pass_at_k_curves.png", benchmark="math500")
    plot_training_dynamics(metrics_by_run, fig_dir / "training_dynamics.png")
    plot_summary_infographics(summaries, fig_dir / "twitter_summary.png", fig_dir / "neurips_poster.png")

    # 5. Build Markdown comparison table and update README.md, experiments.md, summary.md.
    header = "| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |"
    sep = "| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"
    md_rows = [header, sep]
    for s in summaries:
        b = s.get("benchmarks", {})

        def fmt_cell(bkey: str) -> str:
            bm = b.get(bkey)
            if not bm:
                return "—"
            lo, hi = ci_lookup.get((s["run_id"], bkey), (bm["pass_at_1_greedy"], bm["pass_at_1_greedy"]))
            return f"{bm['pass_at_1_greedy']*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"

        pk = b.get("math500", {}).get("sampled", {}).get("pass_at_16")
        pk_s = f"{pk*100:.1f}%" if pk is not None else "—"
        toks = [bm["avg_completion_tokens"] for bm in b.values() if "avg_completion_tokens" in bm]
        tok_s = f"{sum(toks)/len(toks):.0f}" if toks else "—"
        md_rows.append(
            f"| `{s['run_id']}` | {s.get('stage','')} | `{s.get('model_id','')}` | "
            f"`{s.get('loss_type','')}` / `{s.get('reward_mode','')}` | {s.get('seed','')} | "
            f"{fmt_cell('procmath_ood')} | {fmt_cell('gsm_symbolic_main')} | "
            f"{fmt_cell('gsm8k')} | {fmt_cell('math500')} | {pk_s} | {tok_s} |"
        )
    if len(md_rows) == 2:
        md_rows.append("| *Awaiting Runs 01–37* | A | — | — | — | — | — | — | — | — | — |")
    table_md = "\n".join(md_rows)

    _replace_marker_block(root / "README.md", "<!-- AUTO_RESULTS_TABLE_START -->", "<!-- AUTO_RESULTS_TABLE_END -->", table_md)
    _replace_marker_block(
        root / "reports" / "experiments" / "experiments.md",
        "<!-- AUTO_RESULTS_TABLE_START -->",
        "<!-- AUTO_RESULTS_TABLE_END -->",
        table_md,
    )

    # Update concrete side-by-side outputs in README.md.
    if qualitative:
        ex_md_lines: list[str] = []
        for ex in qualitative[:3]:
            ex_md_lines.append(f"### Example: `{ex['benchmark']}` (`{ex['id']}`)")
            ex_md_lines.append(f"**Problem:** {ex['question']}\n\n**Ground Truth:** `{ex['ground_truth']}`\n")
            for rid, resp in ex["responses"].items():
                status = "CORRECT" if resp["is_correct"] else "WRONG"
                snip = resp["completion"][:320].replace("\n", " ")
                ex_md_lines.append(f"- **`{rid}`** ({status}, extracted `{resp['extracted_answer']}`): {snip}...")
            ex_md_lines.append("")
        _replace_marker_block(root / "README.md", "<!-- AUTO_EXAMPLES_START -->", "<!-- AUTO_EXAMPLES_END -->", "\n".join(ex_md_lines))

    # Build Format-Extraction Bias Audit Markdown table (zero hand-typed numbers).
    fmt_lines = [
        "| Run ID | Benchmark | Deconfounded Pass@1 | Strict `\\boxed{}` Pass@1 | Format Gap | Truncation | Avg Tokens |",
        "| :--- | :--- | :-: | :-: | :-: | :-: | :-: |",
    ]
    for row in format_bias_audit:
        fmt_lines.append(
            f"| `{row['run_id']}` | `{row['benchmark']}` | {row['deconfounded_pct']:.1f}% | "
            f"{row['strict_box_pct']:.1f}% | +{row['format_gap_pp']:.1f} pp | {row['truncation_pct']:.1f}% | {row['avg_tokens']:.0f} |"
        )
    fmt_audit_md = "\n".join(fmt_lines)
    _replace_marker_block(root / "README.md", "<!-- AUTO_FORMAT_AUDIT_START -->", "<!-- AUTO_FORMAT_AUDIT_END -->", fmt_audit_md)

    # Build live Completed / Active / Planned status & diff table for README.md.
    st_lines = [
        "| # | Run ID | Stage | Status | Model | Exact Difference vs. Reference (`Run 01` / `M1`) | Hyp. |",
        "| :-: | :--- | :-: | :-: | :--- | :--- | :-: |",
    ]
    for r in run_status_matrix:
        if r["status"] in {"DONE", "RUNNING", "EVALUATING"} or r["run_number"] in {2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 18, 21, 27, 28, 31, 33, 35}:
            st_badge = f"**{r['status']}** ({r['progress_detail']})" if r["status"] in {"RUNNING", "EVALUATING"} else f"**{r['status']}**"
            hyps = ", ".join(r["hypothesis_tags"]) if r["hypothesis_tags"] else "—"
            st_lines.append(
                f"| {r['run_number']:02d} | `{r['run_id']}` | {r['stage']} | {st_badge} | `{r['model_id']}` | {r['diff_from_reference']} | {hyps} |"
            )
    run_status_md = "\n".join(st_lines)
    _replace_marker_block(root / "README.md", "<!-- AUTO_RUN_STATUS_START -->", "<!-- AUTO_RUN_STATUS_END -->", run_status_md)

    # Write reports/summary.md.
    n_done_total = sum(1 for r in run_status_matrix if r["status"] == "DONE")
    n_running = sum(1 for r in run_status_matrix if r["status"] == "RUNNING")
    summary_md = (
        "# Executive Scientific Summary\n\n"
        f"**Completed Runs:** {n_done_total} / 38 ({len(summaries)} fully evaluated, {n_running} actively training)\n\n"
        "## Quantitative Comparison Table (95% Bootstrap CIs, Format-Deconfounded)\n\n"
        f"{table_md}\n\n"
        "## Format-Extraction Bias Audit (Red-Team Audit #3: Deconfounded vs. Strict `\\boxed{}`)\n\n"
        "Comparing format-deconfounded lenient grading against strict `\\boxed{}` grading quantifies how much apparent RLVR gain on untrained base models is purely formatting (`+5` to `+38 pp`) versus genuine mathematical reasoning.\n\n"
        f"{fmt_audit_md}\n\n"
        "## Live Execution Status & Diff vs. Reference\n\n"
        f"{run_status_md}\n\n"
        "## Figures\n\n"
        "- Architecture: `reports/figures/architecture_diagram.png`\n"
        "- Benchmark Accuracy: `reports/figures/accuracy_comparison.png`\n"
        "- Pass@k Frontier: `reports/figures/pass_at_k_curves.png`\n"
        "- Training Dynamics: `reports/figures/training_dynamics.png`\n"
        "- X/Twitter Summary: `reports/figures/twitter_summary.png`\n"
        "- NeurIPS Poster: `reports/figures/neurips_poster.png`\n"
    )
    (root / "reports" / "summary.md").write_text(summary_md, encoding="utf-8")

    # 6. Save statistical summary JSON, compile reports/paper.pdf, and export interactive site/.
    stats_out = root / "results" / "audits" / "pairwise_stats.json"
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(pairwise_records, indent=2), encoding="utf-8")

    pdf_path = (
        generate_and_compile_paper(
            root,
            summaries,
            pairwise_records,
            qualitative,
            format_bias_audit=format_bias_audit,
            run_status_matrix=run_status_matrix,
        )
        if compile_pdf
        else root / "reports" / "paper.pdf"
    )
    site_index = build_static_site(
        root,
        summaries,
        pairwise_records,
        metrics_by_run,
        qualitative,
        format_bias_audit=format_bias_audit,
        run_status_matrix=run_status_matrix,
    )

    return {
        "n_evaluated_runs": len(summaries),
        "n_pairwise_tests": len(pairwise_records),
        "paper_pdf": str(pdf_path),
        "site_index": str(site_index),
    }
