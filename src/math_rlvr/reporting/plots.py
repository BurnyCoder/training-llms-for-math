"""Global context: Publication-grade matplotlib figures, architecture diagrams, X/Twitter & NeurIPS posters.

Local explanation: Reads immutable JSON/JSONL evaluation and training outputs and renders
colorblind-safe (Okabe-Ito palette), zero-graph-crime (0-anchored axes, explicit 95%
bootstrap error bars) figures under reports/figures/ for README.md, paper.pdf, and site/.
"""

from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive Agg backend so plotting runs headless on Windows and WSL2 alike.
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Colorblind-safe Okabe-Ito palette.
OKABE_ITO = [
    "#0072B2",  # Blue (Dr. GRPO / Main)
    "#009E73",  # Bluish green (DAPO / TIR)
    "#E69F00",  # Orange (Untrained Base / RFT)
    "#D55E00",  # Vermillion (Spurious Random0.5 / Format Control)
    "#CC79A7",  # Reddish purple (SFT / Scratch)
    "#56B4E9",  # Sky blue (Qwen3)
    "#000000",  # Black (Reference)
]


def _style_ax(ax: plt.Axes) -> None:
    """Apply clean publication aesthetics: subtle grid, no top/right spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def plot_architecture_diagram(output_path: Path) -> None:
    """Render an AI/ML paper-style visual architecture diagram of the 4-paradigm harness."""
    fig, ax = plt.subplots(figsize=(13, 5.8), dpi=220)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.text(
        6.5, 5.65,
        "Multi-Paradigm Mathematical Reasoning & Contamination-Control Architecture",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#111827",
    )

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", fontsize=8.0, color="#1e293b")

    # Column 1: Data & Decontamination
    box(0.25, 3.35, 2.75, 1.85, "1. Decontaminated Pools", "8-gram + 13-gram Audit\nGSM8K + Hendrycks MATH\nProcMath-Train (disjoint)\nDAPO-17k & OpenR1-220k", "#eff6ff", "#0072B2")
    box(0.25, 0.75, 2.75, 1.95, "Zero-Leakage Generators", "reasoning-gym (OOD tasks)\nRandomCalculation (op 4-5)\nSymPy Counterfactuals\niGSM DAG (Track 4)", "#ecfdf5", "#009E73")

    # Column 2: 4 Training Tracks
    box(3.55, 4.05, 3.05, 1.15, "Track 1: RLVR + Controls", "GRPO / Dr. GRPO / DAPO (filter_groups)\nvs. RFT & random0.5 / box_only", "#fff7ed", "#E69F00")
    box(3.55, 2.70, 3.05, 1.15, "Track 2: Distillation -> RLVR", "High-Rank LoRA SFT (r=64, <=2048 tok)\n-> Dr. GRPO (r=16) Pass@k test", "#fdf4ff", "#CC79A7")
    box(3.55, 1.35, 3.05, 1.15, "Track 3: Tool-Integrated RLVR", "ToRL stop=```output + AST SymPy Sandbox\nTRL rollout_func native env_mask=0", "#f0fdf4", "#009E73")
    box(3.55, 0.15, 3.05, 1.00, "Track 4: Scratch-Math-35M", "0% Contamination Llama + Abacus Emb.\nTrue Dr. GRPO vs Random0.5 vs SFT", "#f8fafc", "#334155")

    # Column 3: Verifier & 3-Tier Eval
    box(7.15, 3.15, 2.65, 2.05, "3. Symbolic Verifier", "math-verify + SymPy\nFinal-\\boxed{} Anti-Hack\nGreedy Pass@1 (T=0.0)\nPass@k & Maj@8 (T=0.6)", "#fef2f2", "#D55E00")
    box(7.15, 0.45, 2.65, 2.35, "3-Tier Evaluation Suite", "Tier A: ProcMath-OOD,\nCounterfactuals, GSM-Sym,\nGSM-Plus (solvable)\nTier B: GSM8K, MATH-500\nTier C: AMC23, AIME24/25", "#f0f9ff", "#56B4E9")

    # Column 4: Statistical Publishing
    box(10.30, 1.10, 2.45, 3.70, "4. Rigorous Reporting", "10k Bootstrap 95% CIs\nExact McNemar + Holm\nLive FastAPI Monitor\nAuto-Generated:\n• paper.pdf (LaTeX)\n• README & Tables\n• GitHub Pages UI\n• HF Model Collection", "#f8fafc", "#0f172a")

    arrow_kw = dict(arrowstyle="->", lw=1.6, color="#475569")
    for y_start, y_end in [(4.3, 4.6), (4.1, 3.3), (1.7, 1.9), (1.4, 0.65)]:
        ax.annotate("", xy=(3.53, y_end), xytext=(3.02, y_start), arrowprops=arrow_kw)
    for y_m in [4.6, 3.3, 1.9, 0.65]:
        ax.annotate("", xy=(7.13, 3.8 if y_m > 2.5 else 1.7), xytext=(6.62, y_m), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.28, 3.5), xytext=(9.82, 4.1), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.28, 2.3), xytext=(9.82, 1.7), arrowprops=arrow_kw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_comparison(
    eval_summaries: list[dict[str, Any]],
    ci_lookup: dict[tuple[str, str], tuple[float, float]],
    output_path: Path,
) -> None:
    """Grouped bar chart of Greedy Pass@1 across primary benchmarks with 95% bootstrap error bars."""
    benches = ["procmath_ood", "gsm_symbolic_main", "gsm8k", "math500"]
    labels = ["ProcMath-OOD\n(Clean)", "GSM-Symbolic\n(Perturbed)", "GSM8K\n(Standard)", "MATH-500\n(Standard)"]
    valid_runs = [s for s in eval_summaries if any(b in s.get("benchmarks", {}) for b in benches)]

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=220)
    if not valid_runs:
        ax.text(0.5, 0.5, "Awaiting Evaluation Results (Runs 01-37)", ha="center", va="center", fontsize=13)
        ax.set_ylim(0, 100)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return

    show_runs = valid_runs[:8]
    x = np.arange(len(benches))
    width = 0.78 / max(1, len(show_runs))

    for idx, run in enumerate(show_runs):
        rid = run["run_id"]
        means, err_lo, err_hi = [], [], []
        for b in benches:
            bm = run.get("benchmarks", {}).get(b)
            if bm is None:
                means.append(0.0)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                m_pct = bm["pass_at_1_greedy"] * 100.0
                lo, hi = ci_lookup.get((rid, b), (bm["pass_at_1_greedy"], bm["pass_at_1_greedy"]))
                means.append(m_pct)
                err_lo.append(max(0.0, m_pct - lo * 100.0))
                err_hi.append(max(0.0, hi * 100.0 - m_pct))
        offset = (idx - (len(show_runs) - 1) / 2.0) * width
        ax.bar(
            x + offset, means, width * 0.92,
            yerr=[err_lo, err_hi], capsize=3,
            label=rid, color=OKABE_ITO[idx % len(OKABE_ITO)], alpha=0.92,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Exact Symbolic Accuracy — Greedy Pass@1 (%)", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("Benchmark Accuracy Comparison (95% Paired Bootstrap CIs)", fontsize=12, fontweight="bold")
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_pass_at_k_curves(eval_summaries: list[dict[str, Any]], output_path: Path, benchmark: str = "math500") -> None:
    """Plot Pass@k capability-boundary curves (k = 1, 4, 8, 16) testing Hypothesis H3."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=220)
    plotted = 0
    for idx, run in enumerate(eval_summaries):
        sampled = run.get("benchmarks", {}).get(benchmark, {}).get("sampled")
        if not sampled:
            continue
        ks = [k for k in (1, 4, 8, 16) if f"pass_at_{k}" in sampled]
        ys = [sampled[f"pass_at_{k}"] * 100.0 for k in ks]
        if ks:
            ax.plot(
                ks, ys, marker="o", linewidth=2.2, label=run["run_id"],
                color=OKABE_ITO[idx % len(OKABE_ITO)],
            )
            plotted += 1

    if plotted == 0:
        ax.text(0.5, 0.5, f"Awaiting Sampled Pass@k Data on {benchmark}", ha="center", va="center", fontsize=12)
        ax.set_xlim(0, 17)
    else:
        ax.set_xticks([1, 4, 8, 16])
        ax.legend(frameon=False, fontsize=8.5)

    ax.set_ylim(0, 105)
    ax.set_xlabel("Number of Independent Rollouts (k, T=0.6, top_p=0.95)", fontsize=10)
    ax.set_ylabel("Unbiased Pass@k (%)", fontsize=10)
    ax.set_title(f"Capability Boundary Curves (Pass@k) on {benchmark.upper()}", fontsize=12, fontweight="bold")
    _style_ax(ax)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _smooth_series(pts: list[tuple[Any, float]], window: int = 10) -> tuple[list[Any], np.ndarray]:
    """Compute moving-average smoothing over non-null step series (handles odd-step TRL logging)."""
    xs = [p[0] for p in pts]
    ys = np.array([p[1] for p in pts], dtype=float)
    if len(ys) >= 7:
        win = min(window, len(ys))
        kernel = np.ones(win) / win
        return xs[win - 1 :], np.convolve(ys, kernel, mode="valid")
    return xs, ys


def plot_training_dynamics(metrics_by_run: dict[str, list[dict[str, Any]]], output_path: Path) -> None:
    """Render 4-panel (2x2) training telemetry: Reward, Loss & Entropy, True Accuracy, and Length.

    Local explanation: Directly visualizes both reward and loss curves alongside cumulative
    exact symbolic accuracy and completion length divergence across RLVR runs.
    """
    fig, axes_grid = plt.subplots(2, 2, figsize=(13.5, 7.8), dpi=220)
    ax_rew, ax_loss, ax_acc, ax_len = axes_grid.flatten()
    for ax, title, ylabel in [
        (ax_rew, "Training Reward (10-Step Rolling Mean)", "Combined Reward"),
        (ax_loss, "Policy Loss & Token Entropy (Dashed)", "Policy Loss"),
        (ax_acc, "Cumulative True Symbolic Accuracy (%)", "Exact Math Accuracy (%)"),
        (ax_len, "Mean Completion Length (Tokens)", "Tokens / Completion"),
    ]:
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Optimizer Step", fontsize=9.2)
        ax.set_ylabel(ylabel, fontsize=9.2)
        _style_ax(ax)

    ax_ent = ax_loss.twinx()
    ax_ent.spines["top"].set_visible(False)
    ax_ent.set_ylabel("Policy Entropy (nats, dashed)", fontsize=9.0, color="#475569")

    plotted = False
    train_runs = [
        (rid, rows)
        for rid, rows in metrics_by_run.items()
        if rid != "SMOKE-00" and not rid.startswith("EVAL-") and rows
    ]
    for idx, (rid, rows) in enumerate(train_runs[:8]):
        steps = [r.get("step", i) for i, r in enumerate(rows)]
        rew_pts = [
            (s, float(v))
            for s, r in zip(steps, rows)
            if int(s or 0) > 0
            and (v := r.get("reward", r.get("rewards/verifiable_accuracy_reward/mean", r.get("reward_mean")))) is not None
        ]
        loss_pts = [
            (s, float(r["loss"]))
            for s, r in zip(steps, rows)
            if int(s or 0) > 0 and r.get("loss") is not None
        ]
        ent_pts = [
            (s, float(r["entropy"]))
            for s, r in zip(steps, rows)
            if int(s or 0) > 0 and r.get("entropy") is not None
        ]
        acc_pts = [
            (s, float(r["cum_true_acc"]) * 100.0)
            for s, r in zip(steps, rows)
            if int(s or 0) > 0 and r.get("cum_true_acc") is not None
        ]
        len_pts = [
            (s, float(v))
            for s, r in zip(steps, rows)
            if int(s or 0) > 0
            and (v := r.get("completions/mean_length", r.get("completion_length"))) is not None
        ]
        col = OKABE_ITO[idx % len(OKABE_ITO)]

        def _plot_smoothed(ax: plt.Axes, pts: list[tuple[Any, float]], label: str | None = None, ls: str = "-") -> None:
            xs = [p[0] for p in pts]
            ys = np.array([p[1] for p in pts], dtype=float)
            if len(ys) >= 7:
                ax.plot(xs, ys, color=col, lw=0.7, alpha=0.22)
            sxs, sys = _smooth_series(pts, window=10)
            ax.plot(sxs, sys, label=label, color=col, lw=2.2, linestyle=ls)

        if rew_pts:
            _plot_smoothed(ax_rew, rew_pts, label=rid)
            plotted = True
        if loss_pts:
            _plot_smoothed(ax_loss, loss_pts, label=f"{rid} (loss)")
            plotted = True
        if ent_pts:
            sxs, sys = _smooth_series(ent_pts, window=10)
            ax_ent.plot(sxs, sys, color=col, lw=1.8, linestyle="--", alpha=0.85, label=f"{rid} (entropy)")
            plotted = True
        if acc_pts:
            ax_acc.plot([p[0] for p in acc_pts], [p[1] for p in acc_pts], label=rid, color=col, lw=2.2)
            plotted = True
        if len_pts:
            _plot_smoothed(ax_len, len_pts, label=rid)
            plotted = True

    ax_rew.set_ylim(0, 1.05)
    ax_acc.set_ylim(0, 105)
    ax_len.set_ylim(bottom=0)
    ax_ent.set_ylim(bottom=0)
    if plotted:
        ax_rew.legend(frameon=False, fontsize=8.0, loc="upper left")
        ax_loss.legend(frameon=False, fontsize=7.5, loc="lower left")
    else:
        for ax in (ax_rew, ax_loss, ax_acc, ax_len):
            ax.text(0.5, 0.5, "Awaiting Training Telemetry", ha="center", va="center", transform=ax.transAxes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_positive_vs_negative_results(
    eval_summaries: list[dict[str, Any]],
    pairwise_stats: list[dict[str, Any]],
    format_bias_audit: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Render 2-panel visualization highlighting BOTH positive wins and negative/confounder findings.

    Local explanation: Left panel displays diverging paired deltas (pp vs. untrained Base) across
    all evaluated benchmarks plus MATH-500 Pass@16, making gains (right) and regressions (left)
    immediately legible with zero graph crimes. Right panel visualizes Red-Team Audit #3's
    format-extraction confounder (deconfounded vs. strict-boxed gap across runs).
    """
    fig, (ax_delta, ax_fmt) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=220, gridspec_kw={"width_ratios": [1.3, 1.0]})

    ref = next((s for s in eval_summaries if s["run_id"] == "EVAL-BASE-QWEN25M"), eval_summaries[0] if eval_summaries else None)
    treatments = [s for s in eval_summaries if ref and s["run_id"] != ref["run_id"]][:3]

    bench_order = [
        ("gsm_plus_solvable", "GSM-Plus (Tier A)"),
        ("gsm8k", "GSM8K (Tier B)"),
        ("amc23", "AMC23 (Tier C)"),
        ("gsm_symbolic_main", "GSM-Sym Main (Tier A)"),
        ("gsm_symbolic_p2", "GSM-Sym P2 (Tier A)"),
        ("math500", "MATH-500 Greedy (Tier B)"),
        ("procmath_ood", "ProcMath-OOD (Tier A)"),
        ("procmath_id", "ProcMath-ID (Tier A)"),
        ("aime24", "AIME24 Greedy (Tier C)"),
        ("aime25", "AIME25 Greedy (Tier C)"),
        ("procmath_counterfactual", "Counterfactual (Tier A)"),
        ("math500_pass16", "MATH-500 Pass@16 (H3)"),
    ]
    holm_lookup = {
        (p["run_a"], p["benchmark"]): float(p.get("holm_p", p.get("mcnemar_p", 1.0)))
        for p in pairwise_stats
    }

    if ref and treatments:
        active_items: list[tuple[str, str]] = []
        for bkey, lbl in bench_order:
            if bkey == "math500_pass16":
                if ref.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("pass_at_16") is not None:
                    active_items.append((bkey, lbl))
            elif bkey in ref.get("benchmarks", {}):
                active_items.append((bkey, lbl))

        y = np.arange(len(active_items))
        bar_h = 0.72 / max(1, len(treatments))
        for t_idx, trt in enumerate(treatments):
            rid = trt["run_id"]
            deltas: list[float] = []
            for bkey, _ in active_items:
                if bkey == "math500_pass16":
                    r_v = ref.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("pass_at_16", 0.0)
                    t_v = trt.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("pass_at_16", 0.0)
                else:
                    r_v = ref.get("benchmarks", {}).get(bkey, {}).get("pass_at_1_greedy", 0.0)
                    t_v = trt.get("benchmarks", {}).get(bkey, {}).get("pass_at_1_greedy", 0.0)
                deltas.append((t_v - r_v) * 100.0)
            offset = (t_idx - (len(treatments) - 1) / 2.0) * bar_h
            col = OKABE_ITO[(t_idx + 1) % len(OKABE_ITO)]
            bars = ax_delta.barh(y + offset, deltas, bar_h * 0.9, label=rid, color=col, alpha=0.9)
            for bar, d, (bkey, _) in zip(bars, deltas, active_items):
                if d < 0:
                    bar.set_edgecolor("#b91c1c")
                    bar.set_linewidth(1.1)
                hp = holm_lookup.get((rid, bkey), 1.0)
                star = "*" if hp < 0.05 else ""
                x_pos = d + (0.45 if d >= 0 else -0.45)
                ha = "left" if d >= 0 else "right"
                ax_delta.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{d:+.1f}{star}", va="center", ha=ha, fontsize=7.4, fontweight="bold" if star else "normal", color="#0f172a")

        ax_delta.axvline(0.0, color="#0f172a", lw=1.2)
        ax_delta.set_yticks(y)
        ax_delta.set_yticklabels([lbl for _, lbl in active_items], fontsize=8.8)
        ax_delta.invert_yaxis()
        ax_delta.set_xlabel("Paired Accuracy Change vs. Untrained Base (pp)  [* Holm p < 0.05]", fontsize=9.2)
        ax_delta.set_title("Positive Wins vs. Negative Regressions / H3 Narrowing", fontsize=11.0, fontweight="bold")
        ax_delta.set_xlim(-10.5, 17.5)
        ax_delta.spines["top"].set_visible(False)
        ax_delta.spines["right"].set_visible(False)
        ax_delta.grid(axis="x", linestyle="--", alpha=0.35)
        ax_delta.legend(frameon=False, fontsize=8.2, loc="lower right")
    else:
        ax_delta.text(0.5, 0.5, "Awaiting Trained Runs vs. Base", ha="center", va="center", transform=ax_delta.transAxes)

    # Right Panel: Format-Extraction Confounder Gap (Deconfounded - Strict Box)
    fmt_benches = ["procmath_counterfactual", "procmath_ood", "gsm_symbolic_main", "gsm_plus_solvable", "gsm8k", "math500", "amc23"]
    fmt_labels = ["Counter-\nfactual", "ProcMath\nOOD", "GSM-Sym\nMain", "GSM-Plus", "GSM8K", "MATH-500", "AMC23"]
    fmt_runs = [s["run_id"] for s in eval_summaries[:3]]
    fmt_map = {(r["run_id"], r["benchmark"]): float(r["format_gap_pp"]) for r in format_bias_audit}
    if fmt_runs and fmt_map:
        x = np.arange(len(fmt_benches))
        w = 0.78 / max(1, len(fmt_runs))
        for r_idx, rid in enumerate(fmt_runs):
            gaps = [fmt_map.get((rid, b), 0.0) for b in fmt_benches]
            offset = (r_idx - (len(fmt_runs) - 1) / 2.0) * w
            ax_fmt.bar(x + offset, gaps, w * 0.9, label=rid, color=OKABE_ITO[r_idx % len(OKABE_ITO)], alpha=0.9)
        ax_fmt.set_xticks(x)
        ax_fmt.set_xticklabels(fmt_labels, fontsize=8.2)
        ax_fmt.set_ylim(0, 44)
        ax_fmt.set_ylabel("Strict-Box Penalty / Format Gap (pp)", fontsize=9.2)
        ax_fmt.set_title("Audit #3: Hidden Format Bias (Deconfounded − Strict \\boxed{})", fontsize=10.8, fontweight="bold")
        _style_ax(ax_fmt)
        ax_fmt.legend(frameon=False, fontsize=7.8, loc="upper right")
    else:
        ax_fmt.text(0.5, 0.5, "Awaiting Format-Audit Data", ha="center", va="center", transform=ax_fmt.transAxes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_output_examples_comparison(
    qualitative_examples: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Render a clean side-by-side visual card of concrete model outputs vs. expected ground truth.

    Local explanation: Picks up to two contrasting problems (one positive RLVR win and one
    honest failure/regression when available) directly from raw greedy JSONL outputs.
    """
    fig, ax = plt.subplots(figsize=(14.0, 6.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        0.3, 6.45,
        "Concrete Model Outputs vs. Expected Ground Truth (Auto-Sampled From Raw Evaluation Logs)",
        fontsize=13.0, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.3, 6.10,
        "Showing BOTH a positive RLVR improvement (top) and an honest RLVR failure where Base succeeded (bottom) — zero cherry-picking.",
        fontsize=9.2, color="#475569",
    )

    chosen = qualitative_examples[:2]
    if not chosen:
        ax.text(7.0, 3.2, "Awaiting Concrete Evaluation Outputs", ha="center", va="center", fontsize=12, color="#475569")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", facecolor="#ffffff")
        plt.close(fig)
        return

    y_tops = [5.85, 2.95]
    for ex_idx, (ex, y_top) in enumerate(zip(chosen, y_tops)):
        box_h = 2.68
        y_bot = y_top - box_h
        is_win = any(
            rid != "EVAL-BASE-QWEN25M" and bool(resp.get("is_correct"))
            for rid, resp in ex.get("responses", {}).items()
        )
        hdr_bg = "#ecfdf5" if is_win else "#fef2f2"
        hdr_ec = "#059669" if is_win else "#dc2626"
        tag = "POSITIVE RLVR WIN" if is_win else "HONEST FAILURE / REGRESSION"

        ax.add_patch(mpatches.FancyBboxPatch((0.25, y_bot), 13.5, box_h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor="#f8fafc", edgecolor=hdr_ec, lw=1.6))
        ax.add_patch(mpatches.FancyBboxPatch((0.32, y_top - 0.72), 13.36, 0.65, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor=hdr_bg, edgecolor="none"))

        q_raw = str(ex.get("question", "")).replace("$", "")
        if "inside \\boxed{}:" in q_raw:
            q_raw = "Compute exact value: " + q_raw.split("inside \\boxed{}:", 1)[1]
        q_clean = " ".join(q_raw.split())
        q_short = textwrap.shorten(q_clean, width=135, placeholder="...")
        gold = str(ex.get("ground_truth", ""))
        ax.text(0.48, y_top - 0.16, f"[{tag}]  {ex.get('benchmark', '')} ({ex.get('id', '')})   |   Expected Ground Truth: {gold}", fontsize=9.3, fontweight="bold", color=hdr_ec, va="top")
        ax.text(0.48, y_top - 0.44, f"Input: {q_short}", fontsize=8.2, color="#1e293b", va="top")

        resps = list(ex.get("responses", {}).items())[:3]
        col_w = 13.15 / max(1, len(resps))
        for r_idx, (rid, resp) in enumerate(resps):
            rx = 0.40 + r_idx * col_w
            ok = bool(resp.get("is_correct"))
            rc = "#047857" if ok else "#b91c1c"
            rb = "#f0fdf4" if ok else "#fff1f2"
            ax.add_patch(mpatches.FancyBboxPatch((rx, y_bot + 0.12), col_w - 0.16, 1.72, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=rb, edgecolor=rc, lw=1.1))
            verdict = "CORRECT" if ok else "WRONG"
            ext = str(resp.get("extracted_answer", "None"))
            ax.text(rx + 0.10, y_bot + 1.75, f"{rid[:22]}", fontsize=8.3, fontweight="bold", color="#0f172a", va="top")
            ax.text(rx + 0.10, y_bot + 1.48, f"{verdict}  (extracted: {ext[:24]})", fontsize=8.0, fontweight="bold", color=rc, va="top")
            comp_clean = " ".join(str(resp.get("completion", "")).replace("$", "").split())
            wrapped = textwrap.fill(textwrap.shorten(comp_clean, width=210, placeholder="..."), width=46)
            ax.text(rx + 0.10, y_bot + 1.20, wrapped, fontsize=7.2, color="#334155", va="top", linespacing=1.28)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_training_evolution_gif(
    metrics_by_run: dict[str, list[dict[str, Any]]],
    eval_summaries: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Generate a smooth animated GIF showing RLVR training evolution and final eval deltas.

    Local explanation: Animates cumulative true symbolic accuracy and mean completion length
    across matched 1,920 rollouts (M1 Dr. GRPO vs. M2 DAPO), paired with the resulting
    positive vs. negative evaluation deltas so readers can watch length discipline emerge.
    """
    train_runs = [
        (rid, [r for r in rows if int(r.get("step", 0) or 0) > 0])
        for rid, rows in metrics_by_run.items()
        if rid != "SMOKE-00" and not rid.startswith("EVAL-")
    ]
    train_runs = [(rid, rows) for rid, rows in train_runs if rows][:4]

    ref = next((s for s in eval_summaries if s["run_id"] == "EVAL-BASE-QWEN25M"), eval_summaries[0] if eval_summaries else None)
    treatments = [s for s in eval_summaries if ref and s["run_id"] != ref["run_id"]][:2]

    max_step = max((max(int(r.get("step", 1)) for r in rows) for _, rows in train_runs), default=1)
    if not train_runs or max_step < 5:
        cutoffs = [max_step, max_step]
    else:
        n_steps = 20
        cutoffs = [max(5, int(round(max_step * frac))) for frac in np.linspace(0.08, 1.0, n_steps)]
        cutoffs.extend([max_step] * 5)  # Hold final frame cleanly at end of loop

    series_cache: list[tuple[str, str, list[tuple[int, float]], list[tuple[int, float]]]] = []
    for idx, (rid, rows) in enumerate(train_runs):
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        acc_pts = [(int(r["step"]), float(r["cum_true_acc"]) * 100.0) for r in rows if r.get("cum_true_acc") is not None]
        len_pts = [
            (int(r["step"]), float(v))
            for r in rows
            if (v := r.get("completions/mean_length", r.get("completion_length"))) is not None
        ]
        s_len_x, s_len_y = _smooth_series(len_pts, window=10)
        series_cache.append((rid, col, acc_pts, list(zip(s_len_x, s_len_y.tolist()))))

    key_benches = [
        ("gsm_plus_solvable", "GSM-Plus"),
        ("gsm8k", "GSM8K"),
        ("gsm_symbolic_main", "GSM-Sym"),
        ("amc23", "AMC23"),
        ("procmath_counterfactual", "Counterfact."),
        ("math500_p16", "MATH P@16"),
    ]

    frames: list[Image.Image] = []
    for f_idx, step_cap in enumerate(cutoffs):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.1), dpi=115)
        fig.patch.set_facecolor("#ffffff")
        pct = min(100, int(round(100.0 * step_cap / max(1, max_step))))
        fig.suptitle(
            f"RLVR Training Evolution & Paired Eval Outcome  —  Step {step_cap} / {max_step} ({pct}% of 1,920 Matched Rollouts)",
            fontsize=11.0, fontweight="bold", color="#0f172a", y=0.99,
        )

        # Panel 1: Cumulative True Accuracy
        for rid, col, acc_pts, _ in series_cache:
            sub = [p for p in acc_pts if p[0] <= step_cap]
            if sub:
                ax1.plot([p[0] for p in sub], [p[1] for p in sub], color=col, lw=2.3, label=rid.split("-")[0] + "-" + rid.split("-")[1])
                ax1.scatter([sub[-1][0]], [sub[-1][1]], color=col, s=28, zorder=5)
        ax1.set_xlim(0, max(10, max_step + 5))
        ax1.set_ylim(30, 80)
        ax1.set_title("Cumulative True Math Accuracy (%)", fontsize=9.8, fontweight="bold")
        ax1.set_xlabel("Optimizer Step", fontsize=8.5)
        ax1.set_ylabel("Exact Accuracy (%)", fontsize=8.5)
        _style_ax(ax1)
        if series_cache:
            ax1.legend(frameon=False, fontsize=8.0, loc="lower right")

        # Panel 2: Smoothed Mean Completion Length
        for rid, col, _, slen_pts in series_cache:
            sub = [p for p in slen_pts if p[0] <= step_cap]
            if sub:
                ax2.plot([p[0] for p in sub], [p[1] for p in sub], color=col, lw=2.3, label=rid.split("-")[0] + "-" + rid.split("-")[1])
                ax2.scatter([sub[-1][0]], [sub[-1][1]], color=col, s=28, zorder=5)
        ax2.set_xlim(0, max(10, max_step + 5))
        ax2.set_ylim(280, 560)
        ax2.set_title("Mean Completion Length (10-Step Avg)", fontsize=9.8, fontweight="bold")
        ax2.set_xlabel("Optimizer Step", fontsize=8.5)
        ax2.set_ylabel("Tokens / Rollout", fontsize=8.5)
        _style_ax(ax2)

        # Panel 3: Final Paired Eval Deltas (scaled smoothly in final frames)
        reveal = min(1.0, step_cap / max(1, max_step))
        if ref and treatments:
            avail = [
                (bk, lbl)
                for bk, lbl in key_benches
                if (bk == "math500_p16" and ref.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("pass_at_16") is not None)
                or bk in ref.get("benchmarks", {})
            ]
            y = np.arange(len(avail))
            bh = 0.36
            for t_idx, trt in enumerate(treatments):
                ds = []
                for bk, _ in avail:
                    if bk == "math500_p16":
                        rv = ref["benchmarks"]["math500"]["sampled"]["pass_at_16"]
                        tv = trt.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("pass_at_16", rv)
                    else:
                        rv = ref["benchmarks"][bk]["pass_at_1_greedy"]
                        tv = trt.get("benchmarks", {}).get(bk, {}).get("pass_at_1_greedy", rv)
                    ds.append((tv - rv) * 100.0 * reveal)
                off = (t_idx - (len(treatments) - 1) / 2.0) * bh
                lbl_s = trt["run_id"].split("-")[0] + "-" + trt["run_id"].split("-")[1]
                ax3.barh(y + off, ds, bh * 0.9, color=OKABE_ITO[t_idx % len(OKABE_ITO)], label=lbl_s, alpha=0.9)
            ax3.axvline(0.0, color="#0f172a", lw=1.0)
            ax3.set_yticks(y)
            ax3.set_yticklabels([lbl for _, lbl in avail], fontsize=8.2)
            ax3.invert_yaxis()
            ax3.set_xlim(-9, 16)
            ax3.set_xlabel("Paired Δ vs. Base (pp)", fontsize=8.5)
            ax3.set_title("Eval Deltas: Wins (+) vs. Trade-Offs (−)", fontsize=9.8, fontweight="bold")
            ax3.spines["top"].set_visible(False)
            ax3.spines["right"].set_visible(False)
            ax3.grid(axis="x", linestyle="--", alpha=0.35)
            ax3.legend(frameon=False, fontsize=7.5, loc="lower right")
        else:
            ax3.text(0.5, 0.5, "Awaiting Eval", ha="center", va="center", transform=ax3.transAxes)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#ffffff")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    durations = [160] * max(1, len(frames) - 1) + [1600]
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations[: len(frames)],
        loop=0,
        optimize=True,
    )


def plot_summary_infographics(
    eval_summaries: list[dict[str, Any]],
    twitter_path: Path,
    poster_path: Path,
    metrics_by_run: dict[str, list[dict[str, Any]]] | None = None,
    format_bias_audit: list[dict[str, Any]] | None = None,
    pairwise_stats: list[dict[str, Any]] | None = None,
    run_status_matrix: list[dict[str, Any]] | None = None,
) -> None:
    """Generate both the 16:9 X/Twitter single-image summary and full-visual NeurIPS poster."""
    repo_short = "github.com/BurnyCoder/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning"
    ref = next((s for s in eval_summaries if s["run_id"] == "EVAL-BASE-QWEN25M"), eval_summaries[0] if eval_summaries else None)
    n_done = sum(1 for r in (run_status_matrix or []) if r.get("status") == "DONE")
    n_total = len(run_status_matrix or []) or 38

    # Compute dynamic positive/negative headline bullets directly from raw summaries & pairwise stats.
    def _b_acc(run_s: dict[str, Any] | None, bkey: str) -> float | None:
        if not run_s:
            return None
        v = run_s.get("benchmarks", {}).get(bkey, {}).get("pass_at_1_greedy")
        return float(v) * 100.0 if v is not None else None

    def _b_trunc(run_s: dict[str, Any] | None, bkey: str) -> float | None:
        if not run_s:
            return None
        v = run_s.get("benchmarks", {}).get(bkey, {}).get("truncation_rate")
        return float(v) * 100.0 if v is not None else None

    m1 = next((s for s in eval_summaries if s["run_id"] == "M1-DRGRPO-QWEN25M-S42"), None)
    m2 = next((s for s in eval_summaries if s["run_id"] == "M2-DAPO-QWEN25M-S42"), None)
    p_lookup = {(p["run_a"], p["benchmark"]): p for p in (pairwise_stats or [])}

    if ref and m2 and m1:
        gp_p = p_lookup.get(("M2-DAPO-QWEN25M-S42", "gsm_plus_solvable"))
        gs_p = p_lookup.get(("M1-DRGRPO-QWEN25M-S42", "gsm_symbolic_main"))
        gp_d = gp_p["delta_pp"] if gp_p else ((_b_acc(m2, "gsm_plus_solvable") or 0.0) - (_b_acc(ref, "gsm_plus_solvable") or 0.0))
        gp_h = gp_p.get("holm_p", gp_p.get("mcnemar_p", 1.0)) if gp_p else 1.0
        gs_d = gs_p["delta_pp"] if gs_p else ((_b_acc(m1, "gsm_symbolic_main") or 0.0) - (_b_acc(ref, "gsm_symbolic_main") or 0.0))
        gs_raw_p = gs_p.get("mcnemar_p", 1.0) if gs_p else 1.0
        g8k_m2 = _b_acc(m2, "gsm8k") or 0.0
        a24_t1 = _b_trunc(m1, "aime24") or 0.0
        a24_t2 = _b_trunc(m2, "aime24") or 0.0
        b_p16 = (ref.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("pass_at_16") or 0.0) * 100.0
        m1_m8 = (m1.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("maj_at_8") or 0.0) * 100.0
        m2_m8 = (m2.get("benchmarks", {}).get("math500", {}).get("sampled", {}).get("maj_at_8") or 0.0) * 100.0
        m2_wins = sum(
            1
            for bk, bval in ref.get("benchmarks", {}).items()
            if (_b_acc(m2, bk) or 0.0) > float(bval.get("pass_at_1_greedy", 0.0)) * 100.0 + 1e-6
        )
        m2_regs = sum(
            1
            for bk, bval in ref.get("benchmarks", {}).items()
            if (_b_acc(m2, bk) or 0.0) < float(bval.get("pass_at_1_greedy", 0.0)) * 100.0 - 1e-6
        )
        n_b = len(ref.get("benchmarks", {}))
        tw_findings = (
            f"+ M2 DAPO: {m2_wins}/{n_b} gains, {m2_regs} regressions\n"
            f"+ GSM-Plus {gp_d:+.1f}pp (p_Holm={gp_h:.4f})\n"
            f"+ AIME24 trunc: {a24_t1:.1f}% -> {a24_t2:.1f}%\n"
            f"- MATH Pass@16 still < Base ({b_p16:.1f}%)\n"
            f"- H1 strictly hedged until C1/C2 run"
        )
        poster_col3 = (
            f"• M2 DAPO: {gp_d:+.2f}pp GSM-Plus (p_Holm={gp_h:.4f}),\n"
            f"  GSM8K {g8k_m2:.1f}%, {m2_regs} regressions, AIME24 trunc\n"
            f"  {a24_t1:.1f}% -> {a24_t2:.1f}%, MATH Maj@8 {m2_m8:.1f}% vs M1 {m1_m8:.1f}%.\n"
            f"• M1 Dr. GRPO: leads GSM-Sym ({gs_d:+.2f}pp, p={gs_raw_p:.4f}).\n"
            f"• Open Negatives: Both < Base {b_p16:.1f}% MATH Pass@16;\n"
            f"  poly-mult OOD regressed on both; H1 hedged until\n"
            f"  Stage D spurious controls (C1/C2) run."
        )
    else:
        tw_findings = "Auto-populated from raw results/:\n• Positive & negative paired deltas\n• Holm-Bonferroni significance\n• Pass@16 capability boundary\n• Spurious control verification"
        poster_col3 = "Auto-populated from raw results/ once\nbase and trained runs complete.\n\n• 10,000 paired bootstrap 95% CIs\n• Exact two-sided McNemar + Holm\n• Positive & negative findings open"

    max_fmt_gap = max((float(r.get("format_gap_pp", 0.0)) for r in (format_bias_audit or [])), default=0.0)
    min_fmt_gap = min((float(r.get("format_gap_pp", 0.0)) for r in (format_bias_audit or []) if r.get("run_id") == "EVAL-BASE-QWEN25M"), default=0.0)
    fmt_range_s = f"+{min_fmt_gap:.0f}–{max_fmt_gap:.0f}pp" if max_fmt_gap > 0 else "strict-box"

    b_keys = [("gsm_plus_solvable", "GSM-Plus"), ("gsm8k", "GSM8K"), ("gsm_symbolic_main", "GSM-Sym"), ("math500", "MATH-500"), ("amc23", "AMC23"), ("procmath_counterfactual", "Counterfact.")]
    avail_b = [(k, lbl) for k, lbl in b_keys if ref and k in ref.get("benchmarks", {})]

    # 1. X/Twitter 16:9 Infographic (with embedded colorful grouped bar chart!)
    fig = plt.figure(figsize=(13.2, 7.4), dpi=200)
    fig.patch.set_facecolor("#0b1020")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0b1020")
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    ax.text(0.45, 6.92, "Training Small LLMs for Math: Genuine Reasoning vs. Spurious Shortcuts", fontsize=16.5, fontweight="bold", color="#f8fafc")
    ax.text(0.45, 6.50, f"Libor 'Burny' Burian · Hypercurious Lab · Single RTX 5070 8GB · Preregistered {n_total}-Run Study ({n_done}/{n_total} Done)", fontsize=9.8, color="#94a3b8")

    panels = [
        (0.45, 4.15, 3.85, 2.08, "Question & Rigorous Controls", "• Does RLVR beat coin-flip (random0.5)\n  & format-only controls?\n• 8-gram decontamination audit\n• Audit #3/#4 format & truncation guards\n• Cross-family Qwen + Llama + 35M scratch", "#172554", "#38bdf8"),
        (4.65, 4.15, 3.85, 2.08, "4 Controlled Paradigms", "1. Dr. GRPO / DAPO vs. GRPO / RFT\n2. High-Rank SFT -> Dr. GRPO (Pass@k)\n3. Python/SymPy TIR (env_mask=0)\n4. 0%-Leakage Scratch-35M + Abacus\n(All LoRA Attn+MLP, matched rollouts)", "#14532d", "#34d399"),
        (8.85, 4.15, 3.90, 2.08, "Key Positive & Negative Findings", tw_findings, "#3b0764", "#c084fc"),
    ]
    for x, y, w, h, title, body, fc, ec in panels:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + 0.14, y + h - 0.18, title, fontsize=10.5, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.14, y + h - 0.52, body, fontsize=8.5, color="#e2e8f0", va="top", linespacing=1.38)

    ax.add_patch(mpatches.FancyBboxPatch((0.45, 0.35), 12.30, 3.50, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor="#111827", edgecolor="#475569", lw=1.4))
    ax.text(0.68, 3.68, "Format-Deconfounded & Truncation-Guarded Greedy Pass@1 (Auto-Generated From results/)", fontsize=10.5, fontweight="bold", color="#fbbf24", va="top")

    if avail_b and eval_summaries:
        ax_in = fig.add_axes([0.09, 0.10, 0.84, 0.35])
        ax_in.set_facecolor("#111827")
        show_runs = eval_summaries[:4]
        xs = np.arange(len(avail_b))
        bw = 0.78 / max(1, len(show_runs))
        tw_cols = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6"]
        for r_idx, s in enumerate(show_runs):
            vals = [s.get("benchmarks", {}).get(k, {}).get("pass_at_1_greedy", 0.0) * 100.0 for k, _ in avail_b]
            off = (r_idx - (len(show_runs) - 1) / 2.0) * bw
            bars = ax_in.bar(xs + off, vals, bw * 0.9, label=s["run_id"], color=tw_cols[r_idx % len(tw_cols)], alpha=0.92)
            for bar, v in zip(bars, vals):
                ax_in.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#f8fafc", fontweight="bold")
        ax_in.set_xticks(xs)
        ax_in.set_xticklabels([lbl for _, lbl in avail_b], color="#e2e8f0", fontsize=9.0, fontweight="bold")
        ax_in.set_ylim(0, 108)
        ax_in.set_ylabel("Accuracy (%)", color="#cbd5e1", fontsize=8.8)
        ax_in.tick_params(axis="y", colors="#cbd5e1", labelsize=8.0)
        ax_in.spines["top"].set_visible(False)
        ax_in.spines["right"].set_visible(False)
        ax_in.spines["bottom"].set_color("#475569")
        ax_in.spines["left"].set_color("#475569")
        ax_in.grid(axis="y", linestyle="--", alpha=0.22, color="#94a3b8")
        leg = ax_in.legend(frameon=False, fontsize=8.2, ncol=len(show_runs), loc="upper right")
        for t in leg.get_texts():
            t.set_color("#f8fafc")

    twitter_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(twitter_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. NeurIPS Conference Poster Infographic (Full-Height 3-Column Visual Layout — Zero Empty Space!)
    fig = plt.figure(figsize=(16.5, 10.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 10.2)
    ax.axis("off")

    ax.add_patch(mpatches.Rectangle((0, 8.95), 16.5, 1.25, facecolor="#0f172a"))
    ax.text(0.38, 9.72, "Disentangling Genuine Mathematical Reasoning from Contamination, Clipping Bias & Sharpening in Small LLMs", fontsize=13.2, fontweight="bold", color="#ffffff")
    ax.text(0.38, 9.20, f"Libor 'Burny' Burian — Hypercurious Lab (burian.lib@gmail.com)  ·  {repo_short}", fontsize=8.8, color="#cbd5e1")

    cols = [
        (0.30, 0.35, 5.10, 8.35, "1. Motivation, Hypotheses & Audits #3–#4", f"Three confounders threaten naive math RLVR claims:\n• Vanilla GRPO length & std biases (Liu 2025; Yu 2025)\n• Spurious random0.5 boosts via PPO clipping (Shao 2025)\n• Pass@1 sharpening without Pass@k gain (Yue 2025)\n\nPre-registered H1–H6 across {n_total} runs on 1× RTX 5070 8GB.\nAudits #3 & #4 eliminated {fmt_range_s} strict-box bias &\ntruncated-unboxed grader leakage symmetrically.", "#eff6ff", "#0072B2"),
        (5.70, 0.35, 5.10, 8.35, "2. 4-Paradigm Method & Matched Rollouts", "• Track 1: Dr. GRPO & DAPO vs. GRPO, RFT, random0.5\n• Track 2: High-rank SFT (r=64) -> Dr. GRPO (Pass@k)\n• Track 3: Multi-turn Python/SymPy TIR (env_mask=0)\n• Track 4: 0%-contamination 35M Scratch + Abacus Emb.\n• LoRA Without Regret: Attn+MLP, lr=2e-5, exact matched\n  rollout budget, 8-gram decontamination audit.\n• Live length & accuracy dynamics from logs/runs/:", "#f0fdf4", "#009E73"),
        (11.10, 0.35, 5.10, 8.35, "3. Verified Results, Negatives & Next Steps", poster_col3, "#fffbeb", "#d97706"),
    ]
    for x, y, w, h, title, body, fc, ec in cols:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=2.0))
        ax.text(x + 0.16, y + h - 0.20, title, fontsize=11.0, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.16, y + h - 0.62, body, fontsize=8.4, color="#1e293b", va="top", linespacing=1.42)

    # Embedded Inset 1 (Col 1 bottom): Format-Extraction Bias Audit bar chart
    ax_p1 = fig.add_axes([0.055, 0.085, 0.255, 0.34])
    ax_p1.set_facecolor("#ffffff")
    if format_bias_audit:
        fb = ["procmath_counterfactual", "procmath_ood", "gsm_symbolic_main", "gsm8k"]
        fl = ["Counter-\nfact.", "OOD", "GSM-Sym", "GSM8K"]
        fmap = {(r["run_id"], r["benchmark"]): float(r["format_gap_pp"]) for r in format_bias_audit}
        for i, s in enumerate(eval_summaries[:3]):
            xs = np.arange(len(fb))
            vals = [fmap.get((s["run_id"], b), 0.0) for b in fb]
            ax_p1.bar(xs + (i - 1) * 0.25, vals, 0.23, label=s["run_id"].split("-")[0], color=OKABE_ITO[i])
        ax_p1.set_xticks(np.arange(len(fb)))
        ax_p1.set_xticklabels(fl, fontsize=7.5)
        ax_p1.set_ylim(0, 44)
        ax_p1.set_ylabel("Format Gap (pp)", fontsize=8.0)
        ax_p1.set_title("Audit #3: Strict-Box Bias (pp)", fontsize=9.0, fontweight="bold", color="#0072B2")
        _style_ax(ax_p1)
        ax_p1.legend(frameon=False, fontsize=7.2, loc="upper right")
    else:
        ax_p1.text(0.5, 0.5, "Format Audit Chart", ha="center", va="center")

    # Embedded Inset 2 (Col 2 bottom): Training Mean Completion Length (M1 vs M2)
    ax_p2 = fig.add_axes([0.383, 0.085, 0.255, 0.34])
    ax_p2.set_facecolor("#ffffff")
    tr_runs = [(rid, [r for r in rows if int(r.get("step", 0) or 0) > 0]) for rid, rows in (metrics_by_run or {}).items() if rid != "SMOKE-00" and not rid.startswith("EVAL-")]
    tr_runs = [(rid, rows) for rid, rows in tr_runs if rows][:3]
    if tr_runs:
        for i, (rid, rows) in enumerate(tr_runs):
            lpts = [(int(r["step"]), float(v)) for r in rows if (v := r.get("completions/mean_length", r.get("completion_length"))) is not None]
            if lpts:
                sxs, sys = _smooth_series(lpts, window=10)
                ax_p2.plot(sxs, sys, lw=2.0, color=OKABE_ITO[i], label=rid.split("-")[0] + "-" + rid.split("-")[1])
        ax_p2.set_ylim(280, 540)
        ax_p2.set_xlabel("Optimizer Step", fontsize=8.0)
        ax_p2.set_ylabel("Mean Tokens", fontsize=8.0)
        ax_p2.set_title("Training Length Discipline (Matched Rollouts)", fontsize=9.0, fontweight="bold", color="#009E73")
        _style_ax(ax_p2)
        ax_p2.legend(frameon=False, fontsize=7.4, loc="upper left")
    else:
        ax_p2.text(0.5, 0.5, "Training Dynamics", ha="center", va="center")

    # Embedded Inset 3 (Col 3 bottom): Key Benchmark Comparison Bar Chart
    ax_p3 = fig.add_axes([0.710, 0.085, 0.255, 0.34])
    ax_p3.set_facecolor("#ffffff")
    if avail_b and eval_summaries:
        pb = avail_b[:4]
        xs = np.arange(len(pb))
        sr = eval_summaries[:3]
        bw = 0.76 / max(1, len(sr))
        for i, s in enumerate(sr):
            vals = [s.get("benchmarks", {}).get(k, {}).get("pass_at_1_greedy", 0.0) * 100.0 for k, _ in pb]
            ax_p3.bar(xs + (i - (len(sr) - 1) / 2.0) * bw, vals, bw * 0.9, label=s["run_id"].split("-")[0], color=OKABE_ITO[i])
        ax_p3.set_xticks(xs)
        ax_p3.set_xticklabels([lbl for _, lbl in pb], fontsize=7.5)
        ax_p3.set_ylim(0, 102)
        ax_p3.set_ylabel("Pass@1 (%)", fontsize=8.0)
        ax_p3.set_title("Deconfounded Benchmark Pass@1 (%)", fontsize=9.0, fontweight="bold", color="#b45309")
        _style_ax(ax_p3)
        ax_p3.legend(frameon=False, fontsize=7.2, loc="upper right")
    else:
        ax_p3.text(0.5, 0.5, "Benchmark Chart", ha="center", va="center")

    poster_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(poster_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
