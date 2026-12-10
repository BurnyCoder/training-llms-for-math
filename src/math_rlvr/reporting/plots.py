"""Global context: Publication-grade matplotlib figures, architecture diagrams, X/Twitter & NeurIPS posters.

Local explanation: Reads immutable JSON/JSONL evaluation and training outputs and renders
colorblind-safe (Okabe-Ito palette), zero-graph-crime (0-anchored axes, explicit 95%
bootstrap error bars) figures under reports/figures/ for README.md, paper.pdf, and site/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive Agg backend so plotting runs headless on Windows and WSL2 alike.
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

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


def plot_training_dynamics(metrics_by_run: dict[str, list[dict[str, Any]]], output_path: Path) -> None:
    """Render 3-panel training telemetry (Reward, Cumulative True Accuracy, Mean Completion Length)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=220)
    titles = ["Training Reward", "Cumulative True Symbolic Accuracy (%)", "Mean Completion Length (Tokens)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Optimizer Step")
        _style_ax(ax)

    plotted = False
    train_runs = [(rid, rows) for rid, rows in metrics_by_run.items() if rid != "SMOKE-00" and not rid.startswith("EVAL-") and rows]
    for idx, (rid, rows) in enumerate(train_runs[:8]):
        steps = [r.get("step", i) for i, r in enumerate(rows)]
        rew_pts = [
            (s, float(v))
            for s, r in zip(steps, rows)
            if (v := r.get("reward", r.get("rewards/verifiable_accuracy_reward/mean", r.get("reward_mean")))) is not None
        ]
        acc_pts = [
            (s, float(r["cum_true_acc"]) * 100.0)
            for s, r in zip(steps, rows)
            if r.get("cum_true_acc") is not None
        ]
        len_pts = [
            (s, float(v))
            for s, r in zip(steps, rows)
            if (v := r.get("completions/mean_length", r.get("completion_length"))) is not None
        ]
        col = OKABE_ITO[idx % len(OKABE_ITO)]

        def _plot_smoothed(ax: plt.Axes, pts: list[tuple[Any, float]], label: str | None = None) -> None:
            xs = [p[0] for p in pts]
            ys = np.array([p[1] for p in pts], dtype=float)
            if len(ys) >= 7:
                ax.plot(xs, ys, color=col, lw=0.8, alpha=0.25)
                win = min(10, len(ys))
                kernel = np.ones(win) / win
                smooth = np.convolve(ys, kernel, mode="valid")
                ax.plot(xs[win - 1 :], smooth, label=label, color=col, lw=2.2)
            else:
                ax.plot(xs, ys, label=label, color=col, lw=2.0)

        if rew_pts:
            _plot_smoothed(axes[0], rew_pts, label=rid)
            plotted = True
        if acc_pts:
            axes[1].plot([p[0] for p in acc_pts], [p[1] for p in acc_pts], label=rid, color=col, lw=2.0)
            plotted = True
        if len_pts:
            _plot_smoothed(axes[2], len_pts, label=rid)
            plotted = True

    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, 105)
    axes[2].set_ylim(bottom=0)
    if plotted:
        axes[0].legend(frameon=False, fontsize=7.5)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "Awaiting Training Telemetry", ha="center", va="center", transform=ax.transAxes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_summary_infographics(
    eval_summaries: list[dict[str, Any]],
    twitter_path: Path,
    poster_path: Path,
) -> None:
    """Generate both the 16:9 X/Twitter single-image summary and NeurIPS conference poster."""
    # Extract top headline numbers strictly from results (never hand-typed!).
    lines: list[str] = []
    for s in eval_summaries[:6]:
        b = s.get("benchmarks", {})
        ood = b.get("procmath_ood", {}).get("pass_at_1_greedy")
        m500 = b.get("math500", {}).get("pass_at_1_greedy")
        g8k = b.get("gsm8k", {}).get("pass_at_1_greedy")
        ood_s = f"{ood*100:.1f}%" if ood is not None else "—"
        m500_s = f"{m500*100:.1f}%" if m500 is not None else "—"
        g8k_s = f"{g8k*100:.1f}%" if g8k is not None else "—"
        lines.append(f"{s['run_id']:<26} | Clean OOD: {ood_s:>6} | GSM8K: {g8k_s:>6} | MATH-500: {m500_s:>6}")
    results_block = "\n".join(lines) if lines else "Pre-results preregistered snapshot —\nrun `math-rlvr build-reports` after Runs 01-37."
    poster_lines: list[str] = []
    for s in eval_summaries[:8]:
        b = s.get("benchmarks", {})
        ood = b.get("procmath_ood", {}).get("pass_at_1_greedy")
        m500 = b.get("math500", {}).get("pass_at_1_greedy")
        ood_s = f"{ood*100:.1f}%" if ood is not None else "—"
        m500_s = f"{m500*100:.1f}%" if m500 is not None else "—"
        poster_lines.append(f"{s['run_id'][:22]:<22} OOD:{ood_s:>5} M500:{m500_s:>5}")
    poster_results_block = "\n".join(poster_lines) if poster_lines else "Pre-results preregistered snapshot.\nAuto-populated via build-reports\nonce Runs 01-37 execute."

    # 1. X/Twitter 16:9 Infographic
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=200)
    fig.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(0.5, 6.65, "Training Small LLMs for Math: Genuine Reasoning vs. Spurious Shortcuts", fontsize=17, fontweight="bold", color="#f8fafc")
    ax.text(0.5, 6.22, "Libor 'Burny' Burian · Hypercurious Lab · Single RTX 5070 8GB · Preregistered Multi-Paradigm Study", fontsize=10.5, color="#94a3b8")

    panels = [
        (0.5, 3.65, 3.7, 2.25, "Question & Controls", "• Does RLVR beat coin-flip\n  (random0.5) & format-only?\n• 8-gram decontamination\n• Cross-family: Qwen vs Llama\n• 0%-leakage 35M scratch LLM", "#172554", "#38bdf8"),
        (4.55, 3.65, 3.7, 2.25, "4 Training Paradigms", "1. Dr. GRPO / DAPO vs GRPO/RFT\n2. SFT Distillation -> Dr. GRPO\n3. Python/SymPy TIR (env_mask=0)\n4. From-Scratch 35M + Abacus", "#14532d", "#34d399"),
        (8.6, 3.65, 3.7, 2.25, "3-Tier Verification", "Tier A: ProcMath-OOD, Counter-\n  factuals, GSM-Sym, GSM-Plus\nTier B: GSM8K, MATH-500\nTier C: AMC23, AIME24/25\n(10k Bootstrap CIs + McNemar)", "#3b0764", "#c084fc"),
    ]
    for x, y, w, h, title, body, fc, ec in panels:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor=fc, edgecolor=ec, lw=1.8))
        ax.text(x + 0.15, y + h - 0.25, title, fontsize=11, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.15, y + h - 0.65, body, fontsize=9.2, color="#e2e8f0", va="top", linespacing=1.4)

    ax.add_patch(mpatches.FancyBboxPatch((0.5, 0.55), 11.8, 2.75, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor="#111827", edgecolor="#475569", lw=1.4))
    ax.text(0.7, 3.05, "Empirical Results Snapshot (Auto-Generated From Raw results/*.json)", fontsize=11, fontweight="bold", color="#fbbf24", va="top")
    ax.text(0.7, 2.60, results_block, fontsize=8.8, family="monospace", color="#f1f5f9", va="top", linespacing=1.45)

    twitter_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(twitter_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. NeurIPS Conference Poster Infographic (24x14 aspect)
    fig, ax = plt.subplots(figsize=(16, 9.5), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    ax.add_patch(mpatches.Rectangle((0, 8.2), 16, 1.3, facecolor="#0f172a"))
    ax.text(0.40, 8.98, "Disentangling Mathematical Reasoning from Contamination, Clipping Bias & Sharpening in Small LLMs", fontsize=13.5, fontweight="bold", color="#ffffff")
    ax.text(0.40, 8.48, "Libor 'Burny' Burian — Hypercurious Lab (burian.lib@gmail.com) · github.com/BurnyCoder/training-llms-for-math", fontsize=10.2, color="#cbd5e1")

    cols = [
        (0.35, 0.4, 4.9, 7.5, "1. Motivation & Hypotheses (H1–H6)", "Recent RLVR studies uncovered three confounders:\n• Vanilla GRPO length & std bias (Dr. GRPO, DAPO)\n• Spurious random0.5 rewards boosting leaked Qwen\n  benchmarks via PPO clipping (Shao et al., 2025)\n• RLVR sharpening Pass@1 without expanding Pass@k\n\nWe pre-register 6 falsifiable hypotheses (H1–H6)\nacross 38 ordered runs on 8GB RTX 5070 hardware,\nseparating genuine OOD reasoning from memorization.", "#eff6ff", "#0072B2"),
        (5.55, 0.4, 4.9, 7.5, "2. Controlled Experimental Matrix", "• Models: Qwen2.5-Math-1.5B, Qwen3-1.7B,\n  Llama-3.2-1B-Instruct, Scratch-Math-35M\n• LoRA Without Regret: all linear Attn+MLP,\n  lr=2e-5 (~10x FullFT), r=16 RLVR / r=64 SFT\n• Active clipping (num_iterations=2) + causal\n  clip-off ablation (num_iterations=1)\n• Track 3 TIR: stop=```output + AST SymPy sandbox\n  with TRL native env_mask=0 on stdout tokens\n• Strict 8-gram decontamination (open-r1/s1)", "#f0fdf4", "#009E73"),
        (10.75, 0.4, 4.9, 7.5, "3. Quantitative Snapshot & Takeaways", f"Auto-populated from raw results/:\n\n{poster_results_block}\n\nStatistical Rigor:\n• 10,000 paired bootstrap 95% CIs\n• Exact two-sided McNemar + Holm\n• 3-seed variance & LoRA rank/LR sweeps\n• Positive & negative results open", "#fffbeb", "#d97706"),
    ]
    for x, y, w, h, title, body, fc, ec in cols:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor=fc, edgecolor=ec, lw=2.0))
        ax.text(x + 0.18, y + h - 0.25, title, fontsize=11.5, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.18, y + h - 0.75, body, fontsize=7.9 if "Quantitative" in title else 8.8, color="#1e293b", va="top", linespacing=1.45, family="monospace" if "Quantitative" in title else "sans-serif")

    poster_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(poster_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
