"""Global context: Pre-registered statistical inference utilities (bootstrap CIs, McNemar, Holm).

Local explanation: Implements every statistical test specified in reports/preregistration.md:
- 10,000-resample percentile bootstrap 95% confidence intervals (fixed seed 20261209).
- Exact two-sided McNemar test on paired binary correctness vectors (using scipy.stats.binomtest).
- Holm-Bonferroni step-down family-wise error adjustment across hypothesis families.
- Cohen's h effect size for two proportions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class BootstrapCI:
    """Mean proportion and percentile bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


@dataclass(frozen=True)
class PairedComparison:
    """Complete paired comparison statistics between Run A (treatment) and Run B (reference)."""

    run_a: str
    run_b: str
    benchmark: str
    n_paired: int
    acc_a: float
    acc_b: float
    delta_pp: float
    ci_low_pp: float
    ci_high_pp: float
    discordant_a_only: int
    discordant_b_only: int
    mcnemar_p: float
    cohens_h: float


def cohens_h(p1: float, p2: float) -> float:
    """Compute Cohen's h effect size = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2))."""
    p1_c = min(1.0, max(0.0, p1))
    p2_c = min(1.0, max(0.0, p2))
    return float(2.0 * math.asin(math.sqrt(p1_c)) - 2.0 * math.asin(math.sqrt(p2_c)))


def bootstrap_accuracy_ci(
    outcomes: Sequence[int | bool],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261209,
) -> BootstrapCI:
    """Compute mean accuracy and (1-alpha) percentile bootstrap CI with fixed RNG seed."""
    arr = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapCI(mean=float(arr.mean()), ci_low=lo, ci_high=hi, n=n)


def paired_mcnemar_bootstrap(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
    run_a: str,
    run_b: str,
    benchmark: str,
    n_resamples: int = 10000,
    seed: int = 20261209,
) -> PairedComparison:
    """Compute exact two-sided McNemar p-value and paired bootstrap 95% CI for (acc_a - acc_b)."""
    a = np.asarray([1 if bool(x) else 0 for x in outcomes_a], dtype=np.int32)
    b = np.asarray([1 if bool(x) else 0 for x in outcomes_b], dtype=np.int32)
    if len(a) != len(b):
        raise ValueError(f"Paired outcome length mismatch: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return PairedComparison(run_a, run_b, benchmark, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1.0, 0.0)

    b01 = int(np.sum((a == 1) & (b == 0)))
    b10 = int(np.sum((a == 0) & (b == 1)))
    discordant = b01 + b10
    # Exact binomial test on discordant pairs (two-sided exact McNemar test).
    p_val = 1.0 if discordant == 0 else float(binomtest(k=min(b01, b10), n=discordant, p=0.5).pvalue)

    diffs = (a - b).astype(np.float64) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_deltas = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_deltas, 2.5))
    hi = float(np.percentile(boot_deltas, 97.5))

    acc_a = float(a.mean())
    acc_b = float(b.mean())
    return PairedComparison(
        run_a=run_a,
        run_b=run_b,
        benchmark=benchmark,
        n_paired=n,
        acc_a=round(acc_a, 4),
        acc_b=round(acc_b, 4),
        delta_pp=round((acc_a - acc_b) * 100.0, 2),
        ci_low_pp=round(lo, 2),
        ci_high_pp=round(hi, 2),
        discordant_a_only=b01,
        discordant_b_only=b10,
        mcnemar_p=p_val,
        cohens_h=round(cohens_h(acc_a, acc_b), 4),
    )


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction to a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted
