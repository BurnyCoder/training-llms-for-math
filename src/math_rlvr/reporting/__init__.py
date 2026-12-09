"""Global context: Statistical testing, visualization, paper PDF, and GitHub Pages reporting."""

from math_rlvr.reporting.stats import (
    BootstrapCI,
    PairedComparison,
    bootstrap_accuracy_ci,
    cohens_h,
    holm_bonferroni_adjust,
    paired_mcnemar_bootstrap,
)

__all__ = [
    "BootstrapCI",
    "PairedComparison",
    "bootstrap_accuracy_ci",
    "cohens_h",
    "holm_bonferroni_adjust",
    "paired_mcnemar_bootstrap",
]
