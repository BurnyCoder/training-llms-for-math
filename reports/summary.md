# Executive Scientific Summary

**Completed Evaluated Runs:** 2 / 38

## Quantitative Comparison Table (95% Bootstrap CIs)

| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | A | `Qwen/Qwen2.5-Math-1.5B` | `none` / `none` | 42 | 65.3% [57.3, 72.7] | 62.7% [54.7, 70.0] | 76.7% [70.0, 83.3] | 60.7% [52.7, 68.0] | 93.8% | 369 |
| `M1-DRGRPO-QWEN25M-S42` | B | `Qwen/Qwen2.5-Math-1.5B` | `dr_grpo` / `true_math` | 42 | 67.3% [60.0, 74.7] | 74.0% [66.7, 80.7] | 81.3% [74.7, 87.3] | 63.3% [55.3, 70.7] | 87.5% | 480 |

## Figures

- Architecture: `reports/figures/architecture_diagram.png`
- Benchmark Accuracy: `reports/figures/accuracy_comparison.png`
- Pass@k Frontier: `reports/figures/pass_at_k_curves.png`
- Training Dynamics: `reports/figures/training_dynamics.png`
- X/Twitter Summary: `reports/figures/twitter_summary.png`
- NeurIPS Poster: `reports/figures/neurips_poster.png`
