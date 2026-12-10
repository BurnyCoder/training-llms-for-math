# Experiment Report: `Run 07 — M2-DAPO-QWEN25M-S42`

**Date:** 2026-12-10  
**Stage / Category:** Stage C — Second Main Method (`DAPO`, Single Seed `42`)  
**Model & Adapter:** `Qwen/Qwen2.5-Math-1.5B` + All-Linear LoRA (`r=16, alpha=32`, no `lm_head`)  
**Published HF Weights:** [`BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42) (Collection: [`BurnyCoder/training-llms-for-math`](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167))  
**Raw Results:** [`train_summary.json`](../../../results/runs/M2-DAPO-QWEN25M-S42/train_summary.json) | [`summary.json`](../../../results/evals/M2-DAPO-QWEN25M-S42/summary.json)  
**Independent Red-Team Audit:** [`review-04-m2-results.md`](../../reviews/review-04-m2-results.md)

---

## 1. Methodology & Exact Difference vs. `Run 06 (M1-DRGRPO-QWEN25M-S42)`

- **Algorithm (`DAPO`, Yu et al. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)):** Built on upstream `huggingface/trl` (`loss_type="dapo"` token-level active-token normalization, `scale_rewards="group"`, asymmetric Clip-Higher `epsilon=0.2, epsilon_high=0.28`, `beta=0.0`, `mask_truncated_completions=True`) + DAPO soft linear overlong length shaping over `[768, 1024]` tokens (`overlong_buffer_len=256`, Eq. 13) + `DAPOFilterGRPOTrainer` (`filter_groups=True`).
- **Matched Variables vs. `M1`:** Identical base model (`Qwen/Qwen2.5-Math-1.5B`), identical `Mix-Train` 8-gram decontaminated pool (`2,105 / 16,973` overlapping rows removed, [`leakage_mix_train.json`](../../../results/audits/leakage_mix_train.json)), identical all-linear LoRA (`r=16, alpha=32`, `lr=2e-5`, cosine `5%` warmup, `paged_adamw_8bit`), identical `seed=42`, identical `num_iterations=2`, and **exact matched `1,920` total rollouts** (`237` optimizer steps, `generation_batch_size=16`, `num_generations=4`, `4h 31m` training on single RTX 5070 Laptop 8 GB, peak PyTorch VRAM `3,802.2 MiB`, `55–69 °C`).
- **Causal Attribution Caveat (Red-Team Audit #4):** Because `generation_batch_size=16` groups 4 prompts per batch and soft overlong shaping creates non-zero reward variance whenever any rollout exceeds `768` tokens, our batch-level `filter_groups` check fired only **`1 / 120` generation batches** (`filtered_silent_groups=1`), even though per-prompt math-accuracy silence was `40.62%` (matching `M1`'s `40.83%`). Consequently, `M2`'s empirical differences from `M1` stem from **token-level DAPO loss + group advantage scaling + Clip-Higher (`0.28`) + truncated-completion masking + soft overlong shaping**, rather than dynamic prompt resampling.

---

## 2. Training Dynamics Comparison (`M2-DAPO` vs. `M1-Dr. GRPO`, Exact `1,920` Rollouts)

| Step Window | `M1` Math Acc | **`M2` Math Acc** | `M2` Overlong Pen. | `M1` Mean Len | **`M2` Mean Len** | `M1` Entropy | **`M2` Entropy** | `M1` PPO Hi-Clip | **`M2` PPO Hi-Clip** | `M1` Grad Norm | `M2` Grad Norm |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Steps 1–40 | 53.1% | 49.4% | `-0.114` | 383.0 | 390.5 | 0.432 | 0.417 | 0.009% | 0.000% | 0.0088 | 0.0619 |
| Steps 41–80 | 55.6% | 51.2% | `-0.121` | 420.3 | **393.9** | 0.384 | 0.334 | 0.009% | 0.001% | 0.0111 | 0.0560 |
| Steps 81–120 | 56.2% | **57.8%** | `-0.108` | 461.1 | **425.1** | 0.310 | 0.278 | 0.005% | 0.001% | 0.0086 | 0.0490 |
| Steps 121–160 | 66.6% | **67.2%** | `-0.090` | 443.5 | **389.3** | 0.255 | 0.249 | 0.009% | 0.003% | 0.0094 | 0.0582 |
| Steps 161–200 | 65.6% | 63.4% | `-0.099` | 445.2 | **414.5** | 0.230 | 0.234 | 0.005% | 0.002% | 0.0081 | 0.0464 |
| Steps 201–end | 64.4% | 63.8% | `-0.142` | 479.6 | **440.0** | 0.231 | 0.225 | 0.013% | 0.002% | 0.0102 | 0.0496 |
| **Total / Final** | **60.78% cum.** | **60.83% cum.** | — | **990,354 tok** | **930,424 tok (`-60k`)** | **0.231 (last 40)** | **0.225 (last 40)** | — | **~5× lower** | **~0.009** | **~0.054** |

- **Key Mechanistic Takeaways:**
  1. **Genuine Token Discipline:** `M1`'s mean training length drifted steadily upward (`383 → 480` tok, `+97` tok), whereas `M2`'s soft overlong shaping kept length ~`40` tokens shorter in late training and saved **`59,930` total training tokens** (`930,424` vs. `990,354`) at identical cumulative math accuracy (`60.83%` vs. `60.78%`).
  2. **Entropy & Clip-Higher Reality Check:** Upper PPO clipping dropped ~5× (`0.000–0.003%` vs. `0.005–0.013%`), while final-40-step mean policy entropy was **virtually identical** (`0.225` vs. `0.231` — correcting an earlier single-step snapshot noise of `0.323` at Step 237).
  3. **Gradient Scale:** `M2`'s `~5.5×` larger pre-Adam `grad_norm` (`~0.054` vs. `~0.009`) matches analytical expectations: `dapo` normalizes by actual active tokens (~`410`) rather than fixed `max_completion_length` (`1024`), and `scale_rewards="group"` divides by group std (~`0.4`).

---

## 3. Final Audit #4 Paired Evaluation Results (`M2` vs. `Base` AND `M2` vs. `M1`)

*All scores use identical format-deconfounded + truncation-guarded grading (`require_box=hit_max`, Audit #3 & #4), exact 1:1 matched problems (`EVAL_BENCHMARK_SEED = 42`), 10,000-resample paired percentile bootstrap 95% CIs, and exact two-sided McNemar tests with 11-benchmark Holm-Bonferroni correction.*

### Greedy `Pass@1` Across All 11 Benchmarks (`N = 1,300` Total Problems)

| Tier | Benchmark | $N$ | Base | `M1` (Dr. GRPO) | **`M2` (DAPO)** | **`M2 − Base` [95% CI]** | McNemar $p$ ($p_{\text{Holm}}$) | **`M2 − M1`** ($p$) | Mean Len (`Base/M1/M2`) | Trunc. (`Base/M1/M2`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **A** | `procmath_id` | 150 | 88.7% | 90.0% | **90.0%** | `+1.33 pp` `[-2.67, +5.33]` | `0.727` (`1.00`) | `0.00 pp` (`1.00`) | `134 / 209 / 182` | `0.0 / 0.7 / 0.7%` |
| **A** | `procmath_ood` | 150 | 65.3% | 67.3% | **68.0%** | `+2.67 pp` `[-2.67, +8.00]` | `0.481` (`1.00`) | `+0.67 pp` (`1.00`) | `255 / 292 / 292` | `3.3 / 2.7 / 2.0%` |
| **A** | `procmath_counterfactual` | 150 | **92.7%** | 88.0% | **92.7%** | `0.00 pp` `[-4.67, +4.67]` | `1.000` (`1.00`) | **`+4.67 pp`** (`0.092`) | `182 / 308 / 295` | `0.7 / 1.3 / 3.3%` |
| **A** | `gsm_symbolic_main` | 150 | 62.7% | **74.0%** | 68.7% | `+6.00 pp` `[+0.00, +12.67]` | `0.093` (`0.84`) | `-5.33 pp` (`0.134`) | `225 / 333 / 291` | `2.0 / 0.0 / 0.7%` |
| **A** | `gsm_symbolic_p2` | 150 | 37.3% | **44.0%** | 43.3% | `+6.00 pp` `[-0.67, +12.67]` | `0.122` (`0.98`) | `-0.67 pp` (`1.00`) | `382 / 518 / 467` | `0.7 / 0.7 / 0.7%` |
| **A** | **`gsm_plus_solvable`** | 150 | 65.3% | 70.7% | **74.7%** | **`+9.33 pp`** `[+4.00, +14.67]` | **`0.0013` (`0.0144`)** | `+4.00 pp` (`0.210`) | `283 / 368 / 328` | `0.0 / 2.0 / 0.0%` |
| **B** | **`gsm8k`** | 150 | 76.7% | 81.3% | **84.0%** | **`+7.33 pp`** `[+2.00, +12.67]` | **`0.0127`** (`0.13`) | `+2.67 pp` (`0.289`) | `251 / 319 / 298` | `1.3 / 1.3 / 0.0%` |
| **B** | `math500` | 150 | 60.7% | 63.3% | **64.0%** | `+3.33 pp` `[-2.00, +9.33]` | `0.359` (`1.00`) | `+0.67 pp` (`1.00`) | `445 / 580 / 531` | `8.0 / 14.0 / 10.0%` |
| **C** | `amc23` | 40 | 27.5% | **40.0%** | **40.0%** | `+12.50 pp` `[-2.50, +27.50]` | `0.227` (`1.00`) | `0.00 pp` (`1.00`) | `518 / 721 / 667` | `10.0 / 27.5 / 22.5%` |
| **C** | `aime24` | 30 | 3.3% | **6.7%** | **6.7%** | `+3.33 pp` `[-6.67, +16.67]` | `1.000` (`1.00`) | `0.00 pp` (`1.00`) | `678 / 793 / 749` | `20.0 / 43.3 / 23.3%` |
| **C** | `aime25` | 30 | 0.0% | 0.0% | **3.3%** | `+3.33 pp` `[+0.00, +10.00]` | `1.000` (`1.00`) | `+3.33 pp` (`1.00`) | `702 / 839 / 827` | `30.0 / 46.7 / 46.7%` |
| **All** | **Pooled 1,300 (Exploratory)** | 1300 | 64.31% | 68.15% | **69.00%** | **`+4.69 pp`** `[+2.85, +6.62]` | **`1.25e-6`** | `+0.85 pp` (`0.367`) | **`369 / 480 / 448`** | — |

### Sampled Capability-Boundary Curves ($T=0.6, top_p=0.95, n=16$, Audit #4 Truncation-Guarded)

| Benchmark | $N$ | Base `Pass@1` | `M1` `Pass@1` | **`M2` `Pass@1`** | Base `Maj@8` | `M1` `Maj@8` | **`M2` `Maj@8`** | Base `Pass@16` | `M1` `Pass@16` | **`M2` `Pass@16`** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `math500` | 32 | 56.0% | 56.8% | **58.8%** | 75.0% | 68.8% | **78.1%** | **93.8%** | 87.5% | **90.6%** |
| `procmath_ood` | 32 | 61.5% | 68.4% | **69.5%** | **81.2%** | **81.2%** | 78.1% | 90.6% | **93.8%** | **93.8%** |
| `amc23` | 40 | 26.6% | **34.4%** | 32.8% | 45.0% | 52.5% | **55.0%** | 75.0% | **82.5%** | 77.5% |
| `aime24` | 30 | 3.3% | **7.5%** | 6.0% | 6.7% | **13.3%** | **13.3%** | 20.0% | **26.7%** | 23.3% |
| `aime25` | 30 | 1.9% | **4.2%** | 3.1% | 3.3% | **6.7%** | **6.7%** | **23.3%** | 20.0% | **23.3%** |

### `ProcMath-OOD` Per-Family Diagnostic Breakdown (`N = 150`)

| Unseen Procedural Family | $N$ | Base | `M1` | **`M2`** | `M2 − Base` |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `reasoning_gym:lcm` | 22 | 86.4% | **100.0%** | **100.0%** | **`+13.6 pp`** |
| `reasoning_gym:polynomial_equations` | 22 | 59.1% | 68.2% | **72.7%** | **`+13.6 pp`** |
| `reasoning_gym:prime_factorization` | 22 | 90.9% | 90.9% | **95.5%** | `+4.5 pp` |
| `random_calculation` | 40 | 57.5% | **62.5%** | 60.0% | `+2.5 pp` |
| `reasoning_gym:gcd` *(neg.)* | 22 | **81.8%** | 77.3% | 77.3% | `-4.5 pp` |
| `reasoning_gym:polynomial_multiplication` *(neg.)* | 22 | **22.7%** | 9.1% | 9.1% | **`-13.6 pp`** |

---

## 4. Scientific Interpretation (Positive & Negative Findings)

1. **Positive — First Holm-Significant Individual Win & Zero Regressions:** `M2-DAPO` improved on `10 / 11` benchmarks (and tied Base on `procmath_counterfactual` `92.7%` with exact `base=92%, swap=90%, noop=96%`), delivering our study's first individual benchmark surviving 11-benchmark Holm-Bonferroni correction: **`gsm_plus_solvable` `+9.33 pp`** (`p = 0.0013`, **`p_Holm = 0.0144`**), plus `gsm8k` (`+7.33 pp`, `p = 0.0127`) and our first clean greedy `AIME25` solve (`aime25_5`, exact derivation `504`, `hit_max=False`).
2. **Positive — Strong Support for Hypothesis H2 Efficiency & Sampling Quality:** Compared directly against `M1 (Dr. GRPO)` at exact `1,920` matched rollouts, `M2 (DAPO)` used `60k` fewer training tokens (`930k` vs. `990k`), produced shorter completions on **all 11 benchmarks** (`-32` avg tokens overall), nearly halved `AIME24` truncation (`43.3% → 23.3%`), erased `M1`'s `-4.67 pp` regression on `procmath_counterfactual` (`88.0% → 92.7%`), beat `M1` on **`MATH-500 Maj@8` by `+9.4 pp`** (`78.1%` vs. `68.8%`, `+3.1 pp` above Base), and cut `M1`'s `MATH-500 Pass@16` narrowing in half (`90.6%` vs. `87.5%`) while preserving Base's `AIME25 Pass@16` (`23.3%`). *(Final H2 verdict still awaits `B1 Vanilla GRPO` in Stage E.)*
3. **Negative / Trade-Off Results (Openly Reported):**
   - **No statistically significant aggregate greedy gap over `M1`:** Pooled across 1,300 greedy problems, `M2 vs. M1` is `+0.85 pp` (`69.00%` vs. `68.15%`, $p = 0.367$), and `M2` lagged `M1` by `-5.33 pp` on `gsm_symbolic_main` (`68.7%` vs. `74.0%`), `-3.1 pp` on `procmath_ood Maj@8` (`78.1%` vs. `81.2%`), and `-5.0 pp` on `amc23 Pass@16` (`77.5%` vs. `82.5%`).
   - **Reproducible OOD Blind Spot:** Both `M1` and `M2` regressed identically **`-13.6 pp`** on unseen `polynomial_multiplication` (`22.7% → 9.1%`) and `-4.5 pp` on `gcd`, proving pure-text RLVR on `Mix-Train` struggles on unseen symbolic expansion algorithms regardless of `Dr. GRPO` vs. `DAPO` (motivating Track 3 Python/SymPy TIR).
   - **Zero-KL `Pass@16` Narrowing Persists:** Even with Clip-Higher (`0.28`), `M2`'s `MATH-500 Pass@16` (`90.6%`) remains `-3.1 pp` below Base (`93.8%`), replicating Yue et al. ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)).
   - **AIME25 Bottleneck & Pending H1 Controls:** `AIME25` greedy truncation remains `46.7%` with hallucinated ` ```output ` blocks, and **H1 remains strictly hedged** until Stage D spurious controls (`C1 random0.5`, `C2 box_only_format`) run next session.
