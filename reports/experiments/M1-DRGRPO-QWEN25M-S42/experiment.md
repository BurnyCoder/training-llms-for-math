# Experiment Report: `Run 06 — M1-DRGRPO-QWEN25M-S42`

**Date:** 2026-12-10  
**Stage / Category:** Stage B — First Main Method (12-Hour Milestone, Single Seed `42`)  
**Model & Adapter:** `Qwen/Qwen2.5-Math-1.5B` + All-Linear LoRA (`r=16, alpha=32`, no `lm_head`)  
**Published HF Weights:** [`BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42) (Collection: [`BurnyCoder/training-llms-for-math`](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167))  
**Raw Results:** [`train_summary.json`](../../../results/runs/M1-DRGRPO-QWEN25M-S42/train_summary.json) | [`summary.json`](../../../results/evals/M1-DRGRPO-QWEN25M-S42/summary.json)

---

## 1. Methodology & Hyperparameter Justification

- **Algorithm (`Dr. GRPO`, Liu et al. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)):** `loss_type="dr_grpo"` (constant sequence-length denominator removing vanilla GRPO's length bias), `scale_rewards="none"` (unbiased `r - mean(r)` advantage removing group-std difficulty distortion), `beta=0.0`, `epsilon=0.2`, `num_iterations=2` (active PPO clipping matching `ruixin31/Spurious_Rewards` and `ToRL`).
- **LoRA & Optimizer (*LoRA Without Regret*, [Schulman 2025](https://thinkingmachines.ai/blog/lora/)):** `bf16` LoRA `r=16, alpha=32` targeting all 7 linear Attention + MLP projections (`q/k/v/o/gate/up/down`, excluding `lm_head`), `lr=2e-5` (~10× FullFT LR), cosine schedule (`5%` warmup), `paged_adamw_8bit`, gradient checkpointing (`use_cache=False` backward, `generation_kwargs={"use_cache": True}` during rollouts).
- **Decontaminated Data & Exact Matched Budget:** `Mix-Train` (`GSM8K train` + `Hendrycks MATH train` + `ProcMath-Train`), pruned by word-level 8-gram decontamination (`2,105 / 16,973` rows removed, [`leakage_mix_train.json`](../../../results/audits/leakage_mix_train.json)). Trained for **exact `1,920` rollouts** (`239` optimizer steps, `generation_batch_size=16`, `num_generations=4`, `4h 27m` on single RTX 5070 Laptop 8 GB, peak PyTorch VRAM `3,802.3 MiB`, `55–69 °C`).

---

## 2. Training Dynamics

- Rolling strict verifiable reward (`require_box=True` + `math-verify`/SymPy) climbed smoothly from **`53.1%`** (`Steps 1–40`) → **`55.6%`** (`41–80`) → **`56.2%`** (`81–120`) → **`66.6%`** (`121–160`) → **`65.6%`** (`161–200`) → **`64.2%`** (`201–239`), with `60.8%` cumulative true accuracy across all `1,920` rollouts.
- Policy token entropy sharpened smoothly from **`0.432 → 0.222`** with zero collapse; `grad_norm` stayed finite and stable (`0.0080–0.0117`); mean completion length increased moderately (`383 → 462` tok) without exploding.

---

## 3. Paired Evaluation Results vs. Untrained Base (`Run 01`) — Deconfounded & Strict-Box

*All paired comparisons use exact 1:1 matched problems (`EVAL_BENCHMARK_SEED = 42`), 10,000-resample paired percentile bootstrap 95% CIs, and two-sided exact McNemar tests (with 11-benchmark Holm-Bonferroni correction).*

### Greedy `Pass@1` (Deconfounded vs. Strict `\boxed{}`)

| Tier | Benchmark | $N$ | Base (Deconf.) | **`M1` (Deconf.)** | **True Paired $\Delta$ [95% CI]** | Exact McNemar $p$ | Cohen's $h$ | Strict `\boxed{}` $\Delta$ | Mean Tokens |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **A** | **`gsm_symbolic_main`** | 150 | 62.7% | **74.0%** | **`+11.33 pp`** `[+3.98, +19.33]` | **`0.0076`** | `+0.244` | `+27.4 pp` | `225 → 333` |
| **A** | `gsm_symbolic_p2` | 150 | 37.3% | **44.0%** | `+6.67 pp` `[-1.33, +14.67]` | `0.143` | `+0.136` | `+11.3 pp` | `382 → 518` |
| **A** | `gsm_plus_solvable` | 150 | 65.3% | **70.7%** | `+5.33 pp` `[-1.33, +12.00]` | `0.185` | `+0.114` | `+17.4 pp` | `283 → 368` |
| **A** | `procmath_ood` | 150 | 65.3% | **67.3%** | `+2.00 pp` `[-2.67, +7.33]` | `0.607` | `+0.042` | `+12.0 pp` | `255 → 292` |
| **A** | `procmath_id` | 150 | 88.7% | **90.0%** | `+1.33 pp` `[-2.00, +4.67]` | `0.688` | `+0.043` | `+4.0 pp` | `134 → 209` |
| **A** | **`procmath_counterfactual`** *(neg.)* | 150 | **92.7%** | 88.0% | **`-4.67 pp`** `[-9.33, +0.00]` | `0.092` | `-0.159` | `+33.3 pp` *(artifact!)* | `182 → 308` |
| **B** | `gsm8k` | 150 | 76.7% | **81.3%** | `+4.67 pp` `[-1.33, +10.67]` | `0.189` | `+0.115` | `+14.0 pp` | `251 → 319` |
| **B** | `math500` | 150 | 60.7% | **63.3%** | `+2.67 pp` `[-4.00, +9.33]` | `0.572` | `+0.055` | `+8.6 pp` | `445 → 580` |
| **C** | **`amc23`** | 40 | 27.5% | **40.0%** | `+12.50 pp` `[-2.50, +27.50]` | `0.227` | `+0.265` | `+17.5 pp` | `518 → 721` |
| **C** | `aime24` | 30 | 3.3% | **6.7%** | `+3.33 pp` `[-6.67, +13.33]` | `1.000` | `+0.155` | `+3.3 pp` | `678 → 793` |
| **C** | `aime25` | 30 | 0.0% | 0.0% | `0.00 pp` `[0.00, 0.00]` | `1.000` | `0.000` | `0.0 pp` | `702 → 839` |

### Sampled Capability-Boundary Curves ($T=0.6, top_p=0.95, n=16$)

| Benchmark | $N$ | Base `Pass@1` | `M1` `Pass@1` ($\Delta$) | Base `Maj@8` | `M1` `Maj@8` ($\Delta$) | Base `Pass@16` | **`M1` `Pass@16` ($\Delta$)** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `procmath_ood` | 32 | 61.5% | **68.4%** (`+6.9 pp`) | 81.2% | 81.2% (`0.0 pp`) | 90.6% | **93.8%** (`+3.1 pp`) |
| `math500` | 32 | 56.0% | **56.8%** (`+0.8 pp`) | **75.0%** | 68.8% (`-6.2 pp`) | **93.8%** | **87.5%** (**`-6.2 pp` narrowing!**) |
| `amc23` | 40 | 26.6% | **34.4%** (`+7.8 pp`) | 45.0% | **52.5%** (`+7.5 pp`) | 75.0% | **82.5%** (`+7.5 pp`) |
| `aime24` | 30 | 3.3% | **7.5%** (`+4.2 pp`) | 6.7% | **13.3%** (`+6.7 pp`) | 20.0% | **26.7%** (`+6.7 pp`) |
| `aime25` | 30 | 1.9% | **4.2%** (`+2.3 pp`) | 3.3% | **6.7%** (`+3.3 pp`) | **23.3%** | 20.0% (`-3.3 pp`) |

*Note (Red-Team Audit #4): Updated symmetrically with `require_box=hit_max` truncation guard (`amc23` greedy `42.5% → 40.0%` after removing 1 truncated-unboxed false positive `amc23_41`; sampled `Pass@k` / `Maj@8` cleaned of 11 truncated-unboxed samples in `M1` and 10 in `Base`).*

---

## 4. Scientific Interpretation (Positive & Negative Findings)

1. **Positive — Genuine Contamination-Free Gains on Word/Competition Math:** Even after eliminating all `\boxed{}` and truncated-unboxed extraction bias, `Dr. GRPO` (`1,920` rollouts) yields a statistically significant **`+11.33 pp`** paired jump on `GSM-Symbolic (main)` ($p = 0.0076$, 95% CI `[+3.98, +19.33]`), plus consistent directional improvements on `AMC23` (`+12.5 pp` greedy, `+7.8 pp` `Avg@16`, `+7.5 pp` `Maj@8` & `Pass@16`), `GSM-Symbolic (p2)` (`+6.7 pp`), `GSM-Plus` (`+5.3 pp`), `GSM8K` (`+4.7 pp`), `MATH-500` (`+2.7 pp`), and `AIME24/25` `Avg@16` (`~2×`).
2. **Negative / Critical Discovery — Strict `\boxed{}` Inflates Gains Massively (`+5` to `+38 pp`):** On `procmath_counterfactual`, strict `\boxed{}` reported a fake `+33.3 pp` gain (`54.7% -> 88.0%`) when true deconfounded accuracy actually **declined `-4.67 pp`** (`92.7% -> 88.0%`)! On `gsm_symbolic_main`, `+16 pp` of the apparent `+27.4 pp` strict-box gain was pure formatting. This underscores the necessity of our upcoming `C1 (random0.5)` and `C2 (box_only_format)` controls!
3. **Negative / Mechanistic — Zero-KL `Pass@16` Narrowing & Competition Truncation:** Under `beta = 0.0`, `MATH-500 Pass@16` **shrank `-6.2 pp`** (`93.8% -> 87.5%`, directly replicating Yue et al., [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)) and `Maj@8` dropped `-6.2 pp` (`75.0% -> 68.8%`), while `AIME24/25` truncation jumped from `20%/30%` to **`43.3%/46.7%`**, motivating **`Run 07 (M2-DAPO)`** (overlong masking + soft shaping + Clip-Higher `0.28`) and **`Run 18 (A3-KL004)`**!
4. **Negative — Held-Out Procedural Families (`ProcMath-OOD`) Barely Moved (`+2.0 pp` greedy):** While `lcm` (`+13.6 pp`), `polynomial_equations` (`+9.1 pp`), and `random_calculation` (`+5.0 pp`) improved, `polynomial_multiplication` regressed (`22.7% -> 9.1%`, `-13.6 pp`), showing pure-text RLVR on `Mix-Train` does not automatically generalize to unseen symbolic expansion algorithms (directly motivating Track 3 Python/SymPy TIR!).
