# Training Small LLMs for Mathematical Reasoning

**A Pre-Registered Multi-Paradigm Empirical Study Disentangling Genuine Mathematical Reasoning from Data Contamination, Format Bias, PPO Clipping Bias, and Distribution Sharpening on a Single 8 GB Consumer GPU**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-Collection-fcd022?logo=huggingface&logoColor=000)](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167)
[![Interactive Explorer](https://img.shields.io/badge/Interactive-GitHub_Pages_Explorer-2ea44f)](https://burnycoder.github.io/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(LaTeX)-b31b1b)](reports/paper.pdf)
[![Preregistration](https://img.shields.io/badge/Preregistered-Pre--Results-orange)](reports/preregistration.md)

---

## 1. Overview, Motivation, Novelty & Key Results (Layman & Expert)

### What This Project Is & Why It Matters

- **In plain language:** Modern AI models are commonly trained on math using *Reinforcement Learning with Verifiable Rewards* (**RLVR**): the AI tries solving a problem several times, a computer checks which final answers are mathematically right, and the AI gets rewarded for reasoning paths that reach the right answer. Surprisingly, recent studies showed that on some models and popular tests, **even random coin-flip rewards** can boost math scores—not because the AI learned new math, but because training accidentally amplified memorized homework patterns or better `\boxed{}` answer formatting! This project runs a strict, pre-registered **38-run** scientific study on a single consumer laptop GPU (`NVIDIA RTX 5070 Laptop 8 GB`) comparing four major math-training paradigms against fake-reward controls and guaranteed-unseen math problems to find out **what genuinely teaches small LLMs to reason—and what is an illusion**.
- **In technical terms:** Built directly on canonical upstream implementations ([`huggingface/trl`](https://github.com/huggingface/trl), [`huggingface/open-r1`](https://github.com/huggingface/open-r1), [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify), [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym), [`sail-sg/understand-r1-zero`](https://github.com/sail-sg/understand-r1-zero), [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo), [`ruixin31/Spurious_Rewards`](https://github.com/ruixin31/Spurious_Rewards), [`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL), [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation), [`facebookresearch/iGSM`](https://github.com/facebookresearch/iGSM), and [`mcleish7/arithmetic`](https://github.com/mcleish7/arithmetic)), this harness tests six pre-registered, falsifiable hypotheses (**H1–H6**) across **four controlled tracks**:
  1. **Track 1 — Bias-Corrected RLVR vs. Spurious & Matched-Compute Controls:** `Dr. GRPO` ([Liu et al., arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) and `DAPO` ([Yu et al., arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) vs. vanilla `GRPO` ([Shao et al., arXiv:2402.03300](https://arxiv.org/abs/2402.03300)), matched-compute `RFT` ([Yuan et al., arXiv:2308.01825](https://arxiv.org/abs/2308.01825)), active-clipping `random0.5` and `box_only_format` controls ([Shao et al., arXiv:2506.10947](https://arxiv.org/abs/2506.10947)), plus cross-family transfer (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `unsloth/Llama-3.2-1B-Instruct`).
  2. **Track 2 — Distillation SFT & Two-Stage `SFT → Dr. GRPO`:** Testing whether high-rank LoRA teacher distillation (`open-r1/OpenR1-Math-220k`, `<= 2,048` tok) expands the `Pass@16` capability boundary beyond pure RLVR sharpening ([Yue et al., arXiv:2504.13837](https://arxiv.org/abs/2504.13837)).
  3. **Track 3 — Tool-Integrated RLVR (`TIR-Dr. GRPO`):** Multi-turn AST-sandboxed Python/SymPy execution (`stop=["```output"]`) using TRL's native `rollout_func` `env_mask=0` observation masking ([ToRL, arXiv:2503.23383](https://arxiv.org/abs/2503.23383); [ReTool, arXiv:2504.11536](https://arxiv.org/abs/2504.11536)).
  4. **Track 4 — Zero-Contamination From-Scratch 35M Math Transformer:** Random-init `LlamaForCausalLM` with single-digit tokenization, `iGSM`-style DAG curriculum ([Ye et al., arXiv:2407.20311](https://arxiv.org/abs/2407.20311)), and Abacus Embeddings ([McLeish et al., arXiv:2405.17399](https://arxiv.org/abs/2405.17399)), establishing an airtight `0%`-leakage testbed for `Dr. GRPO` vs. `random0.5`.

### Novelty, Core Features & Technologies

- **Novelty:** First open, pre-registered single-consumer-GPU empirical study unifying all four math post-training paradigms under a single **word-level 8-gram decontaminated** harness (`2,105 / 16,973` rows pruned), **exact matched `1,920`-rollout accounting**, **active-clipping spurious controls**, **format-deconfounded & truncation-guarded symbolic grading** (Audits #3 & #4), **10,000-resample paired bootstrap / exact McNemar / Holm-Bonferroni inference**, and **zero-hand-typed automated publishing** (LaTeX `paper.pdf`, figures, animated GIF, GitHub Pages UI, and Hugging Face Model Collection).
- **Key Features & Stack:** Python 3.12 (`uv`), PyTorch CUDA 12.8 (`sm_120` Blackwell), `trl`, `transformers`, `peft`, `bitsandbytes`, `math-verify`, `sympy`, `reasoning-gym`, AST-restricted Python/SymPy subprocess sandbox, `scipy` / `matplotlib` / `plotly` / `Pillow`, real-time FastAPI training dashboard (`http://127.0.0.1:8765`), and MiKTeX `pdflatex`.

### Highlights: What Worked & What Didn't (Auto-Generated From `results/` — Zero Hand-Typed Numbers)

<!-- AUTO_HIGHLIGHTS_START -->
> **Current Status:** **`4 / 38` Runs Completed, Independently Audited & Published** (`Run 00`, `Run 01`, `Run 06: M1-DRGRPO`, `Run 07: M2-DAPO`). Remaining runs are cleanly paused for the next session; every number below is auto-computed from `results/` and `logs/` by `uv run math-rlvr build-reports`.

- **Positive Highlights *(Evidence: 1:1 paired evaluation vs. Untrained Base at exact `1,920` matched rollouts; strictly hedged on H1 until Stage D spurious controls run)*:**
  - **`M2 (DAPO)`** improved over Base on **`10 / 11` benchmarks with `0` regressions** and generated shorter responses than `M1` on **`11 / 11` benchmarks** (`930,424` vs. `990,354` training tokens, saving `60k` tokens). It achieved the study's **first individual benchmark surviving 11-benchmark Holm-Bonferroni correction**: **`gsm_plus_solvable` `74.7%`** (`+9.33 pp`, 95% CI `[+4.00, +14.67]`, exact McNemar $p = 0.0013$, **$p_{\text{Holm}} = 0.0144 < 0.05$**), alongside **`gsm8k` `84.0%`** (`+7.33 pp`, $p = 0.0127$, `0.0%` truncation), **`amc23` `40.0%`**, first clean greedy **`aime25` solve (`3.3%`)**, **`aime24` truncation nearly halved (`43.3%` → `23.3%`)**, and **`MATH-500 Maj@8` `78.1%` vs. `M1` `68.8%`** (`Pass@16` `90.6%` vs. `87.5%`).
  - **`M1 (Dr. GRPO)`** leads on contamination-free **`gsm_symbolic_main` (`74.0%`** vs. Base `62.7%`, `+11.33 pp`, $p = 0.0076$, vs. `M2` `68.7%`) and ties `M2` on `amc23` (`40.0%`) and `procmath_ood Pass@16` (`93.8%`).
  - **Pooled Aggregate *(exploratory post-hoc across `1,300` paired problems)*:** Both `M2` (`69.00%`, `+4.69 pp`, $p = 1.25e-06$) and `M1` (`68.15%`, `+3.85 pp`, $p = 4.99e-04$) outperform Base (`64.31%`), while **`M2 vs. M1` (`+0.85 pp`, $p = 0.367$) is NOT statistically significant on aggregate greedy accuracy alone** — `M2`'s clearest verified advantages are token discipline, truncation control, counterfactual preservation, and `MATH-500 Maj@8`.
- **Negative, Confounder & Trade-Off Highlights *(Openly Reported — Independent Audits #3 & #4)*:**
  1. **Audit #3 Format-Extraction Bias (`+6` to `+38 pp`):** Strict `\boxed{}` grading falsely inflated `M1`'s `procmath_counterfactual` delta because Base derived exact prose answers without boxes; true deconfounded `M1` **regressed `-4.67 pp`** (`92.7% → 88.0%`), whereas `M2` restored `92.7%`.
  2. **Audit #4 Truncated-Unboxed Grader Leakage & Mechanistic Attribution:** Enforcing `require_box=hit_max` removed 3 greedy `amc23` and 30 `Pass@16` truncated-unboxed false positives symmetrically (`0` remain). Final-40-step mean training entropy was virtually identical (`M2 0.225` vs. `M1 0.231`), and batch-level `filter_groups` fired only `1 / 120` batches due to soft overlong variance — proving `M2`'s gains came from token-level loss + soft overlong shaping + truncated masking + Clip-Higher rather than dynamic resampling.
  3. **Zero-KL `Pass@16` Narrowing & Shared OOD Blind Spot:** Both `M1` (`87.5%`) and `M2` (`90.6%`) remain below Base's `93.8%` `MATH-500 Pass@16` ceiling (replicating [Yue et al., 2025](https://arxiv.org/abs/2504.13837)), both regressed identically `-13.6 pp` on unseen `polynomial_multiplication` (`22.7% → 9.1%`), and both still truncate at `46.7%` on `AIME25` while hallucinating ` ```output ` blocks (motivating Track 3 `TIR-Dr. GRPO`).
  4. **H1 Strictly Hedged Until Stage D:** Spurious controls `C1 (random0.5)` and `C2 (box_only_format)` are queued for the next session; genuine-reasoning vs. clipping-bias causality cannot be declared until Stage D completes.
- **Links:** [Preregistration](reports/preregistration.md) | [Paper PDF](reports/paper.pdf) | [Audit #1](reports/reviews/review-01-preregistration.md) | [Audit #2](reports/reviews/review-02-code-and-smoke-audit.md) | [Audit #3](reports/reviews/review-03-m1-results.md) | [Audit #4](reports/reviews/review-04-m2-results.md) | HF Models: [`M1`](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42) · [`M2`](https://huggingface.co/BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42) | [Progress Log](reports/progress.md)
<!-- AUTO_HIGHLIGHTS_END -->

---

## 2. Visual Paper Summaries, Architecture & Results Dashboard

> **Interactive Explorer (Colorful Live Plotly UI with Layman/Expert Toggle):** [**Launch GitHub Pages Dashboard →**](https://burnycoder.github.io/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning/)

### Whole-Paper Diagrams: X/Twitter Summary, NeurIPS Conference Poster & Paper Architecture

| X/Twitter One-Image Paper Summary | NeurIPS Conference Poster |
| :---: | :---: |
| ![X/Twitter Summary](reports/figures/twitter_summary.png) | ![NeurIPS Conference Poster](reports/figures/neurips_poster.png) |

![Publication Architecture Diagram](reports/figures/architecture_diagram.png)

### Animated RLVR Training & Evaluation Evolution (1,920 Matched Rollouts)

*Watch `M1 (Dr. GRPO)` vs. `M2 (DAPO)` evolve step-by-step across exact `1,920` matched rollouts: cumulative true accuracy converges identically (`~60.8%`) while `M2`'s soft overlong shaping keeps completions shorter (`-60k` training tokens), producing the paired positive wins and negative trade-offs on the right.*

![Animated RLVR Training Evolution](reports/figures/rlvr_training_evolution.gif)

### Positive Wins vs. Negative Regressions & Format-Extraction Confounder (Audits #3 & #4)

![Positive vs Negative Results and Format Bias](reports/figures/positive_vs_negative_results.png)

### Benchmark Accuracy (95% Bootstrap CIs), `Pass@k` Capability Frontier & 4-Panel Reward/Loss/Accuracy/Length Dynamics

| Greedy `Pass@1` Across Clean & Standard Tiers | `MATH-500` `Pass@k` Frontier (Testing H3) |
| :---: | :---: |
| ![Benchmark Accuracy](reports/figures/accuracy_comparison.png) | ![Pass@k Capability Frontier](reports/figures/pass_at_k_curves.png) |

![4-Panel Training Dynamics: Reward, Loss & Entropy, True Accuracy, and Length](reports/figures/training_dynamics.png)

---

## 3. Side-by-Side Quantitative Comparisons (Auto-Generated From `results/`)

### Compact Headline Table (Primary Clean & Standard Tiers, 95% Bootstrap CIs)

<!-- AUTO_RESULTS_TABLE_START -->
| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | A | `Qwen/Qwen2.5-Math-1.5B` | `none` / `none` | 42 | 65.3% [57.3, 72.7] | 62.7% [54.7, 70.0] | 76.7% [70.0, 83.3] | 60.7% [52.7, 68.0] | 93.8% | 369 |
| `M1-DRGRPO-QWEN25M-S42` | B | `Qwen/Qwen2.5-Math-1.5B` | `dr_grpo` / `true_math` | 42 | 67.3% [60.0, 74.7] | 74.0% [66.7, 80.7] | 81.3% [74.7, 87.3] | 63.3% [55.3, 70.7] | 87.5% | 480 |
| `M2-DAPO-QWEN25M-S42` | C | `Qwen/Qwen2.5-Math-1.5B` | `dapo` / `true_math` | 42 | 68.0% [60.0, 75.3] | 68.7% [61.3, 76.0] | 84.0% [78.0, 89.3] | 64.0% [56.7, 71.3] | 90.6% | 448 |
<!-- AUTO_RESULTS_TABLE_END -->

### Full 11-Benchmark & Sampled `Maj@8` / `Pass@16` Side-by-Side Matrix

<!-- AUTO_FULL_COMPARISON_START -->
#### Greedy `Pass@1` Across All 11 Benchmarks (1:1 Paired, Format-Deconfounded & Truncation-Guarded)

| Tier | Benchmark | $N$ | Base (`Run 01`) | `M1` Dr. GRPO (`Run 06`) | `M2` DAPO (`Run 07`) | `M2 − Base` [95% CI] | $p$ ($p_{\text{Holm}}$) | Mean Tokens (`Base/M1/M2`) | Trunc. (`Base/M1/M2`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| A (Clean) | `procmath_id` | 150 | 88.7% | **90.0%** | **90.0%** | `+1.33 pp` `[-2.7, +5.3]` | `0.7266` (`1.0000`) | `134 / 209 / 182` | `0.0 / 0.7 / 0.7%` |
| A (Clean) | `procmath_ood` | 150 | 65.3% | 67.3% | **68.0%** | `+2.67 pp` `[-2.7, +8.0]` | `0.4807` (`1.0000`) | `255 / 292 / 292` | `3.3 / 2.7 / 2.0%` |
| A (Counterfact.) | `procmath_counterfactual` | 150 | **92.7%** | 88.0% | **92.7%** | `+0.00 pp` `[-4.7, +4.7]` | `1.0000` (`1.0000`) | `182 / 308 / 295` | `0.7 / 1.3 / 3.3%` |
| A (Perturbed) | `gsm_symbolic_main` | 150 | 62.7% | **74.0%** | 68.7% | `+6.00 pp` `[+0.0, +12.7]` | `0.0931` (`0.8383`) | `224 / 332 / 291` | `2.0 / 0.0 / 0.7%` |
| A (Perturbed) | `gsm_symbolic_p2` | 150 | 37.3% | **44.0%** | 43.3% | `+6.00 pp` `[-0.7, +12.7]` | `0.1221` (`0.9766`) | `382 / 518 / 467` | `0.7 / 0.7 / 0.7%` |
| A (Perturbed) | `gsm_plus_solvable` | 150 | 65.3% | 70.7% | **74.7%** | `+9.33 pp` `[+4.0, +14.7]` | **`0.0013` (`0.0144`)** | `282 / 368 / 328` | `0.0 / 2.0 / 0.0%` |
| B (Standard) | `gsm8k` | 150 | 76.7% | 81.3% | **84.0%** | `+7.33 pp` `[+2.0, +12.7]` | `0.0127` (`0.1273`) | `251 / 319 / 298` | `1.3 / 1.3 / 0.0%` |
| B (Standard) | `math500` | 150 | 60.7% | 63.3% | **64.0%** | `+3.33 pp` `[-2.0, +9.3]` | `0.3593` (`1.0000`) | `445 / 580 / 530` | `8.0 / 14.0 / 10.0%` |
| C (Comp.) | `amc23` | 40 | 27.5% | **40.0%** | **40.0%** | `+12.50 pp` `[-2.5, +27.5]` | `0.2266` (`1.0000`) | `518 / 720 / 666` | `10.0 / 27.5 / 22.5%` |
| C (Comp.) | `aime24` | 30 | 3.3% | **6.7%** | **6.7%** | `+3.33 pp` `[-6.7, +16.7]` | `1.0000` (`1.0000`) | `678 / 793 / 749` | `20.0 / 43.3 / 23.3%` |
| C (Comp.) | `aime25` | 30 | 0.0% | 0.0% | **3.3%** | `+3.33 pp` `[+0.0, +10.0]` | `1.0000` (`1.0000`) | `702 / 839 / 826` | `30.0 / 46.7 / 46.7%` |
| **All (Post-Hoc)** | **Pooled 1300 Problems** | **1300** | 64.31% | 68.15% | **69.00%** | **`+4.69 pp`** `[+2.85, +6.62]` | **`1.25e-06`** | — | — |

#### Sampled Capability-Boundary Curves ($T=0.6, top_p=0.95, n=16$ — Testing Hypothesis H3)

| Benchmark | $N$ | Base `Pass@1` | `M1` `Pass@1` | `M2` `Pass@1` | Base `Maj@8` | `M1` `Maj@8` | `M2` `Maj@8` | Base `Pass@16` | `M1` `Pass@16` | `M2` `Pass@16` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `math500` | 32 | 56.0% | 56.8% | **58.8%** | 75.0% | 68.8% | **78.1%** | **93.8%** | 87.5% | 90.6% |
| `procmath_ood` | 32 | 61.5% | 68.4% | **69.5%** | **81.2%** | **81.2%** | 78.1% | 90.6% | **93.8%** | **93.8%** |
| `amc23` | 40 | 26.6% | **34.4%** | 32.8% | 45.0% | 52.5% | **55.0%** | 75.0% | **82.5%** | 77.5% |
| `aime24` | 30 | 3.3% | **7.5%** | 6.0% | 6.7% | **13.3%** | **13.3%** | 20.0% | **26.7%** | 23.3% |
| `aime25` | 30 | 1.9% | **4.2%** | 3.1% | 3.3% | **6.7%** | **6.7%** | **23.3%** | 20.0% | **23.3%** |
<!-- AUTO_FULL_COMPARISON_END -->

### Plain-Language Summary: Where Each Method Got Better vs. Worse

<!-- AUTO_PLAIN_SUMMARY_START -->
- **Where `M2 (DAPO)` clearly beat both Untrained Base and `M1 (Dr. GRPO)`:** `GSM-Plus` (`65.3% → 74.7%`, first Holm-significant win, `0.0%` cutoffs), `GSM8K` (`76.7% → 84.0%`, `0.0%` cutoffs), `MATH-500` greedy (`60.7% → 64.0%`) and 8-vote majority (`Maj@8` `78.1%` vs. `M1` `68.8%`), first clean greedy `AIME25` solve (`3.3%`), `AIME24` cutoff rate nearly cut in half (`43.3% → 23.3%`), full recovery of `M1`'s counterfactual drop (`88.0% → 92.7%`), and shorter answers across **all 11 tests**.
- **Where `M1 (Dr. GRPO)` beat `M2 (DAPO)`:** Perturbed word problems `GSM-Symbolic (main)` (`74.0%` vs. `M2` `68.7%`, $+11.33$ pp over Base, $p=0.0076$), `AMC23 Pass@16` (`82.5%` vs. `77.5%`), and `ProcMath-OOD Maj@8` (`81.2%` vs. `78.1%`). Both tied exactly on greedy `AMC23` (`40.0%`), `AIME24` (`6.7%`), and `ProcMath-ID` (`90.0%`).
- **Where BOTH models got worse or hit hard limits:** Both dropped below the untrained Base model's `93.8%` 16-try ceiling on `MATH-500` (`M1 87.5%`, `M2 90.6%`), both lost `-13.6 pp` on unseen polynomial multiplication (`22.7% → 9.1%`), both still ran out of tokens `46.7%` of the time on `AIME25` while inventing fake Python outputs, and we have **not yet run** our fake coin-flip (`C1`) and format-only (`C2`) controls to rule out shortcut effects.
<!-- AUTO_PLAIN_SUMMARY_END -->

---

## 4. Concrete Inputs, Model Outputs & Expected Ground Truth (Wins & Failures)

*Auto-sampled directly from immutable `results/evals/*/*_greedy.jsonl` logs—displaying BOTH a positive RLVR improvement and an honest RLVR failure where the untrained Base model succeeded (zero cherry-picking).*

![Side-by-Side Concrete Outputs vs Expected Ground Truth](reports/figures/output_examples_comparison.png)

<!-- AUTO_EXAMPLES_START -->
### Example: `procmath_ood` (`randcalc_ood_93000_1`)
**Problem:** Compute the exact value of the following expression and write your final answer as an integer or simplified fraction inside \boxed{}:
$$((27 \times (\frac{5}{4} + 15 \times \frac{5}{5})) \times 13) \times 32$$

**Ground Truth:** `182520`

- **`EVAL-BASE-QWEN25M`** (WRONG, extracted `182340`): $$((27 \times (\frac{5}{4} + 15 \times \frac{5}{5})) \times 13) \times 32$$ First, simplify the expression inside the parentheses: $$= (27 \times (\frac{5}{4} + 15)) \times 13) \times 32$$ $$= (27 \times (\frac{5}{4} + \frac{60}{4})) \times 13) \times 32$$ $$= (27 \times \frac{65}{4}) \times 13) \times 32$$ $$= \frac{1...
- **`M1-DRGRPO-QWEN25M-S42`** (WRONG, extracted `181720`): $$((27 \times (\frac{5}{4} + 15 \times \frac{5}{5})) \times 13) \times 32$$ First, simplify the expression inside the parentheses: $$= (27 \times (\frac{5}{4} + 15)) \times 13) \times 32$$ $$= (27 \times (\frac{5}{4} + \frac{60}{4})) \times 13) \times 32$$ $$= (27 \times \frac{65}{4}) \times 13) \times 32$$ $$= \frac{1...
- **`M2-DAPO-QWEN25M-S42`** (CORRECT, extracted `182520`): First, let's simplify the expression inside the parentheses: $$\frac{5}{4} + 15 \times \frac{5}{5} = \frac{5}{4} + 15 \times 1 = \frac{5}{4} + 15 = \frac{5}{4} + \frac{60}{4} = \frac{65}{4}$$  Next, we multiply the result by 27: $$27 \times \frac{65}{4} = \frac{1755}{4}$$  Then, we multiply the result by 13: $$\frac{17...

### Example: `math500` (`test/algebra/1072.json`)
**Problem:** Consider the geometric sequence $\frac{125}{9}, \frac{25}{3}, 5, 3, \ldots$. What is the eighth term of the sequence? Express your answer as a common fraction.

**Ground Truth:** `\frac{243}{625}`

- **`EVAL-BASE-QWEN25M`** (CORRECT, extracted `\frac{2187}{5625}`): The common ratio of the geometric sequence is $\frac{3}{5}$. To find the eighth term, we can use the formula for the nth term of a geometric sequence, which is $a_n = a_1 \cdot r^{n-1}$, where $a_1$ is the first term, $r$ is the common ratio, and $n$ is the term number.  In this case, $a_1 = \frac{125}{9}$, $r = \frac{...
- **`M1-DRGRPO-QWEN25M-S42`** (WRONG, extracted `\frac{7}{18}`): To find the eighth term of the geometric sequence, we first need to determine the common ratio, $r$. The common ratio is found by dividing any term by the preceding term. For example, $\frac{25/3}{125/9} = \frac{25}{3} \cdot \frac{9}{125} = \frac{3}{5}$. Therefore, the common ratio $r = \frac{3}{5}$.  The formula for t...
- **`M2-DAPO-QWEN25M-S42`** (WRONG, extracted `\frac{108}{25}`): To find the eighth term of the geometric sequence, we first need to determine the common ratio, $r$. We can find $r$ by dividing any term by the preceding term. For example, dividing the second term by the first term gives us $r = \frac{25/3}{125/9} = \frac{25}{3} \cdot \frac{9}{125} = \frac{3}{5}$. Now, to find the ei...

### Example: `gsm_symbolic_main` (`gsm_symbolic_main_11_34`)
**Problem:** Santiago wants to make different sized ice cubes with 344 ounces of water. He can make giant cubes that use 13 ounces per cube, medium cubes that use 11 ounces, and small cubes that use 2/5 of ounce. If he makes 8 giant cubes, 15 small cubes, and 14 medium cubes, how many ounces of water does he have left?

**Ground Truth:** `80`

- **`EVAL-BASE-QWEN25M`** (WRONG, extracted `69.4`): To find out how many ounces of water Santiago has left, we need to calculate the total amount of water used for each type of cube and then subtract that from the initial 344 ounces.  First, calculate the total water used for giant cubes: 8 cubes * 13 ounces/cube = 104 ounces. Next, calculate the total water used for sm...
- **`M1-DRGRPO-QWEN25M-S42`** (CORRECT, extracted `80`): To determine how many ounces of water Santiago has left after making the ice cubes, we need to follow these steps:  1. Calculate the total amount of water used for the giant cubes. 2. Calculate the total amount of water used for the medium cubes. 3. Calculate the total amount of water used for the small cubes. 4. Sum t...
- **`M2-DAPO-QWEN25M-S42`** (CORRECT, extracted `80`): To determine how many ounces of water Santiago has left after making the ice cubes, we need to follow these steps:  1. Calculate the total amount of water used for the giant cubes. 2. Calculate the total amount of water used for the medium cubes. 3. Calculate the total amount of water used for the small cubes. 4. Sum t...

<!-- AUTO_EXAMPLES_END -->

---

## 5. Format-Extraction & Truncation Audits (Red-Team Audits #3 & #4)

- **Layman explanation:** If a grader only checks answers wrapped inside `\boxed{...}`, an untrained model writing *"Therefore, Nadia packed a total of 171 glass vials."* gets scored **0%**, making RLVR look like it invented `+33.3%` new math ability when it mostly taught `\boxed{}` formatting ([Audit #3](reports/reviews/review-03-m1-results.md))! Conversely, if a flexible grader scans text that got cut off mid-thought at 1,024 tokens, it can accidentally give credit for a stray intermediate number or infinite loop ([Audit #4](reports/reviews/review-04-m2-results.md)).
- **Expert explanation:** Keeping `require_box=True` strictly unchanged for RLVR rewards, evaluation enforces `require_box=hit_max` (flexible prose fallback only on completed responses; strict `\boxed{}` on truncated responses). This calibrated Base `GSM8K` to **`76.7%`** (matching Qwen's published `76.8%` report within `0.1 pp`), eliminated `100%` of truncated-unboxed false positives symmetrically across all runs, and reports both deconfounded and strict-box scores side by side:

<!-- AUTO_FORMAT_AUDIT_START -->
| Run ID | Benchmark | Deconfounded Pass@1 | Strict `\boxed{}` Pass@1 | Format Gap | Truncation | Avg Tokens |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | `procmath_counterfactual` | 92.7% | 54.7% | +38.0 pp | 0.7% | 182 |
| `EVAL-BASE-QWEN25M` | `procmath_ood` | 65.3% | 44.0% | +21.3 pp | 3.3% | 255 |
| `EVAL-BASE-QWEN25M` | `gsm_symbolic_main` | 62.7% | 45.3% | +17.3 pp | 2.0% | 224 |
| `EVAL-BASE-QWEN25M` | `gsm_plus_solvable` | 65.3% | 53.3% | +12.0 pp | 0.0% | 282 |
| `EVAL-BASE-QWEN25M` | `gsm8k` | 76.7% | 67.3% | +9.3 pp | 1.3% | 251 |
| `EVAL-BASE-QWEN25M` | `math500` | 60.7% | 54.7% | +6.0 pp | 8.0% | 445 |
| `EVAL-BASE-QWEN25M` | `amc23` | 27.5% | 20.0% | +7.5 pp | 10.0% | 518 |
| `M1-DRGRPO-QWEN25M-S42` | `procmath_counterfactual` | 88.0% | 88.0% | +0.0 pp | 1.3% | 308 |
| `M1-DRGRPO-QWEN25M-S42` | `procmath_ood` | 67.3% | 56.0% | +11.3 pp | 2.7% | 292 |
| `M1-DRGRPO-QWEN25M-S42` | `gsm_symbolic_main` | 74.0% | 72.7% | +1.3 pp | 0.0% | 332 |
| `M1-DRGRPO-QWEN25M-S42` | `gsm_plus_solvable` | 70.7% | 70.7% | +0.0 pp | 2.0% | 368 |
| `M1-DRGRPO-QWEN25M-S42` | `gsm8k` | 81.3% | 81.3% | +0.0 pp | 1.3% | 319 |
| `M1-DRGRPO-QWEN25M-S42` | `math500` | 63.3% | 63.3% | +0.0 pp | 14.0% | 580 |
| `M1-DRGRPO-QWEN25M-S42` | `amc23` | 40.0% | 37.5% | +2.5 pp | 27.5% | 720 |
| `M2-DAPO-QWEN25M-S42` | `procmath_counterfactual` | 92.7% | 92.0% | +0.7 pp | 3.3% | 295 |
| `M2-DAPO-QWEN25M-S42` | `procmath_ood` | 68.0% | 57.3% | +10.7 pp | 2.0% | 292 |
| `M2-DAPO-QWEN25M-S42` | `gsm_symbolic_main` | 68.7% | 66.7% | +2.0 pp | 0.7% | 291 |
| `M2-DAPO-QWEN25M-S42` | `gsm_plus_solvable` | 74.7% | 73.3% | +1.3 pp | 0.0% | 328 |
| `M2-DAPO-QWEN25M-S42` | `gsm8k` | 84.0% | 84.0% | +0.0 pp | 0.0% | 298 |
| `M2-DAPO-QWEN25M-S42` | `math500` | 64.0% | 63.3% | +0.7 pp | 10.0% | 530 |
| `M2-DAPO-QWEN25M-S42` | `amc23` | 40.0% | 32.5% | +7.5 pp | 22.5% | 666 |
<!-- AUTO_FORMAT_AUDIT_END -->

---

## 6. Jargon Glossary (Layman & Expert Explanations)

Every core technical term used above is defined in both plain language and technical detail (see full extended glossary in [docs/glossary.md](docs/glossary.md)):

| Jargon | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **RLVR** | Training an AI via trial-and-error math attempts graded by an exact symbolic answer checker. | Reinforcement Learning with Verifiable Rewards optimizing deterministic symbolic outcomes $r \in \{0,1\}$ without a learned reward model ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). |
| **GRPO / Dr. GRPO / DAPO** | Three group-scoring RL recipes: GRPO is the original; Dr. GRPO removes length/difficulty bias; DAPO adds active-token averaging, Clip-Higher, and overlong length shaping. | Critic-free group-relative policy gradients differing in normalization ($1/|o_i|$ vs. $1/L_{\max}$ vs. active tokens), advantage scaling (`group` vs. `none`), asymmetric clipping ($\epsilon_{\text{high}}=0.28$), and overlong shaping ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783), [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)). |
| **Spurious Rewards (`random0.5`, `box_only_format`)** | Fake coin-flip or box-only rewards testing whether score gains come from shortcuts rather than real math. | Negative causal controls isolating PPO clipping asymmetry (`num_iterations=2`) and format compliance from true reasoning ([arXiv:2506.10947](https://arxiv.org/abs/2506.10947)). |
| **Pass@1 / Maj@8 / Pass@16** | `Pass@1`: 1 best try. `Maj@8`: majority vote of 8 tries. `Pass@16`: at least 1 right answer in 16 tries. | Greedy exact accuracy (`T=0.0`), modal symbolic voting, and unbiased $1-\binom{n-c}{k}/\binom{n}{k}$ (`T=0.6, top_p=0.95`, [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)). |
| **LoRA** | Small trainable adapter layers attached to a frozen base model so 1.5B–1.7B models train on 8 GB VRAM. | Low-rank update $\Delta W = (\alpha/r)BA$ on all 7 Attention+MLP linear projections (no `lm_head`) at `~10×` FullFT LR ([Schulman 2025](https://thinkingmachines.ai/blog/lora/)). |
| **8-Gram Decontamination** | Removing any training problem sharing an 8-word phrase with any test problem before training. | Normalized word-level 8-gram overlap deduplication matching `open-r1` / `s1` ([arXiv:2501.19393](https://arxiv.org/abs/2501.19393)); pruned `2,105/16,973` (`12.4%`) rows. |
| **McNemar, Bootstrap 95% CI, Holm $p$** | Statistical tests verifying whether paired gains on the exact same problems are real after accounting for multiple tests. | Exact two-sided binomial test on discordant pairs $(n_{01}, n_{10})$, 10,000-resample paired percentile bootstrap CI, and step-down family-wise error adjustment across 11 benchmarks. |
| **TIR & `env_mask=0`** | Letting the AI execute real Python/SymPy code mid-solution without training it to mimic calculator stdout. | Tool-Integrated Reasoning (`stop=["```output"]`) with AST-whitelisted sandbox and zeroed loss mask on external observation tokens ([arXiv:2503.23383](https://arxiv.org/abs/2503.23383)). |
| **Counterfactual Triples & Abacus Embeddings** | Swapping numbers or adding distracting facts to test true understanding; digit-position markers aiding arithmetic in a 0%-leakage 35M scratch Transformer. | Paired $\Delta_{\text{NumSwap}}$ / $\Delta_{\text{NoOp}}$ probes and right-aligned digit positional embeddings ([arXiv:2405.17399](https://arxiv.org/abs/2405.17399)). |

---

## 7. Methodology Summary (Model, Data, Training & Evaluation)

Full mathematical formulations, hyperparameter tables, and preregistered falsification criteria live in [docs/methodology.md](docs/methodology.md) and [reports/preregistration.md](reports/preregistration.md):

- **Models:** `Qwen/Qwen2.5-Math-1.5B` (primary math base, plain `apply_qwen_math_template`), `Qwen/Qwen3-1.7B` (no-think `1024` & think `2048`), `unsloth/Llama-3.2-1B-Instruct` (non-Qwen cross-family), and `scratch-math-35m` (zero-contamination 35M `LlamaForCausalLM` + Abacus Embeddings).
- **Data & Leakage Control:** `Mix-Train` (`GSM8K train` + `EleutherAI/hendrycks_math train` + seed-disjoint `ProcMath-Train`), word-level 8-gram decontaminated against all 11 eval benchmarks ([`leakage_mix_train.json`](results/audits/leakage_mix_train.json)); `OpenR1-Math-220k` (`<= 2,048` tok) for Track 2; fresh `iGSM`-style DAGs (`op <= 6` train, `op in {7..10}` OOD) for Track 4.
- **Training & Compute Parity:** Single RTX 5070 Laptop `8 GB` (`WSL2 Ubuntu`, PyTorch `cu128` `sm_120`, `bf16`, `paged_adamw_8bit`, gradient checkpointing, `generation_kwargs={"use_cache": True}`). All Track 1 runs match **exact `1,920` rollouts** (`grad_accum=16`, `generation_batch_size=16`, `G=4`, `lr=2e-5`, LoRA `r=16, alpha=32` on all 7 linear layers, checkpointed every 40 steps to `D:\AI\training-llms-for-math\checkpoints`).
- **3-Tier Verifiable Evaluation:** `EVAL_BENCHMARK_SEED = 42` invariant across all runs (`1,300` greedy problems + `16`-sample `Pass@1/4/8/16` & `Maj@8` at `T=0.6, top_p=0.95` on 5 benchmarks), symbolically graded via `math-verify` + SymPy with last-`\boxed{}` anti-shotgun extraction and `require_box=hit_max` truncation guard.

---

## 8. Graph-Based System Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Data["1. Decontaminated Data & Procedural Suite"]
        D1["Mix-Train (8-gram Deduped)<br/>GSM8K + Hendrycks MATH + ProcMath-Train"]
        D2["DAPO-Math-17k (en) &<br/>OpenR1-Math-220k (Filtered <=2048 tok)"]
        D3["iGSM-Style DAG Curriculum<br/>(Track 4: 0% Pre-Training Leakage)"]
    end

    subgraph Train["2. Modular Training Engines (WSL2 RTX 5070 8GB sm_120)"]
        T1["Track 1: TRL GRPOTrainer<br/>Dr. GRPO / DAPO / GRPO<br/>+ RFT + Spurious Controls (random0.5, format)"]
        T2["Track 2: Distillation + RLVR<br/>High-Rank LoRA SFT (r=64) -> Dr. GRPO (r=16)"]
        T3["Track 3: Tool-Integrated RLVR<br/>rollout_func + AST Python/SymPy Sandbox<br/>env_mask=0 on stdout tokens"]
        T4["Track 4: Scratch-Math-35M<br/>Single-Digit Tok + Abacus Embeddings<br/>True Dr. GRPO vs Random0.5 vs SFT"]
    end

    subgraph Eval["3. 3-Tier Verifiable Evaluation (math-verify + SymPy)"]
        E1["Tier A (Clean & Perturbations)<br/>ProcMath-ID / ProcMath-OOD / Counterfactuals<br/>GSM-Symbolic (main/p2) + GSM-Plus"]
        E2["Tier B (Standard Literature)<br/>GSM8K + MATH-500"]
        E3["Tier C (Competition Diagnostics)<br/>AMC23 (40) + AIME24 (30) + AIME25 (30)<br/>Pass@1, Maj@8, Pass@16 (T=0.6)"]
    end

    subgraph Pub["4. Reproducible Reporting & Live Monitoring"]
        P1["Live FastAPI Dashboard<br/>(Reward, Loss, Acc, Entropy, VRAM, Live Outputs)"]
        P2["math-rlvr build-reports<br/>Bootstrap 95% CIs, McNemar, Holm-Bonferroni<br/>paper.pdf + GIF + Figures + GH Pages Site"]
    end

    Data --> Train --> Eval --> Pub
```

### What Happens When You Run the Project (End-to-End Data Flow)

1. **Decontaminate & Build Procedural Sets (`math-rlvr prepare-data`):** Downloads HF datasets into shared `D:\AI\shared\huggingface`, generates seed-disjoint `ProcMath-Train / ID / OOD / Counterfactual` benchmarks, prunes 8-gram overlapping training rows, and writes `results/audits/leakage_<pool>.json`.
2. **Train with Live Telemetry (`math-rlvr train --run-id <RUN_ID>`):** Runs resumable WSL2 Blackwell GPU training via `trl.GRPOTrainer` / `SFTTrainer`, streams step metrics and verbatim untruncated prompts/completions to `logs/runs/<run_id>/`, checkpoints every 40 steps to `D:\AI\training-llms-for-math\checkpoints`, and updates the live dashboard (`http://127.0.0.1:8765`).
3. **Evaluate Across All 3 Tiers (`math-rlvr evaluate --run-id <RUN_ID>`):** Merges LoRA adapters for fast inference, runs batched greedy (`Pass@1`) and sampled (`Pass@16` / `Maj@8`) decoding, grades with `math-verify` + SymPy (`require_box=hit_max`), and writes immutable logs under `results/evals/<run_id>/`.
4. **Publish Reproducibly (`math-rlvr build-reports` & `upload-hf`):** Recomputes all CIs, McNemar & Holm tests, regenerates every figure + animated GIF + X/Twitter & NeurIPS posters, compiles `reports/paper.pdf`, updates `README.md`, `reports/summary.md`, `reports/experiments/experiments.md`, `site/` (GitHub Pages), and uploads weights + Model Card to Hugging Face.

---

## 9. Live 38-Run Status & Exact Diff Matrix (Auto-Generated)

Complete 38-run specifications (`Stages A–H`) and GPU time estimates are documented in [reports/planned-runs.md](reports/planned-runs.md) and [configs/runs.yaml](configs/runs.yaml):

<!-- AUTO_RUN_STATUS_START -->
| # | Run ID | Stage | Status | Model | Exact Difference vs. Reference (`Run 01` / `M1`) | Hyp. |
| :-: | :--- | :-: | :-: | :--- | :--- | :-: |
| 00 | `SMOKE-00` | A | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | 2-step Dr. GRPO + DAPO GPU smoke check & checkpoint resume verification | — |
| 01 | `EVAL-BASE-QWEN25M` | A | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | Zero-shot untrained Qwen2.5-Math-1.5B baseline (Pass@1, Maj@8, Pass@16) | H1, H3 |
| 02 | `EVAL-BASE-QWEN3-NOTHINK` | A | **PLANNED** | `Qwen/Qwen3-1.7B` | Untrained Qwen3-1.7B with enable_thinking=False (token-matched 1024) | H4 |
| 03 | `EVAL-BASE-QWEN3-THINK` | A | **PLANNED** | `Qwen/Qwen3-1.7B` | Untrained Qwen3-1.7B with enable_thinking=True (2048 token budget) | H4 |
| 04 | `EVAL-BASE-LLAMA32` | A | **PLANNED** | `unsloth/Llama-3.2-1B-Instruct` | Untrained non-Qwen cross-family Llama-3.2-1B-Instruct baseline | H4 |
| 05 | `EVAL-BASE-QWEN25M-TIR` | A | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Zero-shot Tool-Integrated control (Python/SymPy sandbox, no RL) | H5 |
| 06 | `M1-DRGRPO-QWEN25M-S42` | B | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | Reference Main Method: Dr. GRPO (loss_type=dr_grpo, scale_rewards=none, beta=0) | H1, H2, H3 |
| 07 | `M2-DAPO-QWEN25M-S42` | C | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: DAPO (token-mean, Clip-Higher 0.28, overlong mask+shaping, filter_groups, matched rollouts) | H2 |
| 08 | `M3-DRGRPO-QWEN3-S42` | C | **PLANNED** | `Qwen/Qwen3-1.7B` | Diff vs M1: Qwen3-1.7B backbone (enable_thinking=False, 1024 budget) | H4 |
| 09 | `M4-DRGRPO-LLAMA32-S42` | C | **PLANNED** | `unsloth/Llama-3.2-1B-Instruct` | Diff vs M1: Non-Qwen cross-family Llama-3.2-1B-Instruct backbone | H4 |
| 10 | `C1-RAND05-QWEN25M-S42` | D | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Spurious random0.5 Bernoulli(0.5) reward (clipping active, num_iterations=2) | H1 |
| 11 | `C2-FORMAT-QWEN25M-S42` | D | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Spurious box_only_format reward (ignores math correctness) | H1 |
| 14 | `B1-GRPO-QWEN25M-S42` | E | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Vanilla DeepSeekMath GRPO (loss_type=grpo, scale_rewards=group, beta=0.04) | H2 |
| 15 | `B2-RFT-QWEN25M-S42` | E | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Matched-compute Rejection-Sampling SFT (RFT) using identical 1,920 base rollout budget as M1 | H3 |
| 16 | `A1-CLIPOFF-RAND05-QWEN25M` | F | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs C1: num_iterations=1 (on-policy, ratio=1, zero clipping, matched 1,920 rollouts) testing Shao et al. clipping bias | H1 |
| 18 | `A3-KL004-DRGRPO-QWEN25M` | F | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Adds KL penalty beta=0.04 to isolate Pass@1 vs Pass@16 entropy narrowing | H2, H3 |
| 21 | `S1-BEST-QWEN25M-S1337` | G | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Independent random seed 1337 | H1, H2, H3 |
| 27 | `T2-SFT-QWEN25M-S42` | H | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Track 2 Distillation: High-rank LoRA SFT (r=64) on <=2048-tok verified OpenR1-Math-220k | H3 |
| 28 | `T2-SFT-DRGRPO-QWEN25M-S42` | H | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Track 2 Two-Stage: Merges Run 27 SFT adapter then runs M1 Dr. GRPO on top | H3 |
| 31 | `T3-TIR-DRGRPO-QWEN25M-S42` | H | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Track 3 TIR: Multi-turn Python/SymPy sandbox rollout_func (stop=```output, env_mask=0 on stdout) | H5 |
| 33 | `T4-SCRATCH-PRETRAIN-ROPE` | H | **PLANNED** | `scratch-math-35m` | Track 4 Pretrain: Random-init 35M LlamaForCausalLM (RoPE, single-digit tok, 0% contamination) | H6 |
| 35 | `T4-SCRATCH-DRGRPO-TRUE` | H | **PLANNED** | `scratch-math-35m` | Track 4 Main: True-reward Dr. GRPO on zero-contamination 35M scratch Transformer | H6 |
<!-- AUTO_RUN_STATUS_END -->

---

## 10. Installation, Setup & Reproducibility

### Prerequisites
- Windows 11 + WSL2 Ubuntu with NVIDIA driver supporting CUDA 12.8+ (verified on `RTX 5070 Laptop 8 GB`, `sm_120`, `3.8 GB` peak PyTorch training VRAM)
- [`uv`](https://docs.astral.sh/uv/), `git`, `gh`, `hf`, and `pdflatex` (for compiling `reports/paper.pdf`)

### Setup
```powershell
git clone https://github.com/BurnyCoder/training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning.git
cd training-llms-for-math-reinforcement-learning-drgrpo-dapo-finetuning
Copy-Item .env.example .env

# 1. Local Windows CPU environment (tests, data audits, reporting, live dashboard)
uv sync --python 3.12 --group dev

# 2. WSL2 Ubuntu CUDA 12.8 (sm_120) GPU environment (fast ext4 venv; caches & checkpoints on D:\AI)
wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/Happy/Documents/projects/training-llms-for-math && bash scripts/setup_wsl_env.sh"
```

### Commands (Tests, Live Dashboard, Training/Eval, Single-Command Report Rebuild)
```powershell
# Run unit test suite (29/29 TDD tests) & linter
uv run pytest tests/unit -v
uv run ruff check src tests

# Start real-time training accuracy, loss & VRAM dashboard (http://127.0.0.1:8765)
uv run math-rlvr dashboard

# Execute smoke test or any numbered experiment in WSL2 (resumes automatically if interrupted)
.\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main run --run-id SMOKE-00"
.\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main run --run-id M2-DAPO-QWEN25M-S42"

# Regenerate ALL tables, 95% CIs, figures, animated GIF, paper.pdf, README stats, and GH Pages site
uv run math-rlvr build-reports
```

---

## 11. Roadmap & To-Do List

- [x] Literature review ([`literature-review.md`](reports/literature-review.md)), SoTA codebase audit ([`state-of-the-art-review.md`](reports/state-of-the-art-review.md)), preregistration ([`preregistration.md`](reports/preregistration.md)), and 38-run matrix ([`planned-runs.md`](reports/planned-runs.md))
- [x] Red-Team Audit #1 (pre-results methodology) & Audit #2 (code, math, leakage, `SMOKE-00` verified, `29/29` unit tests)
- [x] Stage B (`Run 06` — 12h Milestone): `M1-DRGRPO-QWEN25M-S42` + `Run 01` baseline + HF upload + Red-Team Audit #3 (format-extraction bias eliminated)
- [x] Stage C (`Run 07`): `M2-DAPO-QWEN25M-S42` full 1,920-rollout training + 11-benchmark & 5-benchmark `Pass@16` eval + HF upload + Red-Team Audit #4 (truncated-unboxed guard & mechanistic attribution)
- [ ] *(Next session)* Upgrade `DAPOFilterGRPOTrainer` to prompt-level math-accuracy `filter_groups` before multi-seed DAPO sweeps; complete Stage A/C cross-family baselines & main models (`Runs 02–05, 08–09`: `Qwen3-1.7B` & `Llama-3.2-1B-Instruct`)
- [ ] *(Next session)* Stages D–G (`Runs 10–26`): Spurious controls (`C1 random0.5`, `C2 box_only_format`, `C3–C4`), trained baselines (`B1` Vanilla GRPO, `B2` Matched RFT), causal ablations (`A1–A5`), 3-seed & LoRA/LR sweeps + Red-Team Audits #5–6
- [ ] *(Next session)* Stage H (`Runs 27–37`): Track 2 (`SFT → Dr. GRPO`), Track 1B (`Qwen3-Think`), Track 3 (`TIR-Dr. GRPO` Python/SymPy sandbox), Track 4 (`Scratch-Math-35M` + Abacus) + Red-Team Audits #7–8
- [ ] Final full-study `reports/paper.pdf`, X/Twitter & NeurIPS posters, GitHub Pages explorer, and Final Independent Scientific Audit #8

---

## 12. Documentation, Reports & Upstream References

- **Project Docs & Reports:** [Architecture (`docs/architecture.md`)](docs/architecture.md) | [Methodology (`docs/methodology.md`)](docs/methodology.md) | [Extended Glossary (`docs/glossary.md`)](docs/glossary.md) | [Operations Guide (`AGENTS.md`)](AGENTS.md) | [Experiments Master Log](reports/experiments/experiments.md) | [Learnings Log](reports/experiments/learnings.md) | [Executive Summary](reports/summary.md) | [Paper PDF](reports/paper.pdf)
- **GRPO / DeepSeekMath:** Shao et al. (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- **DeepSeek-R1:** DeepSeek-AI (2025), [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | [`huggingface/open-r1`](https://github.com/huggingface/open-r1)
- **Dr. GRPO:** Liu et al. (2025), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) | [`sail-sg/understand-r1-zero`](https://github.com/sail-sg/understand-r1-zero)
- **DAPO:** Yu et al. (2025), [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo)
- **Spurious Rewards:** Shao et al. (2025), [arXiv:2506.10947](https://arxiv.org/abs/2506.10947) | [`ruixin31/Spurious_Rewards`](https://github.com/ruixin31/Spurious_Rewards)
- **Reasoning or Memorization (`RandomCalculation`):** Wu et al. (2025), [arXiv:2507.10532](https://arxiv.org/abs/2507.10532) | [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation)
- **Limit of RLVR (`Pass@k`):** Yue et al. (2025), [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)
- **ToRL & ReTool:** Li et al. (2025), [arXiv:2503.23383](https://arxiv.org/abs/2503.23383) ([`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL)); Feng et al. (2025), [arXiv:2504.11536](https://arxiv.org/abs/2504.11536)
- **Reasoning Gym:** Stojanovski et al. (2025), [arXiv:2505.24760](https://arxiv.org/abs/2505.24760) | [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym)
- **GSM-Symbolic & GSM-Plus:** Mirzadeh et al. (2024), [arXiv:2410.05229](https://arxiv.org/abs/2410.05229); Li et al. (2024), [arXiv:2402.19255](https://arxiv.org/abs/2402.19255)
- **LoRA Without Regret:** Thinking Machines Lab / Schulman (2025), [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
- **iGSM & Abacus Embeddings:** Ye et al. (2024), [arXiv:2407.20311](https://arxiv.org/abs/2407.20311); McLeish et al. (2024), [arXiv:2405.17399](https://arxiv.org/abs/2405.17399)

## License

MIT License. See individual upstream dataset and base model cards for third-party licensing terms.
