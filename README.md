# Training Small LLMs for Mathematical Reasoning

**A Controlled Multi-Paradigm Study of RLVR (`GRPO`, `Dr. GRPO`, `DAPO`), Spurious-Reward & Contamination Controls, SFT Distillation, Tool-Integrated Reasoning, and Zero-Contamination From-Scratch Math Transformers**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-Collection-fcd022?logo=huggingface&logoColor=000)](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167)
[![GitHub Pages Explorer](https://img.shields.io/badge/Interactive-Results_Explorer-2ea44f)](https://burnycoder.github.io/training-llms-for-math/)
[![Preregistration](https://img.shields.io/badge/Preregistered-Pre--Results-orange)](reports/preregistration.md)

---

## What This Project Is (Layman & Expert Overview)

**In plain language:** Modern AI models are often trained to get better at math using *Reinforcement Learning with Verifiable Rewards* (RLVR): the AI tries solving a math problem several times, a computer checks which final answers are right or wrong, and the AI gets rewarded for reasoning steps that reach the right answer. Surprisingly, recent research found that on some models and popular tests, **even random coin-flip rewards** can boost math test scores—not because the AI learned new math, but because it activated memorized homework patterns or better answer formatting! This repository runs a strict, pre-registered scientific experiment on a single consumer laptop GPU (`RTX 5070 Laptop 8 GB`) to find out **what actually teaches small LLMs genuine mathematical reasoning**, testing four major approaches side by side against fake-reward controls and guaranteed-unseen math problems.

**In technical terms:** We build a unified, reproducible experimental harness built directly on canonical upstream implementations ([`huggingface/trl`](https://github.com/huggingface/trl), [`huggingface/open-r1`](https://github.com/huggingface/open-r1), [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify), [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym), and exact recipes from [`sail-sg/understand-r1-zero`](https://github.com/sail-sg/understand-r1-zero), [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo), [`ruixin31/Spurious_Rewards`](https://github.com/ruixin31/Spurious_Rewards), [`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL), [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation), [`facebookresearch/iGSM`](https://github.com/facebookresearch/iGSM), and [`mcleish7/arithmetic`](https://github.com/mcleish7/arithmetic)) to test six pre-registered hypotheses (**H1–H6**) across:

1. **Track 1 — Bias-Corrected RLVR vs. Spurious & Matched-Compute Controls:** `Dr. GRPO` ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) and `DAPO` ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) vs. vanilla `GRPO` ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)), matched-compute `RFT` ([arXiv:2308.01825](https://arxiv.org/abs/2308.01825)), active-clipping `random0.5` and `box_only_format` controls ([arXiv:2506.10947](https://arxiv.org/abs/2506.10947)), plus cross-family evaluation (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `unsloth/Llama-3.2-1B-Instruct`).
2. **Track 2 — Distillation SFT & Two-Stage `SFT → Dr. GRPO`:** Testing whether teacher distillation (`open-r1/OpenR1-Math-220k`, length-filtered for context parity) expands the `Pass@16` capability boundary beyond pure RLVR sharpening ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)).
3. **Track 3 — Tool-Integrated RLVR (`TIR-Dr. GRPO`):** Multi-turn AST-restricted Python/SymPy sandbox execution (`stop=["```output"]`) using TRL's native `rollout_func` `env_mask=0` observation masking ([ToRL, arXiv:2503.23383](https://arxiv.org/abs/2503.23383); [ReTool, arXiv:2504.11536](https://arxiv.org/abs/2504.11536)).
4. **Track 4 — Zero-Contamination From-Scratch 35M Math Transformer:** Random-initialization `LlamaForCausalLM` with single-digit math tokenization, `iGSM`-style DAG curriculum ([arXiv:2407.20311](https://arxiv.org/abs/2407.20311)), and Abacus Embeddings ([arXiv:2405.17399](https://arxiv.org/abs/2405.17399)), establishing an airtight 0%-leakage mechanistic testbed for `Dr. GRPO` vs. `random0.5`.

---

## Status & Highlights (Auto-Updated From `results/`)

> **Current Stage:** **`4 / 38` Runs Completed & Published (`Run 00`, `Run 01`, `Run 06: M1-DRGRPO`, `Run 07: M2-DAPO`)** — Remaining 34 runs cleanly paused for next session. All tables, confidence intervals, figures, X/Twitter & NeurIPS poster diagrams, and side-by-side concrete model outputs below are auto-populated by `uv run math-rlvr build-reports`.

<!-- AUTO_HIGHLIGHTS_START -->
- **Headline Positive Result (`M2 DAPO` vs. `M1 Dr. GRPO` vs. Untrained Base at Exact `1,920` Matched Rollouts, Format-Deconfounded & Truncation-Guarded):**
  - **`M2 (DAPO)`** (`loss_type=dapo`, `scale_rewards=group`, Clip-Higher `0.28`, truncated-completion masking, soft overlong shaping) improved on **`10 / 11` benchmarks with ZERO regressions** and **beat or tied `M1` on `9 / 11` greedy benchmarks while writing shorter responses on all 11**: **`GSM-Plus` `74.7%`** (`+9.33 pp` vs. Base `65.3%`, 95% CI `[+4.00, +14.67]`, exact McNemar $p = 0.0013$, **first individual benchmark surviving 11-benchmark Holm-Bonferroni correction at $p_{\text{Holm}} = 0.0144 < 0.05$**), **`GSM8K` `84.0%`** (`+7.33 pp`, $p = 0.0127$, `0.0%` truncation), `AMC23` `40.0%` (`+12.5 pp`), `MATH-500` `64.0%`, first greedy `AIME25` solve (`3.3%`, clean unboxed derivation `504`), **`AIME24` truncation nearly halved (`43.3% → 23.3%`)**, `60k` fewer training tokens (`930k` vs. `990k`), and superior `MATH-500` sampled performance (`Pass@1` `58.8%` vs. `56.8%`, `Maj@8` **`78.1%` vs. `68.8%`**, `Pass@16` `90.6%` vs. `87.5%`).
  - **`M1 (Dr. GRPO)`** leads on contamination-free `GSM-Symbolic (main)` (**`74.0%`** vs. Base `62.7%`, `+11.33 pp`, exact McNemar $p = 0.0076$, vs. `M2`'s `68.7%`) and ties `M2` on `AMC23` (`40.0%`) and `ProcMath-OOD Pass@16` (`93.8%` vs. Base `90.6%`).
  - **Honest `M2 vs. M1` Paired Comparison:** On pooled `1,300`-problem greedy accuracy (exploratory aggregate), `M2` (`69.00%`) and `M1` (`68.15%`) both strongly beat `Base` (`64.31%`, $p = 1.25 \times 10^{-6}$ and $p = 5.0 \times 10^{-4}$), while `M2 vs. M1` (`+0.85 pp`, $p = 0.367$) is **not statistically significant on aggregate greedy accuracy** — `M2`'s clearest verified advantages are **token discipline (`11/11` shorter), truncation control (`AIME24` halved), counterfactual retention (`92.7%` vs. `88.0%`), and `MATH-500 Maj@8`/`Pass@16`**.
- **Key Methodological & Negative Results (Red-Team Audits #3 & #4 — Openly Reported):**
  1. **Audit #3 Format-Extraction Confounder (`+5` to `+38 pp`):** Strict `\boxed{}` evaluation falsely inflated `M1`'s `procmath_counterfactual` delta to `+33.3 pp` when true format-deconfounded accuracy actually **declined `-4.67 pp`** (`92.7% → 88.0%`) because `Base` wrote correct prose answers without `\boxed{}`. (`M2-DAPO` erased that regression, restoring `92.7%`.)
  2. **Audit #4 Truncated-Unboxed Grader Leakage & Mechanistic Corrections:** Independent audit of `M2` caught `3` greedy (`amc23`: `1` in `M1`, `2` in `M2`) and `30` `Pass@16` samples where truncated unboxed completions (`hit_max_tokens=True`, including infinite repetition loops) matched an intermediate number via fallback regex. Enforcing `require_box=hit_max` symmetrically across `Base`, `M1`, and `M2` eliminated 100% of these false positives (`amc23` corrected to exact `40.0%` tie for `M1` & `M2`). Audit #4 also established that (a) `M2` and `M1` had **nearly identical final-40-step mean entropy (`0.225` vs. `0.231`)** despite single-step noise, and (b) `DAPOFilterGRPOTrainer`'s batch-level check fired only `1 / 120` batches (`filtered_silent_groups=1`) because soft overlong shaping added non-zero variance across 4-prompt batches — proving `M2`'s efficiency gains came from token-level loss + soft overlong shaping + truncated masking + Clip-Higher rather than dynamic prompt resampling.
  3. **Zero-KL `Pass@16` Ceiling & Shared OOD Failure (H3 Preview):** Both `M1` (`87.5%`, `-6.2 pp`) and `M2` (`90.6%`, `-3.1 pp`) sit below untrained Base's `93.8%` `MATH-500 Pass@16` (replicating Yue et al.), both regressed identically **`-13.6 pp`** on unseen `polynomial_multiplication` (`22.7% → 9.1%`), and both still truncate at `46.7%` on `AIME25` with hallucinated ` ```output ` blocks (motivating Track 3 `TIR-Dr. GRPO`).
  4. **H1 Still Pending Stage D Controls:** Spurious controls `C1 (random0.5)` and `C2 (box_only_format)` are queued for the next session; **H1 remains strictly hedged** until those causal comparisons finish.
- **Preregistration & Literature:** [reports/preregistration.md](reports/preregistration.md) | [reports/literature-review.md](reports/literature-review.md) | [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md)
- **Red-Team Audit Trail:** [Review #1](reports/reviews/review-01-preregistration.md) | [Review #2](reports/reviews/review-02-code-and-smoke-audit.md) | [Review #3 (`M1` Results)](reports/reviews/review-03-m1-results.md) | [Review #4 (`M2` Results & Truncation Audit)](reports/reviews/review-04-m2-results.md)
- **Published Models (HF Collection):** [`M1 Dr. GRPO`](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42) | [`M2 DAPO`](https://huggingface.co/BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42) | [Live Progress Tracker](reports/progress.md)
<!-- AUTO_HIGHLIGHTS_END -->

---

## Visual Paper Summaries & Architecture

| Architecture Diagram | X/Twitter One-Image Summary | NeurIPS Conference Poster |
| :---: | :---: | :---: |
| ![Architecture](reports/figures/architecture_diagram.png) | ![Twitter Summary](reports/figures/twitter_summary.png) | ![NeurIPS Poster](reports/figures/neurips_poster.png) |

![Benchmark Accuracy](reports/figures/accuracy_comparison.png)

---

## System & Experimental Architecture

```mermaid
flowchart LR
    subgraph Data["1. Decontaminated Data & Procedural Suite"]
        D1["Mix-Train (8-gram Deduped)<br/>GSM8K + Hendrycks MATH + ProcMath-Train"]
        D2["DAPO-Math-17k (en) &<br/>OpenR1-Math-220k (Filtered)"]
        D3["iGSM-Style DAG Curriculum<br/>(Track 4: 0% Pre-Training Leakage)"]
    end

    subgraph Train["2. Modular Training Engines (WSL2 RTX 5070 8GB sm_120)"]
        T1["Track 1: TRL GRPOTrainer<br/>Dr. GRPO / DAPO (+filter_groups) / GRPO<br/>+ RFT + Spurious Controls (random0.5, format)"]
        T2["Track 2: Distillation + RLVR<br/>High-Rank LoRA SFT (r=64) -> Dr. GRPO (r=16)"]
        T3["Track 3: Tool-Integrated RLVR<br/>rollout_func + AST Python/SymPy Sandbox<br/>env_mask=0 on stdout tokens"]
        T4["Track 4: Scratch-Math-35M<br/>Single-Digit Tok + Abacus Embeddings<br/>True Dr. GRPO vs Random0.5 vs SFT"]
    end

    subgraph Eval["3. 3-Tier Verifiable Evaluation (math-verify + SymPy)"]
        E1["Tier A (Contamination-Free & Perturbations)<br/>ProcMath-ID / ProcMath-OOD / Counterfactuals<br/>GSM-Symbolic (main/p1/p2) + GSM-Plus"]
        E2["Tier B (Standard Literature)<br/>GSM8K Test (1,319) + MATH-500"]
        E3["Tier C (Competition Diagnostics)<br/>AMC23 (40) + AIME24 (30) + AIME25 (30)<br/>Pass@1, Maj@8, Pass@16 (T=0.6)"]
    end

    subgraph Pub["4. Reproducible Reporting & Live Monitoring"]
        P1["Live FastAPI Dashboard<br/>(Reward, Acc, Entropy, VRAM, Live Outputs)"]
        P2["math-rlvr build-reports<br/>Bootstrap 95% CIs, McNemar, Holm-Bonferroni<br/>paper.pdf + Figures + GH Pages Site"]
    end

    Data --> Train --> Eval --> Pub
```

---

## Evaluation Comparison Table (Auto-Generated — Zero Hand-Typed Numbers)

<!-- AUTO_RESULTS_TABLE_START -->
| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | A | `Qwen/Qwen2.5-Math-1.5B` | `none` / `none` | 42 | 65.3% [57.3, 72.7] | 62.7% [54.7, 70.0] | 76.7% [70.0, 83.3] | 60.7% [52.7, 68.0] | 93.8% | 369 |
| `M1-DRGRPO-QWEN25M-S42` | B | `Qwen/Qwen2.5-Math-1.5B` | `dr_grpo` / `true_math` | 42 | 67.3% [60.0, 74.7] | 74.0% [66.7, 80.7] | 81.3% [74.7, 87.3] | 63.3% [55.3, 70.7] | 87.5% | 480 |
| `M2-DAPO-QWEN25M-S42` | C | `Qwen/Qwen2.5-Math-1.5B` | `dapo` / `true_math` | 42 | 68.0% [60.0, 75.3] | 68.7% [61.3, 76.0] | 84.0% [78.0, 89.3] | 64.0% [56.7, 71.3] | 90.6% | 448 |
<!-- AUTO_RESULTS_TABLE_END -->

---

## Concrete Model Outputs vs. Ground Truth (Side-by-Side)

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

## Format-Extraction Bias Audit (Red-Team Audit #3 — Auto-Generated)

**Why this matters (plain language):** If you only check answers wrapped inside `\boxed{...}`, an untrained model that writes *"Therefore, Nadia packed a total of 171 glass vials."* gets scored **0%**, making RLVR look like it invented `+33.3%` new math ability when it mostly taught `\boxed{}` formatting! After our independent [Red-Team Audit #3](reports/reviews/review-03-m1-results.md) upgraded the evaluation-only lenient extractor (keeping `require_box=True` strictly unchanged during RLVR training), base `GSM8K` calibrated to **`76.7%`** (matching Qwen's published `76.8%` technical report), and we now report **both** format-deconfounded and strict `\boxed{}` accuracy side by side:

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

### Plain-Language Summary: Where `M1 (Dr. GRPO)` & `M2 (DAPO)` Got Better vs. Worse Than Untrained Base
- **Where `M2 (DAPO)` improved over both Base and `M1`:** `GSM8K` (`76.7% → 84.0%`, `0%` truncation), `GSM-Plus` (`65.3% → 74.7%`, `0%` truncation), `AMC23` (`27.5% → 45.0%`), `MATH-500` (`60.7% → 64.0%`), `ProcMath-OOD` (`65.3% → 68.0%`), first greedy `AIME25` solve (`3.3%`), halved `AIME24` truncation (`43.3% → 23.3%`), erased `M1`'s counterfactual drop (`88.0% → 92.7%`), cut `MATH-500 Pass@16` narrowing in half (`87.5% → 90.6%`), and stayed shorter across all 11 benchmarks (`60k` fewer training tokens).
- **Where `M1 (Dr. GRPO)` still leads:** Contamination-free `GSM-Symbolic (main)` (`62.7% → 74.0%`, `+11.33 pp`, $p=0.0076$, vs. `M2`'s `68.7%`).
- **Where both RLVR models still fall short / show trade-offs:** Both sit below Base's `93.8%` `MATH-500 Pass@16` ceiling (`M1` `87.5%`, `M2` `90.6%`), both truncate at `46.7%` on `AIME25` while fabricating ` ```output ` Python blocks without a real interpreter, and **H1 stays strictly hedged** until Stage D spurious controls (`C1 random0.5`, `C2 box_only_format`) complete.

---

## Live Run Status & How Current / Planned Runs Differ From Completed Runs (Auto-Generated)

Full 38-run specifications and GPU budgets live in [reports/planned-runs.md](reports/planned-runs.md) and [configs/runs.yaml](configs/runs.yaml):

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

## Planned Runs Overview (38 Sequential Runs)

Full per-run specifications, exact hyperparameter diffs, and estimated GPU budgets are documented in [reports/planned-runs.md](reports/planned-runs.md):

- **Stage A (`Runs 00–05`):** GPU smoke test + all untrained baselines (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B` no-think & think, `unsloth/Llama-3.2-1B-Instruct`) and zero-shot TIR control.
- **Stage B (`Run 06` — 12h Milestone):** First single-seed main model (`M1-DRGRPO-QWEN25M-S42`) + HF/GitHub push + Red-Team Audit #3.
- **Stage C (`Runs 07–09`):** Additional single-seed main models (`DAPO`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) + Red-Team Audit #4.
- **Stage D (`Runs 10–13`):** Trained spurious-reward controls (`random0.5` & `box_only_format` across families).
- **Stage E (`Runs 14–15`):** Trained baselines (`Vanilla GRPO` & matched-compute `RFT`).
- **Stage F (`Runs 16–20`):** Causal ablations (clipping on/off `num_iterations=1` vs. `2`, `r1` vs. `qwen_math` template, KL $\beta$, `scale_rewards`, DAPO `filter_groups`) + Red-Team Audit #5.
- **Stage G (`Runs 21–26`):** 3-seed sweep (`42`, `1337`, `2026`), LoRA rank sweep (`r ∈ {4, 16, 64}`), and learning-rate sweep (`5e-6`, `2e-5`, `5e-5`) + Red-Team Audit #6.
- **Stage H (`Runs 27–37`):** Track 2 (`SFT-Only` & `SFT → Dr. GRPO`), `Qwen3-1.7B` thinking RLVR, Track 3 (`TIR-Dr. GRPO` Python/SymPy sandbox + random control, Red-Team Audit #7), and Track 4 (zero-contamination from-scratch 35M Transformer + Abacus ablation + RLVR/control/SFT, Final Audit #8).

---

## Data Flow: What Happens When You Run the Project

1. **Decontamination & Procedural Generation:** `math-rlvr prepare-data` downloads HF pools to `D:\AI\shared\huggingface`, generates seed-disjoint `ProcMath-Train`, `ProcMath-ID`, `ProcMath-OOD`, and `ProcMath-Counterfactual` sets, runs word-level 8-gram + 13-gram deduplication against every eval split, and emits `results/audits/leakage_<pool>.json`.
2. **Training & Live Telemetry:** `math-rlvr train --run-id <RUN_ID>` launches WSL2 Blackwell GPU training via `trl.GRPOTrainer` / `SFTTrainer`, writes step-level metrics and full verbatim prompts/generations to `logs/runs/<run_id>/`, saves resumable LoRA checkpoints every 40 steps to `D:\AI\training-llms-for-math\checkpoints`, and feeds the real-time dashboard (`math-rlvr dashboard` at `http://127.0.0.1:8765`).
3. **Verifiable Evaluation:** `math-rlvr evaluate --run-id <RUN_ID>` runs batched greedy (`Pass@1`) and sampled (`Pass@1`, `Maj@8`, `Pass@16` at `T=0.6, top_p=0.95`) evaluation across Tiers A–C using `math-verify` + SymPy, writing immutable JSONL logs to `results/evals/<run_id>/`.
4. **Reproducible Reporting:** `math-rlvr build-reports` reads `results/`, computes paired bootstrap 95% CIs, exact McNemar tests, and Holm-Bonferroni corrections, regenerates all plots (including X/Twitter & NeurIPS poster diagrams), updates `README.md` & `reports/experiments/experiments.md`, compiles `reports/paper.pdf`, and builds the static interactive explorer in `site/`.

---

## Features & Technologies

- **Training & PEFT:** Python 3.12 (`uv`), PyTorch `>=2.7` CUDA 12.8 (`sm_120`), Hugging Face `trl`, `transformers`, `peft`, `accelerate`, `bitsandbytes`.
- **Symbolic Verification & Procedural Math:** `math-verify`, `latex2sympy2-extended`, `sympy`, `reasoning-gym`, `RandomCalculation`, AST-restricted Python/SymPy subprocess sandbox.
- **Statistical & Visual Publishing:** `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `plotly`, `fastapi` + `uvicorn` (live monitor), LaTeX `pdflatex` (`reports/paper.pdf`), GitHub Actions → GitHub Pages (`site/`).

---

## Installation, Setup & Reproducibility

### Prerequisites
- Windows 11 with WSL2 Ubuntu + NVIDIA driver supporting CUDA 12.8+ (verified on RTX 5070 Laptop `8 GB`, `sm_120`)
- [`uv`](https://docs.astral.sh/uv/), `git`, `gh`, `hf`, and `pdflatex` (for compiling `reports/paper.pdf`)

### Setup
```powershell
git clone https://github.com/BurnyCoder/training-llms-for-math.git
cd training-llms-for-math
Copy-Item .env.example .env

# 1. Local Windows CPU environment (tests, data checks, reporting, dashboard)
uv sync --python 3.12 --group dev

# 2. WSL2 Ubuntu CUDA 12.8 (sm_120) GPU environment (on fast Linux ext4, models on D:\AI)
wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/Happy/Documents/projects/training-llms-for-math && bash scripts/setup_wsl_env.sh"
```

### Running Tests, Training, Monitoring & Rebuilding Reports
```powershell
# Unit tests (TDD suite)
uv run pytest tests/unit -v

# Start live real-time training dashboard (http://127.0.0.1:8765)
uv run math-rlvr dashboard

# Run GPU smoke test or any numbered experiment in WSL2
.\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main run --run-id SMOKE-00"
.\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main run --run-id M1-DRGRPO-QWEN25M-S42"

# Regenerate ALL tables, figures, paper.pdf, README stats, and GitHub Pages site
uv run math-rlvr build-reports
```

---

## Roadmap & To-Do List

- [x] Literature review, SoTA codebase audit, preregistration, and planned 38-run matrix
- [x] Red-Team Review #1 (pre-results methodology audit)
- [x] Core modular package (`src/math_rlvr/`) + full unit & GPU integration TDD suite (`29/29` passing)
- [x] Red-Team Audit #2 (code, math, leakage, and anti-reward-hacking review + `SMOKE-00` verified)
- [x] Stage B (`Run 06` — 12h Milestone): `M1-DRGRPO-QWEN25M-S42` + `Run 01` baseline + HF Collection upload + Red-Team Audit #3 (format-extraction bias caught & resolved)
- [x] Stage C (`Run 07`): `M2-DAPO-QWEN25M-S42` full 1,920-rollout training + 11-benchmark & 5-benchmark `Pass@16` eval + HF Collection upload + Red-Team Audit #4 (truncated-unboxed grader guard & mechanistic attribution)
- [ ] *(Postponed to next session)* Upgrade `DAPOFilterGRPOTrainer` to prompt-level math-accuracy `filter_groups` before multi-seed DAPO runs; complete Stage A/C cross-family models (`Runs 02–05, 08–09`: `Qwen3-1.7B` & `Llama-3.2-1B-Instruct`)
- [ ] *(Next session)* Stages D–G (`Runs 10–26`): Spurious controls (`C1–C4`), trained baselines (`B1–B2`), ablations (`A1–A5`), 3-seed & HP sweeps + Red-Team Audits #5–6
- [ ] *(Next session)* Stage H (`Runs 27–37`): Track 2 (`SFT → Dr. GRPO`), Track 1B (`Qwen3-Think`), Track 3 (`TIR-Dr. GRPO` Python/SymPy sandbox), Track 4 (`Scratch-Math-35M`) + Red-Team Audits #7–8
- [ ] Final `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, live GitHub Pages explorer, and Final Independent Scientific Audit #8

---

## Key Upstream References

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
