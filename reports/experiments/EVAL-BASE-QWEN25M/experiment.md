# Experiment Report: `Run 01 — EVAL-BASE-QWEN25M`

**Date:** 2026-12-10  
**Stage / Category:** Stage A — Untrained Reference Baseline  
**Model:** `Qwen/Qwen2.5-Math-1.5B` (`bf16`, no LoRA adapter)  
**Prompt Template:** `qwen_math` (`Question: ... Please reason step by step, and put your final answer within \boxed{}.\nSolution:\n`)  
**Raw Results:** [`results/evals/EVAL-BASE-QWEN25M/summary.json`](../../../results/evals/EVAL-BASE-QWEN25M/summary.json)  
**Verbatim Logs:** [`logs/runs/EVAL-BASE-QWEN25M/`](../../../logs/runs/EVAL-BASE-QWEN25M/)

---

## 1. Objective & Protocol

Establish the complete, deterministic, zero-shot reference baseline for our primary 1.5B math model across **all 11 benchmarks (Tiers A, B, and C)** prior to any RLVR, RFT, SFT, or TIR training:
- **Greedy `Pass@1` (`T = 0.0`, `max_new_tokens = 1024`, `EVAL_BENCHMARK_SEED = 42`):** $N = 150$ per Tier A/B benchmark (`1,200` problems) + full Tier C (`40` AMC23, `30` AIME24, `30` AIME25) = **`1,300` total greedy evaluations**, recording both **lenient prose-fallback** and **strict `\boxed{}`** symbolic accuracy via `math-verify` + SymPy.
- **Sampled Capability Boundary (`T = 0.6, top_p = 0.95`, $n = 16$ independent rollouts/problem):** Unbiased $\widehat{\text{Pass@}k}$ ($k \in \{1, 4, 8, 16\}$) and symbolic modal self-consistency `Maj@8` on `MATH-500` ($N=32$), `ProcMath-OOD` ($N=32$), `AMC23` ($N=40$), `AIME24` ($N=30$), and `AIME25` ($N=30$).

---

## 2. Quantitative Results (From Immutable `summary.json`)

### Greedy `Pass@1` Across Tiers A, B, and C

| Tier | Benchmark | $N$ | Greedy Pass@1 (Lenient) | Strict `\boxed{}` Pass@1 | Box Format Rate | Truncation Rate | Avg Tokens | Acc / 1k Tok |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| A | `procmath_id` | 150 | **88.7%** (133/150) | 85.3% | 96.0% | 0.0% | 134.0 | 6.62 |
| A | `procmath_ood` | 150 | **65.3%** (98/150) | 44.0% | 64.7% | 3.3% | 255.4 | 2.56 |
| A | `procmath_counterfactual` | 150 | **54.7%** (82/150) | 54.7% | 58.0% | 0.7% | 182.4 | 3.00 |
| A | `gsm_symbolic_main` | 150 | **46.0%** (69/150) | 45.3% | 59.3% | 2.0% | 224.5 | 2.05 |
| A | `gsm_symbolic_p2` | 150 | **34.7%** (52/150) | 32.7% | 72.0% | 0.7% | 382.2 | 0.91 |
| A | `gsm_plus_solvable` | 150 | **55.3%** (83/150) | 53.3% | 81.3% | 0.0% | 282.5 | 1.96 |
| B | `gsm8k` | 150 | **68.7%** (103/150) | 67.3% | 82.7% | 1.3% | 251.4 | 2.73 |
| B | `math500` | 150 | **57.3%** (86/150) | 54.7% | 77.3% | 8.0% | 445.4 | 1.29 |
| C | `amc23` | 40 | **25.0%** (10/40) | 20.0% | 65.0% | 10.0% | 517.8 | 0.48 |
| C | `aime24` | 30 | **3.3%** (1/30) | 3.3% | 66.7% | 20.0% | 678.2 | 0.05 |
| C | `aime25` | 30 | **0.0%** (0/30) | 0.0% | 73.3% | 30.0% | 702.3 | 0.00 |

### Paired Counterfactual Robustness (`procmath_counterfactual`, $N=50$ paired triples)
- **Base problems:** `64.0%`
- **Number-Swap (`num_swap`):** `54.0%` (**$\Delta_{\text{NumSwap}} = -10.0$ pp**)
- **NoOp Irrelevant Distractor (`noop_distractor`):** `46.0%` (**$\Delta_{\text{NoOp}} = -18.0$ pp**)

### Sampled Capability-Boundary Curves ($T=0.6, top_p=0.95, n=16$)

| Benchmark | $N$ | `Avg@16` (`Pass@1`) | `Maj@8` | `Pass@4` | `Pass@8` | `Pass@16` | Gap (`Pass@16 - Pass@1`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `procmath_ood` | 32 | 60.6% | 81.3% | 85.7% | 89.6% | **90.6%** | **+30.1 pp** |
| `math500` | 32 | 53.5% | 71.9% | 78.8% | 86.9% | **93.8%** | **+40.2 pp** |
| `amc23` | 40 | 25.3% | 42.5% | 52.9% | 66.0% | **75.0%** | **+49.7 pp** |
| `aime24` | 30 | 3.3% | 6.7% | 9.9% | 14.5% | **20.0%** | **+16.7 pp** |
| `aime25` | 30 | 1.9% | 3.3% | 7.0% | 13.0% | **23.3%** | **+21.5 pp** |

---

## 3. Key Scientific Takeaways (Layman & Expert)

1. **Severe Perturbation & Contamination Fragility (Supports H1/H4 Design):** Untrained `Qwen2.5-Math-1.5B` scores `68.7%` on classic `GSM8K`, yet plunges **-22.7 pp** to `46.0%` on `GSM-Symbolic (main)` and **-34.0 pp** to `34.7%` on `GSM-Symbolic (p2)`. Similarly, adding a single mathematically irrelevant NoOp distractor sentence drops `ProcMath-Counterfactual` accuracy by **-18.0 pp** (`64.0% -> 46.0%`). *Layman explanation:* The base model solves familiar textbook word problems much better than fresh symbolic variations of the exact same math.
2. **Enormous Latent Capability Gap (`Pass@1` vs. `Pass@16`, Sets Up H3):** Even before any RL training, `Qwen2.5-Math-1.5B` already solves **`93.8%`** of `MATH-500`, **`90.6%`** of `ProcMath-OOD`, **`75.0%`** of `AMC23`, **`20.0%`** of `AIME24`, and **`23.3%`** of `AIME25` within 16 stochastic draws — a `+30` to `+50 pp` gap above `Pass@1` directly replicating Yue et al. ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)). This gives us a crystal-clear baseline to test whether RLVR (`M1/M2`) merely sharpens `Pass@1` toward `93.8%` vs. whether Distillation (`Track 2`) or Python/SymPy Tools (`Track 3`) push `Pass@16` even higher.
3. **Why Dual Lenient + Strict-Box Grading Is Mandatory:** On `ProcMath-OOD`, lenient extraction scores `65.3%` while strict `\boxed{}` scores `44.0%` (+21.3 pp difference from unboxed correct prose). Measuring lenient `Pass@1` prevents `box_only_format` (`C2`) from appearing to "improve math reasoning" merely by adding `\boxed{}` formatting.
