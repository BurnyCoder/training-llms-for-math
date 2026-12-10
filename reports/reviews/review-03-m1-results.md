# Red-Team Audit #3: Independent NeurIPS Review of First Main Method (`Run 06: M1-DRGRPO-QWEN25M-S42`) vs. Untrained Base (`Run 01`)

**Reviewer Persona:** Independent Adversarial NeurIPS Reviewer (Methodology, Statistics, Leakage & Anti-Reward-Hacking Auditor)  
**Date:** 2026-12-10  
**Scope Audited:** `M1-DRGRPO-QWEN25M-S42` training logs (`1,920` rollouts / `239` steps), `results/audits/leakage_mix_train.json`, raw per-problem completions across all 11 benchmarks (`1,300` greedy + `2,624` sampled `Pass@16` completions per model), `src/math_rlvr/verifiers/math_grader.py`, `src/math_rlvr/reporting/`, `README.md`, `reports/paper.pdf`, and Hugging Face card `BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42`.

---

## 1. Critical Findings Uncovered & Resolved During This Audit

### Finding 3.1 (CRITICAL — CAUGHT & RESOLVED): Severe Format-Extraction Bias Inflating Base-vs-RLVR Deltas by `+5` to `+38 pp`
- **What the audit uncovered:** Before accepting `M1`'s initial headline numbers (`+33.3 pp` on `procmath_counterfactual`, `+26.7 pp` on `gsm_symbolic_main`, `+12.7 pp` on `gsm8k`), we inspected raw `format_no_answer` and `wrong_unboxed` completions from `EVAL-BASE-QWEN25M`.
  - On `procmath_counterfactual`, **55 / 55 (`100%`)** of `Base`'s `format_no_answer` completions actually derived the exact right answer in clean prose (e.g., `"Therefore, Nadia packed a total of 171 glass vials."`), omitting `\boxed{}` and using verbs like `"packed"` / `"has"` / `"will pay"` instead of `"is"` / `"="`.
  - On `gsm_symbolic_main` (`24/31`) and `gsm8k` (`10/11`), the same pattern occurred, plus unit-suffixed clauses (`"80 crackers"`, `"35 cars"`, `"30 eggs"`) failed `math-verify` parsing inside `\boxed{...}` wrappers.
  - On `procmath_ood`, pure-English concluding phrases (`"already in its simplest form"`) preempted numeric fallback.
- **Impact:** Under strict `\boxed{}` (or naive `"is/="` regex), **`100%` of the apparent `+33.3 pp` gain on `procmath_counterfactual` was a pure formatting artifact** — true deconfounded accuracy actually **dropped `-4.67 pp` (`92.7% -> 88.0%`)**! On `gsm_symbolic_main`, `+16.1 pp` of the apparent `+27.4 pp` strict-box gain was formatting, leaving a **genuine `+11.33 pp` reasoning gain** (`62.7% -> 74.0%`, exact McNemar $p = 0.0076$).
- **Resolution & External Validation:** Upgraded `extract_final_answer_text(..., allow_fallback=True)` in `src/math_rlvr/verifiers/math_grader.py` (with prose-unit stripping, pure-English rejection, negative-fraction sign preservation, and final-line fallback matching `Qwen2.5-Math/evaluation/parser.py` & `lm-evaluation-harness`), added 5 regression tests in `tests/unit/test_math_grader.py` (28/28 passing), kept `require_box=True` RLVR rewards strictly unchanged, and identically re-graded all saved `Run 01` and `Run 06` greedy + `Pass@16` JSONLs. Re-graded base `GSM8K` (`76.7%`) now matches Qwen's published `Qwen2.5-Math-1.5B` report (`76.8%`) within `0.1 pp`.

### Finding 3.2 (HIGH — OPEN, TO BE TESTED BY STAGE D CONTROLS): Hypothesis H1 Cannot Be Claimed Yet Without `C1 (random0.5)` and `C2 (box_only_format)`
- **Adversarial critique:** While `M1` beats `Base` by `+11.33 pp` ($p = 0.0076$, 95% CI `[+3.98, +19.33]`) on `gsm_symbolic_main`, **11-benchmark Holm-Bonferroni adjustment yields $p_{\text{Holm}} = 0.084$** (above our strict pre-registered $\alpha = 0.01$ threshold), and `procmath_ood` moved only `+2.00 pp` (`65.3% -> 67.3%`, $p = 0.607$) while `polynomial_multiplication` dropped `-13.6 pp` (`22.7% -> 9.1%`). Moreover, we have **not yet run** `C1 (random0.5)` or `C2 (box_only_format)` to rule out PPO clipping bias (Shao et al., 2025)!
- **Required scientific discipline:** We MUST **NOT** claim H1 is confirmed yet. All current claims are strictly hedged as *preliminary Base-vs-`M1` comparisons awaiting Stage D spurious controls (`C1`, `C2`), Stage C (`M2–M4`), and larger-sample verification*.

### Finding 3.3 (MEDIUM — OBSERVED MECHANISTIC TRADE-OFF): Zero-KL `Pass@16` Narrowing & Competition Truncation
- **Evidence:** On `MATH-500` ($N=32$), `M1` narrowed `Pass@16` by **`-6.2 pp`** (`93.8% -> 87.5%`) and `Maj@8` by `-3.1 pp` (`75.0% -> 71.9%`), while `AIME24/25` truncation surged from `20%/30%` to `43.3%/46.7%` and mean completion length rose across every benchmark (`+37` to `+203` tokens).
- **Actionable next tests:** Directly motivates (a) **`Run 07 (M2-DAPO)`** with truncated-completion masking + soft overlong shaping + Clip-Higher `0.28`, (b) **`Run 18 (A3-KL004)`** testing whether `beta=0.04` preserves `MATH-500 Pass@16`, and (c) **`Run 31 (T3-TIR-DRGRPO)`** replacing hallucinated ` ```output ` blocks with a real SymPy sandbox.

### Finding 3.4 (MEDIUM — RESOLVED): Silent Broken Line Plot in `training_dynamics.png` & Stale `README.md` Header
- Visual inspection caught that TRL's odd-step logging under `num_iterations=2` inserted `NaN` on even steps, preventing `Training Reward` and `Mean Completion Length` lines from rendering in `training_dynamics.png`, and `README.md` line 27 still read `"0 / 38 runs executed"`. Fixed `plot_training_dynamics` with non-null filtering + 10-step rolling mean (visually verified clean) and updated `README.md`, `experiments.md`, `paper.tex` date/backticks, and `progress.md`.

---

## 2. Independent Verification Checklist

| Audit Dimension | Status | Evidence |
| :--- | :-: | :--- |
| **Data Leakage & Decontamination** | **PASS** | `results/audits/leakage_mix_train.json` pruned `2,105 / 16,973` (`12.4%`) 8-gram overlapping rows (`1,001` at 13-gram) across all 11 eval benchmarks prior to training. |
| **Anti-Reward-Hacking Verification** | **PASS** | Spot-checked late rollouts (`Steps 46, 96, 156, 239`); `M1` performs genuine step-by-step math with single final `\boxed{}`. Zero multi-box shotgun gaming or reward collapse (`grad_norm 0.008–0.011`, `entropy 0.43 -> 0.22`). |
| **Paired Evaluation Determinism** | **PASS** | Locked `EVAL_BENCHMARK_SEED = 42` in `evaluator.py`; exact `N=150` (Tiers A/B), `40/30/30` (Tier C), and `N=32` (`MATH-500`/`ProcMath-OOD` `Pass@16`) 1:1 paired between `Run 01` and `Run 06`. |
| **Zero Hand-Typed Numbers** | **PASS** | All summary tables, 95% CIs, McNemar $p$-values, figures, `paper.pdf`, `site/`, and HF Model Card regenerated via `uv run math-rlvr build-reports` + `upload-hf`. |
| **Format-Bias Deconfounding** | **PASS (Post-Fix)** | Caught & resolved Finding 3.1; both deconfounded lenient and strict `\boxed{}` metrics reported side by side. |
| **Negative Results Reported Openly** | **PASS** | `-4.67 pp` on `procmath_counterfactual`, `-6.2 pp` `MATH-500 Pass@16` narrowing, `-13.6 pp` on `polynomial_multiplication`, and `43–47%` `AIME` truncation highlighted prominently. |

---

## 3. Audit Verdict

**Verdict:** **PASS WITH HEDGED CLAIMS — APPROVED TO PROCEED TO STAGE C (`Run 07: M2-DAPO-QWEN25M-S42`) & STAGE D SPURIOUS CONTROLS.**  
`Run 06 (M1)` successfully completed the 12-hour initial milestone, learned genuine reasoning improvements on `GSM-Symbolic (main)` (`+11.33 pp`, $p = 0.0076$) and `AMC23` (`+15.0 pp` greedy / `+8.1 pp` `Avg@16`), and uncovered a crucial format-extraction bias trap (`+5` to `+38 pp`) that is now permanently eliminated across all remaining 32 runs.
