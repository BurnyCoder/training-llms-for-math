# Red-Team Review #1: Pre-Results Experimental Design & Preregistration Audit

**Reviewer Persona:** Adversarial NeurIPS Area Chair & Methodology Reviewer  
**Date:** 2026-12-09  
**Reviewed Artifacts:** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `README.md`

---

## Summary Assessment

The pre-registered research program addresses three genuinely open, high-impact scientific questions in small-LLM mathematical post-training (GRPO optimization bias, spurious-reward clipping/contamination artifacts, and Pass@k capability boundaries across RLVR, SFT distillation, Tool-Integrated RLVR, and a zero-contamination from-scratch control). Grounding every algorithm and verifier directly in audited upstream repositories (`huggingface/trl`, `open-r1`, `understand-r1-zero`, `Spurious_Rewards`, `ToRL`, `verl-recipe/dapo`, `reasoning-gym`, `LLM-Math-Evaluation`) is a major methodological strength.

However, a rigorous pre-execution review surfaces **six substantive methodological risks** that MUST be resolved in the preregistration and run matrix **before** writing code or running experiments.

---

## Major Findings & Required Fixes

### Finding 1 (High): In-Distribution vs. Out-of-Distribution Procedural Leakage in `ProcMath`
- **Critique:** In the initial draft, `Mix-Train` includes `ProcMath-Train` while Tier A evaluates on `ProcMath-Test`. If both splits draw from the *same* `reasoning-gym` task templates and `RandomCalculation` operator depths, improvements on `ProcMath-Test` prove **contamination-free in-distribution procedural generalization**, NOT out-of-distribution (OOD) mathematical transfer! A skeptical reviewer will argue the RL policy simply memorized the `reasoning-gym` task schemas.
- **Required Fix:** Strictly partition `ProcMath` into two disjoint evaluation suites:
  - **`ProcMath-ID`** (unseen random seeds of templates present in `ProcMath-Train`: `basic_arithmetic`, `chain_sum`, `simple_equations`, `fraction_simplification`, `RandomCalculation op <= 3`).
  - **`ProcMath-OOD`** (**completely held-out task families and higher structural complexity NEVER seen during training**: `polynomial_equations`, `polynomial_multiplication`, `gcd`, `lcm`, `prime_factorization`, `RandomCalculation op >= 4`, plus `ProcMath-Counterfactual` NoOp/NumSwap pairs!). Make `ProcMath-OOD` + `GSM-Symbolic` the primary Tier A targets for H1/H4.

### Finding 2 (High): Compute-Budget Confound in DAPO `filter_groups` Dynamic Sampling
- **Critique:** DAPO (`Run 07: M2`) resamples silent zero-variance groups up to `max_num_gen_batches=3`. If `M2` runs the same number of **optimizer steps** as `M1 (Dr. GRPO)` and `B1 (Vanilla GRPO)`, `M2` consumes up to **2×–3× more rollout generations and verifier queries**! Comparing `M2` vs. `M1` at equal optimizer steps without controlling total rollout budget is a classic RL compute-accounting flaw.
- **Required Fix:** Log BOTH `optimizer_steps` AND `total_rollout_generations` / `total_generated_tokens` / `wall_clock_seconds` on every step, and compare `M1`, `M2`, `B1`, and `B2 (RFT)` under **matched total rollout budget** (stopping DAPO when total rollouts match `M1`'s rollout count, AND plotting accuracy vs. total rollout tokens as well as vs. optimizer steps!).

### Finding 3 (Medium-High): Statistical Under-Powering on Tier C (`AMC23`, `AIME24`, `AIME25`)
- **Critique:** `AMC23` ($N=40$), `AIME24` ($N=30$), and `AIME25` ($N=30$) are tiny benchmarks; a single flipped problem changes greedy `Pass@1` by $3.3$ pp, producing $\pm 15$ pp confidence intervals that cannot statistically separate models.
- **Required Fix:** Designate Tier C explicitly as **secondary competition diagnostics** evaluated using **`Avg@16`** (mean accuracy across all 16 sampled completions, cutting variance by ~4×!) alongside `Maj@8` and `Pass@16`, while anchoring all confirmatory hypothesis tests (H1–H5) on high-$N$ Tier A & B benchmarks (`ProcMath-OOD` $N=500$, `ProcMath-Counterfactual` $N=300$ pairs, `GSM-Symbolic` $N=500$/config, `GSM-Plus` solvable subset, `GSM8K` $N=1,319$, `MATH-500` $N=500$).

### Finding 4 (Medium): `GSM-Plus` `critical_thinking` Unsolvable Items Break Symbolic Graders
- **Critique:** `qintongli/GSM-Plus` includes 8 perturbation categories; `critical_thinking` contains unsolvable/insufficient-information problems whose ground truth is `"None"` (not a mathematical expression). Passing `"None"` through `math-verify` causes parse skips or silent scoring bugs!
- **Required Fix:** Explicitly partition `qintongli/GSM-Plus` into the **7 numerically verifiable perturbation categories** (including `distraction_insertion`, `numerical_substitution`, `digit_expansion`, `integer_decimal_fraction`, `adding_operation`, `reversing_operation`, `problem_understanding`) for symbolic `math-verify` evaluation, and log `critical_thinking` separately (explicitly documented in `loaders.py` and the paper).

### Finding 5 (Medium): Base vs. Instruct Confounder in Cross-Family Comparison (`Qwen2.5-Math-1.5B` vs. `Llama-3.2-1B-Instruct`)
- **Critique:** `Qwen2.5-Math-1.5B` is a math-specialized *base* model, whereas `unsloth/Llama-3.2-1B-Instruct` is a general-domain *instruct* model. Comparing only those two confounds model family with pre-training specialization and instruction tuning.
- **Required Fix:** Acknowledge this confounder transparently in `preregistration.md` and note that `Qwen3-1.7B` (`Run 08`/`13`) serves as a general-domain instruct Qwen comparator alongside `Qwen2.5-Math-1.5B` (`Run 06`/`10`) and `Llama-3.2-1B-Instruct` (`Run 09`/`12`), partially de-confounding family from instruction tuning!

### Finding 6 (Low-Medium): Reproducibility of `random0.5` Spurious Rewards
- **Critique:** Upstream `ruixin31/Spurious_Rewards` uses Python's global `random.random() < 0.5`, which can be perturbed by unrelated library calls in the process.
- **Required Fix:** Use a dedicated isolated `random.Random(seed)` instance (or deterministic SHA-256 hash of `(seed, step, completion_index)`) inside `spurious_random_reward` so random-reward runs are 100% bitwise reproducible across restarts.

---

## Audit Verdict & Action Items

**Verdict:** **Resolved (Pre-Execution Revision 1.1)** — All 6 findings have been incorporated into `reports/preregistration.md` and `reports/planned-runs.md` prior to pushing the locked preregistration commit to GitHub and beginning Phase 4 implementation.
