# Red-Team Audit #4: Independent NeurIPS Review of Second Main Method (`Run 07: M2-DAPO-QWEN25M-S42`) vs. `M1` & `Base`

**Reviewer Persona:** Independent Adversarial NeurIPS Reviewer (Methodology, Statistics, Grader Integrity & Upstream Implementation Auditor)  
**Date:** 2026-12-10  
**Scope Audited:** `M2-DAPO-QWEN25M-S42` training logs (`237` steps / `1,920` rollouts), `src/math_rlvr/trainers/rlvr_trainer.py` (`DAPOFilterGRPOTrainer`), `src/math_rlvr/verifiers/rewards.py` (`dapo_soft_overlong_score`), `src/math_rlvr/eval/evaluator.py`, raw per-problem completions across all 3 runs (`EVAL-BASE-QWEN25M`, `M1`, `M2`: `3,900` greedy + `7,872` sampled `Pass@16` completions), `README.md`, `reports/paper.pdf`, `site/`, and Hugging Face Model Cards.

---

## 1. Critical Findings Uncovered & Resolved During This Audit

### Finding 4.1 (CRITICAL — CAUGHT & RESOLVED): Truncated-Unboxed Grader Leakage Inflating `amc23` & `Pass@16`
- **What the audit uncovered:** Inspecting every fallback-rescued hit (`is_correct=True` & `is_correct_strict_box=False`) in `M2-DAPO` immediately exposed two greedy false positives on `amc23`:
  - `M2` `amc23_29` (`gold='13'`): hit `max_new_tokens=1024` (`hit_max_tokens=True`) mid-hallucinated Python code (`print(diagonal_length) ... 2.500000000000`), and the fallback regex grabbed an intermediate `13` from earlier algebra!
  - `M2` `amc23_41` & `M1` `amc23_41` (`gold='3'`): BOTH hit `max_new_tokens=1024` mid-derivation (`\max(y_1, y_4) = 3`), and final-line fallback grabbed the trailing `3`!
  - Extending the audit to all `7,872` sampled `Pass@16` completions (where `evaluator.py` had previously discarded `hit_max`!) caught **`30` additional truncated-unboxed false-positive samples** (`10` in `Base` — including infinite repetition loops `6^{6^{6...` on `MATH-500` and `7^{106}` on `AIME25` — `11` in `M1`, and `9` in `M2`).
  - Conversely, `M2`'s greedy `aime25_5` solve (`gold='504'`) was verified as a **100% genuine complete derivation** (`hit_max_tokens=False`, ending with `2(252) = 504`), and all `16` `procmath_ood` fallback hits were verified clean prose conclusions (`hit_max_tokens=False`).
- **Impact:** Eliminating truncated-unboxed fallback leakage corrected greedy `amc23` from an illusory `M2 45.0% vs. M1 42.5%` lead down to an **exact `40.0%` tie** (`Base 27.5% -> M1 40.0% / M2 40.0%`), cleaned `AIME25 Pass@16` to `Base 23.3% / M1 20.0% / M2 23.3%`, and cleaned `MATH-500 Maj@8` to `Base 75.0% / M1 68.8% / M2 78.1%`.
- **Resolution:** Updated `src/math_rlvr/eval/evaluator.py` to enforce `require_box=hit_max` across greedy, `Pass@k`, and `compute_majority_vote_correct` (saving `hit_max_flags` in `*_passk.jsonl`), added regression test `test_audit4_truncated_unboxed_guard_and_majority_vote` (`29/29` unit tests passing), and symmetrically re-graded all 3 existing runs (`EVAL-BASE-QWEN25M`, `M1`, `M2`). Sanity check confirmed **0 truncated-unboxed false positives remain**. *(RLVR training was unaffected because training always used `require_box=True`.)*

### Finding 4.2 (HIGH — CAUGHT & RESOLVED): Single-Step Entropy Overclaim (`0.323` vs. `0.222`)
- **What the audit uncovered:** Earlier draft summaries cited single-step final entropy (`Step 237: 0.323` for `M2` vs. `Step 239: 0.222` for `M1`) as evidence that Clip-Higher kept `M2`'s policy entropy `+0.101` higher.
- **Ground-truth check:** Computing exact 40-step bucket averages across `logs/runs/*/metrics.jsonl` proved that **`M2` (`0.225`) and `M1` (`0.231`) had virtually identical final-40-step mean entropy** (`Steps 201–end`)! Clip-Higher (`0.28`) did reduce upper PPO clipping ~5× (`0.000–0.003%` vs. `0.005–0.013%`), but total upper clipping at `lr=2e-5, num_iterations=2` was too small to shift aggregate training entropy.
- **Resolution:** Removed the single-step `0.323 vs 0.222` entropy claim everywhere (`README.md`, `paper_gen.py`, `site_gen.py`, `progress.md`, `M2/experiment.md`) and replaced it with exact 40-step bucket means.

### Finding 4.3 (HIGH — DOCUMENTED UPSTREAM DIVERGENCE): Batch-Level vs. Prompt-Level `filter_groups` in `DAPOFilterGRPOTrainer`
- **What the audit uncovered:** `M2` recorded `cum_silent_group_rate = 40.62%` (nearly identical to `M1`'s `40.83%`), yet `filtered_silent_groups` was only **`1`** across `120` generation batches!
- **Root cause in `src/math_rlvr/trainers/rlvr_trainer.py` (L203–216):**
  1. Checking `adv.abs().max() < 1e-8` across an entire 4-prompt batch (`generation_batch_size=16, G=4`) only fires when **all 4 prompts simultaneously collapse** ($0.406^4 \approx 2.7\%$), unlike upstream `verl-project/verl-recipe/dapo/dapo_ray_trainer.py` (L251–271) which filters per individual prompt group (`std(acc) > 0`).
  2. Combining `dapo_overlong_reward` with `verifiable_accuracy_reward` broke zero variance inside math-silent groups whenever one rollout exceeded `768` tokens (dropping TRL's `frac_reward_zero_std` to `15–33%`).
- **Scientific & engineering resolution:** We do **not** retroactively alter `rlvr_trainer.py` for completed `Run 07` so git history matches the exact executed code; instead, we attribute `M2`'s verified gains transparently to **DAPO token-level loss + group scaling + soft overlong shaping + truncated masking + Clip-Higher** (with near-zero resampling contribution) and log a prompt-level math-accuracy `filter_groups` upgrade in our To-Do list before multi-seed DAPO runs (`Run 24+`).

### Finding 4.4 (MEDIUM — STATISTICAL & GRADER NUANCES NOTED OPENLY)
1. **Honest `M2 vs. M1` statistical scope:** While `M2` achieved the study's first individual benchmark surviving 11-benchmark Holm-Bonferroni correction (`gsm_plus_solvable`: `+9.33 pp`, $p = 0.0013$, **`p_Holm = 0.0144`**), pooled `M2 vs. M1` greedy accuracy across all `1,300` problems (`69.00%` vs. `68.15%`, `+0.85 pp`, $p = 0.367$) is **not statistically significant**. Claims favoring `M2` over `M1` are properly scoped to **token efficiency (`60k` fewer training tokens, shorter on `11/11` benchmarks), `AIME24` truncation control (`43.3% → 23.3%`), `procmath_counterfactual` preservation (`92.7%` vs. `88.0%`), and `MATH-500 Maj@8` (`78.1%` vs. `68.8%`) / `Pass@16` (`90.6%` vs. `87.5%`)**.
2. **`prime_factorization` symbolic-equivalence nuance:** During the `Pass@16` audit, we noticed one `Base` unfactored completion (`pred='989'` vs. `gold='23 × 43'`) passed `math-verify` symbolic equivalence before our truncation guard caught it (because it was truncated). For non-truncated `prime_factorization` prompts, `math-verify` treats `989 == 23 * 43` as symbolically equivalent; future Track 1/3 audits should keep an eye on factor-form verification (spot-checked `M2`'s greedy `prime_factorization` answers: genuine factorizations like `2 × 3 × 89`).
3. **H1 still strictly hedged:** Neither `C1 (random0.5)` nor `C2 (box_only_format)` has run yet; H1 cannot be declared supported until Stage D completes next session.

---

## 2. Independent Verification Checklist

| Audit Dimension | Status | Evidence |
| :--- | :-: | :--- |
| **Data Leakage & Decontamination** | **PASS** | Same 8-gram decontaminated `Mix-Train` (`2,105 / 16,973` rows pruned, `leakage_mix_train.json`); zero test leakage. |
| **Exact Rollout-Budget Parity** | **PASS** | `M1`: `1,920` rollouts (`239` steps); `M2`: `1,920` rollouts (`237` steps); identical `seed=42`, LoRA, LR, and template. |
| **DAPO Math Fidelity** | **PASS WITH CAVEAT** | `dapo_soft_overlong_score` matches Yu et al. Eq. 13 verbatim; `loss_type="dapo"`, `epsilon_high=0.28`, `mask_truncated_completions=True` match upstream `trl`; batch-level `filter_groups` caveat documented (Finding 4.3). |
| **Grader Integrity & Anti-Reward-Hacking** | **PASS (Post-Fix)** | Caught & eliminated 100% of truncated-unboxed false positives symmetrically across `Base`, `M1`, `M2` (`require_box=hit_max`, `29/29` unit tests passing). |
| **Zero Hand-Typed Numbers & No Graph Crimes** | **PASS** | All tables, 95% CIs, McNemar/Holm $p$-values, figures (`ylim(0,105)`, Okabe-Ito), `paper.pdf`, `site/`, and both HF Model Cards regenerated via `build-reports` + `upload-hf`. |
| **Fact-Check Across All Docs & UI** | **PASS** | Fixed single-step entropy overclaim, updated `amc23`/`Pass@16`/`Maj@8` across `README.md`, `paper_gen.py`, `site_gen.py`, `M1` & `M2` experiment reports, `progress.md`, and HF cards. |

---

## 3. Audit Verdict

**Verdict:** **PASS AFTER AUDIT #4 FIXES — `Run 07 (M2-DAPO)` VERIFIED & APPROVED FOR PUBLICATION (REMAINING 34 RUNS CLEANLY PAUSED PER USER DIRECTIVE).**  
`M2-DAPO` provides credible, statistically grounded evidence for token-efficiency and truncation-control gains over `Dr. GRPO` (supporting **H2**'s efficiency half prior to `B1 Vanilla GRPO`) and achieves the study's first Holm-Bonferroni-significant individual benchmark gain (`gsm_plus_solvable`, $p_{\text{Holm}} = 0.0144$), while transparently documenting all negative results, grader corrections, and pending Stage D spurious controls.
