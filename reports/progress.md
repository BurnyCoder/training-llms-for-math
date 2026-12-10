# Live Progress Report

**Last Updated:** 2026-12-10 19:25 CET  
**Overall Plan Completion:** ~44% (`4 / 38` runs 100% completed, audited & published: `Run 00`, `Run 01`, `Run 06: M1-DRGRPO`, `Run 07: M2-DAPO`; **remaining `34 / 38` runs cleanly paused/postponed for next session per user request** — GPU is idle).

---

## Current Status

### Done (`4 / 38` Runs Completed & Published, PRs `#1`–`#16`)
- **Phase 0–4 & Red-Team Audits #1–#4:** Full modular repo (`29/29` unit tests passing, `0` `ruff` errors), WSL2 Blackwell `sm_120` runtime, live dashboard (`http://127.0.0.1:8765`), live GitHub Pages (`https://burnycoder.github.io/training-llms-for-math/`), HF Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`), 8-gram decontamination (`2,105 / 16,973` rows pruned), Audit #3 format-deconfounding fix (`GSM8K` base `76.7%` vs. Qwen published `76.8%`), and Audit #4 truncation-guard fix (`require_box=hit_max`, eliminating 100% of truncated-unboxed false positives symmetrically across all runs).
- **`Run 00 (SMOKE-00)`:** GPU end-to-end training & eval smoke verified (`3.18 GB` peak VRAM).
- **`Run 01 (EVAL-BASE-QWEN25M)`:** Complete 11-benchmark greedy (`1,300` problems) + 5-benchmark `Pass@16` / `Maj@8` baseline.
- **`Run 06 (M1-DRGRPO-QWEN25M-S42)` — HF: [`BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42):** Complete 1,920-rollout `Dr. GRPO` run (`gsm_symbolic_main` **`+11.33 pp`** $p=0.0076$, `amc23` `+12.5 pp`, pooled 1,300 `+3.85 pp` $p=5.0 \times 10^{-4}$; negative/trade-off results `-4.67 pp` `procmath_counterfactual`, `-6.2 pp` `MATH-500 Pass@16` & `Maj@8`, `43–47%` `AIME` truncation, `-13.6 pp` `polynomial_multiplication`).
- **`Run 07 (M2-DAPO-QWEN25M-S42)` — 100% COMPLETE, AUDITED & PUBLISHED ON HF: [`BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42):**
  - Exact matched `1,920` rollouts (`237` steps, `4h 31m` train + `3h 02m` eval, `3,802.2 MiB` peak PyTorch VRAM), **`60k` fewer training tokens** (`930,424` vs. `990,354`), shorter completions on **11 / 11** benchmarks, **`AIME24` truncation halved** (`43.3% → 23.3%`), **0 regressions across 11 / 11 benchmarks**.
  - **First Holm-Significant Individual Win:** `gsm_plus_solvable` **`+9.33 pp`** (`65.3% → 74.7%`, 95% CI `[+4.00, +14.67]`, $p = 0.0013$, **`p_Holm = 0.0144 < 0.05`**), alongside `gsm8k` **`84.0%`** (`+7.33 pp`, $p = 0.0127$), `amc23` `40.0%` (`+12.5 pp`), first clean greedy `AIME25` solve (`3.3%`, `504`), `procmath_counterfactual` restored (`92.7%` vs. `M1` `88.0%`), and `MATH-500 Maj@8` **`78.1%`** (`+9.4 pp` vs. `M1`, `+3.1 pp` vs. Base) / `Pass@16` `90.6%`.
  - **Honest Negative / Caveat Findings (Audit #4):** Pooled `M2 vs. M1` greedy accuracy (`+0.85 pp`, $p = 0.367$) is not statistically significant; final-40-step mean entropy was virtually identical (`0.225` vs. `0.231`); batch-level `filter_groups` fired only `1 / 120` batches due to soft overlong variance; both `M1` and `M2` regressed identically `-13.6 pp` on unseen `polynomial_multiplication`; **H1 remains strictly hedged** pending Stage D controls.

### Paused / Postponed for Next Session (`34 / 38` Remaining Runs — GPU Idle)
1. **Next to resume (Stage A/C cross-family):** `Run 02 (EVAL-BASE-QWEN3-NOTHINK)` → `Run 08 (M3-DRGRPO-QWEN3-NOTHINK-S42)` → `Run 04 (EVAL-BASE-LLAMA32-1B)` → `Run 09 (M4-DRGRPO-LLAMA32-S42)`.
2. **Stage D & E (`Runs 10–15`):** Spurious controls (`C1 random0.5`, `C2 box_only_format`, `C3/C4` cross-family), `B1` Vanilla GRPO, `B2` Matched RFT — decisive causal test of **H1, H2, H3, H4**.
3. **Stage F & G (`Runs 16–26`):** Causal ablations (`A1–A5`), 3-seed & LoRA/LR sweeps (upgrading `DAPOFilterGRPOTrainer` to prompt-level math-accuracy `filter_groups` before multi-seed DAPO runs) → **Red-Team Audits #5–6**.
4. **Stage H (`Runs 27–37`):** Track 2 (`SFT → Dr. GRPO`), Track 1B (`Qwen3-Think`), Track 3 (`TIR-Dr. GRPO` Python/SymPy sandbox), Track 4 (`Scratch-Math-35M`) → **Red-Team Audits #7–8**.

## Run Tracker Summary
- **Completed:** `4 / 38` (`Run 00`, `Run 01`, `Run 06: M1-DRGRPO`, `Run 07: M2-DAPO`).
- **Running Now:** None (GPU idle; remaining runs postponed cleanly for next session per user request).
- **Remaining:** `34 / 38` runs queued across the remaining 7-day budget.
