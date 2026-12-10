# Live Progress Report

**Last Updated:** 2026-12-10 16:05 CET  
**Overall Plan Completion:** ~41% (`Run 00`, `Run 01`, `Run 06: M1-DRGRPO` complete; **`Run 07: M2-DAPO-QWEN25M-S42` training 100% COMPLETE & uploaded to HF Collection**, starting `M2-DAPO` 11-benchmark + 5-benchmark `Pass@16` paired evaluation!)

---

## Current Status

### Done
- **Phase 0–4 & Audits #1–#3 (`PR #1–#13`):** Full modular repo (`28/28` unit tests, `0` ruff errors), WSL2 Blackwell `sm_120` runtime, live dashboard (`http://127.0.0.1:8765`), live GitHub Pages (`https://burnycoder.github.io/training-llms-for-math/`), HF Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`), 8-gram decontamination (`2,105 / 16,973` rows pruned), and Red-Team Audit #3 format-deconfounding fix (`GSM8K` base calibrated to `76.7%` vs. published `76.8%`).
- **`Run 01 (EVAL-BASE-QWEN25M)` (`PR #9`, re-graded `PR #12`):** Complete 11-benchmark greedy + 5-benchmark `Pass@16` baseline.
- **`Run 06 (M1-DRGRPO-QWEN25M-S42)` (`PR #11–#12`, HF: [`BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42)):** Complete 1,920-rollout `Dr. GRPO` run (`+11.33 pp` $p=0.0076$ on `gsm_symbolic_main`, `+15.0 pp` on `amc23`, alongside negative/trade-off results `-4.67 pp` `procmath_counterfactual`, `-6.2 pp` `MATH-500 Pass@16` narrowing, and `43–47%` `AIME` truncation).
- **`Run 07 (M2-DAPO-QWEN25M-S42)` — TRAINING 100% COMPLETE & PUBLISHED ON HUGGING FACE:**
  - Trained `DAPO` (`loss_type=dapo`, `scale_rewards=group`, Clip-Higher `epsilon_high=0.28`, `mask_truncated_completions=True`, soft overlong shaping `L_cache=256`, `filter_groups=True`, `seed=42`) to **exact matched `1,920` rollouts** (`237` steps, `filtered_silent_groups=1`, `4h 31m` training runtime, `3,802.2 MiB` peak PyTorch VRAM, `55–69 °C`).
  - **Headline Training Comparison vs. `M1` at Exact Matched `1,920` Rollouts:** `M2-DAPO` consumed **60k fewer training tokens** (`930,424` vs. `990,354`), achieved `60.83%` cumulative true accuracy (vs. `60.78%`), preserved **`+0.101` higher final entropy** (`0.323` vs. `0.222` via Clip-Higher `0.28`), and finished **`100` tokens shorter** (`361.1` vs. `461.5` tok)!
  - **Hugging Face Adapter:** [`BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m2-dapo-qwen25m-s42) (linked in project collection).

### Starting Now
- **`Run 07 (M2-DAPO-QWEN25M-S42)` Paired 11-Benchmark + 5-Benchmark `Pass@16` Evaluation:** Exact 1:1 paired test vs. `Run 01 (Base)` and `Run 06 (M1 Dr. GRPO)` testing **Hypothesis H2** (token efficiency, `AIME` truncation reduction, and whether Clip-Higher `0.28` preserves `MATH-500 Pass@16`!).

### Planned Next
1. Finish Stage A/C cross-family baselines & main models (`Run 02 + Run 08: Qwen3-1.7B`, `Run 04 + Run 09: Llama-3.2-1B-Instruct`) → **Red-Team Audit #4**.
2. Stage D & E (`Runs 10–15`: Spurious controls `C1–C4` `random0.5` & `box_only_format`, `B1` Vanilla GRPO, `B2` Matched RFT) — decisive causal test of **H1, H2, H3, H4**.
3. Stage F & G (`Runs 16–26`: Causal ablations `A1–A5`, 3-seed & LoRA/LR sweeps) → **Red-Team Audits #5–6**.
4. Stage H (`Runs 27–37`: Track 2 `SFT → Dr. GRPO`, Track 1B `Qwen3-Think`, Track 3 `TIR-Dr. GRPO`, Track 4 `Scratch-Math-35M`) → **Red-Team Audits #7–8**.

## Run Tracker Summary
- **Completed:** 3 / 38 fully evaluated (`Run 00`, `Run 01`, `Run 06`); 1 / 38 trained & evaluating (`Run 07: M2-DAPO-QWEN25M-S42`).
- **Running Now:** `Run 07 (M2-DAPO)` paired evaluation (~2.8h est. including full 5-benchmark `Pass@16`).
- **Remaining:** 34 / 38 runs across our 7-day budget.
