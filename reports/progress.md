# Live Progress Report

**Last Updated:** 2026-12-10 11:08 CET  
**Overall Plan Completion:** ~38% (**12-Hour Milestone ACHIEVED:** `Run 00` + `Run 01` + `Run 06 (M1-DRGRPO-QWEN25M-S42)` 100% trained, evaluated across all 11 benchmarks + 5 `Pass@16` curves, uploaded to Hugging Face, and independently audited in **Red-Team Audit #3**; launching **Stage C `Run 07: M2-DAPO-QWEN25M-S42`** next!)

---

## Current Status

### Done
- **Phase 0–4 & Pre-Flight Hardening (`PR #1–#10`):** Full modular repo (`28/28` unit tests passing, `0` ruff errors), WSL2 Blackwell `sm_120` runtime, live dashboard (`http://127.0.0.1:8765`), live GitHub Pages (`https://burnycoder.github.io/training-llms-for-math/`), HF Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`), 8-gram decontamination (`2,105 / 16,973` rows pruned), paired `EVAL_BENCHMARK_SEED = 42`, multi-EOS stopping, exact `1,920`-rollout Track 1 budget parity, KV-cached rollouts, and merged-LoRA evaluation.
- **`Run 01 (EVAL-BASE-QWEN25M)` (`PR #9`, re-graded post-Audit #3):** Complete 11-benchmark greedy + 5-benchmark `Pass@16` baseline (`GSM8K` = `76.7%`, matching Qwen's published `76.8%`!).
- **`Run 06 (M1-DRGRPO-QWEN25M-S42)` (`PR #11–#12`, 12-Hour Milestone Complete!):**
  - Trained `Dr. GRPO` (`1,920` rollouts / `239` steps, `3,802 MiB` peak PyTorch VRAM, `4h 27m`), published adapter & updated model card at [`BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42`](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42).
  - **Deconfounded Paired Results (`M1` vs. `Base`, 11 benchmarks + 5 `Pass@16`):**
    - *Positive:* `gsm_symbolic_main` **`+11.33 pp`** (`62.7% → 74.0%`, 95% CI `[+3.98, +19.33]`, exact McNemar $p = 0.0076$), `amc23` `+15.0 pp` greedy (`27.5% → 42.5%`) & `+10.0 pp` `Pass@16` (`75.0% → 85.0%`), `gsm_symbolic_p2` `+6.7 pp`, `gsm_plus_solvable` `+5.3 pp`, `gsm8k` `+4.7 pp`, `math500` `+2.7 pp`, `procmath_ood` `+2.0 pp` greedy / `+6.6 pp` `Avg@16`, `aime24/25` `Avg@16` `2×`.
    - *Negative / Trade-Off:* `procmath_counterfactual` `-4.67 pp` (`92.7% → 88.0%`), `MATH-500 Pass@16` narrowed **`-6.2 pp`** (`93.8% → 87.5%`, zero-KL sharpening), `AIME24/25` truncation jumped to `43–47%`, `polynomial_multiplication` `-13.6 pp`.
- **Red-Team Audit #3 (`reports/reviews/review-03-m1-results.md`):** Independently caught & permanently eliminated a `+5` to `+38 pp` format-extraction bias in unboxed prose completions (`math_grader.py`), keeping `require_box=True` RLVR rewards untouched and re-grading both `Run 01` and `Run 06` identically.

### Starting Now — Stage C (Additional Main Method Models)
- **`Run 07 (M2-DAPO-QWEN25M-S42)`:** Diff vs. `M1` = `loss_type="dapo"` (token-mean), `scale_rewards="group"`, Clip-Higher `epsilon_high=0.28`, `mask_truncated_completions=True`, soft overlong shaping (`L_cache=256`), and fresh-prompt `filter_groups` resampling — strictly matched to **`1,920` total rollouts**! Directly tests Hypothesis **H2** and whether overlong masking + Clip-Higher cure `M1`'s `AIME` truncation (`43–47%`) and `MATH-500 Pass@16` narrowing (`-6.2 pp`)!

### Planned Next
1. Finish Stage C (`Run 07: M2-DAPO`, `Run 02 + Run 08: Qwen3-1.7B Base & M3-DRGRPO`, `Run 04 + Run 09: Llama-3.2 Base & M4-DRGRPO`) → **Red-Team Audit #4**.
2. Stage D & E (`Runs 10–15`: Spurious controls `C1–C4` `random0.5` & `box_only_format`, Vanilla `B1-GRPO`, Matched-Compute `B2-RFT`) — decisive causal test of **H1, H2, H3, H4**!
3. Stage F & G (`Runs 16–26`: Ablations `A1–A5` including `A1-CLIPOFF` & `A3-KL004`, 3-seed & LoRA/LR sweeps) → **Red-Team Audits #5–6**.
4. Stage H (`Runs 27–37`: Track 2 `SFT -> Dr. GRPO`, Track 1B `Qwen3` Thinking, Track 3 `TIR-Dr. GRPO`, Track 4 `Scratch-Math-35M`) → **Red-Team Audits #7–8**.

## Run Tracker Summary
- **Completed:** 3 / 38 (`Run 00: SMOKE-00`, `Run 01: EVAL-BASE-QWEN25M`, `Run 06: M1-DRGRPO-QWEN25M-S42`)
- **Launching Next:** `Run 07 (M2-DAPO-QWEN25M-S42)` (~4.5h train + ~2.2h eval)
- **Remaining:** 35 / 38 runs across our 7-day training budget.
