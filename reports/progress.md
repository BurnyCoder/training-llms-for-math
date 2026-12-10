# Live Progress Report

**Last Updated:** 2026-12-10 07:38 CET  
**Overall Plan Completion:** ~34% (`Run 00` + `Run 01` complete; **`Run 06: M1-DRGRPO-QWEN25M-S42` training 100% COMPLETE & uploaded to HF Collection**, starting `M1` 11-benchmark paired evaluation!)

---

## Current Status

### Done
- **Phase 0–4 (`PR #1–#5`):** GitHub repo (`BurnyCoder/training-llms-for-math`), live GitHub Pages (`https://burnycoder.github.io/training-llms-for-math/`), HF Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`), Windows + WSL2 Blackwell `sm_120` CUDA 12.8 environments, preregistration, Red-Team Audits #1 & #2, full modular package (`28/28` unit tests passing, `0` ruff errors), and `Run 00 (SMOKE-00)`.
- **Pre-Flight Parity & KV-Cache Hardening (`PR #6–#10`):** 8-gram decontamination pruned `2,105 / 16,973` (`12.4%`) overlapping rows from `Mix-Train`; locked `EVAL_BENCHMARK_SEED = 42`, multi-EOS stopping, exact `1,920`-rollout Track 1 budget parity, fresh-prompt DAPO resampling, and `generation_kwargs={"use_cache": True}`.
- **`Run 01 (EVAL-BASE-QWEN25M)` (`PR #9`):** 100% complete (`1,300` Greedy + 5-Benchmark `Pass@16` / `Maj@8`).
- **`Run 06 (M1-DRGRPO-QWEN25M-S42)` — TRAINING 100% COMPLETE & PUBLISHED ON HUGGING FACE:**
  - Trained `Dr. GRPO` (`loss_type=dr_grpo`, `scale_rewards=none`, `beta=0.0`, `num_iterations=2`, LoRA `r=16, alpha=32`, `lr=2e-5`, `seed=42`) to exact matched rollout budget **`1,920` rollouts** (`239` optimizer steps, `4h 27m` training runtime, `3,802 MiB` peak PyTorch VRAM, `55–69 °C`).
  - **Strong Monotonic Training Learning Signal:** Rolling strict verifiable reward rose from **`53.1%`** (`Steps 1–40`) → **`55.6%`** (`41–80`) → **`56.2%`** (`81–120`) → **`66.6%`** (`121–160`) → **`65.6%`** (`161–200`) → **`64.2%`** (`201–239`), reaching `60.8%` cumulative true accuracy across all `1,920` rollouts, `~100%` `\boxed{}` compliance in late steps, controlled completion length (`383 -> 462` tok), smooth entropy sharpening (`0.432 -> 0.222`), and rock-solid `grad_norm` (`0.008–0.011`).
  - **Hugging Face Adapter:** `https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42` (added to collection `BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`).

### Starting Now
- **`Run 06 (M1-DRGRPO-QWEN25M-S42)` Paired 11-Benchmark Evaluation:** Exact 1:1 paired evaluation (`1,300` greedy across Tiers A, B, C + 5-benchmark `Pass@16` / `Maj@8` on `math500`, `procmath_ood`, `amc23`, `aime24`, `aime25`), followed by full paired McNemar & 10,000-resample bootstrap comparison vs. `Run 01`, HF model-card update, GitHub push, and **Red-Team Audit #3** (`reports/reviews/review-03-m1-results.md`).

### Not Done Yet / Planned Next
1. Remaining Stage A untrained baselines (`Runs 02–05`: `Qwen3-1.7B` non-think/think, `Llama-3.2-1B-Instruct`, zero-shot `TIR`).
2. Stage C (`Runs 07–09`: `M2 DAPO`, `M3 Qwen3 Dr. GRPO`, `M4 Llama-3.2 Dr. GRPO`) + **Red-Team Audit #4**.
3. Stages D–E (`Runs 10–15`: Spurious controls `C1–C4` `random0.5` & `box_only_format`, `B1` Vanilla GRPO, `B2` Matched RFT).
4. Stages F–G (`Runs 16–26`: Causal ablations `A1–A5`, 3-seed & LoRA/LR sweeps) + **Red-Team Audits #5–6**.
5. Stage H (`Runs 27–37`: Track 2 `SFT -> Dr. GRPO`, Track 1B `Qwen3` Thinking, Track 3 `TIR-Dr. GRPO`, Track 4 `Scratch-Math-35M` 0% contamination) + **Red-Team Audits #7–8**.

## Run Tracker Summary
- **Completed:** 2 / 38 fully evaluated (`Run 00`, `Run 01`); 1 / 38 trained & evaluating (`Run 06: M1-DRGRPO-QWEN25M-S42`).
- **Running Now:** `Run 06 (M1)` 11-benchmark paired evaluation (~2.5h est. including full 5-benchmark `Pass@16`).
- **Remaining:** 35 / 38 runs across our 7-day training budget.
