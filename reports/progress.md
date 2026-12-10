# Live Progress Report

**Last Updated:** 2026-12-10 02:32 CET  
**Overall Plan Completion:** ~30% (`Runs 00–01` complete; starting `Runs 02–05` then `Run 06: M1-DRGRPO-QWEN25M-S42`)

---

## Current Status

### Done
- **Phase 0–4 (`PR #1–#5`):** GitHub repo (`BurnyCoder/training-llms-for-math`), live GitHub Pages (`https://burnycoder.github.io/training-llms-for-math/`), HF Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`), Windows + WSL2 Blackwell `sm_120` CUDA 12.8 environments, preregistration, Red-Team Audits #1 & #2, full modular package (`28/28` unit tests passing, `0` ruff errors), and `Run 00 (SMOKE-00)` verified at `3.18 GB` peak PyTorch VRAM.
- **Data Audit & Pre-Flight Hardening (`PR #6–#8`):** 8-gram decontamination pruned `2,105 / 16,973` (`12.4%`) overlapping rows from `Mix-Train`; upgraded evaluator to 16-way GPU `Pass@16` batching, fixed `EVAL_BENCHMARK_SEED = 42` paired determinism, multi-EOS stopping, fresh-prompt DAPO resampling, and exact `1,920`-rollout Track 1 budget parity.
- **`Run 01 (EVAL-BASE-QWEN25M)` — 100% COMPLETE (`1,300` Greedy + 5-Benchmark `Pass@16` / `Maj@8`):** All results audited, reports/figures/paper/site rebuilt via `math-rlvr build-reports`.

### Starting Now
- **Stage A Remaining Untrained Baselines (`Runs 02–05`):**
  1. `Run 02 (EVAL-BASE-QWEN3-NOTHINK)`: `Qwen/Qwen3-1.7B` (`enable_thinking=False`, 1024 budget)
  2. `Run 03 (EVAL-BASE-QWEN3-THINK)`: `Qwen/Qwen3-1.7B` (`enable_thinking=True`, 2048 budget)
  3. `Run 04 (EVAL-BASE-LLAMA32)`: `unsloth/Llama-3.2-1B-Instruct` (non-Qwen cross-family control)
  4. `Run 05 (EVAL-BASE-QWEN25M-TIR)`: Zero-shot Python/SymPy Tool-Integrated control
- **Next Major Milestone — Stage B (`Run 06: M1-DRGRPO-QWEN25M-S42`):** First trained main method (`Dr. GRPO`, `1,920` rollouts, ~1.6h training + ~1.5h eval) + HF Collection upload + GitHub push + **Red-Team Audit #3**.

### Not Done Yet / Planned
- **Stage C (`Runs 07–09`):** `M2 (DAPO)`, `M3 (Qwen3 Dr. GRPO)`, `M4 (Llama-3.2 Dr. GRPO)` + **Red-Team Audit #4**.
- **Stages D–E (`Runs 10–15`):** Trained spurious controls (`C1–C4`: `random0.5`, `box_only_format`) & trained baselines (`B1` Vanilla GRPO, `B2` Matched RFT).
- **Stages F–G (`Runs 16–26`):** Causal ablations (`A1–A5`) + 3-seed (`1337`, `2026`) & LoRA rank/LR sweeps + **Red-Team Audits #5–6**.
- **Stage H (`Runs 27–37`):** Track 2 (`SFT -> Dr. GRPO`), Track 1B (`Qwen3` Thinking), Track 3 (`TIR-Dr. GRPO`), Track 4 (`Scratch-Math-35M` 0% contamination) + **Red-Team Audits #7–8**.

## Headline Empirical Results So Far (`Run 01: EVAL-BASE-QWEN25M`)
- **Tier A Greedy `Pass@1` ($N=150$ each):** `procmath_id` = `88.7%`, `procmath_ood` = `65.3%` (`44.0%` strict box), `procmath_counterfactual` = `54.7%` (**$\Delta_{\text{NumSwap}} = -10.0$ pp**, **$\Delta_{\text{NoOp}} = -18.0$ pp**), `gsm_symbolic_main` = `46.0%`, `gsm_symbolic_p2` = `34.7%`, `gsm_plus_solvable` = `55.3%`.
- **Tier B Greedy `Pass@1` ($N=150$ each):** `gsm8k` = `68.7%` (**+22.7 pp higher than `gsm_symbolic_main`, +34.0 pp higher than `gsm_symbolic_p2`!**), `math500` = `57.3%`.
- **Tier C Greedy `Pass@1`:** `amc23` = `25.0%` (10/40), `aime24` = `3.3%` (1/30), `aime25` = `0.0%` (0/30).
- **Sampled Capability Boundary (`Pass@1 -> Maj@8 -> Pass@16`, $n=16, T=0.6$):**
  - `math500` ($N=32$): `53.5% -> 71.9% -> 93.8%` (**+40.2 pp**)
  - `procmath_ood` ($N=32$): `60.6% -> 81.3% -> 90.6%` (**+30.1 pp**)
  - `amc23` ($N=40$): `25.3% -> 42.5% -> 75.0%` (**+49.7 pp**)
  - `aime24` ($N=30$): `3.3% -> 6.7% -> 20.0%` (**+16.7 pp**)
  - `aime25` ($N=30$): `1.9% -> 3.3% -> 23.3%` (**+21.5 pp**)

## Run Tracker Summary
- **Completed:** 2 / 38 (`Run 00: SMOKE-00`, `Run 01: EVAL-BASE-QWEN25M`)
- **Starting Now:** `Run 02 (EVAL-BASE-QWEN3-NOTHINK)` (~55–70 min est.)
- **Remaining:** 36 / 38 runs (well within 7-day training budget)
