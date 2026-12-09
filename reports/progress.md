# Live Progress Report

**Last Updated:** 2026-12-09 23:25 CET  
**Overall Plan Completion:** ~25% (Phases 0–4 + Smoke Test + Red-Team Audit #2 complete; entering Stage A Untrained Baselines & Stage B Main Run `M1`)

---

## Current Status

### Done
- **Phase 0–3:** GitHub repo (`BurnyCoder/training-llms-for-math`), GitHub Pages (`https://burnycoder.github.io/training-llms-for-math/`), HF Collection (`BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`), Windows `.venv` + WSL2 Blackwell `sm_120` CUDA 12.8 `.venv` (`torch 2.11+cu128`, `trl 1.20`, `transformers 5.27`, `peft 0.22`, `bitsandbytes 0.50`), literature & SoTA reviews, locked preregistration (`PR #1`), Red-Team Review #1.
- **Phase 4:** Full modular `src/math_rlvr/` package merged via `PR #2`, `PR #3`, `PR #4`, and `PR #5` with 26/26 Windows unit tests + 27/27 WSL2 unit/GPU integration tests passing, 0 `ruff` errors, compiled `reports/paper.pdf`, visually verified figures (`architecture_diagram.png`, `twitter_summary.png`, `neurips_poster.png`), and live FastAPI monitor running at `http://127.0.0.1:8765`.
- **Run 00 (`SMOKE-00`) & Red-Team Audit #2:** Verified end-to-end Blackwell `sm_120` training + eval (`3.18 GB` peak PyTorch VRAM, `48–53 °C`, `75%` Step 1 rollout accuracy, finite LoRA gradients `grad_norm=0.0365 -> 0.0558`). Caught and resolved base `Qwen2.5-Math-1.5B` `<|im_start|>` repetition collapse and added dual lenient + strict-box evaluation fairness.

### In Progress Now
- **Stage A (`Runs 01–05`):** Running 8-gram decontamination audit (`prepare-data`) and evaluating all untrained baselines (`EVAL-BASE-QWEN25M`, `EVAL-BASE-QWEN3-NOTHINK`, `EVAL-BASE-QWEN3-THINK`, `EVAL-BASE-LLAMA32`, `EVAL-BASE-QWEN25M-TIR`), pushing results to GitHub, then training **Stage B (`Run 06: M1-DRGRPO-QWEN25M-S42`)** for the 12-hour milestone.

### Not Done Yet / Next Up
1. Complete Stage A (`Runs 01–05`) & Stage B (`Run 06: M1-DRGRPO-QWEN25M-S42`) + HF/GitHub push + **Red-Team Audit #3**.
2. Execute Stage C (`Runs 07–09`: `DAPO`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) + **Red-Team Audit #4**.
3. Execute Stages D–G (`Runs 10–26`: Spurious controls `random0.5` & `box_only_format`, Vanilla `GRPO`, Matched `RFT`, Causal Ablations, 3-seed & HP sweeps) + **Red-Team Audits #5–6**.
4. Execute Stage H (`Runs 27–37`: Track 2 Distillation SFT→RLVR, `Qwen3` thinking, Track 3 TIR Python/SymPy RLVR, Track 4 Scratch-35M zero-contamination control) + **Red-Team Audit #7** & **Final Independent Audit #8**.

## Highlights (Positive / Negative Results)
- **Empirical Finding (`SMOKE-00`):** Using ChatML `<|im_start|>` tokens on base `Qwen/Qwen2.5-Math-1.5B` collapses greedy output to `0/4` repetition loops, whereas plain `Question: ... Solution:\n` immediately yields clean Euclidean/algebraic derivations and `75%` rollout accuracy on Step 1.

## Run Tracker Summary
- **Completed:** 1 / 38 (`Run 00: SMOKE-00`)
- **Running Next:** `prepare-data` (8-gram decontamination audit) → `Runs 01–05` (Untrained Baselines) → `Run 06 (M1-DRGRPO-QWEN25M-S42)`.
