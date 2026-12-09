# Live Progress Report

**Last Updated:** 2026-12-09 22:36 CET  
**Overall Plan Completion:** ~10% (Phase 0–2 active; 0 of 38 experimental runs executed)

---

## Current Status

### Done
- Verified local hardware (`NVIDIA GeForce RTX 5070 Laptop GPU`, `8,151 MiB` VRAM, Blackwell `sm_120`; AMD Ryzen 7 260; `31.3 GB` RAM; `D:` `281.4 GB` free; WSL2 Ubuntu `/` `601 GB` free).
- Created GitHub repository: [BurnyCoder/training-llms-for-math](https://github.com/BurnyCoder/training-llms-for-math).
- Created Hugging Face Collection: [BurnyCoder/training-llms-for-math](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167).
- Initialized `uv` project (`pyproject.toml`), `.gitignore`, `.env.example`, `.env`, WSL2 GPU setup scripts, GitHub Pages workflow, and synced Windows local `.venv` (`math-verify 0.9.0`, `reasoning-gym 0.1.25`, `sympy 1.14.0`, `pytest 9.2.0`).
- Completed two-pass upstream codebase & arXiv API audit (`huggingface/trl`, `huggingface/open-r1`, `sail-sg/understand-r1-zero`, `ruixin31/Spurious_Rewards`, `GAIR-NLP/ToRL`, `verl-project/verl-recipe/dapo`, `wumingqi/LLM-Math-Evaluation`, `open-thought/reasoning-gym`, `facebookresearch/iGSM`, `mcleish7/arithmetic`).
- Authored `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, and `reports/plan.md`.

### In Progress Now
- Installing WSL2 CUDA 12.8 (`sm_120`) GPU virtual environment in `/home/burny/projects/training-llms-for-math/.venv` (background download).
- Writing detailed initial `README.md`, `AGENTS.md`, `docs/architecture.md`, and running **Red-Team Review #1** before pushing the pre-results scientific baseline to GitHub.

### Not Done Yet / Next Up
1. Complete **Red-Team Review #1** (`reports/reviews/review-01-preregistration.md`), fix any methodology flaws, and push preregistration + initial `README.md` to GitHub before any code execution.
2. Implement modular `src/math_rlvr/` package and TDD `tests/unit/` + `tests/integration/` via feature branches and merged PRs.
3. Run `Run 00 (SMOKE-00)` on RTX 5070 (`sm_120`) and complete **Red-Team Audit #2**.
4. Execute **12-hour milestone** (`Runs 01–05` untrained baselines + `Run 06: M1-DRGRPO-QWEN25M-S42`), followed by Stages C–H (`Runs 07–37`) across Days 2–7.

## Highlights (Positive / Negative Results)
- *No experimental results yet* (pre-results preregistration stage).

## Run Tracker Summary
- **Completed:** 0 / 38
- **Running:** 0
- **Next Planned:** `Run 00 (SMOKE-00)` → `Runs 01–05` (Untrained Baselines) → `Run 06 (M1-DRGRPO-QWEN25M-S42)`.
- **Estimated Time Remaining:** ~10h to 12-hour milestone (`Run 06`); ~108 GPU hours across all 38 runs within 7-day budget.
