# Experiments Master Log

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-10  

> *Status:* `4 / 38` runs completed, audited & published (`Run 00` smoke verified, `Run 01` untrained baseline, `Run 06: M1-DRGRPO-QWEN25M-S42`, and `Run 07: M2-DAPO-QWEN25M-S42` fully evaluated across all 11 benchmarks + 5 `Pass@16` curves; Red-Team Audits #3 & #4 complete; remaining 34 runs paused cleanly for next session). This table is updated automatically from `results/` after each completed run via `math-rlvr build-reports` (zero hand-typed numbers).

---

## Plain-Language Overview (For Non-Specialists)

Every row in the table below represents one controlled scientific test of how to teach a small AI model (~1B–1.7B parameters, small enough to train on one laptop GPU) to solve math problems reliably. Instead of trusting a single benchmark score—which can be fooled if the AI memorized old homework questions during pre-training—we compare:
1. **Untrained starting models** (how well each AI starts out);
2. **Real math-verified training** (`Dr. GRPO`, `DAPO`, `Vanilla GRPO`, `RFT`, `SFT`, and **Python-calculator tool use**);
3. **Fake-reward controls** (`random0.5` coin-flip rewards and `box_only_format` formatting-only rewards) that reveal whether a score jump is genuine reasoning or memorized shortcuts;
4. **A tiny brand-new AI trained from scratch** on freshly generated math so pre-training memorization is literally 0%.

---

## Key Terms Reference

- **Architecture / Backbone:** Base neural network weights (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`, or from-scratch 35M `LlamaForCausalLM`) + parameter-efficient LoRA rank (`r`).
- **Training Objective:** Loss formulation (`dr_grpo`, `dapo`, `grpo`, `sft`, `tir_dr_grpo`) and reward verifier (`true_math`, `random0.5`, `box_only_format`).
- **Pass@1 (Greedy):** Exact symbolic match accuracy on a single deterministic answer (`T=0.0`).
- **Maj@8 / Pass@16 (`T=0.6`):** Majority-vote accuracy across 8 tries / upper-bound accuracy across 16 tries.
- **Tier A (Clean):** Contamination-free procedural & perturbation benchmarks (`ProcMath-Test`, `ProcMath-Counterfactual`, `GSM-Symbolic`, `GSM-Plus`).
- **Tier B (Standard):** Classical literature benchmarks (`GSM8K`, `MATH-500`).
- **Tier C (Competition):** High-school olympiad/competition math (`AMC23`, `AIME24`, `AIME25`).

---

## Results Summary Table (Auto-Populated from `results/`)

<!-- AUTO_RESULTS_TABLE_START -->
| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | A | `Qwen/Qwen2.5-Math-1.5B` | `none` / `none` | 42 | 65.3% [57.3, 72.7] | 62.7% [54.7, 70.0] | 76.7% [70.0, 83.3] | 60.7% [52.7, 68.0] | 93.8% | 369 |
| `M1-DRGRPO-QWEN25M-S42` | B | `Qwen/Qwen2.5-Math-1.5B` | `dr_grpo` / `true_math` | 42 | 67.3% [60.0, 74.7] | 74.0% [66.7, 80.7] | 81.3% [74.7, 87.3] | 63.3% [55.3, 70.7] | 87.5% | 480 |
| `M2-DAPO-QWEN25M-S42` | C | `Qwen/Qwen2.5-Math-1.5B` | `dapo` / `true_math` | 42 | 68.0% [60.0, 75.3] | 68.7% [61.3, 76.0] | 84.0% [78.0, 89.3] | 64.0% [56.7, 71.3] | 90.6% | 448 |
<!-- AUTO_RESULTS_TABLE_END -->

---

## Per-Experiment Subfolders

As each run finishes, its full configuration, training dynamics, qualitative model outputs vs. ground truth, error taxonomy, and learnings are written to `reports/experiments/<run_id>/experiment.md` and `reports/experiments/<run_id>/learnings.md`:

- [`M1-DRGRPO-QWEN25M-S42`](M1-DRGRPO-QWEN25M-S42/experiment.md) ([learnings](M1-DRGRPO-QWEN25M-S42/learnings.md)) — `Run 06`, Dr. GRPO (`seed=42`, `1,920` rollouts)
- [`M2-DAPO-QWEN25M-S42`](M2-DAPO-QWEN25M-S42/experiment.md) ([learnings](M2-DAPO-QWEN25M-S42/learnings.md)) — `Run 07`, DAPO (`seed=42`, `1,920` rollouts)
