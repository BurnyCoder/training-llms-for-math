# Red-Team Audit #2: Independent Code, Math, Anti-Reward-Hacking & GPU Smoke Review

**Reviewer Persona:** Independent Adversarial NeurIPS Code & Methodology Auditor  
**Date:** 2026-12-09  
**Reviewed Scope:** Full `src/math_rlvr/` package, `configs/runs.yaml`, `tests/unit/` (26 tests), `tests/integration/test_gpu_smoke.py`, and live RTX 5070 Laptop GPU smoke run (`SMOKE-00`).

---

## Audit Checklist & Findings

### 1. Algorithmic & Mathematical Fidelity vs. Upstream Codebases
- **TRL `GRPOTrainer` Loss Mapping (`rlvr_trainer.py`):** Verified directly against installed `trl==1.20.0` (`grpo_trainer.py`).
  - `Dr. GRPO`: `loss_type="dr_grpo"`, `scale_rewards="none"`, `beta=0.0`, `epsilon=0.2`, `num_iterations=2`. Matches Liu et al. ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) verbatim.
  - `DAPO`: `loss_type="dapo"`, `scale_rewards="group"`, `epsilon=0.2`, `epsilon_high=0.28`, `mask_truncated_completions=True`, soft overlong shaping (`dapo_soft_overlong_score`), plus `DAPOFilterGRPOTrainer` resampling zero-variance groups under a hard matched-rollout budget (`max_total_rollouts`). *Note documented transparently:* `DAPOFilterGRPOTrainer` resamples stochastic rollouts on the current silent batch (up to `max_num_gen_batches=3`) rather than mutating TRL's internal dataloader iterator, while counting every single generated rollout against `max_total_rollouts`.
  - `Spurious Controls`: `random0.5` uses an isolated `random.Random(seed)` RNG with active clipping (`num_iterations=2`), and true symbolic accuracy is logged strictly for telemetry without touching the training reward vector.
  - `LoRA Targets`: Targets all 7 linear Attention+MLP modules (`q/k/v/o/gate/up/down`) and excludes `lm_head` (matching *LoRA Without Regret* & TRL L911–918).
- **Finding 2.1 (Resolved — `transformers 5.27` `warmup_ratio` removal):** `SMOKE-00` caught `TypeError` on `warmup_ratio` in `trl 1.20` / `transformers 5.27`. Fixed to explicit integer `warmup_steps=max(0, int(cfg.max_steps * 0.05))` in both `rlvr_trainer.py` and `rft_sft_trainer.py`.
- **Finding 2.2 (Resolved — SFT prompt loss dilution):** Upgraded `rft_sft_trainer.py` to TRL 1.20's `completion_only_loss=True` with explicit `(prompt, completion)` columns so RFT and Distillation SFT optimize only solution tokens.

### 2. Verbatim Smoke Log Audit & Confounder Discovery (`SMOKE-00`)
- **Finding 2.3 (Critical — Resolved — `Qwen/Qwen2.5-Math-1.5B` Untrained ChatML Collapse):** Inspecting the raw `SMOKE-00` completions revealed that `Qwen/Qwen2.5-Math-1.5B` is a **base model** whose `<|im_start|>` (`151644`) and `<|im_end|>` (`151645`) tokens are untrained, causing greedy repetition loops (`What is 15 + 27? Eaglet...`, `.Highlight`, `userId`, `0/4` accuracy). Switching `apply_qwen_math_template` to plain `Question: ... Please reason step by step, and put your final answer within \boxed{}.\nSolution:\n` immediately restored coherent step-by-step math (`75%` rollout reward on Step 1, `reward_std=0.5`, finite `grad_norm=0.0365 -> 0.0558`, entropy `0.47 -> 0.39`).
- **Finding 2.4 (High — Resolved — Format-Extraction Bias in Base Evaluation):** In `SMOKE-00`, `Qwen2.5-Math-1.5B` derived `GCD(885, 66) = 3` correctly in prose without `\boxed{3}`. To prevent unfair format-extraction bias against untrained base models, `evaluator.py` now reports **BOTH** lenient extracted accuracy (`pass_at_1_greedy`, `require_box=False`) AND strict boxed accuracy (`pass_at_1_strict_box`, `require_box=True`), while RLVR training strictly enforces `require_box=True`.
- **Finding 2.5 (Medium — Resolved — Symbolic Majority Voting):** Upgraded `compute_majority_vote_correct` (`evaluator.py`) from raw string equality to symbolic equivalence clustering so `\frac{1}{2}`, `0.5`, and `\frac{2}{4}` aggregate into one cluster during `Maj@8`.
- **Finding 2.6 (Medium — Resolved — Windows `math-verify` Spawn Handle Crash & Unicode `×`):** Fixed `parsing_timeout=None` on Windows (`nt`) while preserving `SIGALRM` `3s` timeout on WSL2 POSIX, added Unicode operator normalization (`×`, `−`, `÷`) for `reasoning-gym`, and verified 100% pass across both Windows (26/26) and WSL2 Linux (27/27 including CUDA `sm_120`).
- **Finding 2.7 (Low — Resolved — Visual Layout & LaTeX Compilation):** Fixed MiKTeX `microtype` font-expansion fatal error (compiling clean 678 KB `reports/paper.pdf`) and fixed two right-edge text overflows in `neurips_poster.png` confirmed via visual inspection.

### 3. Hardware & Memory Profile Verified (`SMOKE-00`, RTX 5070 Laptop 8 GB)
- Peak PyTorch VRAM: **`3,182.7 MiB`** (`4,228 MiB` total GPU used out of `8,151 MiB` — ~3.9 GB headroom).
- GPU Temperature: **`48–53 °C`**.
- Step timing: `31.4s` (rollout + Step 1) + `1.37s` (Step 2 inner PPO update).

---

## Audit Verdict

**Verdict:** **APPROVED FOR STAGE A & STAGE B EXECUTION.** Zero reward hacking, zero leakage vulnerabilities, verified non-zero finite RLVR gradients on Blackwell `sm_120`, and all 7 code/smoke audit findings resolved and regression-tested.
