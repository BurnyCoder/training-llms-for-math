# Research & Engineering Learnings Log

**Last Updated:** 2026-12-09  

---

## Phase 0–1 Learnings: Literature & Upstream Codebase Audit

1. **Spurious-Reward Clipping Mechanism (`ruixin31/Spurious_Rewards`, [arXiv:2506.10947](https://arxiv.org/abs/2506.10947)):**
   - *What we discovered:* Random rewards (`random0.5`) only boost `Qwen2.5-Math` when PPO clipping actually activates ($\pi_\theta \neq \pi_{\text{old}}$). Hugging Face TRL's `GRPOConfig` defaults to `num_iterations=1` (pure on-policy, ratio $\equiv 1$, clipping never fires!).
   - *Decision:* Set `num_iterations=2` across Track 1 RLVR and spurious controls so clipping is active (faithfully replicating `Spurious_Rewards` and `ToRL`), AND add an explicit causal clipping ablation (`Run 16: A1-CLIPOFF-RAND05`, `num_iterations=1` vs. `2`).

2. **Prompt-Template Confounder (`sail-sg/understand-r1-zero`, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)):**
   - *What we discovered:* Forcing a mismatched DeepSeek-R1 `<think>/<answer>` prompt onto `Qwen2.5-Math-1.5B` crashes base accuracy prior to RL, artificially inflating measured RL improvement.
   - *Decision:* Default to model-native `apply_qwen_math_template` for `Qwen2.5-Math-1.5B`, and isolate the template effect explicitly via `Run 17 (A2-TEMPLATE-R1)`.

3. **Model Context Caps & Thinking Budgets (`config.json` & `tokenizer_config.json` verification):**
   - *What we discovered:* `Qwen/Qwen2.5-Math-1.5B` has `max_position_embeddings = 4096` (`rope_theta = 10000`), whereas `Qwen3-1.7B` has `40,960` and defaults to `enable_thinking=True` (which risks truncating mid-`<think>` at `1024` tokens).
   - *Decision:* Length-filter `OpenR1-Math-220k` SFT traces to $\le 2,048$ tokens for `Qwen2.5-Math-1.5B`; cap TIR prompt+response at $\le 3,472 < 4,096$ (matching `GAIR-NLP/ToRL/scripts/torl_1.5b.sh`); evaluate `Qwen3-1.7B` in both `enable_thinking=False` (`1024`) and `enable_thinking=True` (`2048`).

4. **LoRA Hyperparameter Scaling (*LoRA Without Regret*, [Schulman / Thinking Machines Lab, 2025](https://thinkingmachines.ai/blog/lora/)):**
   - *What we discovered:* LoRA matches FullFT only when applied to **all linear layers (Attention + MLP)** at **~10× FullFT learning rate** (`2e-5` vs. `1e-6`–`2e-6`), and while RLVR succeeds at low rank ($r \le 16$), SFT distillation benefits from higher rank ($r \ge 64$). Additionally, TRL raises `ValueError` if `lm_head` is included in LoRA `target_modules` (`grpo_trainer.py` L911–918).
   - *Decision:* Target `q/k/v/o/gate/up/down` (no `lm_head`) with `lr=2e-5`, `r=16` for RLVR (sweeping `r ∈ {4, 16, 64}`), and `r=64` for Track 2 SFT distillation.

5. **TRL Native Multi-Turn Tool Masking (`grpo_trainer.py` L2515–2516, L2762, L3205) & DAPO Dynamic Filtering (`verl-recipe/dapo`):**
   - *What we discovered:* TRL `GRPOTrainer` natively accepts `env_mask` from a custom `rollout_func` to zero-mask external sandbox observation tokens, matching `GAIR-NLP/ToRL` (`stop=["```output"]`) cleanly without forking GRPO. Conversely, TRL does *not* natively resample zero-variance silent groups for DAPO, so we add a clean `filter_groups` hook matching `dapo_ray_trainer.py` L251–271.

6. **Live Hugging Face Dataset & Schema Audit:**
   - *What we discovered:* `meta-llama/Llama-3.2-1B-Instruct` is manually gated (use ungated exact mirror `unsloth/Llama-3.2-1B-Instruct`); `DigitalLearningGmbH/MATH-lighteval` 404s on datasets-server (use verified `EleutherAI/hendrycks_math` + `open-r1/DAPO-Math-17k-Processed`); `apple/ml-gsm-symbolic` only released `main`, `p1`, `p2` (distractors come from `qintongli/GSM-Plus` `distraction_insertion` + `ProcMath-Counterfactual`); `math-ai/aime24` stores ground truth in `solution` rather than `answer`; `open-r1/scripts/decontaminate.py` uses stricter word-level **8-gram** overlap from `s1` ([arXiv:2501.19393](https://arxiv.org/abs/2501.19393)).

7. **Storage & WSL2 Performance Architecture:**
   - *What we discovered:* `C:` has only `30.7 GB` free while WSL2 ext4 `/` has `601 GB` free and `D:` has `281.4 GB` free. Putting heavy CUDA wheels on `/mnt/c` suffers 9P I/O overhead and risks filling `C:`.
   - *Decision:* Use `UV_PROJECT_ENVIRONMENT=/home/burny/projects/training-llms-for-math/.venv` inside WSL2 while keeping source files in the single Windows git repo and storing HF caches + checkpoints on `D:\AI`.

---

## Phase 4–5 Learnings: TDD, Code Audit & `SMOKE-00` GPU Run

8. **`Qwen/Qwen2.5-Math-1.5B` Base ChatML Token Collapse (Critical Empirical Discovery):**
   - *Issue:* In our first `SMOKE-00` run, passing `<|im_start|>system ... <|im_start|>assistant\n` caused `Qwen/Qwen2.5-Math-1.5B` to degenerate into repetition loops (`What is 15 + 27? Eaglet...`, `.Highlight`, `userId`, `0/4` solved).
   - *Root Cause:* Unlike `Qwen2.5-Math-1.5B-Instruct`, the base checkpoint `Qwen/Qwen2.5-Math-1.5B` was never ChatML-tuned on `<|im_start|>` (`151644`) / `<|im_end|>` (`151645`).
   - *Fix & Result:* Switching `apply_qwen_math_template` to plain `Question: {q}\nPlease reason step by step, and put your final answer within \boxed{}.\nSolution:\n` immediately restored crisp step-by-step math (`75%` Step 1 rollout reward, `grad_norm=0.0365 -> 0.0558`, entropy `0.47 -> 0.39`, peak VRAM `3.18 GB`). Directly empirically confirms Liu et al. (2025) on template sensitivity!

9. **Separating Format-Extraction Bias From True Math Accuracy:**
   - *Issue:* In `SMOKE-00` eval, the base model correctly derived `GCD(885, 66) = 3` in prose (`Therefore, the GCD of 885 and 66 is 3.`) without `\boxed{3}`.
   - *Fix:* Evaluator now records **both** lenient prose-fallback accuracy (`pass_at_1_greedy`) and strict boxed accuracy (`pass_at_1_strict_box`), while RLVR rewards strictly require `\boxed{}` (`require_box=True`).

10. **Cross-OS `math-verify 0.9.0` & `transformers 5.27` / `trl 1.20` API Compatibility:**
    - *Issues:* (a) `math-verify`'s `parsing_timeout=3` uses `multiprocessing.spawn` on Windows and throws `[WinError 6]` under piped handles; (b) `reasoning-gym`'s `prime_factorization` emits Unicode `×`; (c) `trl 1.20` dropped `GRPOConfig.max_prompt_length` and `warmup_ratio` (replaced by `warmup_steps`) and uses `SFTConfig.max_length` + `completion_only_loss=True`; (d) MiKTeX `pdflatex` failed on `microtype` font expansion.
    - *Fixes:* OS-aware timeout (`3s` `SIGALRM` on POSIX/WSL2, length-guarded `None` on Windows), Unicode operator normalization, exact `trl 1.20` kwargs, and scalable LaTeX preamble producing clean `reports/paper.pdf`.

---

## Stage A Learnings: `Run 01 (EVAL-BASE-QWEN25M)` & Pre-Flight Parity Audit (`PR #8`)

11. **16-Way Parallel GPU `Pass@16` Batching & Paired Evaluation Determinism:**
    - *Issue:* Generating 4 samples at a time took ~2 min/problem for `Pass@16`; passing `seed=cfg.seed` to `load_eval_benchmark` would have broken 1:1 paired McNemar evaluation on multi-seed runs (`seed=1337, 2026`); single-int `tokenizer.eos_token_id` can miss multi-EOS stop tokens (`<|eot_id|>` on Llama-3.2, `<|im_end|>` on Qwen3).
    - *Fix (`PR #7` & `PR #8`):* Batched `num_return_sequences=16` (~3.5× faster, `5.0–6.3 GB` VRAM, OOM step-down), locked `EVAL_BENCHMARK_SEED = 42` invariant to training seed, filtered resumed `Pass@k` aggregation to `target_ids`, and added `get_eos_token_ids(model, tokenizer)`.

12. **Exact Track 1 Rollout-Budget Parity (`1,920` Rollouts) & Fresh-Prompt DAPO Resampling:**
    - *Issue:* Before launching training, auditing `TRL 1.20`'s `(max_steps / num_iterations) * generation_batch_size` revealed that default `max_steps=120, grad_accum=8, num_iterations=2` drew `480` rollouts while `B2-RFT` (`max_total_rollouts=3840`) drew `3,840` (8× mismatch) and `A1-CLIPOFF` (`num_iterations=1`) drew `960` (2× mismatch).
    - *Fix (`PR #8`):* Standardized Track 1 on `per_device_train_batch_size=1`, `gradient_accumulation_steps=16` (`generation_batch_size=16`), `max_total_rollouts=1920`, `max_steps=240` for `num_iterations=2` RLVR and `max_steps=120` for `A1-CLIPOFF` (`num_iterations=1`) and `B2-RFT`, verified via unit test `test_track1_matched_rollout_budget_parity`. Upgraded `DAPOFilterGRPOTrainer` to pull fresh replacement prompts from `train_ds` on silent batches matching `verl-recipe/dapo`.

13. **Baseline Empirical Findings (`EVAL-BASE-QWEN25M`):**
    - *Perturbation & Distractor Fragility:* `GSM8K` (`68.7%`) drops `-22.7 pp` on `GSM-Symbolic (main)` (`46.0%`) and `-34.0 pp` on `GSM-Symbolic (p2)` (`34.7%`); NoOp distractors drop `ProcMath-Counterfactual` by `-18.0 pp` (`64.0% -> 46.0%`).
    - *Massive Latent `Pass@16` Headroom:* Base `Qwen2.5-Math-1.5B` already achieves `93.8%` `Pass@16` on `MATH-500` (`+40.2 pp` above `Pass@1`), `90.6%` on `ProcMath-OOD`, `75.0%` on `AMC23`, `20.0%` on `AIME24`, and `23.3%` on `AIME25` — cleanly setting up Hypothesis H3!

14. **`transformers 5.27` + `trl 1.20` Hidden KV-Cache Pitfall (`~3×` RLVR Rollout Speedup, `PR #10`):**
    - *Issue:* During the 5-minute health check on `M1-DRGRPO-QWEN25M-S42` Steps 1–4, 16-sequence rollout steps took `115–125s` (vs. `~35–45s` during eval) while backward took only `7.6–8.5s`.
    - *Root Cause:* In `transformers 5.27`, `GenerationConfig().use_cache` defaults to `None`, falling back to `model.config.use_cache` which is `False` during training for gradient checkpointing — silently running quadratic $O(L^2)$ attention without KV caching on every rollout token!
    - *Fix:* Passed `generation_kwargs={"use_cache": True}` to `GRPOConfig` in `rlvr_trainer.py` and `"use_cache": True` in `tir_trainer.py`, keeping `model.config.use_cache=False` for gradient checkpointing while restoring full $O(L)$ KV caching during rollouts.

---

## Stage B Learnings: `Run 06 (M1-DRGRPO-QWEN25M-S42)` & Red-Team Audit #3 (`PR #11–#12`)

15. **LoRA Merging for Evaluation & Multi-Iter Plotting (`PR #11`):**
    - *Fixes:* (a) Passing `merge_adapter=True` in `evaluator.py` eliminates 196 extra LoRA kernel launches per decoded token (~2× faster eval with exact equivalence); (b) resolved HF token fallback (`~/.cache/huggingface/token`) when `HF_HOME` points to `D:\AI\shared\huggingface`; (c) fixed `plot_training_dynamics` so odd-step TRL `num_iterations=2` logs plot cleanly with a 10-step rolling mean rather than breaking on even-step `NaN`s.

16. **Red-Team Audit #3 — Format-Extraction Bias Discovery (`+5` to `+38 pp` Trap!):**
    - *Discovery:* Inspecting raw `Base` `format_no_answer` & `wrong_unboxed` rows exposed that `55/55` of `Base`'s unboxed failures on `procmath_counterfactual` actually solved the problem in clean prose (`"Therefore, Nadia packed a total of 171 glass vials."`), and unit strings (`"80 crackers"`) or pure-English tails (`"already in its simplest form"`) caused false negatives! Strict `\boxed{}` grading turned a real `-4.67 pp` regression (`92.7% -> 88.0%`) into a fake `+33.3 pp` win!
    - *Fix:* Upgraded eval-only `extract_final_answer_text(..., allow_fallback=True)` in `math_grader.py` (prose-unit stripping, pure-English rejection, negative-fraction sign preservation, final-line fallback — matching `Qwen2.5-Math` & `lm-eval-harness`) while keeping `require_box=True` RLVR rewards strictly unchanged. Re-graded `Run 01` and `Run 06` identically; base `GSM8K` (`76.7%`) now matches Qwen's published `76.8%` within `0.1 pp`!

17. **First Empirical RLVR Findings (`M1` vs. `Base`, Deconfounded):**
    - *Genuine positive signal:* `GSM-Symbolic (main)` **`+11.33 pp`** (`62.7% -> 74.0%`, $p=0.0076$, 95% CI `[+3.98, +19.33]`), `AMC23` `+12.5 pp` greedy (`40.0%` post-Audit #4) / `+7.8 pp` `Avg@16` / `+7.5 pp` `Maj@8` & `Pass@16`, `GSM-Symbolic (p2)` `+6.7 pp`, `GSM-Plus` `+5.3 pp`, `GSM8K` `+4.7 pp`, `AIME24/25` `Avg@16` `~2×`.
    - *Honest negative / trade-off signals:* `procmath_counterfactual` `-4.67 pp`, `MATH-500 Pass@16` narrowed `-6.2 pp` (`93.8% -> 87.5%` under `beta=0`, replicating Yue et al.) and `Maj@8` dropped `-6.2 pp` (`75.0% -> 68.8%`), `AIME24/25` truncation jumped to `43–47%`, and `polynomial_multiplication` dropped `-13.6 pp` — directly motivating **`Run 07 (M2-DAPO)`**, **`Stage D (C1/C2)`**, **`A3 (KL=0.04)`**, and **Track 3 `TIR-Dr. GRPO`**!

---

## Stage C Learnings: `Run 07 (M2-DAPO-QWEN25M-S42)` & Red-Team Audit #4 (`PR #14–#16`)

18. **Red-Team Audit #4 — Truncated-Unboxed Grader Leakage (`require_box=hit_max`):**
    - *Discovery:* Auditing fallback-rescued hits on `M2` caught `3` greedy `amc23` false positives (`1` in `M1`: `amc23_41`; `2` in `M2`: `amc23_29`, `amc23_41`) and `30` sampled `Pass@16` false positives (`10` `Base`, `11` `M1`, `9` `M2` — including infinite repetition loops `6^{6^{6...`!) where completions cut off at `1024` tokens (`hit_max_tokens=True`) matched an intermediate equation via lenient fallback.
    - *Fix:* Enforced `require_box=hit_max` across greedy, `Pass@k`, and `Maj@8` in `evaluator.py`, added `test_audit4_truncated_unboxed_guard_and_majority_vote` (`29/29` unit tests passing), and symmetrically re-graded `Base`, `M1`, and `M2` (`0` truncated-unboxed false positives remain; `amc23` corrected to exact `40.0%` tie for `M1` & `M2`).

19. **Mechanistic & Statistical Reality Check on `M2 (DAPO)` vs. `M1 (Dr. GRPO)`:**
    - *Verified wins:* First individual benchmark surviving 11-benchmark Holm-Bonferroni correction (`gsm_plus_solvable`: `65.3% -> 74.7%`, `+9.33 pp`, $p = 0.0013$, **`p_Holm = 0.0144`**); `0` regressions across `11/11` benchmarks; `60k` fewer training tokens (`930k` vs. `990k`); shorter completions on `11/11` benchmarks; `AIME24` truncation nearly halved (`43.3% -> 23.3%`); `procmath_counterfactual` restored (`92.7%` vs. `M1`'s `88.0%`); `MATH-500 Maj@8` **`78.1%` vs. `M1` `68.8%`** (`+9.4 pp`) and `Pass@16` `90.6%` vs. `87.5%`; first clean greedy `AIME25` solve (`aime25_5` = `504`).
    - *Verified caveats & corrections:* (a) Final-40-step mean training entropy was virtually identical (`M2 0.225` vs. `M1 0.231`), debunking single-step noise at Step 237; (b) batch-level `filter_groups` fired only `1 / 120` batches because soft overlong shaping added non-zero reward variance inside 4-prompt batches (upgrade to prompt-level math-accuracy filtering queued before multi-seed DAPO runs); (c) pooled `M2 vs. M1` greedy delta (`+0.85 pp`, $p = 0.367$) is not statistically significant; (d) both `M1` and `M2` regressed identically **`-13.6 pp`** on unseen `polynomial_multiplication`, confirming pure-text RLVR needs Track 3 Python/SymPy TIR for symbolic expansion!




