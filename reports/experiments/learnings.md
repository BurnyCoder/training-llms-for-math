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
