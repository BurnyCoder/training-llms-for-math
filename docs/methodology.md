# Detailed Experimental Methodology

This document records the complete technical specification of models, data decontamination, training objectives, controls, ablations, evaluation tiers, and statistical inference implemented in `src/math_rlvr/`. All primary hypotheses (**H1–H6**) and falsification thresholds were locked prior to running models in [`reports/preregistration.md`](../reports/preregistration.md).

---

## 1. Models & Parameter-Efficient Fine-Tuning (`LoRA Without Regret`)

| Backbone | Role in Study | Context Cap | Prompt Template | LoRA Target & Rank |
| :--- | :--- | :-: | :--- | :--- |
| `Qwen/Qwen2.5-Math-1.5B` | Track 1 / 2 / 3 primary math-specialized base | `4,096` tok | Plain `apply_qwen_math_template` (`sail-sg/understand-r1-zero`) | All 7 Attn+MLP linears (`q/k/v/o/gate/up/down`, no `lm_head`), `r=16, alpha=32` RLVR (`r=64` SFT) |
| `Qwen/Qwen3-1.7B` | Cross-architecture bridge (`enable_thinking=False` at `1024` & `True` at `2048`) | `40,960` tok | Native Qwen3 chat template | All 7 Attn+MLP linears, `r=16, alpha=32` |
| `unsloth/Llama-3.2-1B-Instruct` | Non-Qwen cross-family control (H4) | `131,072` tok | Native Llama-3 chat template + multi-EOS stopping | All 7 Attn+MLP linears, `r=16, alpha=32` |
| `scratch-math-35m` | Track 4 zero-contamination mechanistic Transformer (H6) | `1,024` tok | Single-digit math tokenizer + optional Abacus Embeddings | Full-parameter training (`bf16`) |

- **Optimizer & Schedule:** `paged_adamw_8bit`, `bf16` weights, cosine LR decay (`5%` warmup), `lr = 2e-5` (~`10×` FullFT LR following [Schulman / Thinking Machines Lab, 2025](https://thinkingmachines.ai/blog/lora/)), gradient checkpointing (`use_reentrant=False`, `model.config.use_cache=False` backward with `generation_kwargs={"use_cache": True}` during rollouts).
- **Exact Track 1 Rollout-Budget Parity:** Every Track 1 run (`M1`, `M2`, `C1–C4`, `B1–B2`, `A1–A5`) draws **exact `1,920` rollouts** (`per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `generation_batch_size=16`, `num_generations=4`, `max_steps=240` for `num_iterations=2` or `max_steps=120` for on-policy `A1` / `B2-RFT`), enforced by unit test `test_track1_matched_rollout_budget_parity`.

---

## 2. Training Data & 8-Gram Decontamination

- **`Mix-Train` (Track 1 / 3):** Balanced blend of `GSM8K train`, `EleutherAI/hendrycks_math train`, and seed-disjoint procedural `ProcMath-Train` (distinct seeds from `ProcMath-ID` and distinct problem families from `ProcMath-OOD`).
- **Word-Level 8-Gram Decontamination (`huggingface/open-r1` / `s1` [arXiv:2501.19393](https://arxiv.org/abs/2501.19393)):** Before training, every training prompt is hashed against all 11 evaluation benchmarks; exact audit log [`results/audits/leakage_mix_train.json`](../results/audits/leakage_mix_train.json) pruned **`2,105 / 16,973` (`12.4%`)** overlapping rows (`1,001` at 13-gram).
- **Track 2 (`OpenR1-Math-220k`):** Length-filtered to `<= 2,048` tokens so traces fit well inside `Qwen2.5-Math-1.5B`'s `4,096` context cap.
- **Track 4 (`iGSM`-style DAG Arithmetic):** Freshly generated bounded-depth DAG math (`op <= 6` train, unseen depths `op in {7..10}` OOD test), guaranteeing literal `0%` pre-training leakage.

---

## 3. Four Training Paradigms & Mathematical Objectives

1. **Track 1 — Bias-Corrected RLVR (`Dr. GRPO`, `DAPO`) vs. Controls (`GRPO`, `RFT`, `random0.5`, `box_only_format`):**
   - **Vanilla GRPO** ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)): Group-std advantage scaling `(r_i - mean(r)) / (std(r) + 1e-4)`, per-sequence `1/|o_i|` normalization, symmetric `epsilon = 0.2`, `beta = 0.04`.
   - **Dr. GRPO** ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)): Unbiased `r_i - mean(r)` (`scale_rewards="none"`), constant `1 / (B * L_max)` denominator (`loss_type="dr_grpo"`), `beta = 0.0`, `num_iterations = 2`.
   - **DAPO** ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)): Active-token normalization (`loss_type="dapo"`), `scale_rewards="group"`, asymmetric Clip-Higher (`epsilon = 0.2, epsilon_high = 0.28`), `mask_truncated_completions=True`, soft linear overlong penalty over `[768, 1024]` tokens (Eq. 13), and `filter_groups`. *(Note: Audit #4 established that batch-level `filter_groups` fired only `1/120` batches in `Run 07` due to soft overlong variance across 4-prompt batches; prompt-level math-accuracy filtering is queued before multi-seed DAPO runs.)*
   - **Spurious Controls** ([arXiv:2506.10947](https://arxiv.org/abs/2506.10947)): Active-clipping (`num_iterations=2`) `random0.5` Bernoulli(0.5) rewards and `box_only_format` rewards, plus causal clip-off ablation (`A1-CLIPOFF`, `num_iterations=1`).
2. **Track 2 — Distillation SFT & Two-Stage `SFT -> Dr. GRPO`:** High-rank `r=64` LoRA SFT followed by merged `r=16` `Dr. GRPO`, testing whether teacher traces expand `Pass@16` beyond pure RLVR sharpening ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)).
3. **Track 3 — Tool-Integrated RLVR (`TIR-Dr. GRPO`):** Multi-turn generation stopping on ` ```output `, executing the preceding Python/SymPy block inside an AST-whitelisted, timeout- and memory-bounded subprocess sandbox (`src/math_rlvr/sandbox/python_executor.py`), injecting stdout with TRL's native `env_mask = 0` so policy gradients update solely over model-generated tokens ([ToRL, arXiv:2503.23383](https://arxiv.org/abs/2503.23383); [ReTool, arXiv:2504.11536](https://arxiv.org/abs/2504.11536)).
4. **Track 4 — Zero-Contamination 35M From-Scratch Math Transformer:** Random-init `LlamaForCausalLM` with single-digit tokenizer + Abacus embeddings ([arXiv:2405.17399](https://arxiv.org/abs/2405.17399)) pre-trained on `op <= 6` DAG arithmetic, then post-trained with true `Dr. GRPO` vs. `random0.5` vs. `SFT`.

---

## 4. 3-Tier Symbolic Verification & Statistical Rigor

- **Symbolic Grader (`src/math_rlvr/verifiers/math_grader.py`):** Built on `huggingface/Math-Verify` + SymPy equivalence fallback. Extracts strictly the **last** balanced `\boxed{...}` (blocking multi-box shotgun reward hacking).
- **Format-Deconfounded + Truncation-Guarded Eval (Audits #3 & #4):**
  - Training RLVR rewards ALWAYS enforce `require_box=True`.
  - Evaluation uses `require_box=hit_max`: completed responses (`hit_max_tokens=False`) allow prose-conclusion fallback matching `Qwen2.5-Math` & `lm-evaluation-harness` (calibrating Base `GSM8K` to `76.7%` vs. Qwen's published `76.8%`), while truncated completions (`hit_max_tokens=True`) strictly require `\boxed{}` so cut-off intermediate equations or infinite loops never score false positives. Both deconfounded and strict-box scores are reported side by side.
- **Paired Inference (`src/math_rlvr/reporting/stats.py`):** Every model is evaluated on identical `EVAL_BENCHMARK_SEED = 42` slices (`1,300` greedy problems across 11 benchmarks + `16`-sample `Pass@1/4/8/16` and `Maj@8` at `T=0.6, top_p=0.95` on 5 benchmarks). Comparisons report **10,000-resample paired percentile bootstrap 95% CIs**, **exact two-sided McNemar $p$-values**, **Holm-Bonferroni adjusted $p$-values**, and **Cohen's $h$**.
