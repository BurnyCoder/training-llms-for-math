# System Architecture & Module Reference

## Package Structure (`src/math_rlvr/`)

- `config.py` — Typed Pydantic configuration schemas (`RuntimeSettings`, `RunConfig`) loading `.env` storage paths and YAML run recipes from `configs/runs.yaml`.
- `logging_utils.py` — Timestamped real-time terminal + JSONL logger (`logs/runs/<run_id>/`) recording full untruncated LLM prompts, completions, and metrics.
- `data/templates.py` — Canonical upstream prompt templates (`qwen_math`, `r1`, `tir_base_0309`, `qwen3_nothink`, `qwen3_think`, `llama3_chat`).
- `data/procmath.py` — Seed-disjoint contamination-free procedural math suite built on `reasoning-gym`, `RandomCalculation`, and a SymPy-verified counterfactual `(base, num_swap, noop_distractor)` generator, strictly split into `ProcMath-Train`, `ProcMath-ID`, and `ProcMath-OOD`.
- `data/loaders.py` — Unified `MathExample` dataset loader covering all training pools and Evaluation Tiers A, B, and C with verified Hugging Face schema mappings.
- `data/leakage.py` — Word-level 8-gram (`open-r1` / `s1`) + 13-gram + normalized exact-hash decontamination engine emitting `results/audits/leakage_report.json`.
- `verifiers/math_grader.py` — `open-r1`-aligned `math-verify` + SymPy symbolic grader with timeout guards and final-`\boxed{}` anti-reward-hacking extraction.
- `verifiers/rewards.py` — Composable verifiable, spurious (`random0.5`, `box_only_format`), and DAPO soft-overlong reward functions.
- `sandbox/python_executor.py` — AST-whitelisted, resource-bounded subprocess Python/SymPy executor for Track 3 Tool-Integrated Reasoning.
- `trainers/rlvr_trainer.py` — TRL `GRPOTrainer` wrapper implementing `GRPO`, `Dr. GRPO`, and `DAPO` (including `filter_groups` dynamic silent-group resampling, rollout-budget tracking, and OS-restart checkpoint resumption).
- `trainers/rft_sft_trainer.py` — Matched-compute Rejection-Sampling SFT (`RFT`) and high-rank LoRA distillation SFT (`r=64`, length-filtered for `Qwen2.5-Math-1.5B` 4096 context cap).
- `trainers/tir_trainer.py` — Multi-turn TRL `rollout_func` (`stop=["```output"]`, `env_mask=0` on sandbox output tokens) plugging directly into `trl.GRPOTrainer`.
- `trainers/scratch_transformer.py` — From-scratch ~35M `LlamaForCausalLM` with single-digit math tokenizer, `iGSM`-style DAG curriculum, and optional `mcleish7/arithmetic/abacus.py` embeddings.
- `eval/evaluator.py` — Batched greedy (`Pass@1`) and sampled (`Pass@1`, `Maj@8`, `Pass@16` at `T=0.6, top_p=0.95`) evaluator with counterfactual deltas and failure taxonomy.
- `monitor/dashboard.py` — Real-time FastAPI + Plotly dashboard (`http://127.0.0.1:8765`) monitoring live training metrics, validation accuracy, GPU health, and verbatim generations.
- `reporting/` — Statistical testing (`stats.py`), publication figures + X/Twitter & NeurIPS poster diagrams (`plots.py`), and single-command regeneration (`build_all.py` updating `README.md`, `reports/experiments/experiments.md`, `reports/summary.md`, `reports/paper.pdf`, and `site/`).
- `cli/main.py` — Single readable CLI entrypoint orchestrating every phase cleanly.
