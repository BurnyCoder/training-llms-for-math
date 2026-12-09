# Master Research & Engineering Plan

**Project:** Training Small LLMs for Mathematical Reasoning (`BurnyCoder/training-llms-for-math`)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Last Updated:** 2026-12-09  

---

## 1. Scientific Goal

Test six pre-registered, falsifiable hypotheses (**H1–H6**, locked in `reports/preregistration.md`) comparing four mathematical training paradigms on compact open-weights models (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `unsloth/Llama-3.2-1B-Instruct`, and a zero-contamination from-scratch 35M Transformer) under strict contamination, clipping-bias, and capability-boundary (`Pass@1` vs. `Maj@8` vs. `Pass@16`) controls on an RTX 5070 Laptop GPU (`8,151 MiB` VRAM, Blackwell `sm_120`).

## 2. Architecture & Component Plan

1. **Runtime & Storage:**
   - Git repository & lightweight CPU `.venv` in `c:\Users\Happy\Documents\projects\training-llms-for-math`.
   - Fast Linux ext4 GPU `.venv` (`torch cu128` for `sm_120`, `trl`, `peft`, `bitsandbytes`) in WSL2 `/home/burny/projects/training-llms-for-math/.venv`.
   - Shared HF models/datasets in `D:\AI\shared\huggingface` (`/mnt/d/AI/shared/huggingface`), checkpoints in `D:\AI\training-llms-for-math\checkpoints` (`/mnt/d/AI/training-llms-for-math/checkpoints`).
   - Hugging Face Collection: `BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167`.
2. **Modular Package (`src/math_rlvr/`):**
   - `config.py`: Pydantic settings & experiment YAML configs.
   - `logging_utils.py`: Timestamped real-time terminal + `logs/runs/<run_id>/` JSONL verbatim LLM prompt/output logging.
   - `data/`: `procmath.py` (`reasoning-gym` + `RandomCalculation` + SymPy counterfactual pairs), `loaders.py` (Tier A/B/C + training pools), `leakage.py` (`open-r1` 8-gram + 13-gram decontamination audit), `templates.py` (`qwen_math`, `r1`, `tir_base_0309`, `qwen3` think/nothink, `llama3`).
   - `verifiers/`: `math_grader.py` (`open-r1` `math-verify` + anti-multi-box extraction + timeout), `rewards.py` (`verifiable_accuracy`, `random0.5`, `box_only_format`, `dapo_soft_overlong`).
   - `sandbox/`: `python_executor.py` (AST-restricted, resource-limited subprocess Python/SymPy executor for Track 3 TIR).
   - `trainers/`: `rlvr_trainer.py` (TRL `GRPOTrainer` supporting `grpo`/`dr_grpo`/`dapo` + dynamic `filter_groups`), `rft_sft_trainer.py` (matched-compute RFT + high-rank SFT distillation), `tir_trainer.py` (TRL `rollout_func` returning native `env_mask` with `stop=["```output"]`), `scratch_transformer.py` (35M `LlamaForCausalLM` + single-digit tokenizer + `abacus.py` embeddings).
   - `eval/`: `evaluator.py` (batched greedy `Pass@1`, sampled `Pass@k`/`Maj@k` at `T=0.6, top_p=0.95`, counterfactual deltas, error taxonomy).
   - `monitor/`: `dashboard.py` (FastAPI live training accuracy/reward/telemetry/generation viewer on `http://127.0.0.1:8765`).
   - `reporting/`: `stats.py` (10,000-resample bootstrap 95% CIs, exact McNemar, Holm-Bonferroni, Cohen's $h$), `plots.py` (Okabe-Ito publication figures, X/Twitter infographic, NeurIPS poster diagram), `build_all.py` (single command regenerating tables, `README.md`, `reports/paper.pdf`, `reports/summary.md`, `site/` GitHub Pages explorer).
   - `cli/main.py`: Single readable wrapper dispatching every phase.

## 3. Phased Schedule & Audit Gates

- **Phases 0–3 (Hours 0–2):** Environment setup, literature/SoTA review, preregistration, initial `README.md`, push before results, **Red-Team Review #1**.
- **Phase 4 (Hours 2–5):** Modular core code + TDD tests + feature-branch PRs + GPU smoke test (`Run 00`), **Red-Team Review #2**.
- **Phase 5 (Hours 5–12 — 12h Milestone):** Untrained baselines (`Runs 01–05`) + First Main Model (`Run 06: M1-DRGRPO-QWEN25M-S42`) + HF/GitHub push + **Red-Team Review #3**.
- **Phase 6 (Days 2–3):** Additional Main Models (`Runs 07–09`, **Red-Team #4**) + Trained Controls (`Runs 10–13`) + Trained Baselines (`Runs 14–15`).
- **Phase 7 (Days 3–4):** Causal Ablations (`Runs 16–20`, **Red-Team #5**) + Multi-Seed & Hyperparameter Sweeps (`Runs 21–26`, **Red-Team #6**).
- **Phase 8 (Days 4–6):** Tracks 2, 3, and 4 (`Runs 27–37`, **Red-Team #7** after Run 31).
- **Phase 9 (Day 7):** Final `build-reports`, `reports/paper.pdf`, live GitHub Pages verification, **Final Independent Audit #8**.
