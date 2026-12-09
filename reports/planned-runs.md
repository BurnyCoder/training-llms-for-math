# Planned Runs Matrix (Sequential Execution Order: Run 00 – Run 37)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-09  
**Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` VRAM, Blackwell `sm_120`, WSL2 Ubuntu + `D:\AI` storage)

---

## Shared Defaults (Unless Overridden Per Run)

- **Adapter / Optimizer:** `bf16` PEFT LoRA (`r=16, alpha=32`, targeting all linear Attention + MLP projections `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, explicitly excluding `lm_head` per `trl` `grpo_trainer.py` L911–918), gradient checkpointing, `paged_adamw_8bit`, `lr=2e-5` (~10× FullFT per *LoRA Without Regret*, [Schulman 2025](https://thinkingmachines.ai/blog/lora/)), cosine schedule, warmup ratio `0.05`.
- **RLVR Rollout Settings:** `num_iterations=2` (active clipping matching `ruixin31/Spurious_Rewards` & `ToRL`), `num_generations=4` (or `8` if smoke profile fits `< 7.5 GB` VRAM), `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_prompt_length=400`, `max_completion_length=1024`, `temperature=1.0`, `top_p=1.0`, `save_steps=25` (OS-restart resumable), `seed=42`.
- **Training Pool (`Mix-Train`):** 8-gram-decontaminated union of `openai/gsm8k` (`main/train`) + `EleutherAI/hendrycks_math` (7 configs `train`) + `ProcMath-Train` (tasks: `basic_arithmetic`, `chain_sum`, `simple_equations`, `fraction_simplification`, `RandomCalculation op <= 3`, seeds `[10000, 19999]`).
- **Compute-Fairness Guard:** Every RLVR & RFT run logs BOTH optimizer steps AND **total rollout generations / generated tokens**, capping DAPO (`M2`) at matched total rollout budget relative to `M1 (Dr. GRPO)` and `B1 (GRPO)`.
- **Evaluation Protocol:** Greedy `Pass@1` (`T=0.0`) + Sampled `Pass@1`, `Avg@16`, `Maj@8`, `Pass@16` (`T=0.6, top_p=0.95`) across:
  - **Tier A (Contamination-Free & Perturbation — Primary Confirmatory):** `ProcMath-ID` (unseen seeds of train tasks), **`ProcMath-OOD`** (held-out task families `polynomial_equations`, `polynomial_multiplication`, `gcd`, `lcm`, `prime_factorization`, `RandomCalculation op >= 4`), `ProcMath-Counterfactual` (paired base/num-swap/NoOp triples), `apple/GSM-Symbolic` (`main`, `p1`, `p2`), and `qintongli/GSM-Plus` (7 numerically verifiable perturbation categories from `testmini`, with `critical_thinking` `"None"` rows scored separately).
  - **Tier B (Standard Literature — Primary Confirmatory):** `openai/gsm8k` (`main/test`), `HuggingFaceH4/MATH-500`.
  - **Tier C (Competition Math — Secondary Diagnostics, `Avg@16` / `Pass@16`):** `math-ai/amc23`, `math-ai/aime24`, `math-ai/aime25`.

---

## Stage A — Smoke Verification & Untrained Baselines / Controls (No Training)

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **00** | `SMOKE-00` | Smoke Test | `Qwen2.5-Math-1.5B` (`qwen_math`) | 2-step `Dr. GRPO` + 2-step `DAPO` + checkpoint resume + 4-sample eval + peak VRAM check (`<7.5 GB`) | Mini slice / Pipeline check | — | ~5m | Planned |
| **01** | `EVAL-BASE-QWEN25M` | Untrained Baseline | `Qwen2.5-Math-1.5B` (`qwen_math`) | Zero-shot CoT base model (no weight updates); base `Pass@1` & `Pass@16` boundary | Eval Tier A + B + C | H1, H3 | ~45m | Planned |
| **02** | `EVAL-BASE-QWEN3-NOTHINK` | Untrained Baseline | `Qwen3-1.7B` (`enable_thinking=False`) | Token-budget matched (`max_len=1024`) non-thinking base evaluation | Eval Tier A + B + C | H4 | ~45m | Planned |
| **03** | `EVAL-BASE-QWEN3-THINK` | Untrained Baseline | `Qwen3-1.7B` (`enable_thinking=True`) | Native thinking mode (`max_len=2048`) base evaluation | Eval Tier A + B + C | H4 | ~1.2h | Planned |
| **04** | `EVAL-BASE-LLAMA32` | Untrained Baseline | `unsloth/Llama-3.2-1B-Instruct` (chat) | Non-Qwen cross-family base evaluation (`max_len=1024`) | Eval Tier A + B + C | H4 | ~35m | Planned |
| **05** | `EVAL-BASE-QWEN25M-TIR` | Untrained Control | `Qwen2.5-Math-1.5B` (`tir_base_0309`) | Zero-shot Tool-Integrated control (`stop=["```output"]`, max 3 Python/SymPy calls, no RL) | Eval Tier A + B + C | H5 | ~1.0h | Planned |

*Push gate after Run 05: Commit & push all untrained baseline results, initial tables/figures, README, and GH Pages site to GitHub before training Run 06.*

---

## Stage B — First Main Method Model (Single Seed — 12-Hour Milestone)

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **06** | `M1-DRGRPO-QWEN25M-S42` | **Main Method #1** | `Qwen2.5-Math-1.5B` (`qwen_math`) | True verifiable reward `Dr. GRPO`: `loss_type="dr_grpo"`, `scale_rewards="none"`, `epsilon=0.2`, `beta=0.0`, `num_iterations=2`, `seed=42` | `Mix-Train` / Eval Tier A + B + C | H1, H2, H3 | ~3.5h | Planned |

*Push & audit gate after Run 06: Upload adapter to HF Collection, push updated paper/results/README/site to GitHub, execute **Red-Team Review #3**.*

---

## Stage C — Additional Main Method Models (Single Seed)

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **07** | `M2-DAPO-QWEN25M-S42` | **Main Method #2** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `loss_type="dapo"`, `scale_rewards="group"`, `epsilon_high=0.28`, `mask_truncated_completions=True`, soft overlong penalty (`L_cache=256`), dynamic `filter_groups` (`std(acc)>0`) | `Mix-Train` / Eval Tier A + B + C | H2 | ~4.0h | Planned |
| **08** | `M3-DRGRPO-QWEN3-S42` | **Main Method #3** | `Qwen3-1.7B` (`enable_thinking=False`) | Diff vs. `M1`: `Qwen3-1.7B` backbone (`max_len=1024`, same `Dr. GRPO` recipe) | `Mix-Train` / Eval Tier A + B + C | H4 | ~3.5h | Planned |
| **09** | `M4-DRGRPO-LLAMA32-S42` | **Main Method #4** | `unsloth/Llama-3.2-1B-Instruct` (chat) | Diff vs. `M1`: non-Qwen cross-family backbone (`Llama-3.2-1B-Instruct`, same `Dr. GRPO` recipe) | `Mix-Train` / Eval Tier A + B + C | H4 | ~2.5h | Planned |

*Push & audit gate after Run 09: Push after each trained/evaluated model; execute **Red-Team Review #4**.*

---

## Stage D — Trained Control Models (Spurious Rewards & Contamination Controls)

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **10** | `C1-RAND05-QWEN25M-S42` | **Trained Control #1** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `ruixin31/Spurious_Rewards` `random0.5` (`Bernoulli(0.5)`), clipping active (`num_iterations=2`) | `Mix-Train` / Eval Tier A + B + C | H1 | ~3.0h | Planned |
| **11** | `C2-FORMAT-QWEN25M-S42` | **Trained Control #2** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `box_only_format` reward (`1.0` iff non-empty `\boxed{...}` present, ignoring correctness) | `Mix-Train` / Eval Tier A + B + C | H1 | ~3.0h | Planned |
| **12** | `C3-RAND05-LLAMA32-S42` | **Trained Control #3** | `unsloth/Llama-3.2-1B-Instruct` (chat) | Diff vs. `M4`: `random0.5` reward (`num_iterations=2`) — tests Qwen-specific prior/contamination asymmetry | `Mix-Train` / Eval Tier A + B | H4 | ~2.0h | Planned |
| **13** | `C4-RAND05-QWEN3-S42` | **Trained Control #4** | `Qwen3-1.7B` (`enable_thinking=False`) | Diff vs. `M3`: `random0.5` reward (`num_iterations=2`) | `Mix-Train` / Eval Tier A + B | H4 | ~3.0h | Planned |

---

## Stage E — Trained Baseline Models (Standard RL & Matched-Compute SFT)

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **14** | `B1-GRPO-QWEN25M-S42` | **Trained Baseline #1** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: vanilla DeepSeekMath `GRPO` (`loss_type="grpo"`, `scale_rewards="group"`, `beta=0.04`) | `Mix-Train` / Eval Tier A + B + C | H2 | ~3.5h | Planned |
| **15** | `B2-RFT-QWEN25M-S42` | **Trained Baseline #2** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Matched-Compute Rejection-Sampling SFT (`RFT`): identical base rollout count as `M1`, train LoRA `SFTTrainer` (`r=16`) on verified hits | Base rollouts on `Mix-Train` / Eval Tier A + B + C | H3 | ~2.5h | Planned |

---

## Stage F — Causal Ablation Models

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **16** | `A1-CLIPOFF-RAND05-QWEN25M` | **Ablation #1 (Clipping)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `C1`: `num_iterations=1` (pure on-policy, ratio $\equiv 1$, zero clipping) — causally tests Shao et al. clipping bias | `Mix-Train` / Eval Tier A + B | H1 | ~2.5h | Planned |
| **17** | `A2-TEMPLATE-R1-QWEN25M` | **Ablation #2 (Template)** | `Qwen2.5-Math-1.5B` (`r1` template) | Diff vs. `M1` & `Run 01`: `apply_r1_template` (`<think>/<answer>`) — causally tests Liu et al. template-destruction illusion | `Mix-Train` / Eval Tier A + B | H1, H2 | ~3.0h | Planned |
| **18** | `A3-KL004-DRGRPO-QWEN25M` | **Ablation #3 (KL $\beta$)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `beta=0.04` (vs. `0.0`) — isolates KL penalty effect on `Pass@1` vs. `Pass@16` | `Mix-Train` / Eval Tier A + B | H2, H3 | ~3.5h | Planned |
| **19** | `A4-SCALESTD-DRGRPO-QWEN25M` | **Ablation #4 (Std Scale)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `scale_rewards="group"` (vs. `"none"`) — separates length-norm fix from std-removal fix | `Mix-Train` / Eval Tier A + B | H2 | ~3.0h | Planned |
| **20** | `A5-NOFILTER-DAPO-QWEN25M` | **Ablation #5 (Dyn. Sample)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M2`: `filter_groups=False` — isolates Clip-Higher + token-mean vs. dynamic silent-group filtering | `Mix-Train` / Eval Tier A + B | H2 | ~3.0h | Planned |

*Push & audit gate after Run 20: Execute **Red-Team Review #5**.*

---

## Stage G — Multi-Seed & Hyperparameter Sensitivity Sweeps

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **21** | `S1-BEST-QWEN25M-S1337` | **Seed Sweep #2** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Exact clone of winner of `{M1, M2}` with `seed=1337` | `Mix-Train` / Eval Tier A + B + C | H1–H3 | ~3.5h | Planned |
| **22** | `S2-BEST-QWEN25M-S2026` | **Seed Sweep #3** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Exact clone of winner of `{M1, M2}` with `seed=2026` (completes 3-seed mean ± std) | `Mix-Train` / Eval Tier A + B + C | H1–H3 | ~3.5h | Planned |
| **23** | `H1-LORARANK-R4-QWEN25M` | **Hyperparam (Rank Low)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: LoRA `r=4, alpha=8` (tests *LoRA Without Regret* low-rank RLVR claim) | `Mix-Train` / Eval Tier A + B | H2 | ~3.0h | Planned |
| **24** | `H2-LORARANK-R64-QWEN25M` | **Hyperparam (Rank High)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: LoRA `r=64, alpha=128` | `Mix-Train` / Eval Tier A + B | H2 | ~3.5h | Planned |
| **25** | `H3-LR-5E6-QWEN25M` | **Hyperparam (LR Low)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `lr=5e-6` (vs. `2e-5`) | `Mix-Train` / Eval Tier A + B | H2 | ~3.0h | Planned |
| **26** | `H4-LR-5E5-QWEN25M` | **Hyperparam (LR High)** | `Qwen2.5-Math-1.5B` (`qwen_math`) | Diff vs. `M1`: `lr=5e-5` (vs. `2e-5`) | `Mix-Train` / Eval Tier A + B | H2 | ~3.0h | Planned |

*Push & audit gate after Run 26: Execute **Red-Team Review #6**.*

---

## Stage H — Additional Experimental Paradigms (Tracks 2, 3, and 4 + Thinking Mode)

| # | Run ID | Category | Model & Template | Exact Setup / Difference vs. Reference | Data / Eval Tiers | Hyp. | Est. Time | Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :-: | :-: |
| **27** | `T2-SFT-QWEN25M-S42` | **Track 2: SFT-Only** | `Qwen2.5-Math-1.5B` (`qwen_math`) | High-rank LoRA SFT (`r=64, alpha=128`) on 8-gram-deduped verified `OpenR1-Math-220k` traces $\le 2,048$ tokens | `OpenR1-Math-220k` / Eval Tier A + B + C | H3 | ~2.5h | Planned |
| **28** | `T2-SFT-DRGRPO-QWEN25M-S42` | **Track 2: SFT→RLVR** | Merged `Run 27` (`qwen_math`) | Applies `M1` (`Dr. GRPO`, `r=16, lr=2e-5`) on top of merged `T2-SFT` weights | `Mix-Train` / Eval Tier A + B + C | H3 | ~3.5h | Planned |
| **29** | `T2-SFT-DRGRPO-LLAMA32-S42` | **Track 2: Cross-Family** | `unsloth/Llama-3.2-1B-Instruct` (chat) | Two-stage `SFT (r=64)` on `OpenR1-Math-220k` → `Dr. GRPO (r=16)` | `OpenR1-Math` → `Mix-Train` / Eval Tier A + B | H3, H4 | ~3.5h | Planned |
| **30** | `T1B-DRGRPO-QWEN3-THINK-S42` | **Track 1B: Thinking RLVR** | `Qwen3-1.7B` (`enable_thinking=True`) | Diff vs. `M3`: thinking mode enabled, `max_completion_length=2048`, `mask_truncated_completions=True` | `DAPO-17k + Mix-Train` / Eval Tier A + B + C | H2, H4 | ~5.0h | Planned |
| **31** | `T3-TIR-DRGRPO-QWEN25M-S42` | **Track 3: TIR-RLVR Main** | `Qwen2.5-Math-1.5B` (`tir_base_0309`) | Multi-turn Python/SymPy sandbox `rollout_func` (`stop=["```output"]`, max 3 calls, `env_mask=0` on stdout, `Dr. GRPO`) | `Mix-Train + DAPO-17k` / Eval Tier A + B + C + Tool stats | H5 | ~5.0h | Planned |
| **32** | `T3-TIR-RAND05-QWEN25M-S42` | **Track 3: TIR Control** | `Qwen2.5-Math-1.5B` (`tir_base_0309`) | Diff vs. `Run 31`: reward replaced with `random0.5` (`num_iterations=2`) | `Mix-Train + DAPO-17k` / Eval Tier A + B | H1, H5 | ~4.0h | Planned |
| **33** | `T4-SCRATCH-PRETRAIN-ROPE` | **Track 4: Scratch Pretrain** | `Scratch-Math-35M` (RoPE, digit tok.) | Random-init 35M `LlamaForCausalLM` pre-trained on zero-contamination `iGSM`-style DAG `ProcMath-Train` (`op <= 6`) | `iGSM-ProcMath-Train` / Eval ID + OOD (`op 7–10`, unseen digits) | H6 | ~2.5h | Planned |
| **34** | `T4-SCRATCH-PRETRAIN-ABACUS` | **Track 4: Scratch Abacus** | `Scratch-Math-35M` (+ `abacus.py`) | Diff vs. `Run 33`: adds `mcleish7/arithmetic/abacus.py` Abacus digit embeddings | `iGSM-ProcMath-Train` / Eval ID + OOD | H6 | ~2.5h | Planned |
| **35** | `T4-SCRATCH-DRGRPO-TRUE` | **Track 4: Scratch RLVR** | Best of `Run 33/34` | True-reward `Dr. GRPO` (`num_iterations=2`) on `op <= 6` + boundary `op=7` | `iGSM-ProcMath-RL` / Eval ID + OOD | H6 | ~2.0h | Planned |
| **36** | `T4-SCRATCH-DRGRPO-RAND05` | **Track 4: Scratch Control** | Best of `Run 33/34` | Diff vs. `Run 35`: `random0.5` reward (`num_iterations=2`, clipping active) — 0% contamination test | `iGSM-ProcMath-RL` / Eval ID + OOD | H1, H6 | ~2.0h | Planned |
| **37** | `T4-SCRATCH-SFT-MATCHED` | **Track 4: Scratch SFT** | Best of `Run 33/34` | Diff vs. `Run 35`: matched-compute SFT continuation baseline | `iGSM-ProcMath-RL` / Eval ID + OOD | H3, H6 | ~1.5h | Planned |

*Final gates: **Red-Team Review #7** after Run 31; **Final Independent Scientific Audit #8** + final `build-reports`, `reports/paper.pdf`, and GitHub Pages deployment after Run 37.*
