# State-of-the-Art (SoTA) Methods & Codebase Review

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-09  
**Target Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` VRAM, Blackwell `sm_120`), WSL2 Ubuntu + `D:\AI` storage.

---

## 1. Published Small-Model (1B–1.7B) Mathematical Reasoning Benchmarks

To anchor our empirical expectations and verify our evaluation pipeline against published baselines, the table below compiles verified published reference numbers on `1.5B`–`1.7B` models from upstream papers and repositories:

| Reference System | Backbone | Paradigm | Tool Use | MATH-500 | AMC23 | AIME24 | AIME25 | Source |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| `Qwen2.5-Math-1.5B-Instruct` | 1.5B | Instruct + RL | No | 66.0% | 62.5% | 10.0% | 10.0% | [ToRL README](https://github.com/GAIR-NLP/ToRL) ([arXiv:2503.23383](https://arxiv.org/abs/2503.23383)) |
| `Qwen2.5-Math-1.5B-Instruct-TIR` | 1.5B | Instruct + TIR | Yes | 73.8% | 55.0% | 13.3% | 13.3% | [ToRL README](https://github.com/GAIR-NLP/ToRL) ([arXiv:2503.23383](https://arxiv.org/abs/2503.23383)) |
| `ToRL-1.5B` (GAIR-NLP) | `Qwen2.5-Math-1.5B` | Outcome RL + Sandbox | Yes | **77.8%** | **67.5%** | **26.7%** | **26.7%** | [ToRL README](https://github.com/GAIR-NLP/ToRL) ([arXiv:2503.23383](https://arxiv.org/abs/2503.23383)) |
| `Dr. GRPO` (`oat-zero`) | `Qwen2.5-Math-1.5B` / `7B` | Unbiased RLVR | No | Improved token efficiency vs. GRPO | — | 43.3% (7B) | — | [sail-sg/understand-r1-zero](https://github.com/sail-sg/understand-r1-zero) ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) |
| `Spurious Rewards (random0.5)` | `Qwen2.5-Math-7B` | Random-Reward GRPO (clipping active) | No | +21.4 pp over base (vs. +29.1 pp true) | — | — | — | [ruixin31/Spurious_Rewards](https://github.com/ruixin31/Spurious_Rewards) ([arXiv:2506.10947](https://arxiv.org/abs/2506.10947)) |
| `RandomCalculation` clean eval | `Qwen2.5` vs. `Llama` | Spurious vs. True RLVR | No | Spurious $\approx 0$ gain on clean generator | — | — | — | [wumingqi/LLM-Math-Evaluation](https://github.com/wumingqi/LLM-Math-Evaluation) ([arXiv:2507.10532](https://arxiv.org/abs/2507.10532)) |

---

## 2. Algorithm Comparison Matrix (Exact Mathematical & TRL Mapping)

All three RLVR algorithms map directly onto audited source code in [`huggingface/trl/trl/trainer/grpo_trainer.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) and [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo):

| Dimension | Vanilla GRPO ([2402.03300](https://arxiv.org/abs/2402.03300)) | Dr. GRPO ([2503.20783](https://arxiv.org/abs/2503.20783)) | DAPO ([2503.14476](https://arxiv.org/abs/2503.14476)) |
| :--- | :--- | :--- | :--- |
| **Advantage $\hat{A}_i$** | $(r_i - \bar{r}) / (\text{std}(r) + 10^{-4})$ | $r_i - \bar{r}$ (no std division) | $(r_i - \bar{r}) / (\text{std}(r) + 10^{-4})$ |
| **Token Normalization** | Per-sequence $\frac{1}{|o_i|}$ | Global constant $\frac{1}{B \cdot L_{\max}}$ | Global active tokens $\frac{1}{\sum |o_i|}$ |
| **TRL `loss_type`** | `"grpo"` | `"dr_grpo"` (L3398–3402) | `"dapo"` (L3403–3409) |
| **TRL `scale_rewards`** | `"group"` | `"none"` (L3001–3004) | `"group"` |
| **Clip Bounds** | Symmetric $[0.8, 1.2]$ | Symmetric $[0.8, 1.2]$ | Asymmetric $[0.8, 1.28]$ (`epsilon_high=0.28`) |
| **KL Penalty $\beta$** | `0.04` | `0.0` | `0.0` |
| **Truncated Sequences** | Included | Included | Masked (`mask_truncated_completions=True`) + soft overlong penalty |
| **Zero-Variance Groups** | Kept (zero gradient) | Kept (zero gradient) | Dynamically dropped (`filter_groups`, $\text{std}(\text{acc}) > 0$) |
| **Inner Updates (`num_iterations`)** | `2` (clipping active) | `2` (clipping active) | `2` (clipping active) |

---

## 3. Codebase & Library Reuse Architecture

Rather than re-implementing fragile training or grading primitives from scratch, we ground each subsystem in verified upstream libraries:

1. **RLVR & SFT Core:** [`huggingface/trl`](https://github.com/huggingface/trl) (`GRPOTrainer`, `GRPOConfig`, `SFTTrainer`, `SFTConfig`) + [`huggingface/peft`](https://github.com/huggingface/peft) (all-linear LoRA excluding `lm_head` per `grpo_trainer.py` L911–918) + `bitsandbytes` (`paged_adamw_8bit`).
2. **Multi-Turn Tool Masking (Track 3):** TRL's native `rollout_func` returning `env_mask` (`grpo_trainer.py` L2515–2516, L2762, L3205) combined with [`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL/blob/main/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py)'s exact `tir_base_0309` template and `stop=["```output"]` stop trigger.
3. **Symbolic Verification:** [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify) with [`huggingface/open-r1/src/open_r1/rewards.py`](https://github.com/huggingface/open-r1/blob/main/src/open_r1/rewards.py) `LatexExtractionConfig` + `NormalizationConfig` + `ExprExtractionConfig` fallback and multi-`\boxed{}` anti-reward-hacking enforcement.
4. **Contamination-Free Generators:**
   - [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym) (`simple_equations`, `polynomial_equations`, `polynomial_multiplication`, `basic_arithmetic`, `chain_sum`, `fraction_simplification`, `gcd`, `lcm`, `prime_factorization`).
   - `RandomCalculation` adapted directly from [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation).
   - [`apple/GSM-Symbolic`](https://huggingface.co/datasets/apple/GSM-Symbolic) (`main`, `p1`, `p2`) & [`qintongli/GSM-Plus`](https://huggingface.co/datasets/qintongli/GSM-Plus) (`testmini`, including `distraction_insertion`).
   - SymPy-verified counterfactual `(base, num_swap, noop_distractor)` pair generator.
5. **Decontamination:** Word-level 8-gram (`s1` / [`open-r1/scripts/decontaminate.py`](https://github.com/huggingface/open-r1/blob/main/scripts/decontaminate.py)) + 13-gram & exact normalized-hash audit.
6. **From-Scratch Math Transformer (Track 4):** `transformers.LlamaForCausalLM` (~35M params) with single-digit math tokenization, `iGSM`-inspired bounded-depth DAG curriculum ([`facebookresearch/iGSM`](https://github.com/facebookresearch/iGSM)), and Abacus Embeddings adapted from [`mcleish7/arithmetic/abacus.py`](https://github.com/mcleish7/arithmetic/blob/main/abacus.py).

---

## 4. Verified Model & Dataset Technical Constraints

| Artifact | Verified Spec / Constraint | Operational Consequence |
| :--- | :--- | :--- |
| `Qwen/Qwen2.5-Math-1.5B` | `max_position_embeddings = 4096`, `rope_theta = 10000`, `gated = False` | Cap `prompt + completion <= 3472`; filter `OpenR1-Math-220k` SFT traces to $\le 2048$ tokens so `\boxed{}` is never truncated. |
| `Qwen/Qwen3-1.7B` | `max_position_embeddings = 40960`, `enable_thinking` toggle in chat template, `gated = False` | Run both `enable_thinking=False` (`max_len=1024`, token-matched) and `enable_thinking=True` (`max_len=2048`) to prevent mid-`<think>` truncation. |
| `unsloth/Llama-3.2-1B-Instruct` | `max_position_embeddings = 131072`, `gated = False` (ungated mirror of Meta weights) | Non-Qwen cross-family control testing Qwen-specific contamination / prior hypotheses. |
| `EleutherAI/hendrycks_math` | 7 subject configs (`train`/`test`), cols `problem, level, type, solution` | Verified working Hendrycks MATH train pool (replaces 404 `MATH-lighteval`). |
| `open-r1/DAPO-Math-17k-Processed` | Configs `en`, `cn`, `all`, cols `prompt, solution, ...` | Verified clean English competition RLVR pool. |
| `math-ai/aime24` vs. `aime25`/`amc23` | `aime24` ground truth column is **`solution`**; `aime25`/`amc23` use **`answer`** | Explicit per-benchmark schema mapping in `loaders.py` + unit test coverage. |
| **RTX 5070 Laptop (`8,151 MiB`, `sm_120`)** | Requires PyTorch `>=2.7` `cu128` wheels on WSL2 Linux | `bf16` LoRA (`r=16` RLVR / `r=64` SFT) + gradient checkpointing + `paged_adamw_8bit` + `batch=1, grad_accum=8` keeps peak VRAM `< 7.5 GB`. |
