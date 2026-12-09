# Literature Review: Training Small LLMs for Mathematical Reasoning

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-09  
**Repository:** [BurnyCoder/training-llms-for-math](https://github.com/BurnyCoder/training-llms-for-math)

---

## 1. Executive Summary (Layman & Expert Perspectives)

**In plain language:** Teaching a language model to do math reliably is much harder than teaching it to chat. Recently, researchers discovered a trick called **Reinforcement Learning with Verifiable Rewards (RLVR)**: instead of asking humans to grade every solution step, a computer checks whether the final mathematical answer is right (`1`) or wrong (`0`) and nudges the AI to produce more winning chains of thought. However, 2025–2026 science uncovered three major traps: (1) early RL math formulas accidentally rewarded verbose rambling, (2) some models looked smarter even when given *random coin-flip rewards* because they had already memorized benchmark answers during pre-training, and (3) RL often just makes an AI pick answers it already knew how to find occasionally, rather than discovering truly new problem-solving strategies. This review synthesizes the papers, mathematics, and open-source codebases behind these findings so our experiments build directly on verified foundations and avoid every known methodological trap.

**In technical terms:** Mathematical post-training has converged on critic-free group-relative policy gradient methods—**GRPO** ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)), **Dr. GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)), and **DAPO** ([Yu et al., 2025](https://arxiv.org/abs/2503.14476))—paired with deterministic symbolic verifiers ([`Math-Verify`](https://github.com/huggingface/Math-Verify)). Concurrently, critical audits exposed (i) **spurious-reward clipping bias** on pre-trained Qwen models ([Shao et al., 2025](https://arxiv.org/abs/2506.10947)), (ii) **benchmark contamination** confounding static `MATH-500`/`GSM8K` gains ([Wu et al., 2025](https://arxiv.org/abs/2507.10532); [Mirzadeh et al., 2024](https://arxiv.org/abs/2410.05229); [Li et al., 2024](https://arxiv.org/abs/2402.19255)), and (iii) **distribution sharpening vs. capability expansion** measured via `Pass@k` at large $k$ ([Yue et al., 2025](https://arxiv.org/abs/2504.13837)). Overcoming those limits points to **distillation SFT + RLVR** ([`open-r1`](https://github.com/huggingface/open-r1)), **Tool-Integrated RLVR** with sandboxed execution ([ToRL, Li et al., 2025](https://arxiv.org/abs/2503.23383); [ReTool, Feng et al., 2025](https://arxiv.org/abs/2504.11536)), **parameter-efficient LoRA scaling** (*LoRA Without Regret*, [Schulman / Thinking Machines Lab, 2025](https://thinkingmachines.ai/blog/lora/)), and **zero-contamination procedural/from-scratch testbeds** ([Reasoning Gym, Stojanovski et al., 2025](https://arxiv.org/abs/2505.24760); [iGSM, Ye et al., 2024](https://arxiv.org/abs/2407.20311); [Abacus Embeddings, McLeish et al., 2024](https://arxiv.org/abs/2405.17399)).

---

## 2. Glossary of Key Technical Terms (Layman + Expert)

| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **RLVR** (Reinforcement Learning with Verifiable Rewards) | Training an AI by grading its final math answer automatically (`1` right, `0` wrong) rather than using a learned judge. | Policy-gradient post-training where scalar outcome rewards $r(q, o) \in \{0, 1\}$ are emitted by a deterministic symbolic/code verifier (e.g., SymPy / `math-verify`), avoiding learned reward-model hacking. |
| **GRPO** (Group Relative Policy Optimization) | Generating several candidate solutions to the same math question and rewarding the winners relative to the group's average—no separate value-estimator network required. | Critic-free PPO variant ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) sampling $G$ outputs $\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ with group-standardized advantage $\hat{A}_i = (r_i - \bar{r}) / (\text{std}(r) + \epsilon)$. |
| **Dr. GRPO** (*GRPO Done Right*) | A cleaned-up GRPO formula that stops accidentally rewarding long rambling wrong answers or distorting hard vs. easy problems. | Unbiased objective ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) removing per-sequence length division ($1/|o_i| \to 1/L_{\max}$) and standard-deviation division ($\hat{A}_i = r_i - \bar{r}$). |
| **DAPO** (Decoupled Clip & Dynamic Sampling Policy Optimization) | An upgraded RL math trainer that widens upward exploration clips, skips groups where all attempts are identical, and gently penalizes cut-off answers. | Open RL recipe ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) combining asymmetric Clip-Higher ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$), token-level loss normalization, soft overlong reward shaping, and `filter_groups` dynamic resampling ($\text{std}(\text{acc}) > 0$). |
| **Silent Group** | A question where all $G$ tries are right (or all wrong), so relative grading produces zero learning signal. | Rollout group with $\text{Var}(\{r_i\}_{i=1}^G) = 0 \implies \hat{A}_i = 0\ \forall i$, wasting rollout FLOPs unless dynamically filtered. |
| **Spurious Reward** | A fake reward (like a coin flip or checking only formatting) that ignores whether the math is actually right. | Zero- or negative-correlation training signal (e.g., `random0.5` $\sim \text{Bernoulli}(0.5)$ or `box_only_format`, [arXiv:2506.10947](https://arxiv.org/abs/2506.10947)) used as a negative control to detect clipping bias and pre-training memorization activation. |
| **Pass@k & Maj@k** | `Pass@1`: right on first try. `Maj@k`: majority vote across $k$ tries. `Pass@k`: at least one try out of $k$ is right (measuring what the model *can* solve at all). | Unbiased estimator $\widehat{\text{Pass@}k} = 1 - \binom{n-c}{k}/\binom{n}{k}$ ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) from $n \ge k$ samples with $c$ correct; `Maj@k` takes modal normalized symbolic answer. |
| **RFT** (Rejection-Sampling Fine-Tuning) | Generating lots of answers, throwing away the wrong ones, and doing standard supervised training on the right ones. | Best-of-$N$ filtered supervised fine-tuning ([Yuan et al., 2023](https://arxiv.org/abs/2308.01825)) matched to RLVR's rollout/verifier compute budget to isolate online RL credit assignment. |
| **TIR** (Tool-Integrated Reasoning) | Letting the AI write and run Python/SymPy code mid-thought and read back exact computed results. | Multi-turn interleaved reasoning + sandboxed code execution where external observation tokens are masked out of the policy gradient loss (`env_mask = 0`, [ToRL](https://arxiv.org/abs/2503.23383), [ReTool](https://arxiv.org/abs/2504.11536)). |
| **LoRA** (Low-Rank Adaptation) | Training small plug-in weight matrices instead of updating every parameter in the whole neural network, cutting GPU memory drastically. | Parameterizing weight updates $\Delta W = \frac{\alpha}{r} B A$ with $A \in \mathbb{R}^{r \times d_{\text{in}}}, B \in \mathbb{R}^{d_{\text{out}} \times r}$ across all Attention and MLP linear projections. |
| **Abacus Embeddings** | Special digit-position markers that tell a Transformer which column each digit sits in (ones, tens, hundreds), helping arithmetic generalize to longer numbers. | Learned relative-position embeddings reset at the start of every contiguous digit span ([McLeish et al., 2024](https://arxiv.org/abs/2405.17399)). |

---

## 3. Core Literature Streams

### 3.1 Evolution of RLVR Policy Optimization (GRPO → Dr. GRPO → DAPO)

1. **DeepSeekMath & GRPO ([Shao et al., 2024, arXiv:2402.03300](https://arxiv.org/abs/2402.03300)):** Introduced Group Relative Policy Optimization, removing the critic network required by PPO (halving actor+critic VRAM!). For each prompt $q$, GRPO samples $G$ outputs $\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$, computes group-normalized advantages:
   $$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1,\dots,r_G\})}{\text{std}(\{r_1,\dots,r_G\}) + \epsilon_{\text{std}}}$$
   and maximizes the clipped surrogate objective with per-sequence length normalization $\frac{1}{|o_i|}$ and an explicit KL penalty $\beta \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$:
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\left(\rho_{i,t}\hat{A}_{i,t},\ \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}\right) - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]$$
   where $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$.

2. **DeepSeek-R1 & R1-Zero ([DeepSeek-AI, 2025, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)):** Showed that pure RLVR on verifiable math/code tasks induces long chain-of-thought reflection, and that distilling R1 traces into smaller Qwen/Llama models (1.5B–32B) dramatically lifts benchmark performance. Open replication efforts include **Open-R1** ([`huggingface/open-r1`](https://github.com/huggingface/open-r1)) and **SimpleRL-Zoo** ([Zeng et al., 2025, arXiv:2503.18892](https://arxiv.org/abs/2503.18892)).

3. **Dr. GRPO — *Understanding R1-Zero-Like Training: A Critical Perspective* ([Liu et al., 2025, arXiv:2503.20783](https://arxiv.org/abs/2503.20783); [`sail-sg/understand-r1-zero`](https://github.com/sail-sg/understand-r1-zero)):**
   - **Mathematical bias diagnosis:** Dividing by $|o_i|$ in GRPO penalizes long *correct* answers less when $\hat{A}_i > 0$? Wait—actually when $\hat{A}_i > 0$, dividing by $|o_i|$ favors *shorter* positive completions, whereas when $\hat{A}_i < 0$, dividing by $|o_i|$ gives smaller negative per-token gradients to *longer* wrong completions, causing **response-length bloat on incorrect solutions**! Simultaneously, dividing by $\text{std}(r)$ over-weights very easy/very hard questions with low reward variance ($p \approx 0$ or $p \approx 1$).
   - **Dr. GRPO fix:** Drop $\text{std}(r)$ ($\hat{A}_i = r_i - \bar{r}$, implemented as `scale_rewards="none"` in TRL) and replace $\frac{1}{|o_i|}$ with a global constant $\frac{1}{L_{\max}}$ (`loss_type="dr_grpo"` in TRL `grpo_trainer.py` L3398–3402), with $\beta = 0$.
   - **Prompt-template confounder:** Demonstrated that applying a mismatched DeepSeek-R1 `<think>/<answer>` prompt template to `Qwen2.5-Math-1.5B` severely degrades initial base accuracy, making subsequent RL reconstruction look deceptively large compared to using `apply_qwen_math_template`.

4. **DAPO — *An Open-Source LLM Reinforcement Learning System at Scale* ([Yu et al., 2025, arXiv:2503.14476](https://arxiv.org/abs/2503.14476); [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo)):**
   - Introduces four synergistic fixes:
     1. **Clip-Higher:** Asymmetric clipping $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$ prevents premature entropy collapse of low-probability exploratory reasoning tokens.
     2. **Token-Level Policy Gradient Loss:** Normalizes over global active tokens $\sum_{i=1}^G |o_i|$ rather than per-sequence average (`loss_type="dapo"` in TRL `grpo_trainer.py` L3403–3409).
     3. **Dynamic Sampling (`filter_groups`):** Discards zero-variance groups ($\text{std}(\text{acc}) = 0$) and resamples prompts so every gradient step carries active contrast (`dapo_ray_trainer.py` L251–271).
     4. **Overlong Reward Shaping:** Masks hard-truncated completions (`mask_truncated_completions=True`) and applies a soft linear penalty over the final buffer $[L_{\max} - L_{\text{cache}}, L_{\max}]$.

### 3.2 Spurious Rewards, Data Contamination & Benchmark Fragility

1. **Spurious Rewards ([Shao et al., 2025, arXiv:2506.10947](https://arxiv.org/abs/2506.10947); [`ruixin31/Spurious_Rewards`](https://github.com/ruixin31/Spurious_Rewards)):**
   - Training `Qwen2.5-Math-7B` with completely random binary rewards (`random0.5` = `int(random.random() < 0.5)`) improved `MATH-500` by **+21.4 pp** (vs. +29.1 pp with true rewards), while failing to transfer to Llama-3 or OLMo-2!
   - **Exact mechanism discovered:** When PPO/GRPO clipping is active ($\pi_\theta \neq \pi_{\text{old}}$, i.e., multiple mini-batch steps per rollout batch), clipping asymmetry introduces a non-zero directional bias even under zero-mean random rewards, amplifying high-prior pre-training habits (like latent code-style reasoning in Qwen2.5-Math). When clipping is turned off (`num_iterations = 1` on-policy), expected gradient vanishes and random rewards produce zero gain.
   - **Implication for our design:** Any serious RLVR paper on Qwen models *must* include both `random0.5` and `box_only_format` controls under **active clipping (`num_iterations >= 2`)**, plus a non-Qwen model family (`Llama-3.2-1B-Instruct`) AND a causal `num_iterations=1` vs. `2` clipping ablation.

2. **Reasoning or Memorization? ([Wu et al., 2025, arXiv:2507.10532](https://arxiv.org/abs/2507.10532); [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation)):**
   - Demonstrated that pre-training contamination of `MATH-500`/`AMC`/`AIME` inside Qwen2.5 allows weak/spurious rewards to unmask memorized solutions.
   - Introduced **`RandomCalculation`**, a clean symbolic expression-tree benchmark where **spurious rewards yield zero improvement**, while accurate verifiable rewards still deliver true gains.

3. **Perturbation & Procedural Benchmarks:**
   - **GSM-Symbolic ([Mirzadeh et al., 2024, arXiv:2410.05229](https://arxiv.org/abs/2410.05229); [`apple/ml-gsm-symbolic`](https://github.com/apple/ml-gsm-symbolic)):** Symbolic template instantiations (`main`, `p1`, `p2`) revealing fragile pattern matching when names/numbers/clause counts vary.
   - **GSM-Plus ([Li et al., 2024, arXiv:2402.19255](https://arxiv.org/abs/2402.19255); [`qintongli/GSM-Plus`](https://huggingface.co/datasets/qintongli/GSM-Plus)):** Eight perturbation categories (including `distraction_insertion`, numerical substitution, arithmetic reversal, critical thinking) with a 2,400-problem stratified `testmini`.
   - **Reasoning Gym ([Stojanovski et al., 2025, arXiv:2505.24760](https://arxiv.org/abs/2505.24760); [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym)):** NeurIPS Spotlight library of 100+ procedurally generated, SymPy-verified math/logic environments with exact deterministic seeding and infinite contamination-free scaling.

### 3.3 Capability Boundaries (`Pass@k`), RFT, Distillation & Tool-Integrated RLVR

1. **Limit of RLVR ([Yue et al., 2025, arXiv:2504.13837](https://arxiv.org/abs/2504.13837)):**
   - Evaluated RLVR models across `Pass@k` up to large $k$ (using the unbiased estimator from [Chen et al., 2021, arXiv:2107.03374](https://arxiv.org/abs/2107.03374)). Found that while RLVR substantially improves `Pass@1`, base models often match or surpass RLVR models at large $k$—showing standard CoT RLVR primarily *sharpens* sampling efficiency inside the base support rather than expanding capability boundaries, whereas **teacher distillation (SFT)** genuinely expands `Pass@k`.
   - **Matched-compute RFT baseline ([Yuan et al., 2023, arXiv:2308.01825](https://arxiv.org/abs/2308.01825)):** Essential comparator isolating online RL credit assignment from simple best-of-$N$ rejection sampling on identical verifier compute.

2. **Tool-Integrated RLVR — ToRL & ReTool:**
   - **ToRL ([Li et al., 2025, arXiv:2503.23383](https://arxiv.org/abs/2503.23383); [`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL)):** Applied pure outcome-reward RL directly to `Qwen2.5-Math-1.5B` and `7B` with a Python code sandbox (`stop=["```output"]`, masking sandbox output tokens from policy loss). On 1.5B, `ToRL-1.5B` reached **77.8% MATH-500**, **67.5% AMC23**, and **26.7% AIME24/25**—outperforming pure-text RL by +11.8 pp on MATH-500 and +16.7 pp on AIME24!
   - **ReTool ([Feng et al., 2025, arXiv:2504.11536](https://arxiv.org/abs/2504.11536)):** Independently confirmed that interpreter-output loss masking is critical to prevent policy destabilization and enables emergent code self-correction.

### 3.4 LoRA Scaling Laws & Zero-Contamination From-Scratch Math Transformers

1. **LoRA Without Regret ([Schulman / Thinking Machines Lab, 2025](https://thinkingmachines.ai/blog/lora/)):**
   - Established three quantitative rules for matching FullFT with LoRA: (1) target **all linear layers (Attention + MLP)**, never attention-only; (2) scale learning rate **~10× higher than FullFT** (e.g., `2e-5` vs. `1e-6`–`2e-6`); (3) in outcome RL/GRPO (~1 bit of feedback per episode), low rank ($r \in [1, 16]$) matches FullFT with zero regret, whereas heavy SFT distillation benefits from higher rank ($r \ge 64$).
2. **From-Scratch Mechanistic Math Transformers:**
   - **iGSM / Physics of Language Models Part 2.1 ([Ye et al., 2024, arXiv:2407.20311](https://arxiv.org/abs/2407.20311); [`facebookresearch/iGSM`](https://github.com/facebookresearch/iGSM)):** Controlled DAG-based synthetic grade-school math proving how reasoning-step depth ($op$) governs latent planning and OOD depth generalization with 0% pre-training contamination.
   - **Abacus Embeddings ([McLeish et al., 2024, arXiv:2405.17399](https://arxiv.org/abs/2405.17399); [`mcleish7/arithmetic`](https://github.com/mcleish7/arithmetic)):** Simple digit-span relative embeddings enabling small Transformers trained from scratch on short integers to generalize to vastly longer unseen digit lengths.

### 3.5 Standard Decontamination & Symbolic Verification Practices

- **Decontamination:** [`huggingface/open-r1/scripts/decontaminate.py`](https://github.com/huggingface/open-r1/blob/main/scripts/decontaminate.py) (from **s1**, [Muennighoff et al., 2025, arXiv:2501.19393](https://arxiv.org/abs/2501.19393)) enforces word-level **8-gram** deduplication across normalized strings (stricter than 13-gram checks).
- **Symbolic Verification:** [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify) as wired in [`open-r1/src/open_r1/rewards.py`](https://github.com/huggingface/open-r1/blob/main/src/open_r1/rewards.py) uses `LatexExtractionConfig` + `NormalizationConfig` + SymPy equivalence, returning `None` for unparseable references.

---

## 4. Synthesis & Research Gaps Addressed by This Project

No existing single-GPU open-source study jointly evaluates **all four training paradigms** (bias-corrected RLVR, SFT distillation + RLVR, Tool-Integrated RLVR, and zero-contamination from-scratch RLVR) under **one unified experimental harness** with:
1. Active-clipping spurious controls (`random0.5`, `box_only_format`) + causal `num_iterations=1` vs. `2` clipping ablation;
2. Cross-family controls (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) + prompt-template confounder ablation;
3. Matched-compute RFT + full `Pass@1`/`Maj@8`/`Pass@16` capability-boundary curves;
4. Contamination-free Tier A (`reasoning-gym`, `RandomCalculation`, `GSM-Symbolic`, `GSM-Plus`, SymPy counterfactual pairs) alongside Tier B (`GSM8K`, `MATH-500`) and Tier C (`AMC23`, `AIME24/25`);
5. Zero-contamination 35M-parameter from-scratch Transformer verification under identical `Dr. GRPO` vs. `random0.5` controls.
