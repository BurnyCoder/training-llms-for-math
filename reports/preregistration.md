# Experimental Preregistration

**Title:** Disentangling Genuine Mathematical Reasoning from Contamination, Clipping Bias, and Distribution Sharpening in Small LLMs  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Preregistration Timestamp:** 2026-12-09 (committed and pushed to GitHub **prior to running any training or evaluation experiments**)  
**Repository:** [BurnyCoder/training-llms-for-math](https://github.com/BurnyCoder/training-llms-for-math)  
**Hugging Face Collection:** [BurnyCoder/training-llms-for-math](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167)

---

## 1. Purpose of Preregistration

To eliminate post-hoc storytelling, p-hacking, metric shopping, and cherry-picking, this document locks our scientific hypotheses, primary and secondary evaluation metrics, statistical tests, multiple-comparison corrections, negative controls, decontamination thresholds, random seeds, and explicit falsification criteria **before** any model is trained or evaluated. Any exploratory analyses added after seeing results will be explicitly labeled **Post-Hoc / Exploratory** in the paper and experiment reports.

---

## 2. Pre-Registered Hypotheses & Falsification Criteria

| ID | Pre-Registered Hypothesis | Discriminating Comparison | Primary Metric | Explicit Falsification Criterion |
| :--- | :--- | :--- | :--- | :--- |
| **H1 (Genuine vs. Spurious RLVR)** | Verified-reward RLVR (`Dr. GRPO` / `DAPO`) improves exact symbolic accuracy significantly above both the untrained base model AND active-clipping spurious controls (`random0.5`, `box_only_format`) on **contamination-free OOD** benchmarks (`ProcMath-OOD`, `ProcMath-Counterfactual`, `GSM-Symbolic`, `GSM-Plus` solvable subsets), whereas spurious rewards produce negligible gains on contamination-free problems despite potential gains on static benchmarks (`MATH-500`, `GSM8K`). | `M1 (Dr. GRPO True)` vs. `C1 (random0.5)` & `C2 (box_only_format)` & `Run 01 (Base)` on Tier A (`ProcMath-OOD`, `GSM-Symbolic`) vs. Tier B (`MATH-500`, `GSM8K`). | Greedy `Pass@1` exact symbolic accuracy; paired bootstrap 95% CI & exact McNemar test ($p < 0.01$ after Holm-Bonferroni). | **Falsified** if `M1` fails to exceed both `C1` and `C2` by $\ge +3.0$ percentage points (Holm-adjusted $p < 0.01$) on `ProcMath-OOD` and `GSM-Symbolic`, OR if `C1 (random0.5)` improves `ProcMath-OOD` by $\ge +5.0$ pp while `A1 (clip-off)` does not. |
| **H2 (Bias-Corrected RLVR Optimization)** | Under **matched total rollout / verifier-query budgets** (accounting for DAPO dynamic resampling!), removing GRPO's length and std-scaling biases (`Dr. GRPO` and `DAPO`) achieves higher token efficiency (accuracy per 1k generated tokens) and equal-or-higher OOD accuracy than vanilla `GRPO`. | `M1 (Dr. GRPO)` & `M2 (DAPO)` vs. `B1 (Vanilla GRPO)` + ablations `A3 (KL)`, `A4 (Std Scale)`, `A5 (No Filter)` at matched rollout budgets. | Primary: Tier A (`ProcMath-OOD`) + `MATH-500` `Pass@1`, mean completion tokens, and accuracy per 1k tokens. | **Falsified** if both `M1` and `M2` score $> 1.5$ pp below `B1` on primary accuracy OR generate $\ge 10\%$ longer responses at equal-or-lower accuracy under matched rollout budgets. |
| **H3 (RLVR vs. Matched-Compute RFT & Pass@k Frontier)** | Under identical rollout/verifier budgets, online RLVR (`M1`) outperforms matched-compute Rejection-Sampling SFT (`B2`) on `Pass@1`. However, pure-text RLVR primarily sharpens `Pass@1` toward the base model's `Pass@16`, whereas SFT distillation (`T2-SFT` / `T2-SFT→Dr. GRPO`) expands the `Pass@16` boundary. | `M1` vs. `B2 (RFT)` vs. `Run 01 (Base)` vs. `Run 27 (T2-SFT)` vs. `Run 28 (T2-SFT→Dr. GRPO)` across $k \in \{1, 4, 8, 16\}$. | Unbiased $\widehat{\text{Pass@}k}$ ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)) at $T=0.6, p=0.95$ and `Maj@8`. | **Falsified** if (a) `M1` fails to beat `B2 (RFT)` on `Pass@1` ($p < 0.05$), OR (b) `M1` increases `Pass@16` by $> +3.0$ pp over `Base` without distillation/tools (refuting the sharpening-only bound). |
| **H4 (Cross-Family Generalization & Contamination Asymmetry)** | True-reward `Dr. GRPO` yields positive gains across all three models (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) on Tier A (`ProcMath-OOD`, `GSM-Symbolic`), while `random0.5` spurious gains are significantly larger on `Qwen2.5-Math-1.5B` than on `Llama-3.2-1B-Instruct` (with `Qwen3-1.7B` bridging instruct Qwen vs. math-base Qwen to de-confound base-vs-instruct effects). | Interaction $(\Delta_{\text{True}} - \Delta_{\text{Random}})$ across `M1/C1` (`Qwen2.5-Math`), `M3/C4` (`Qwen3`), `M4/C3` (`Llama-3.2`). | Cross-family interaction delta with bootstrap 95% CI. | **Falsified** if `Llama-3.2-1B-Instruct` exhibits $\ge +5.0$ pp gain under `random0.5` on `ProcMath-OOD`, OR shows $\le 0$ gain under true rewards on all Tier A/B benchmarks. |
| **H5 (Tool-Integrated RLVR Advantage)** | Multi-turn Python/SymPy Tool-Integrated RLVR (`T3-TIR-Dr. GRPO`, sandbox output masked via `env_mask=0`) strictly beats pure-text `CoT-Dr. GRPO` (`M1`) and zero-shot TIR (`Run 05`) on precision-heavy arithmetic, algebra, and competition tasks (`ProcMath-Test`, `RandomCalculation`, `MATH-500`, `AMC23`, `AIME24/25`), expanding `Pass@16`, whereas `T3-TIR-RAND05` fails to learn effective tool use. | `Run 31 (T3-TIR-Dr. GRPO)` vs. `Run 06 (M1 CoT)` vs. `Run 05 (Zero-Shot TIR)` vs. `Run 32 (TIR-Random0.5)`. | `Pass@1` and `Pass@16` on `ProcMath-Test`, `MATH-500`, and Tier C; code execution error rate. | **Falsified** if `T3-TIR-Dr. GRPO` fails to beat `M1` by $\ge +5.0$ pp on `ProcMath-Test` / `RandomCalculation` OR ends training with $> 15\%$ runtime/syntax tool failure rate. |
| **H6 (Zero-Contamination From-Scratch Control)** | On a 35M-parameter Transformer trained from random initialization exclusively on bounded-depth `iGSM`-style procedural math (0% possible web contamination), true-reward `Dr. GRPO` improves OOD reasoning depth/digit generalization above both pre-trained base and `random0.5` control, while `random0.5` produces $\le 2.0$ pp noise even with active clipping (`num_iterations=2`). | `Run 35 (Scratch True Dr. GRPO)` vs. `Run 36 (Scratch Random0.5)` vs. `Run 37 (Scratch Matched SFT)` vs. `Run 33/34 (Pretrained Base)`. | OOD `Pass@1` on unseen reasoning depths ($op \in \{7..10\}$) and unseen digit counts. | **Falsified** if `random0.5` improves OOD `Pass@1` by $> +2.0$ pp on the zero-contamination model, OR if true `Dr. GRPO` fails to beat `random0.5` ($p < 0.01$). |

---

## 3. Primary & Secondary Metrics

### Primary Metrics (Pre-Specified)
1. **Exact Symbolic Accuracy (`Pass@1`, Greedy `T=0.0`):** Determined strictly via `math-verify` + SymPy equivalence (`open-r1` configuration + final-`\boxed{}` extraction) on high-$N$ confirmatory benchmarks:
   - **Tier A (Contamination-Free & Perturbations):** `ProcMath-ID` ($N=300$, unseen seeds of training templates), **`ProcMath-OOD`** ($N=500$, held-out task families & deeper `RandomCalculation op >= 4` NEVER seen in training), **`ProcMath-Counterfactual`** ($N=300$ paired base/num-swap/NoOp triples), **`apple/GSM-Symbolic`** (`main`, `p1`, `p2`), and **`qintongli/GSM-Plus`** (7 numerically verifiable perturbation categories from `testmini`, with unsolvable `"None"` `critical_thinking` rows evaluated separately).
   - **Tier B (Standard Literature):** `openai/gsm8k` (`main/test`, $N=1,319$) and `HuggingFaceH4/MATH-500` ($N=500$).
2. **Capability-Boundary Curve (`Pass@k` for $k \in \{1, 4, 8, 16\}$, `Avg@16`, and `Maj@8`, Sampled `T=0.6, top_p=0.95`):** Computed with $n = 16$ independent generations per problem on `MATH-500`, `ProcMath-OOD`, and **Tier C Secondary Competition Diagnostics** (`AMC23` $N=40$, `AIME24` $N=30$, `AIME25` $N=30$ — explicitly designated secondary due to small $N$, evaluated with `Avg@16`/`Pass@16` to reduce variance) using the unbiased estimator:
   $$\widehat{\text{Pass@}k} = \frac{1}{|\mathcal{D}|} \sum_{x \in \mathcal{D}} \left(1 - \frac{\binom{n - c_x}{k}}{\binom{n}{k}}\right)$$

### Secondary Diagnostic Metrics
- **Counterfactual Robustness Deltas:** $\Delta_{\text{NumSwap}} = \text{Acc}(\text{Swap}) - \text{Acc}(\text{Base})$ and $\Delta_{\text{NoOp}} = \text{Acc}(\text{NoOp}) - \text{Acc}(\text{Base})$ on exact paired problems.
- **Token Efficiency:** Mean generated completion tokens, truncation rate (`hit max_completion_length`), and accuracy per 1,000 generated tokens.
- **RL Optimization Telemetry:** Per-step reward mean/std, silent-group fraction ($\text{std}(r) = 0$), PPO clip ratio (low/high), token entropy, KL divergence from reference policy, and GPU VRAM/wall-clock cost.
- **Failure Taxonomy:** Categorized rates of format/extraction failure, truncation before `\boxed{}`, arithmetic/symbolic error, distractor susceptibility, and (Track 3) Python sandbox syntax/runtime/timeout errors.

---

## 4. Statistical Analysis Plan

1. **Uncertainty Quantification:** Every aggregate accuracy and pairwise difference reports **95% percentile bootstrap confidence intervals** computed from $B = 10,000$ paired resamples with fixed seed `20261209`.
2. **Paired Hypothesis Testing:** Pairwise comparisons on identical evaluation problems use **two-sided exact McNemar's test** (binary paired correctness outcomes) and **paired permutation tests** ($10,000$ permutations) for continuous token-length/efficiency differences.
3. **Multiple-Comparison Control:** Within each hypothesis family (H1–H6), $p$-values are adjusted using the **Holm-Bonferroni step-down procedure** at family-wise error rate $\alpha = 0.01$ (primary claims) and $\alpha = 0.05$ (secondary diagnostics).
4. **Effect Sizes:** Report raw percentage-point deltas ($\Delta$ pp), Cohen's $h = 2\arcsin(\sqrt{p_1}) - 2\arcsin(\sqrt{p_2})$, and odds ratios.
5. **Seed Variance:** The best Track 1 RLVR configuration is replicated across **3 independent random seeds (`42`, `1337`, `2026`)**, reporting mean $\pm$ sample standard deviation alongside per-seed results.
6. **Zero Hand-Typed Numbers:** All tables, confidence intervals, $p$-values, and figures are programmatically generated from immutable raw JSON/JSONL files in `results/` by a single command (`math-rlvr build-reports`).

---

## 5. Leakage Prevention & Contamination Controls

1. **Automated 8-Gram & 13-Gram Decontamination:** Following `huggingface/open-r1/scripts/decontaminate.py` (`s1`, [arXiv:2501.19393](https://arxiv.org/abs/2501.19393)), every training example in `Mix-Train`, `DAPO-Math-17k-Processed`, and `OpenR1-Math-220k` is checked against every evaluation split (`Tier A + B + C`) using normalized exact match, word-level **8-gram**, and **13-gram** overlap. Any overlapping training row is permanently pruned before training, and the exact counts are recorded in `results/audits/leakage_report.json`.
2. **Seed-Disjoint & Task-Disjoint Procedural Sets:** `ProcMath-Train` (`seed ∈ [10000, 19999]`, tasks: `basic_arithmetic`, `chain_sum`, `simple_equations`, `fraction_simplification`, `RandomCalculation op <= 3`) is strictly seed-disjoint from `ProcMath-ID` (`seed ∈ [80000, 89999]`) AND strictly task-family-disjoint from **`ProcMath-OOD`** (`seed ∈ [90000, 99999]`, held-out families: `polynomial_equations`, `polynomial_multiplication`, `gcd`, `lcm`, `prime_factorization`, `RandomCalculation op >= 4`, plus `ProcMath-Counterfactual` NoOp/NumSwap pairs).
3. **Anti-Reward-Hacking Verifier & Deterministic Spurious RNG:** Answer extraction evaluates strictly the **final** `\boxed{...}` expression (blocking multi-box shotgun guessing) and enforces a timeout guard; `spurious_random_reward` uses an isolated, seeded `random.Random(seed)` instance for bitwise reproducibility.
4. **Matched Rollout-Budget Accounting & Confounder Controls:** All Track 1 methods (`M1 Dr. GRPO`, `M2 DAPO`, `B1 Vanilla GRPO`, `B2 RFT`) log BOTH optimizer steps and **total rollout generations / generated tokens**, comparing methods at matched total rollout budget so DAPO's `filter_groups` resampling cannot gain hidden compute. Prompt template (`A2`), clipping activation (`A1`), KL weight (`A3`), advantage std scaling (`A4`), dynamic sampling (`A5`), LoRA rank (`H1–H2`), and learning rate (`H3–H4`) are isolated one factor at a time against `M1`/`M2`. Cross-family base-vs-instruct differences (`Qwen2.5-Math-1.5B` base vs. `Llama-3.2-1B-Instruct`) are explicitly bridged by `Qwen3-1.7B` instruct and documented as a known confounder.

---

## 6. Stopping Rules & Reporting Commitment

- If a training run shows numerical instability (`NaN` loss, complete entropy collapse to $< 0.02$ nats, or `< 2%` format compliance after 50 steps), we diagnose, document the failure in `reports/experiments/learnings.md`, log the failed run transparently (never silently deleting negative results), fix the root cause, and record the updated run under a new versioned run ID.
- Both **positive and negative results**—including every falsified hypothesis—will be reported prominently in `README.md`, `reports/summary.md`, `reports/paper.pdf`, and the GitHub Pages site.
