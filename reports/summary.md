# Executive Scientific Summary

**Completed Runs:** 4 / 38 (3 fully evaluated, 0 actively training)

## Quantitative Comparison Table (95% Bootstrap CIs, Format-Deconfounded)

| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | A | `Qwen/Qwen2.5-Math-1.5B` | `none` / `none` | 42 | 65.3% [57.3, 72.7] | 62.7% [54.7, 70.0] | 76.7% [70.0, 83.3] | 60.7% [52.7, 68.0] | 93.8% | 369 |
| `M1-DRGRPO-QWEN25M-S42` | B | `Qwen/Qwen2.5-Math-1.5B` | `dr_grpo` / `true_math` | 42 | 67.3% [60.0, 74.7] | 74.0% [66.7, 80.7] | 81.3% [74.7, 87.3] | 63.3% [55.3, 70.7] | 87.5% | 480 |
| `M2-DAPO-QWEN25M-S42` | C | `Qwen/Qwen2.5-Math-1.5B` | `dapo` / `true_math` | 42 | 68.0% [60.0, 75.3] | 68.7% [61.3, 76.0] | 84.0% [78.0, 89.3] | 64.0% [56.7, 71.3] | 90.6% | 448 |

## Format-Extraction Bias Audit (Red-Team Audit #3: Deconfounded vs. Strict `\boxed{}`)

Comparing format-deconfounded lenient grading against strict `\boxed{}` grading quantifies how much apparent RLVR gain on untrained base models is purely formatting (`+5` to `+38 pp`) versus genuine mathematical reasoning.

| Run ID | Benchmark | Deconfounded Pass@1 | Strict `\boxed{}` Pass@1 | Format Gap | Truncation | Avg Tokens |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | `procmath_counterfactual` | 92.7% | 54.7% | +38.0 pp | 0.7% | 182 |
| `EVAL-BASE-QWEN25M` | `procmath_ood` | 65.3% | 44.0% | +21.3 pp | 3.3% | 255 |
| `EVAL-BASE-QWEN25M` | `gsm_symbolic_main` | 62.7% | 45.3% | +17.3 pp | 2.0% | 224 |
| `EVAL-BASE-QWEN25M` | `gsm_plus_solvable` | 65.3% | 53.3% | +12.0 pp | 0.0% | 282 |
| `EVAL-BASE-QWEN25M` | `gsm8k` | 76.7% | 67.3% | +9.3 pp | 1.3% | 251 |
| `EVAL-BASE-QWEN25M` | `math500` | 60.7% | 54.7% | +6.0 pp | 8.0% | 445 |
| `EVAL-BASE-QWEN25M` | `amc23` | 27.5% | 20.0% | +7.5 pp | 10.0% | 518 |
| `M1-DRGRPO-QWEN25M-S42` | `procmath_counterfactual` | 88.0% | 88.0% | +0.0 pp | 1.3% | 308 |
| `M1-DRGRPO-QWEN25M-S42` | `procmath_ood` | 67.3% | 56.0% | +11.3 pp | 2.7% | 292 |
| `M1-DRGRPO-QWEN25M-S42` | `gsm_symbolic_main` | 74.0% | 72.7% | +1.3 pp | 0.0% | 332 |
| `M1-DRGRPO-QWEN25M-S42` | `gsm_plus_solvable` | 70.7% | 70.7% | +0.0 pp | 2.0% | 368 |
| `M1-DRGRPO-QWEN25M-S42` | `gsm8k` | 81.3% | 81.3% | +0.0 pp | 1.3% | 319 |
| `M1-DRGRPO-QWEN25M-S42` | `math500` | 63.3% | 63.3% | +0.0 pp | 14.0% | 580 |
| `M1-DRGRPO-QWEN25M-S42` | `amc23` | 40.0% | 37.5% | +2.5 pp | 27.5% | 720 |
| `M2-DAPO-QWEN25M-S42` | `procmath_counterfactual` | 92.7% | 92.0% | +0.7 pp | 3.3% | 295 |
| `M2-DAPO-QWEN25M-S42` | `procmath_ood` | 68.0% | 57.3% | +10.7 pp | 2.0% | 292 |
| `M2-DAPO-QWEN25M-S42` | `gsm_symbolic_main` | 68.7% | 66.7% | +2.0 pp | 0.7% | 291 |
| `M2-DAPO-QWEN25M-S42` | `gsm_plus_solvable` | 74.7% | 73.3% | +1.3 pp | 0.0% | 328 |
| `M2-DAPO-QWEN25M-S42` | `gsm8k` | 84.0% | 84.0% | +0.0 pp | 0.0% | 298 |
| `M2-DAPO-QWEN25M-S42` | `math500` | 64.0% | 63.3% | +0.7 pp | 10.0% | 530 |
| `M2-DAPO-QWEN25M-S42` | `amc23` | 40.0% | 32.5% | +7.5 pp | 22.5% | 666 |

## Live Execution Status & Diff vs. Reference

| # | Run ID | Stage | Status | Model | Exact Difference vs. Reference (`Run 01` / `M1`) | Hyp. |
| :-: | :--- | :-: | :-: | :--- | :--- | :-: |
| 00 | `SMOKE-00` | A | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | 2-step Dr. GRPO + DAPO GPU smoke check & checkpoint resume verification | — |
| 01 | `EVAL-BASE-QWEN25M` | A | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | Zero-shot untrained Qwen2.5-Math-1.5B baseline (Pass@1, Maj@8, Pass@16) | H1, H3 |
| 02 | `EVAL-BASE-QWEN3-NOTHINK` | A | **PLANNED** | `Qwen/Qwen3-1.7B` | Untrained Qwen3-1.7B with enable_thinking=False (token-matched 1024) | H4 |
| 03 | `EVAL-BASE-QWEN3-THINK` | A | **PLANNED** | `Qwen/Qwen3-1.7B` | Untrained Qwen3-1.7B with enable_thinking=True (2048 token budget) | H4 |
| 04 | `EVAL-BASE-LLAMA32` | A | **PLANNED** | `unsloth/Llama-3.2-1B-Instruct` | Untrained non-Qwen cross-family Llama-3.2-1B-Instruct baseline | H4 |
| 05 | `EVAL-BASE-QWEN25M-TIR` | A | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Zero-shot Tool-Integrated control (Python/SymPy sandbox, no RL) | H5 |
| 06 | `M1-DRGRPO-QWEN25M-S42` | B | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | Reference Main Method: Dr. GRPO (loss_type=dr_grpo, scale_rewards=none, beta=0) | H1, H2, H3 |
| 07 | `M2-DAPO-QWEN25M-S42` | C | **DONE** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: DAPO (token-mean, Clip-Higher 0.28, overlong mask+shaping, filter_groups, matched rollouts) | H2 |
| 08 | `M3-DRGRPO-QWEN3-S42` | C | **PLANNED** | `Qwen/Qwen3-1.7B` | Diff vs M1: Qwen3-1.7B backbone (enable_thinking=False, 1024 budget) | H4 |
| 09 | `M4-DRGRPO-LLAMA32-S42` | C | **PLANNED** | `unsloth/Llama-3.2-1B-Instruct` | Diff vs M1: Non-Qwen cross-family Llama-3.2-1B-Instruct backbone | H4 |
| 10 | `C1-RAND05-QWEN25M-S42` | D | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Spurious random0.5 Bernoulli(0.5) reward (clipping active, num_iterations=2) | H1 |
| 11 | `C2-FORMAT-QWEN25M-S42` | D | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Spurious box_only_format reward (ignores math correctness) | H1 |
| 14 | `B1-GRPO-QWEN25M-S42` | E | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Vanilla DeepSeekMath GRPO (loss_type=grpo, scale_rewards=group, beta=0.04) | H2 |
| 15 | `B2-RFT-QWEN25M-S42` | E | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Matched-compute Rejection-Sampling SFT (RFT) using identical 1,920 base rollout budget as M1 | H3 |
| 16 | `A1-CLIPOFF-RAND05-QWEN25M` | F | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs C1: num_iterations=1 (on-policy, ratio=1, zero clipping, matched 1,920 rollouts) testing Shao et al. clipping bias | H1 |
| 18 | `A3-KL004-DRGRPO-QWEN25M` | F | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Adds KL penalty beta=0.04 to isolate Pass@1 vs Pass@16 entropy narrowing | H2, H3 |
| 21 | `S1-BEST-QWEN25M-S1337` | G | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Diff vs M1: Independent random seed 1337 | H1, H2, H3 |
| 27 | `T2-SFT-QWEN25M-S42` | H | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Track 2 Distillation: High-rank LoRA SFT (r=64) on <=2048-tok verified OpenR1-Math-220k | H3 |
| 28 | `T2-SFT-DRGRPO-QWEN25M-S42` | H | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Track 2 Two-Stage: Merges Run 27 SFT adapter then runs M1 Dr. GRPO on top | H3 |
| 31 | `T3-TIR-DRGRPO-QWEN25M-S42` | H | **PLANNED** | `Qwen/Qwen2.5-Math-1.5B` | Track 3 TIR: Multi-turn Python/SymPy sandbox rollout_func (stop=```output, env_mask=0 on stdout) | H5 |
| 33 | `T4-SCRATCH-PRETRAIN-ROPE` | H | **PLANNED** | `scratch-math-35m` | Track 4 Pretrain: Random-init 35M LlamaForCausalLM (RoPE, single-digit tok, 0% contamination) | H6 |
| 35 | `T4-SCRATCH-DRGRPO-TRUE` | H | **PLANNED** | `scratch-math-35m` | Track 4 Main: True-reward Dr. GRPO on zero-contamination 35M scratch Transformer | H6 |

## Figures

- Architecture: `reports/figures/architecture_diagram.png`
- Animated Training & Eval Evolution: `reports/figures/rlvr_training_evolution.gif`
- Positive vs. Negative Results & Format Bias: `reports/figures/positive_vs_negative_results.png`
- Concrete Output Comparison Card: `reports/figures/output_examples_comparison.png`
- Benchmark Accuracy: `reports/figures/accuracy_comparison.png`
- Pass@k Frontier: `reports/figures/pass_at_k_curves.png`
- 4-Panel Training Dynamics (Reward, Loss & Entropy, Accuracy, Length): `reports/figures/training_dynamics.png`
- X/Twitter Summary: `reports/figures/twitter_summary.png`
- NeurIPS Poster: `reports/figures/neurips_poster.png`
