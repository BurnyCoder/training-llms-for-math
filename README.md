# Training Small LLMs for Mathematical Reasoning

**A Controlled Multi-Paradigm Study of RLVR (`GRPO`, `Dr. GRPO`, `DAPO`), Spurious-Reward & Contamination Controls, SFT Distillation, Tool-Integrated Reasoning, and Zero-Contamination From-Scratch Math Transformers**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-Collection-fcd022?logo=huggingface&logoColor=000)](https://huggingface.co/collections/BurnyCoder/training-llms-for-math-6b19c932bf53a610287a8167)
[![GitHub Pages Explorer](https://img.shields.io/badge/Interactive-Results_Explorer-2ea44f)](https://burnycoder.github.io/training-llms-for-math/)
[![Preregistration](https://img.shields.io/badge/Preregistered-Pre--Results-orange)](reports/preregistration.md)

---

## What This Project Is (Layman & Expert Overview)

**In plain language:** Modern AI models are often trained to get better at math using *Reinforcement Learning with Verifiable Rewards* (RLVR): the AI tries solving a math problem several times, a computer checks which final answers are right or wrong, and the AI gets rewarded for reasoning steps that reach the right answer. Surprisingly, recent research found that on some models and popular tests, **even random coin-flip rewards** can boost math test scores—not because the AI learned new math, but because it activated memorized homework patterns or better answer formatting! This repository runs a strict, pre-registered scientific experiment on a single consumer laptop GPU (`RTX 5070 Laptop 8 GB`) to find out **what actually teaches small LLMs genuine mathematical reasoning**, testing four major approaches side by side against fake-reward controls and guaranteed-unseen math problems.

**In technical terms:** We build a unified, reproducible experimental harness built directly on canonical upstream implementations ([`huggingface/trl`](https://github.com/huggingface/trl), [`huggingface/open-r1`](https://github.com/huggingface/open-r1), [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify), [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym), and exact recipes from [`sail-sg/understand-r1-zero`](https://github.com/sail-sg/understand-r1-zero), [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo), [`ruixin31/Spurious_Rewards`](https://github.com/ruixin31/Spurious_Rewards), [`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL), [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation), [`facebookresearch/iGSM`](https://github.com/facebookresearch/iGSM), and [`mcleish7/arithmetic`](https://github.com/mcleish7/arithmetic)) to test six pre-registered hypotheses (**H1–H6**) across:

1. **Track 1 — Bias-Corrected RLVR vs. Spurious & Matched-Compute Controls:** `Dr. GRPO` ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) and `DAPO` ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) vs. vanilla `GRPO` ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)), matched-compute `RFT` ([arXiv:2308.01825](https://arxiv.org/abs/2308.01825)), active-clipping `random0.5` and `box_only_format` controls ([arXiv:2506.10947](https://arxiv.org/abs/2506.10947)), plus cross-family evaluation (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B`, `unsloth/Llama-3.2-1B-Instruct`).
2. **Track 2 — Distillation SFT & Two-Stage `SFT → Dr. GRPO`:** Testing whether teacher distillation (`open-r1/OpenR1-Math-220k`, length-filtered for context parity) expands the `Pass@16` capability boundary beyond pure RLVR sharpening ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)).
3. **Track 3 — Tool-Integrated RLVR (`TIR-Dr. GRPO`):** Multi-turn AST-restricted Python/SymPy sandbox execution (`stop=["```output"]`) using TRL's native `rollout_func` `env_mask=0` observation masking ([ToRL, arXiv:2503.23383](https://arxiv.org/abs/2503.23383); [ReTool, arXiv:2504.11536](https://arxiv.org/abs/2504.11536)).
4. **Track 4 — Zero-Contamination From-Scratch 35M Math Transformer:** Random-initialization `LlamaForCausalLM` with single-digit math tokenization, `iGSM`-style DAG curriculum ([arXiv:2407.20311](https://arxiv.org/abs/2407.20311)), and Abacus Embeddings ([arXiv:2405.17399](https://arxiv.org/abs/2405.17399)), establishing an airtight 0%-leakage mechanistic testbed for `Dr. GRPO` vs. `random0.5`.

---

## Status & Highlights (Auto-Updated From `results/`)

> **Current Stage:** Stage B **12-Hour Milestone Complete** (`3 / 38` runs done: `Run 00` smoke check, `Run 01: EVAL-BASE-QWEN25M`, and `Run 06: M1-DRGRPO-QWEN25M-S42` trained, evaluated across all 11 benchmarks + 5 `Pass@16` curves, uploaded to Hugging Face, and audited in Red-Team Audit #3; launching **Stage C `Run 07: M2-DAPO-QWEN25M-S42`** next). All tables, confidence intervals, figures, X/Twitter & NeurIPS poster diagrams, and side-by-side concrete model outputs below are auto-populated by `uv run math-rlvr build-reports`.

<!-- AUTO_HIGHLIGHTS_START -->
- **Key Positive Result (`M1 Dr. GRPO` vs. Untrained Base, Format-Deconfounded):** On contamination-free `GSM-Symbolic (main)` ($N=150$), `M1` (`1,920` rollouts on RTX 5070 8 GB) jumped **`+11.33 pp`** (`62.7% → 74.0%`, 95% CI `[+3.98, +19.33]`, exact McNemar $p = 0.0076$), with directional gains on `AMC23` (`27.5% → 42.5%` greedy, `75.0% → 85.0%` `Pass@16`), `GSM-Symbolic (p2)` (`+6.7 pp`), `GSM-Plus` (`+5.3 pp`), `GSM8K` (`+4.7 pp`), and `AIME24/25` `Avg@16` (`2×`).
- **Key Methodological & Negative Results (Red-Team Audit #3):**
  1. **Format-Extraction Confounder (`+5` to `+38 pp`):** Strict `\boxed{}` evaluation falsely inflated `M1`'s `procmath_counterfactual` delta to `+33.3 pp` when true format-deconfounded accuracy actually **declined `-4.67 pp`** (`92.7% → 88.0%`) because `Base` wrote correct prose answers without `\boxed{}`. Both deconfounded lenient and strict-box scores are now reported side by side.
  2. **Zero-KL `Pass@16` Narrowing & Truncation (H3 Preview):** Under `beta=0`, `M1` narrowed `MATH-500 Pass@16` by **`-6.2 pp`** (`93.8% → 87.5%`, matching Yue et al.) and raised `AIME24/25` truncation (`20/30% → 43/47%`), directly motivating `M2 (DAPO)` and `A3 (KL=0.04)`.
  3. **H1 Still Pending Stage D Controls:** Spurious controls `C1 (random0.5)` and `C2 (box_only_format)` have not run yet; H1 remains strictly hedged until those causal comparisons finish.
- **Preregistration & Literature:** [reports/preregistration.md](reports/preregistration.md) | [reports/literature-review.md](reports/literature-review.md) | [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md)
- **Red-Team Audit Trail:** [Review #1](reports/reviews/review-01-preregistration.md) | [Review #2](reports/reviews/review-02-code-and-smoke-audit.md) | [Review #3 (`M1` Results)](reports/reviews/review-03-m1-results.md)
- **Published Models (HF Collection):** [BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42](https://huggingface.co/BurnyCoder/math-rlvr-m1-drgrpo-qwen25m-s42) | [Live Progress Tracker](reports/progress.md)
<!-- AUTO_HIGHLIGHTS_END -->

---

## Visual Paper Summaries & Architecture

| Architecture Diagram | X/Twitter One-Image Summary | NeurIPS Conference Poster |
| :---: | :---: | :---: |
| ![Architecture](reports/figures/architecture_diagram.png) | ![Twitter Summary](reports/figures/twitter_summary.png) | ![NeurIPS Poster](reports/figures/neurips_poster.png) |

![Benchmark Accuracy](reports/figures/accuracy_comparison.png)

---

## System & Experimental Architecture

```mermaid
flowchart LR
    subgraph Data["1. Decontaminated Data & Procedural Suite"]
        D1["Mix-Train (8-gram Deduped)<br/>GSM8K + Hendrycks MATH + ProcMath-Train"]
        D2["DAPO-Math-17k (en) &<br/>OpenR1-Math-220k (Filtered)"]
        D3["iGSM-Style DAG Curriculum<br/>(Track 4: 0% Pre-Training Leakage)"]
    end

    subgraph Train["2. Modular Training Engines (WSL2 RTX 5070 8GB sm_120)"]
        T1["Track 1: TRL GRPOTrainer<br/>Dr. GRPO / DAPO (+filter_groups) / GRPO<br/>+ RFT + Spurious Controls (random0.5, format)"]
        T2["Track 2: Distillation + RLVR<br/>High-Rank LoRA SFT (r=64) -> Dr. GRPO (r=16)"]
        T3["Track 3: Tool-Integrated RLVR<br/>rollout_func + AST Python/SymPy Sandbox<br/>env_mask=0 on stdout tokens"]
        T4["Track 4: Scratch-Math-35M<br/>Single-Digit Tok + Abacus Embeddings<br/>True Dr. GRPO vs Random0.5 vs SFT"]
    end

    subgraph Eval["3. 3-Tier Verifiable Evaluation (math-verify + SymPy)"]
        E1["Tier A (Contamination-Free & Perturbations)<br/>ProcMath-ID / ProcMath-OOD / Counterfactuals<br/>GSM-Symbolic (main/p1/p2) + GSM-Plus"]
        E2["Tier B (Standard Literature)<br/>GSM8K Test (1,319) + MATH-500"]
        E3["Tier C (Competition Diagnostics)<br/>AMC23 (40) + AIME24 (30) + AIME25 (30)<br/>Pass@1, Maj@8, Pass@16 (T=0.6)"]
    end

    subgraph Pub["4. Reproducible Reporting & Live Monitoring"]
        P1["Live FastAPI Dashboard<br/>(Reward, Acc, Entropy, VRAM, Live Outputs)"]
        P2["math-rlvr build-reports<br/>Bootstrap 95% CIs, McNemar, Holm-Bonferroni<br/>paper.pdf + Figures + GH Pages Site"]
    end

    Data --> Train --> Eval --> Pub
```

---

## Evaluation Comparison Table (Auto-Generated — Zero Hand-Typed Numbers)

<!-- AUTO_RESULTS_TABLE_START -->
| Run ID | Stage | Backbone | Method / Reward | Seed | ProcMath-OOD Pass@1 | GSM-Sym Pass@1 | GSM8K Pass@1 | MATH-500 Pass@1 | MATH-500 Pass@16 | Avg Tokens |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `EVAL-BASE-QWEN25M` | A | `Qwen/Qwen2.5-Math-1.5B` | `none` / `none` | 42 | 65.3% [57.3, 72.7] | 62.7% [54.7, 70.0] | 76.7% [70.0, 83.3] | 60.7% [52.7, 68.0] | 93.8% | 369 |
| `M1-DRGRPO-QWEN25M-S42` | B | `Qwen/Qwen2.5-Math-1.5B` | `dr_grpo` / `true_math` | 42 | 67.3% [60.0, 74.7] | 74.0% [66.7, 80.7] | 81.3% [74.7, 87.3] | 63.3% [55.3, 70.7] | 87.5% | 480 |
<!-- AUTO_RESULTS_TABLE_END -->

---

## Concrete Model Outputs vs. Ground Truth (Side-by-Side)

<!-- AUTO_EXAMPLES_START -->
### Example: `procmath_ood` (`randcalc_ood_93000_13`)
**Problem:** Compute the exact value of the following expression and write your final answer as an integer or simplified fraction inside \boxed{}:
$$30 + \frac{3}{(\frac{(23 + \frac{11}{9})}{31})}$$

**Ground Truth:** `\frac{7377}{218}`

- **`EVAL-BASE-QWEN25M`** (WRONG, extracted `\frac{153}{218}`): $$30 + \frac{3}{(\frac{(23 + \frac{11}{9})}{31})}$$ First, simplify the denominator: $$30 + \frac{3}{(\frac{23 + \frac{11}{9}}{31})}$$ $$30 + \frac{3}{(\frac{207 + 11}{279})}$$ $$30 + \frac{3}{(\frac{218}{279})}$$ Now, simplify the fraction: $$30 + \frac{3 \times 279}{218}$$ $$30 + \frac{837}{218}$$ To combine the term...
- **`M1-DRGRPO-QWEN25M-S42`** (CORRECT, extracted `\frac{7377}{218}`): $$30 + \frac{3}{(\frac{(23 + \frac{11}{9})}{31})}$$ First, simplify the denominator: $$30 + \frac{3}{(\frac{23 + \frac{11}{9}}{31})}$$ $$30 + \frac{3}{(\frac{207 + 11}{279})}$$ $$30 + \frac{3}{(\frac{218}{279})}$$ Now, simplify the fraction: $$30 + \frac{3 \times 279}{218}$$ $$30 + \frac{837}{218}$$ To combine the term...

### Example: `math500` (`test/algebra/1072.json`)
**Problem:** Consider the geometric sequence $\frac{125}{9}, \frac{25}{3}, 5, 3, \ldots$. What is the eighth term of the sequence? Express your answer as a common fraction.

**Ground Truth:** `\frac{243}{625}`

- **`EVAL-BASE-QWEN25M`** (CORRECT, extracted `\frac{2187}{5625}`): The common ratio of the geometric sequence is $\frac{3}{5}$. To find the eighth term, we can use the formula for the nth term of a geometric sequence, which is $a_n = a_1 \cdot r^{n-1}$, where $a_1$ is the first term, $r$ is the common ratio, and $n$ is the term number.  In this case, $a_1 = \frac{125}{9}$, $r = \frac{...
- **`M1-DRGRPO-QWEN25M-S42`** (WRONG, extracted `\frac{7}{18}`): To find the eighth term of the geometric sequence, we first need to determine the common ratio, $r$. The common ratio is found by dividing any term by the preceding term. For example, $\frac{25/3}{125/9} = \frac{25}{3} \cdot \frac{9}{125} = \frac{3}{5}$. Therefore, the common ratio $r = \frac{3}{5}$.  The formula for t...

### Example: `gsm_symbolic_main` (`gsm_symbolic_main_11_34`)
**Problem:** Santiago wants to make different sized ice cubes with 344 ounces of water. He can make giant cubes that use 13 ounces per cube, medium cubes that use 11 ounces, and small cubes that use 2/5 of ounce. If he makes 8 giant cubes, 15 small cubes, and 14 medium cubes, how many ounces of water does he have left?

**Ground Truth:** `80`

- **`EVAL-BASE-QWEN25M`** (WRONG, extracted `69.4`): To find out how many ounces of water Santiago has left, we need to calculate the total amount of water used for each type of cube and then subtract that from the initial 344 ounces.  First, calculate the total water used for giant cubes: 8 cubes * 13 ounces/cube = 104 ounces. Next, calculate the total water used for sm...
- **`M1-DRGRPO-QWEN25M-S42`** (CORRECT, extracted `80`): To determine how many ounces of water Santiago has left after making the ice cubes, we need to follow these steps:  1. Calculate the total amount of water used for the giant cubes. 2. Calculate the total amount of water used for the medium cubes. 3. Calculate the total amount of water used for the small cubes. 4. Sum t...

<!-- AUTO_EXAMPLES_END -->

---

## Planned Runs Overview (38 Sequential Runs)

Full per-run specifications, exact hyperparameter diffs, and estimated GPU budgets are documented in [reports/planned-runs.md](reports/planned-runs.md):

- **Stage A (`Runs 00–05`):** GPU smoke test + all untrained baselines (`Qwen2.5-Math-1.5B`, `Qwen3-1.7B` no-think & think, `unsloth/Llama-3.2-1B-Instruct`) and zero-shot TIR control.
- **Stage B (`Run 06` — 12h Milestone):** First single-seed main model (`M1-DRGRPO-QWEN25M-S42`) + HF/GitHub push + Red-Team Audit #3.
- **Stage C (`Runs 07–09`):** Additional single-seed main models (`DAPO`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) + Red-Team Audit #4.
- **Stage D (`Runs 10–13`):** Trained spurious-reward controls (`random0.5` & `box_only_format` across families).
- **Stage E (`Runs 14–15`):** Trained baselines (`Vanilla GRPO` & matched-compute `RFT`).
- **Stage F (`Runs 16–20`):** Causal ablations (clipping on/off `num_iterations=1` vs. `2`, `r1` vs. `qwen_math` template, KL $\beta$, `scale_rewards`, DAPO `filter_groups`) + Red-Team Audit #5.
- **Stage G (`Runs 21–26`):** 3-seed sweep (`42`, `1337`, `2026`), LoRA rank sweep (`r ∈ {4, 16, 64}`), and learning-rate sweep (`5e-6`, `2e-5`, `5e-5`) + Red-Team Audit #6.
- **Stage H (`Runs 27–37`):** Track 2 (`SFT-Only` & `SFT → Dr. GRPO`), `Qwen3-1.7B` thinking RLVR, Track 3 (`TIR-Dr. GRPO` Python/SymPy sandbox + random control, Red-Team Audit #7), and Track 4 (zero-contamination from-scratch 35M Transformer + Abacus ablation + RLVR/control/SFT, Final Audit #8).

---

## Data Flow: What Happens When You Run the Project

1. **Decontamination & Procedural Generation:** `math-rlvr prepare-data` downloads HF pools to `D:\AI\shared\huggingface`, generates seed-disjoint `ProcMath-Train`, `ProcMath-ID`, `ProcMath-OOD`, and `ProcMath-Counterfactual` sets, runs word-level 8-gram + 13-gram deduplication against every eval split, and emits `results/audits/leakage_report.json`.
2. **Training & Live Telemetry:** `math-rlvr train --run-id <RUN_ID>` launches WSL2 Blackwell GPU training via `trl.GRPOTrainer` / `SFTTrainer`, writes step-level metrics and full verbatim prompts/generations to `logs/runs/<run_id>/`, saves resumable LoRA checkpoints every 25 steps to `D:\AI\training-llms-for-math\checkpoints`, and feeds the real-time dashboard (`math-rlvr dashboard` at `http://127.0.0.1:8765`).
3. **Verifiable Evaluation:** `math-rlvr evaluate --run-id <RUN_ID>` runs batched greedy (`Pass@1`) and sampled (`Pass@1`, `Maj@8`, `Pass@16` at `T=0.6, top_p=0.95`) evaluation across Tiers A–C using `math-verify` + SymPy, writing immutable JSONL logs to `results/evals/<run_id>/`.
4. **Reproducible Reporting:** `math-rlvr build-reports` reads `results/`, computes paired bootstrap 95% CIs, exact McNemar tests, and Holm-Bonferroni corrections, regenerates all plots (including X/Twitter & NeurIPS poster diagrams), updates `README.md` & `reports/experiments/experiments.md`, compiles `reports/paper.pdf`, and builds the static interactive explorer in `site/`.

---

## Features & Technologies

- **Training & PEFT:** Python 3.12 (`uv`), PyTorch `>=2.7` CUDA 12.8 (`sm_120`), Hugging Face `trl`, `transformers`, `peft`, `accelerate`, `bitsandbytes`.
- **Symbolic Verification & Procedural Math:** `math-verify`, `latex2sympy2-extended`, `sympy`, `reasoning-gym`, `RandomCalculation`, AST-restricted Python/SymPy subprocess sandbox.
- **Statistical & Visual Publishing:** `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `plotly`, `fastapi` + `uvicorn` (live monitor), LaTeX `pdflatex` (`reports/paper.pdf`), GitHub Actions → GitHub Pages (`site/`).

---

## Installation, Setup & Reproducibility

### Prerequisites
- Windows 11 with WSL2 Ubuntu + NVIDIA driver supporting CUDA 12.8+ (verified on RTX 5070 Laptop `8 GB`, `sm_120`)
- [`uv`](https://docs.astral.sh/uv/), `git`, `gh`, `hf`, and `pdflatex` (for compiling `reports/paper.pdf`)

### Setup
```powershell
git clone https://github.com/BurnyCoder/training-llms-for-math.git
cd training-llms-for-math
Copy-Item .env.example .env

# 1. Local Windows CPU environment (tests, data checks, reporting, dashboard)
uv sync --python 3.12 --group dev

# 2. WSL2 Ubuntu CUDA 12.8 (sm_120) GPU environment (on fast Linux ext4, models on D:\AI)
wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/Happy/Documents/projects/training-llms-for-math && bash scripts/setup_wsl_env.sh"
```

### Running Tests, Training, Monitoring & Rebuilding Reports
```powershell
# Unit tests (TDD suite)
uv run pytest tests/unit -v

# Start live real-time training dashboard (http://127.0.0.1:8765)
uv run math-rlvr dashboard

# Run GPU smoke test or any numbered experiment in WSL2
.\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main run --run-id SMOKE-00"
.\scripts\run_wsl.ps1 "python -m math_rlvr.cli.main run --run-id M1-DRGRPO-QWEN25M-S42"

# Regenerate ALL tables, figures, paper.pdf, README stats, and GitHub Pages site
uv run math-rlvr build-reports
```

---

## Roadmap & To-Do List

- [x] Literature review, SoTA codebase audit, preregistration, and planned 38-run matrix
- [x] Red-Team Review #1 (pre-results methodology audit)
- [ ] Core modular package (`src/math_rlvr/`) + full unit & GPU integration TDD suite
- [ ] Red-Team Audit #2 (code, math, leakage, and anti-reward-hacking review)
- [ ] Stage A (`Runs 00–05`): Smoke check + all untrained baselines & zero-shot TIR control
- [ ] Stage B (`Run 06` — 12h Milestone): `M1-DRGRPO-QWEN25M-S42` + HF/GitHub push + Red-Team Audit #3
- [ ] Stages C–G (`Runs 07–26`): Additional main models, spurious controls, trained baselines, ablations, 3-seed & HP sweeps
- [ ] Stage H (`Runs 27–37`): Track 2 (SFT + RLVR), Track 3 (TIR Python/SymPy RLVR), Track 4 (Scratch 35M zero-contamination control)
- [ ] Final `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, live GitHub Pages explorer, and Final Independent Scientific Audit

---

## Key Upstream References

- **GRPO / DeepSeekMath:** Shao et al. (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- **DeepSeek-R1:** DeepSeek-AI (2025), [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | [`huggingface/open-r1`](https://github.com/huggingface/open-r1)
- **Dr. GRPO:** Liu et al. (2025), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) | [`sail-sg/understand-r1-zero`](https://github.com/sail-sg/understand-r1-zero)
- **DAPO:** Yu et al. (2025), [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | [`verl-project/verl-recipe/dapo`](https://github.com/verl-project/verl-recipe/tree/main/dapo)
- **Spurious Rewards:** Shao et al. (2025), [arXiv:2506.10947](https://arxiv.org/abs/2506.10947) | [`ruixin31/Spurious_Rewards`](https://github.com/ruixin31/Spurious_Rewards)
- **Reasoning or Memorization (`RandomCalculation`):** Wu et al. (2025), [arXiv:2507.10532](https://arxiv.org/abs/2507.10532) | [`wumingqi/LLM-Math-Evaluation`](https://github.com/wumingqi/LLM-Math-Evaluation)
- **Limit of RLVR (`Pass@k`):** Yue et al. (2025), [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)
- **ToRL & ReTool:** Li et al. (2025), [arXiv:2503.23383](https://arxiv.org/abs/2503.23383) ([`GAIR-NLP/ToRL`](https://github.com/GAIR-NLP/ToRL)); Feng et al. (2025), [arXiv:2504.11536](https://arxiv.org/abs/2504.11536)
- **Reasoning Gym:** Stojanovski et al. (2025), [arXiv:2505.24760](https://arxiv.org/abs/2505.24760) | [`open-thought/reasoning-gym`](https://github.com/open-thought/reasoning-gym)
- **GSM-Symbolic & GSM-Plus:** Mirzadeh et al. (2024), [arXiv:2410.05229](https://arxiv.org/abs/2410.05229); Li et al. (2024), [arXiv:2402.19255](https://arxiv.org/abs/2402.19255)
- **LoRA Without Regret:** Thinking Machines Lab / Schulman (2025), [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
- **iGSM & Abacus Embeddings:** Ye et al. (2024), [arXiv:2407.20311](https://arxiv.org/abs/2407.20311); McLeish et al. (2024), [arXiv:2405.17399](https://arxiv.org/abs/2405.17399)

## License

MIT License. See individual upstream dataset and base model cards for third-party licensing terms.
