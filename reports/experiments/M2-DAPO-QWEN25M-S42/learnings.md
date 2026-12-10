# Experiment Learnings: `Run 07 — M2-DAPO-QWEN25M-S42`

**Date:** 2026-12-10

1. **Red-Team Audit #4 — Truncated-Unboxed Grader Leakage (`require_box=hit_max`):**
   - *What happened:* Auditing fallback-rescued rows on `M2` immediately caught `amc23_29` (cut off at `1024` tokens inside hallucinated Python output `2.500000000000`, grabbing intermediate `13`) and `amc23_41` (cut off mid-formula `\max(y_1, y_4) = 3`, grabbing `3`) — and revealed the exact same bug on `M1`'s `amc23_41` and on `30` `Pass@16` completions across `Base`, `M1`, and `M2` (including `Base` infinite repetition loops `6^{6^{6...` on `MATH-500` and `7^{106}` on `AIME25`).
   - *Fix & lesson:* Never let lenient prose-fallback extraction run on completions that hit `max_new_tokens` (`hit_max_tokens=True`)! Enforced `require_box=hit_max` across greedy, `Pass@k`, and `Maj@8` in `evaluator.py`, added `test_audit4_truncated_unboxed_guard_and_majority_vote`, and symmetrically re-graded all 3 runs (`amc23` corrected from a fake `M2 45.0% vs M1 42.5%` gap to a clean `40.0%` tie).

2. **Never Cite Single-Step RLVR Telemetry as a Trend (`Entropy` Fact-Check):**
   - *What happened:* At Step 237 (the final step of `M2`), single-batch entropy happened to spike to `0.323` vs. `M1`'s Step 239 `0.222`. Checking 40-step bucket averages (`Steps 201–end`) revealed that `M2` (`0.225`) and `M1` (`0.231`) actually had **nearly identical mean final entropy**!
   - *Lesson:* Always aggregate RLVR telemetry over multi-step windows (40-step buckets), never individual noisy mini-batches.

3. **Batch-Level vs. Prompt-Level `filter_groups` Interaction With Soft Overlong Shaping:**
   - *What happened:* `M2` logged `cum_silent_group_rate = 40.62%` (per-prompt math accuracy), yet `filtered_silent_groups` was only `1` across `120` generation batches!
   - *Root cause:* Two compounding effects: (a) `DAPOFilterGRPOTrainer` checked `adv.abs().max() < 1e-8` across an entire 4-prompt batch ($p^4 \approx 2.7\%$) instead of filtering per prompt as in `verl-recipe/dapo`; (b) adding `dapo_overlong_reward` created non-zero combined-reward variance (`frac_reward_zero_std` fell from `40.6%` to `15–33%`) inside math-silent groups whenever one rollout exceeded `768` tokens.
   - *Next-session action:* Keep `M2`'s exact code documented transparently for `Run 07`, and upgrade `DAPOFilterGRPOTrainer` to prompt-level math-accuracy `filter_groups` (clearly tagged) before multi-seed DAPO sweeps (`Run 24–26`).

4. **Soft Overlong Shaping + Truncated Masking Deliver Measurable Length Discipline:**
   - Even without active prompt resampling, DAPO's soft overlong shaping (`-0.09` to `-0.14` mean penalty) + truncated-completion masking + token-level normalization cut `60k` training tokens (`930k` vs. `990k`), shortened responses on **11 / 11** evaluation benchmarks, halved `AIME24` truncation (`43.3% → 23.3%`), achieved `0.0%` truncation on both `GSM8K` and `GSM-Plus`, and lifted `MATH-500 Maj@8` to `78.1%` (`+9.4 pp` above `M1`).

5. **Reproducible Negative Finding Across Both RLVR Algorithms (`polynomial_multiplication`):**
   - Both `Dr. GRPO` (`M1`) and `DAPO` (`M2`) dropped identically **`-13.6 pp`** (`22.7% → 9.1%`) on held-out `polynomial_multiplication` and `-4.5 pp` on `gcd`, while both hit `100%` on `lcm` and improved `+9–14 pp` on `polynomial_equations`. Pure-text RLVR on `Mix-Train` does not spontaneously invent reliable symbolic algebra expansion — setting up a crisp causal test for Track 3 (`TIR-Dr. GRPO` with Python/SymPy)!
