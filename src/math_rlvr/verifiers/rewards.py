"""Global context: Verifiable, spurious-control, and DAPO overlong reward functions for TRL.

Local explanation: Implements TRL GRPOTrainer-compatible reward callables matching:
- huggingface/open-r1 accuracy_reward (symbolic verification via math_grader)
- ruixin31/Spurious_Rewards random0.5 (isolated seeded RNG for bitwise reproducibility)
- ruixin31/Spurious_Rewards box_only_format (ignoring math correctness)
- verl-project/verl-recipe/dapo soft linear overlong penalty over [L_max - L_cache, L_max].
"""

from __future__ import annotations

import random
from typing import Any, Callable

from math_rlvr.verifiers.math_grader import extract_all_boxed, grade_math_completion


def _completion_to_text(completion: Any) -> str:
    """Normalize either raw string completions or TRL chat-message list completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


def make_verifiable_accuracy_reward(require_box: bool = True) -> Callable[..., list[float | None]]:
    """Build exact outcome accuracy reward (1.0 correct, 0.0 wrong, None unparseable gold)."""

    def verifiable_accuracy_reward(
        completions: list[Any], solution: list[str], **kwargs: Any
    ) -> list[float | None]:
        rewards: list[float | None] = []
        for comp, gold in zip(completions, solution, strict=True):
            text = _completion_to_text(comp)
            verdict = grade_math_completion(text, gold, require_box=require_box)
            if verdict.is_correct is None:
                rewards.append(None)
            else:
                rewards.append(1.0 if verdict.is_correct else 0.0)
        return rewards

    verifiable_accuracy_reward.__name__ = "verifiable_accuracy_reward"
    return verifiable_accuracy_reward


def make_spurious_random_reward(seed: int = 42, rate: float = 0.5) -> Callable[..., list[float]]:
    """Build deterministic Bernoulli(rate) spurious reward (ruixin31/Spurious_Rewards random0.5).

    Local explanation: Uses an isolated random.Random(seed) generator instead of Python's
    global RNG (Red-Team Review #1 Finding 6) so runs remain reproducible across restarts.
    """
    rng = random.Random(seed)

    def spurious_random_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        return [1.0 if rng.random() < rate else 0.0 for _ in completions]

    spurious_random_reward.__name__ = f"spurious_random_{rate}"
    return spurious_random_reward


def make_spurious_format_only_reward() -> Callable[..., list[float]]:
    """Build box_only_format spurious control (1.0 iff non-empty \\boxed{...} exists)."""

    def spurious_format_only_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        rewards: list[float] = []
        for comp in completions:
            boxes = extract_all_boxed(_completion_to_text(comp))
            rewards.append(1.0 if (boxes and len(boxes[-1].strip()) > 0) else 0.0)
        return rewards

    spurious_format_only_reward.__name__ = "spurious_format_only_reward"
    return spurious_format_only_reward


def dapo_soft_overlong_score(
    completion_length: int,
    max_completion_length: int,
    buffer_len: int = 256,
    penalty_factor: float = 1.0,
) -> float:
    """Exact DAPO soft overlong shaping (Yu et al., arXiv:2503.14476 Eq. 13).

    Returns 0.0 when length <= L_max - L_cache, linearly decays to -penalty_factor over
    (L_max - L_cache, L_max], and returns -penalty_factor when length >= L_max.
    """
    if buffer_len <= 0:
        return 0.0
    expected_len = max_completion_length - buffer_len
    exceed_len = completion_length - expected_len
    if exceed_len <= 0:
        return 0.0
    if exceed_len >= buffer_len:
        return -float(penalty_factor)
    return -float(penalty_factor) * (exceed_len / float(buffer_len))


def make_dapo_overlong_reward(
    tokenizer: Any,
    max_completion_length: int,
    buffer_len: int = 256,
    penalty_factor: float = 1.0,
) -> Callable[..., list[float]]:
    """Build TRL-compatible DAPO soft overlong length shaping reward."""

    def dapo_overlong_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        scores: list[float] = []
        for comp in completions:
            text = _completion_to_text(comp)
            tok_len = len(tokenizer.encode(text, add_special_tokens=False))
            scores.append(
                dapo_soft_overlong_score(
                    completion_length=tok_len,
                    max_completion_length=max_completion_length,
                    buffer_len=buffer_len,
                    penalty_factor=penalty_factor,
                )
            )
        return scores

    dapo_overlong_reward.__name__ = "dapo_overlong_reward"
    return dapo_overlong_reward


def build_reward_funcs(
    reward_mode: str,
    seed: int = 42,
    require_box: bool = True,
    tokenizer: Any | None = None,
    use_dapo_overlong: bool = False,
    max_completion_length: int = 1024,
    overlong_buffer_len: int = 256,
) -> list[Callable[..., list[float | None]]]:
    """Factory returning the exact list of reward callables for a given RunConfig."""
    if reward_mode == "true_math":
        funcs: list[Callable[..., Any]] = [make_verifiable_accuracy_reward(require_box=require_box)]
    elif reward_mode == "random0.5":
        funcs = [make_spurious_random_reward(seed=seed, rate=0.5)]
    elif reward_mode == "box_only_format":
        funcs = [make_spurious_format_only_reward()]
    else:
        raise ValueError(f"Unsupported reward_mode: {reward_mode}")

    if use_dapo_overlong and tokenizer is not None:
        funcs.append(
            make_dapo_overlong_reward(
                tokenizer=tokenizer,
                max_completion_length=max_completion_length,
                buffer_len=overlong_buffer_len,
            )
        )
    return funcs
