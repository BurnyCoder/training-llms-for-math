"""Global context: Canonical mathematical prompt templates verified against upstream repos.

Local explanation: Centralizes prompt formatting so training and evaluation use identical
templates. Directly reproduces `apply_qwen_math_template` and `apply_r1_template` from
sail-sg/understand-r1-zero (Liu et al., arXiv:2503.20783) and `tir_base_0309` from
GAIR-NLP/ToRL (Li et al., arXiv:2503.23383), plus Qwen3 thinking-mode controls.
"""

from __future__ import annotations

from typing import Any

# Canonical system instruction shared across non-Qwen-Math instruct templates.
DEFAULT_MATH_SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def apply_qwen_math_template(question: str) -> str:
    """Verified base-model math prompt for Qwen/Qwen2.5-Math-1.5B (no untrained ChatML tokens).

    Local explanation: Empirical smoke testing (SMOKE-00) confirmed that Qwen2.5-Math-1.5B
    is a non-ChatML base model whose <|im_start|>/<|im_end|> special tokens are untrained
    and trigger repetition collapse, whereas plain `Question: ... Solution:\\n` elicits clean
    step-by-step CoT ending in \\boxed{} (consistent with Liu et al., arXiv:2503.20783 Finding 2/4).
    """
    return (
        f"Question: {question}\n"
        "Please reason step by step, and put your final answer within \\boxed{}.\n"
        "Solution:\n"
    )


def apply_qwen_chatml_template(question: str) -> str:
    """ChatML template from sail-sg/understand-r1-zero (for ChatML/Instruct Qwen models)."""
    return (
        "<|im_start|>system\n"
        "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
        "<|im_start|>user\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def apply_r1_template(question: str) -> str:
    """Exact R1-Zero template from sail-sg/understand-r1-zero/train_zero_math.py L53-59.

    Used strictly for Run 17 (A2-TEMPLATE-R1) causal ablation isolating Liu et al.'s
    template-destruction confounder on Qwen2.5-Math-1.5B.
    """
    return (
        "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
        "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
        "The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, "
        "respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
        "User: "
        + question
        + "\nAssistant: <think>"
    )


def apply_tir_base_0309_template(question: str) -> str:
    """Exact TIR template from GAIR-NLP/ToRL/verl/utils/dataset/rl_dataset.py L33-34."""
    return (
        "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
        "User: Please integrate natural language reasoning with programs to solve the problem above, "
        "and put your final answer within \\boxed{}.\n"
        + question
        + "\nAssistant:\n"
    )


def apply_qwen3_template(question: str, enable_thinking: bool, tokenizer: Any | None = None) -> str:
    """Format a math question for Qwen3-1.7B with explicit enable_thinking control.

    Local explanation: If a HF tokenizer is passed, calls tokenizer.apply_chat_template
    with enable_thinking=<bool>. Otherwise renders the exact Qwen3 ChatML format
    (inserting empty <think></think> prefill when enable_thinking=False).
    """
    messages = [
        {"role": "system", "content": DEFAULT_MATH_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            pass
    # Deterministic fallback mirroring Qwen/Qwen3-1.7B tokenizer_config.json chat_template.
    base = (
        f"<|im_start|>system\n{DEFAULT_MATH_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return base if enable_thinking else base + "<think>\n\n</think>\n\n"


def apply_llama3_chat_template(question: str, tokenizer: Any | None = None) -> str:
    """Format a math question using Llama-3.2-1B-Instruct's native chat template."""
    messages = [
        {"role": "system", "content": DEFAULT_MATH_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{DEFAULT_MATH_SYSTEM_PROMPT}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{question}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def apply_scratch_digit_template(question: str) -> str:
    """Minimal structured delimiter prompt for Track 4 from-scratch 35M Transformer."""
    return f"Q: {question}\nA: "


def format_prompt(question: str, template: str, tokenizer: Any | None = None) -> str:
    """Dispatch helper formatting a raw math question using the requested canonical template."""
    if template == "qwen_math":
        return apply_qwen_math_template(question)
    if template == "r1":
        return apply_r1_template(question)
    if template == "tir_base_0309":
        return apply_tir_base_0309_template(question)
    if template == "qwen3_nothink":
        return apply_qwen3_template(question, enable_thinking=False, tokenizer=tokenizer)
    if template == "qwen3_think":
        return apply_qwen3_template(question, enable_thinking=True, tokenizer=tokenizer)
    if template == "llama3_chat":
        return apply_llama3_chat_template(question, tokenizer=tokenizer)
    if template == "scratch_digit":
        return apply_scratch_digit_template(question)
    raise ValueError(f"Unsupported template: {template}")
