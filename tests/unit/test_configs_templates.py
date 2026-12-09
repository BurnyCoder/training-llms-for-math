"""Unit tests verifying configs/runs.yaml registry completeness and prompt templates."""

from math_rlvr.config import get_run_config, load_run_registry
from math_rlvr.data.templates import format_prompt


def test_run_registry_has_all_38_sequential_runs():
    reg = load_run_registry()
    assert len(reg) == 38
    numbers = [cfg.run_number for cfg in reg.values()]
    assert numbers == list(range(38))


def test_preregistered_algorithm_hyperparameters():
    m1 = get_run_config("M1-DRGRPO-QWEN25M-S42")
    assert m1.loss_type == "dr_grpo"
    assert m1.scale_rewards == "none"
    assert m1.beta == 0.0
    assert m1.num_iterations == 2

    m2 = get_run_config("M2-DAPO-QWEN25M-S42")
    assert m2.loss_type == "dapo"
    assert m2.epsilon_high == 0.28
    assert m2.mask_truncated_completions is True
    assert m2.filter_groups is True

    c1 = get_run_config("C1-RAND05-QWEN25M-S42")
    a1 = get_run_config("A1-CLIPOFF-RAND05-QWEN25M")
    assert c1.reward_mode == "random0.5" and c1.num_iterations == 2
    assert a1.reward_mode == "random0.5" and a1.num_iterations == 1


def test_canonical_prompt_templates():
    q = "What is 2 + 2?"
    qm = format_prompt(q, "qwen_math")
    assert "\\boxed{}" in qm and "<|im_start|>assistant\n" in qm

    r1 = format_prompt(q, "r1")
    assert "<think>" in r1 and "<answer>" in r1

    tir = format_prompt(q, "tir_base_0309")
    assert "integrate natural language reasoning with programs" in tir

    q3_off = format_prompt(q, "qwen3_nothink")
    q3_on = format_prompt(q, "qwen3_think")
    assert "<think>\n\n</think>" in q3_off
    assert "<think>\n\n</think>" not in q3_on
