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
    assert "\\boxed{}" in qm and "Solution:\n" in qm

    r1 = format_prompt(q, "r1")
    assert "<think>" in r1 and "<answer>" in r1

    tir = format_prompt(q, "tir_base_0309")
    assert "integrate natural language reasoning with programs" in tir

    q3_off = format_prompt(q, "qwen3_nothink")
    q3_on = format_prompt(q, "qwen3_think")
    assert "<think>\n\n</think>" in q3_off
    assert "<think>\n\n</think>" not in q3_on


def test_track1_matched_rollout_budget_parity():
    # Every Track 1 comparison run must consume the exact same 1,920 rollout budget (Red-Team Finding 2).
    for run_id in (
        "M1-DRGRPO-QWEN25M-S42",
        "M2-DAPO-QWEN25M-S42",
        "C1-RAND05-QWEN25M-S42",
        "C2-FORMAT-QWEN25M-S42",
        "B1-GRPO-QWEN25M-S42",
        "B2-RFT-QWEN25M-S42",
        "A1-CLIPOFF-RAND05-QWEN25M",
    ):
        cfg = get_run_config(run_id)
        assert cfg.max_total_rollouts == 1920
        if cfg.paradigm == "rlvr":
            gen_bsz = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
            expected_rollouts = (cfg.max_steps // cfg.num_iterations) * gen_bsz
            assert expected_rollouts == 1920, f"{run_id}: expected 1920 rollouts, got {expected_rollouts}"
