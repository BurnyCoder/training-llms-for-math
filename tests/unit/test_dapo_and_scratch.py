"""Unit tests for DAPO group-variance helper, LoRA safety list, and Track 4 scratch tokenizer/iGSM."""

from math_rlvr.trainers.common import ALL_LINEAR_LORA_MODULES
from math_rlvr.trainers.rlvr_trainer import has_nonzero_group_variance
from math_rlvr.trainers.scratch_transformer import DigitMathTokenizer, generate_igsm_dag_dataset
from math_rlvr.verifiers.math_grader import grade_math_completion


def test_lora_targets_exclude_lm_head_and_cover_attn_plus_mlp():
    assert "lm_head" not in ALL_LINEAR_LORA_MODULES
    for mod in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert mod in ALL_LINEAR_LORA_MODULES


def test_dapo_group_variance_detection():
    assert has_nonzero_group_variance([0.0, 0.0, 0.0, 0.0], group_size=4) is False
    assert has_nonzero_group_variance([1.0, 1.0, 1.0, 1.0], group_size=4) is False
    assert has_nonzero_group_variance([1.0, 0.0, 0.0, 0.0], group_size=4) is True


def test_scratch_digit_tokenizer_and_igsm_exactness():
    tok = DigitMathTokenizer()
    assert len(tok.digit_token_ids) == 10
    text = "Q: v0=12; v1=34; find v2.\nA: \\boxed{46}"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert tok.decode(ids, skip_special_tokens=True) == text

    items = generate_igsm_dag_dataset(size=20, seed=42, min_ops=2, max_ops=6)
    assert len(items) == 20
    for item in items:
        assert grade_math_completion(item.trace, item.ground_truth, require_box=True).is_correct is True
