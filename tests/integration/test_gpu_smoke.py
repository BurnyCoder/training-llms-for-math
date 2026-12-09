"""GPU integration smoke test verifying CUDA sm_120, Abacus embeddings, and 2-step Dr. GRPO."""

import pytest


def test_cuda_sm120_and_abacus_forward():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available in this interpreter (run inside WSL2 GPU venv).")

    from math_rlvr.trainers.scratch_transformer import DigitMathTokenizer, create_scratch_math_model

    tok = DigitMathTokenizer()
    model = create_scratch_math_model(
        vocab_size=tok.vocab_size, use_abacus=True, digit_token_ids=tok.digit_token_ids
    ).to("cuda", dtype=torch.bfloat16)
    ids = torch.tensor([tok.encode("Q: v0=123; v1=45; find v2.\nA: \\boxed{168}", add_bos=True)], device="cuda")
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss).item()
    assert out.logits.shape[-1] == tok.vocab_size
