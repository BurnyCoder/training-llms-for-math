"""Unit tests verifying 8-gram, 13-gram, and exact-hash decontamination."""

from math_rlvr.data.leakage import audit_and_decontaminate, normalize_string, word_ngrams


def test_decontamination_catches_exact_and_8gram_leaks():
    eval_q = "Alice buys 12 red apples and 8 green apples at the farmer market on Sunday morning."
    train_rows = [
        "Bob drives 60 miles per hour for 3 hours to reach the city.",  # clean
        "  ALICE buys 12 red apples and 8 green apples at the farmer market on Sunday morning. ",  # exact
        "Suppose Alice buys 12 red apples and 8 green apples at a different store.",  # 8-gram overlap
    ]
    kept, audit = audit_and_decontaminate(train_rows, {"eval_bench": [eval_q]}, train_source="unit_train")
    assert kept == [0]
    assert audit.removed_exact_hash == 1
    assert audit.removed_8gram == 2
    assert audit.kept_train_rows == 1


def test_normalize_and_ngrams():
    assert normalize_string("  Hello   WORLD \n ") == "hello world"
    assert word_ngrams("a b c d", 3) == ["a b c", "b c d"]
    assert word_ngrams("short text", 8) == []
