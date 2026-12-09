"""Global context: Decontamination and leakage auditing across train and eval datasets.

Local explanation: Directly adopts the word-level 8-gram decontamination algorithm from
huggingface/open-r1/scripts/decontaminate.py (sourced from simplescaling/s1,
arXiv:2501.19393) and adds normalized exact-hash and 13-gram overlap diagnostics so every
training pool is provably disjoint from all Tier A, B, and C evaluation splits.
"""

from __future__ import annotations

import collections
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


def normalize_string(text: str) -> str:
    """Exact string normalizer from huggingface/open-r1/scripts/decontaminate.py L34-40."""
    # Lowercase and collapse arbitrary whitespace runs into single spaces.
    return " ".join(text.lower().strip().split())


def text_sha256(text: str) -> str:
    """Deterministic SHA-256 digest of a normalized problem string for exact-duplicate checks."""
    return hashlib.sha256(normalize_string(text).encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int) -> list[str]:
    """Generate sliding word-level n-grams (open-r1/scripts/decontaminate.py L43-46)."""
    words = normalize_string(text).split()
    if len(words) < n:
        return []
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def build_ngram_index(documents: Iterable[str], ngram_size: int = 8) -> dict[str, set[int]]:
    """Build an inverted index mapping each word n-gram to matching document indices."""
    lookup: dict[str, set[int]] = collections.defaultdict(set)
    for doc_id, doc in enumerate(documents):
        for gram in set(word_ngrams(doc, ngram_size)):
            lookup[gram].add(doc_id)
    return lookup


@dataclass
class LeakageAuditResult:
    """Structured audit summary written to results/audits/leakage_report.json."""

    train_source: str
    eval_sources: list[str]
    total_train_rows: int
    kept_train_rows: int
    removed_exact_hash: int
    removed_8gram: int
    flagged_13gram: int
    removed_indices: list[int]


def audit_and_decontaminate(
    train_texts: Sequence[str],
    eval_texts_by_source: dict[str, Sequence[str]],
    train_source: str = "train",
    ngram_size: int = 8,
) -> tuple[list[int], LeakageAuditResult]:
    """Identify and filter any training rows matching eval texts by exact hash or n-gram.

    Returns (kept_indices, LeakageAuditResult). Always filters on BOTH exact normalized
    hash and word-level `ngram_size` (default 8, matching open-r1/s1), while also recording
    13-gram hit counts for literature comparability.
    """
    all_eval_texts: list[str] = []
    for texts in eval_texts_by_source.values():
        all_eval_texts.extend(texts)

    # Pre-compute exact hashes, 8-gram index, and 13-gram index across all eval benchmarks.
    eval_hashes = {text_sha256(t) for t in all_eval_texts}
    eval_8grams = set(build_ngram_index(all_eval_texts, ngram_size=ngram_size).keys())
    eval_13grams = set(build_ngram_index(all_eval_texts, ngram_size=13).keys())

    kept_indices: list[int] = []
    removed_indices: list[int] = []
    removed_exact = 0
    removed_8g = 0
    flagged_13g = 0

    for idx, text in enumerate(train_texts):
        exact_hit = text_sha256(text) in eval_hashes
        grams_n = set(word_ngrams(text, ngram_size))
        gram_n_hit = bool(grams_n & eval_8grams)
        grams_13 = set(word_ngrams(text, 13))
        if grams_13 & eval_13grams:
            flagged_13g += 1

        if exact_hit or gram_n_hit:
            removed_indices.append(idx)
            if exact_hit:
                removed_exact += 1
            if gram_n_hit:
                removed_8g += 1
        else:
            kept_indices.append(idx)

    result = LeakageAuditResult(
        train_source=train_source,
        eval_sources=sorted(eval_texts_by_source.keys()),
        total_train_rows=len(train_texts),
        kept_train_rows=len(kept_indices),
        removed_exact_hash=removed_exact,
        removed_8gram=removed_8g,
        flagged_13gram=flagged_13g,
        removed_indices=removed_indices,
    )
    return kept_indices, result


def save_leakage_report(results: Sequence[LeakageAuditResult], output_path: Path) -> None:
    """Persist immutable leakage audit report JSON for reproducibility and red-team review."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"audits": [asdict(r) for r in results]}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
