"""Global context: Data subpackage exporting schemas, templates, procedural generators, loaders, and decontamination."""

from math_rlvr.data.leakage import (
    LeakageAuditResult,
    audit_and_decontaminate,
    normalize_string,
    word_ngrams,
)
from math_rlvr.data.templates import format_prompt

__all__ = [
    "LeakageAuditResult",
    "audit_and_decontaminate",
    "format_prompt",
    "normalize_string",
    "word_ngrams",
]
