"""Global context: Symbolic mathematical answer extraction and equivalence verification.

Local explanation: Directly follows huggingface/open-r1/src/open_r1/rewards.py using
huggingface/Math-Verify (LatexExtractionConfig + NormalizationConfig + ExprExtractionConfig)
with two critical safety hardening guards:
1. Final-\\boxed{} extraction prevents multi-box shotgun reward hacking (taking only the
   last balanced \\boxed{...} block rather than scanning all boxes for any hit).
2. Clean exception and unparseable-gold handling returning None (skipped natively by TRL).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import sympy as sp
from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify


@dataclass(frozen=True)
class GradeResult:
    """Structured symbolic verification outcome for a single completion."""

    extracted: str | None
    has_box: bool
    box_count: int
    is_correct: bool | None  # None iff gold solution could not be parsed (skip in RL).
    parse_error: str | None = None


def extract_all_boxed(text: str) -> list[str]:
    """Extract all balanced \\boxed{...} or \\fbox{...} contents in order of appearance.

    Local explanation: Uses a brace-depth counter instead of naive regex so nested LaTeX
    fractions like \\boxed{\\frac{3}{4}} parse completely without premature cutoff.
    """
    results: list[str] = []
    idx = 0
    pattern = re.compile(r"\\(?:boxed|fbox)\s*\{")
    while True:
        match = pattern.search(text, idx)
        if not match:
            break
        start = match.end()
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[start : pos - 1].strip())
            idx = pos
        else:
            break
    return results


def extract_gsm8k_gold(answer_text: str) -> str:
    """Extract canonical numeric ground truth after GSM8K's '#### ' delimiter."""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip().replace(",", "")
    return answer_text.strip()


def extract_final_answer_text(completion: str, allow_fallback: bool = True) -> tuple[str | None, bool, int]:
    """Return (extracted_text, has_box, box_count) strictly favoring the final \\boxed{}.

    Anti-reward-hacking rule: If a model emits multiple \\boxed{...} expressions, only the
    LAST balanced box is extracted—never earlier guesses.
    """
    boxes = extract_all_boxed(completion)
    if boxes:
        return boxes[-1], True, len(boxes)

    # Check explicit <answer>...</answer> tag (used in Run 17 R1 template ablation).
    ans_matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", completion, flags=re.DOTALL)
    if ans_matches:
        inner = ans_matches[-1].strip()
        inner_boxes = extract_all_boxed(inner)
        if inner_boxes:
            return inner_boxes[-1], True, len(inner_boxes)
        return inner, False, 0

    if not allow_fallback:
        return None, False, 0

    # Check GSM8K-style '#### <num>' fallback if present.
    if "####" in completion:
        return completion.split("####")[-1].strip(), False, 0

    # Lenient evaluation-only fallback (NEVER enabled when require_box=True during RLVR):
    # Matches Qwen2.5-Math/evaluation/parser.py & lm-evaluation-harness flexible-extract so
    # untrained base models that solve a problem in clean prose ("Therefore, Nadia packed a
    # total of 171 glass vials." or "... is 80 crackers.") are not falsely scored 0 solely
    # for omitting \boxed{} (caught during Red-Team Audit #3).
    num_or_frac_re = re.compile(
        r"(?:-?\\frac\{[^{}]+\}\{[^{}]+\}|-?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:/\d+)?|-?\$?\d+(?:\.\d+)?(?:/\d+)?)"
    )

    def _strip_prose_units(raw_cand: str) -> str:
        c = raw_cand.strip().strip("$").strip()
        # Keep pure symbolic/LaTeX expressions intact (strip LaTeX commands before testing for English words).
        if re.search(r"\\(?:sqrt|pi|infty|cdot|times)|[\^]", c):
            return c
        non_latex = re.sub(r"\\[A-Za-z]+", "", c)
        # Strip trailing English words/units after a numeric/fraction answer ("80 crackers" -> "80").
        # Reject pure-English non-math phrases ("already in its simplest form") so fallback keeps scanning.
        if re.search(r"[A-Za-z]{2,}", non_latex):
            found = num_or_frac_re.findall(c)
            if not found:
                return ""
            # For "-\frac{1885}{3} or -628\frac{1}{3}", prefer the first clean fraction; else last number.
            if " or " in non_latex.lower():
                return found[0].lstrip("$").replace(",", "")
            return found[-1].lstrip("$").replace(",", "")
        return c

    tail_patterns = (
        r"(?:final answer|answer|result|value|gcd|lcm|sum|product|total)\s+(?:of\s+[^.\n]{0,40}?\s+)?(?:is|=|:)\s*([^\n.,;!?]+)",
        r"(?:therefore|thus|hence|so),?[^.\n]{0,60}?\s(?:is|=)\s*([^\n.,;!?]+)",
    )
    for pat in tail_patterns:
        matches = re.findall(pat, completion, flags=re.IGNORECASE)
        if matches:
            cand = _strip_prose_units(matches[-1])
            if cand and len(cand) <= 80:
                return cand, False, 0

    # Final-line numeric/fraction fallback for unboxed prose conclusions without "is/="
    # (e.g., "Therefore, Nadia packed a total of 171 glass vials.").
    lines = [ln.strip() for ln in completion.strip().splitlines() if ln.strip()]
    for tail_line in reversed(lines[-2:]):
        found = num_or_frac_re.findall(tail_line)
        if found:
            cand = found[-1].lstrip("$").replace(",", "")
            if cand and len(cand) <= 80:
                return cand, False, 0

    return None, False, 0


def _latex_config() -> LatexExtractionConfig:
    """Build exact open-r1 NormalizationConfig + LatexExtractionConfig (rewards.py L48-64)."""
    return LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            nits=False,
            malformed_operators=False,
            basic_latex=True,
            boxed="all",
            units=True,
        ),
        boxed_match_priority=0,
        try_extract_without_anchor=True,
    )


def _normalize_unicode_math(text: str) -> str:
    """Replace Unicode arithmetic operators (e.g., reasoning-gym '×', '−') with ASCII/LaTeX equivalents."""
    return (
        text.replace("×", "*")
        .replace("·", "*")
        .replace("−", "-")
        .replace("÷", "/")
        .strip()
    )


def _parse_math_string(expr_text: str) -> list:
    """Parse a clean candidate math string using math-verify (LaTeX + plain expr configs).

    Local explanation: On POSIX (WSL2 Linux), math-verify enforces `parsing_timeout=3`
    via fast SIGALRM signals. On Windows (`os.name == 'nt'`), math-verify's timeout spawns
    a child process that fails under piped handles (`WinError 6`), so we disable internal
    spawn timeouts on Windows and guard against pathological lengths upfront.
    """
    cleaned = _normalize_unicode_math(expr_text)
    if len(cleaned) > 2000:
        return []
    timeout = 3 if os.name == "posix" else None
    boxed_candidate = cleaned if "\\boxed" in cleaned else f"\\boxed{{{cleaned}}}"
    parsed = parse(
        boxed_candidate,
        extraction_config=[_latex_config(), ExprExtractionConfig()],
        extraction_mode="first_match",
        parsing_timeout=timeout,
    )
    if parsed:
        return parsed
    return parse(
        cleaned,
        extraction_config=[ExprExtractionConfig()],
        extraction_mode="first_match",
        parsing_timeout=timeout,
    )


def _sympy_fallback_equal(gold_str: str, pred_str: str) -> bool:
    """Conservative SymPy equivalence fallback when math-verify returns False on clean exprs."""
    try:
        g_clean = _normalize_unicode_math(gold_str).replace(",", "").replace("$", "").replace("^", "**").strip()
        p_clean = _normalize_unicode_math(pred_str).replace(",", "").replace("$", "").replace("^", "**").strip()
        if g_clean == p_clean:
            return True
        g_expr = sp.sympify(g_clean)
        p_expr = sp.sympify(p_clean)
        diff = sp.simplify(g_expr - p_expr)
        if diff == 0:
            return True
        return bool(abs(complex(sp.N(diff))) < 1e-7)
    except Exception:
        return False


def grade_math_completion(
    completion: str,
    gold_solution: str,
    require_box: bool = False,
) -> GradeResult:
    """Verify whether `completion`'s final mathematical answer equals `gold_solution`.

    Local explanation:
    1. Extracts gold answer (supports raw numbers, \\boxed{}, or GSM8K '#### ').
    2. Extracts strictly the LAST \\boxed{...} from completion (blocking multi-box hacking).
    3. Grades symbolic equivalence with huggingface/Math-Verify + SymPy fallback.
    """
    gold_clean = extract_gsm8k_gold(gold_solution)
    gold_boxes = extract_all_boxed(gold_clean)
    gold_target = gold_boxes[-1] if gold_boxes else gold_clean

    # Handle explicitly unsolvable items (e.g., GSM-Plus critical_thinking labeled 'None').
    if gold_target.strip().lower() in {"none", "unsolvable", ""}:
        return GradeResult(
            extracted=None,
            has_box=bool(extract_all_boxed(completion)),
            box_count=len(extract_all_boxed(completion)),
            is_correct=None,
            parse_error="unparseable_or_non_numeric_gold",
        )

    extracted, has_box, box_count = extract_final_answer_text(
        completion, allow_fallback=not require_box
    )
    if extracted is None or extracted == "":
        return GradeResult(extracted=extracted, has_box=has_box, box_count=box_count, is_correct=False)

    try:
        gold_parsed = _parse_math_string(gold_target)
        if not gold_parsed:
            return GradeResult(
                extracted=extracted,
                has_box=has_box,
                box_count=box_count,
                is_correct=None,
                parse_error=f"gold_parse_failed:{gold_target}",
            )
        pred_parsed = _parse_math_string(extracted)
        verify_timeout = 3 if os.name == "posix" else None
        if pred_parsed and verify(gold_parsed, pred_parsed, timeout_seconds=verify_timeout):
            return GradeResult(extracted=extracted, has_box=has_box, box_count=box_count, is_correct=True)
        # Fallback handles plain simplified fractions/decimals when LaTeX wrappers differ.
        if _sympy_fallback_equal(gold_target, extracted):
            return GradeResult(extracted=extracted, has_box=has_box, box_count=box_count, is_correct=True)
        return GradeResult(extracted=extracted, has_box=has_box, box_count=box_count, is_correct=False)
    except Exception as exc:
        return GradeResult(
            extracted=extracted,
            has_box=has_box,
            box_count=box_count,
            is_correct=False,
            parse_error=str(exc),
        )
