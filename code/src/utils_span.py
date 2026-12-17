"""Corrected changed-line span extraction.

The original `utils.find_change_token_span` picks `added if added else deleted`
and applies that one span to BOTH versions of the function. `added` indexes
into `func_src_after`, so on `func_src_before` it addresses arbitrary text;
when the resulting char range fails to resolve onto tokens, the
`if n <= m: n = m + 1` guard silently yields a ONE-TOKEN span. Both effects are
strongest for memory-safety CWEs, whose fixes are typically pure insertions
(so `deleted` is empty and the vulnerable side has no changed region at all).

Here the side is explicit: `added` for the secure text, `deleted` for the
vulnerable text. `ok=False` is returned when that side genuinely has no changed
region, so the caller can decide rather than silently degenerating.
"""
from typing import Dict, Tuple


def changed_char_range(line_changes: Dict, side: str):
    """(start, end, ok) in CODE-relative chars for `side` in {'secure','vulnerable'}."""
    lc = line_changes or {}
    key = "added" if side == "secure" else "deleted"
    spans = lc.get(key) or []
    if not spans:
        return None, None, False
    return (min(s["char_start"] for s in spans),
            max(s["char_end"] for s in spans), True)


def char_to_token(offsets, lo_char: int, hi_char: int, n_tok: int) -> Tuple[int, int]:
    m = next((i for i, (a, b) in enumerate(offsets) if b > lo_char), None)
    n = next((i for i, (a, b) in enumerate(offsets) if a >= hi_char), None)
    if m is None:
        m = max(0, n_tok - 1)
    if n is None:
        n = n_tok
    if n <= m:
        n = min(n_tok, m + 1)
    return m, n


def code_token_range(enc_offsets, full_text: str, code: str, n_tok: int):
    """Token range covering the whole code block inside the prompt."""
    s = full_text.rfind(code)
    if s < 0:
        return 0, n_tok
    return char_to_token(enc_offsets, s, s + len(code), n_tok)


def span_token_range(enc_offsets, full_text: str, code: str,
                     line_changes: Dict, side: str, n_tok: int):
    """Token range of the changed region for `side`. Falls back to the whole
    code block (flagged) when that side has no changed region."""
    s = full_text.rfind(code)
    if s < 0:
        return (max(0, n_tok - 1), n_tok), False
    lo, hi, ok = changed_char_range(line_changes, side)
    if not ok:
        return code_token_range(enc_offsets, full_text, code, n_tok), False
    lo, hi = s + lo, s + hi
    if hi > s + len(code) or lo < s:          # offsets don't fit this version
        return code_token_range(enc_offsets, full_text, code, n_tok), False
    return char_to_token(enc_offsets, lo, hi, n_tok), True


def legacy_span(tokenizer, full_text: str, code: str, line_changes: Dict):
    """Exactly what the shipped pipeline does, kept for the ablation."""
    from utils import find_change_token_span
    return find_change_token_span(tokenizer, full_text, code, line_changes)
