"""Canonical words, normalization, extraction checks and prompt relation text."""

from __future__ import annotations

import re
import unicodedata

# A word is a run of alphanumerics, optionally containing internal hyphens or
# apostrophes ("breast-like", "day's").  Leading/trailing punctuation is not
# part of the token.
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'\u2019][A-Za-z0-9]+)*")


_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_REPEAT_PUNCT_RE = re.compile(r"([,.;:!?])(?:\s*[,.;:!?])+")


def tokens(text: str) -> list[str]:
    """Canonical word tokenisation (identical for score and contract checks)."""
    return TOKEN_RE.findall(text)


def norm_word(word: str) -> str:
    """NFKC + casefold + curly-quote folding; used for every comparison."""
    return unicodedata.normalize("NFKC", word).casefold().replace("\u2019", "'")




def multiset_retained(original: str, after: str) -> float:
    """``sum_w min(count_orig(w), count_after(w)) / len(orig)`` over ``tokens``.

    This is the contract quantity, evaluated on **counts**, not on set
    membership: deleting one of two identical words must lower the score.
    """
    orig = [norm_word(w) for w in tokens(original)]
    new = [norm_word(w) for w in tokens(after)]
    if not orig:
        return 0.0
    counts: dict[str, int] = {}
    for w in new:
        counts[w] = counts.get(w, 0) + 1
    kept = 0
    for w in orig:
        if counts.get(w, 0) > 0:
            counts[w] -= 1
            kept += 1
    return kept / len(orig)


def is_subsequence(original: str, after: str) -> bool:
    """True iff ``after``'s word sequence is a subsequence of ``original``'s.

    The compressor only ever deletes whole units, so this must always hold.
    It is the machine-checkable form of the paper's "no invented token" lemma.
    """
    hay = [norm_word(w) for w in tokens(original)]
    needle = [norm_word(w) for w in tokens(after)]
    it = iter(hay)
    return all(any(w == h for h in it) for w in needle)




_RELATION_QUESTION_RE = re.compile(
    r"^\s*does\s+the\s+image\s+show\s+(?:the\s+)?(.+?)\s*\??\s*$",
    re.IGNORECASE)


def relation_statement(text: str) -> str:
    """Turn a relation text into the statement form used in generation prompts.

    63.5% of the released relation texts are themselves judging questions
    ("Does the image show the soju served alongside ...").  A generation prompt
    must state the relation instead of asking it.  Already-stated relations are
    only repaired for whitespace/capitalisation/trailing period, so their token
    sequence is unchanged.  Empty input maps to ``''`` (caller skips it).
    """
    value = _WS_RE.sub(" ", text or "").strip()
    if not value:
        return ""
    match = _RELATION_QUESTION_RE.match(value)
    if match:
        value = match.group(1).strip()
    if not value:
        return ""
    out = value[0].upper() + value[1:]
    if out[-1] in "!?":
        out = out[:-1] + "."
    elif not out.endswith("."):
        out += "."
    return out


def tidy(text: str) -> str:
    """Whitespace/punctuation repair that never introduces a word.

    Only whitespace, capitalisation of the first letter and trailing period are
    touched, so the token sequence of the result is unchanged.
    """
    out = _WS_RE.sub(" ", text).strip()
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _REPEAT_PUNCT_RE.sub(r"\1", out)
    out = out.strip(" ,;:")
    if not out:
        return ""
    if out[0].islower():
        out = out[0].upper() + out[1:]
    if out[-1] not in ".!?":
        out += "."
    return out
