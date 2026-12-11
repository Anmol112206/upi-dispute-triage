"""Deterministic evidence grounding verifier (0-token, <1ms)."""

from __future__ import annotations

import re
import unicodedata

_PUNCT_OR_SPACE_RE = re.compile(r"[^\w]+", flags=re.UNICODE)


def normalize_for_grounding(text: str) -> str:
    """Normalize Unicode, casing, punctuation, and whitespace for substring grounding."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    # Replace punctuation and whitespace runs with a single ASCII space
    cleaned = _PUNCT_OR_SPACE_RE.sub(" ", normalized)
    return " ".join(cleaned.split())


def verify_evidence_quote(source_text: str, evidence_quote: str | None) -> bool:
    """Return True if evidence_quote is None or appears verbatim (normalized) in source_text."""
    if evidence_quote is None:
        return True
    if not evidence_quote.strip():
        return False

    norm_quote = normalize_for_grounding(evidence_quote)
    if not norm_quote:
        return False

    norm_source = normalize_for_grounding(source_text)
    return norm_quote in norm_source
