"""Anti-hallucination guards.

The single most important rule of this system: nothing enters the report
unless it can be traced back to retrieved material. These helpers answer three
questions:

1. Is this quote really present in the source document? (verbatim check)
2. Does this citation marker point to a source we actually retrieved?
3. Does this numeric claim appear anywhere in the retrieved corpus?
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Set, Tuple

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
ALEF_VARIANTS = "\u0622\u0623\u0625\u0671\u0672\u0673"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

CITATION_MARKER = re.compile(r"\[((?:S|E)\d+)\]")
NUMBER_IN_TEXT = re.compile(r"(?:\d+(?:\.\d+)?\s?%|\bn\s*=\s*\d+|\bp\s*<\s*0?\.\d+|\b\d{2,}\b)")


def normalize_for_match(text: str) -> str:
    """Aggressive normalisation used only for matching, never for output."""
    text = unicodedata.normalize("NFKC", text or "")
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    for digit in ARABIC_DIGITS + PERSIAN_DIGITS:
        text = text.replace(digit, str(ARABIC_DIGITS.index(digit) if digit in ARABIC_DIGITS
                                       else PERSIAN_DIGITS.index(digit)))
    text = text.translate(str.maketrans({ord(c): "\u0627" for c in ALEF_VARIANTS}))
    text = re.sub(r"[^\w\s\u0600-\u06FF.,;:()\[\]%\-/&+]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def quote_is_verbatim(quote: str, corpus: str) -> bool:
    """True when the quote appears (after normalisation) inside the corpus."""
    needle = normalize_for_match(quote)
    haystack = normalize_for_match(corpus)
    if not needle or not haystack:
        return False
    if needle in haystack:
        return True
    # tolerate a truncated tail: the first 80 normalised characters must match
    probe = needle[:80]
    return len(probe) >= 40 and probe in haystack


def citation_markers(text: str) -> Set[str]:
    return {m.group(1).upper() for m in CITATION_MARKER.finditer(text or "")}


def fabricated_markers(text: str, known_source_ids: Iterable[str]) -> List[str]:
    """Citation markers in the text that point to unknown sources."""
    known = {sid.upper() for sid in known_source_ids}
    return sorted(marker for marker in citation_markers(text) if marker not in known)


def numeric_claims(text: str) -> List[str]:
    return [m.group(0).strip() for m in NUMBER_IN_TEXT.finditer(text or "")]


def unsupported_numeric_claims(text: str, corpus: str) -> List[Dict[str, str]]:
    """Numbers that appear in the narrative but nowhere in the retrieved corpus."""
    haystack = normalize_for_match(corpus)
    missing: List[Dict[str, str]] = []
    for claim in numeric_claims(text):
        token = normalize_for_match(claim)
        if not token:
            continue
        if token in haystack:
            continue
        bare = re.sub(r"[^\w.]", "", token)
        if bare and bare in haystack:
            continue
        missing.append({"claim": claim, "normalized": token})
    return missing


def cited_sentences(text: str) -> List[Tuple[str, str]]:
    """Split text into sentences keeping the citation marker attached to each."""
    sentences = re.split(r"(?<=[.!?؟。])\s+", text or "")
    out = []
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence:
            out.append((sentence, ", ".join(sorted(citation_markers(sentence)))))
    return out


def sentences_without_citation(text: str) -> List[str]:
    """Sentences that look like evidence claims but carry no source marker."""
    out = []
    for sentence, markers in cited_sentences(text):
        if markers:
            continue
        if len(sentence) < 60:
            continue
        if not NUMBER_IN_TEXT.search(sentence):
            continue
        out.append(sentence)
    return out
