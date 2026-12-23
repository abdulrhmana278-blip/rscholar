"""Anti-hallucination guards.

The single most important rule of this system: nothing enters the report
unless it can be traced back to retrieved material. These helpers answer three
questions:

1. Is this quote really present in the source document? (full verbatim check -
   no prefix tolerance: a quote that matches for its first 80 characters and
   then diverges is fabricated, not "truncated")
2. Does this citation marker point to a source we actually retrieved? (and
   where exactly does the broken marker sit, so the audit can say)
3. Does this numeric claim appear in the text that is allowed to support it?

Number extraction and provenance live in :mod:`rscholar.numbers`; this module
keeps the stable guard API the agents already call.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Set, Tuple

from .numbers import (
    NUMBER_PATTERN,
    ORIGIN_UNSUPPORTED,
    NumberAuditor,
    numeric_claims as _numeric_claims,
)

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
ALEF_VARIANTS = "\u0622\u0623\u0625\u0671\u0672\u0673"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

# The schemes this system issues. Anything else that looks like a citation
# marker is not ignored: a whitelist is how a whole other scheme ([C9], [R2],
# [12]) passes through a guard that only looks for the shapes it knows.
KNOWN_PREFIXES = ("S", "E")
CITATION_MARKER = re.compile(r"\[((?:S|E)\d+)\]")
ANY_MARKER = re.compile(r"\[([A-Za-z]+)(\d+)\]")
# Kept for callers that only need "does this text carry a number at all".
NUMBER_IN_TEXT = NUMBER_PATTERN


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


def quote_match(quote: str, corpus: str) -> Dict[str, object]:
    """How well a quote matches the corpus, in a form the audit can report.

    ``quality`` is ``exact`` only when the whole normalised quote occurs in the
    normalised corpus. Otherwise the longest matching prefix is measured, so a
    reviewer sees "matched the first 95 of 210 characters at offset 1234"
    instead of a silent pass.
    """
    needle = normalize_for_match(quote)
    haystack = normalize_for_match(corpus)
    if not needle or not haystack:
        return {"quality": "none", "matched_chars": 0, "length": len(needle),
                "offset": -1, "reason": "empty quote or empty source"}
    offset = haystack.find(needle)
    if offset >= 0:
        return {"quality": "exact", "matched_chars": len(needle), "length": len(needle),
                "offset": offset, "reason": ""}
    low, high, best = 0, len(needle) - 1, 0
    while low <= high:
        middle = (low + high) // 2
        if middle and haystack.find(needle[:middle]) >= 0:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    prefix_offset = haystack.find(needle[:best]) if best else -1
    return {"quality": "none", "matched_chars": best, "length": len(needle),
            "offset": prefix_offset,
            "reason": "quote diverges from the source text" if best else "quote absent from the source text"}


def quote_match_quality(quote: str, corpus: str) -> str:
    """``exact`` when the whole quote is verbatim in the corpus, else ``none``."""
    return str(quote_match(quote, corpus)["quality"])


def quote_is_verbatim(quote: str, corpus: str) -> bool:
    """True only when the complete quote appears (after normalisation) in the corpus."""
    return quote_match_quality(quote, corpus) == "exact"


def citation_markers(text: str) -> Set[str]:
    return {m.group(1).upper() for m in CITATION_MARKER.finditer(text or "")}


def unknown_marker_report(text: str) -> List[Dict[str, object]]:
    """Every marker written in a scheme this system never issues.

    A marker like ``[C9]`` used to be invisible to the guard: the regex only
    matched ``[S#]`` and ``[E#]``, so an invented scheme resolved to nothing and
    was reported as nothing. It is counted, located, and removed instead.
    """
    text = text or ""
    found: List[Dict[str, object]] = []
    for match in ANY_MARKER.finditer(text):
        prefix = match.group(1).upper()
        if prefix in KNOWN_PREFIXES:
            continue
        line = text.count("\n", 0, match.start()) + 1
        line_start = text.rfind("\n", 0, match.start()) + 1
        found.append({
            "marker": match.group(0)[1:-1],
            "scheme": prefix,
            "line": line,
            "column": match.start() - line_start + 1,
            "offset": match.start(),
            "end": match.end(),
        })
    return found


def unknown_marker_counts(text: str) -> Dict[str, int]:
    """How many markers of each unknown scheme the text carries."""
    counts: Dict[str, int] = {}
    for entry in unknown_marker_report(text):
        scheme = str(entry["scheme"])
        counts[scheme] = counts.get(scheme, 0) + 1
    return counts


def marker_report(text: str, known_ids: Iterable[str]) -> List[Dict[str, object]]:
    """Every marker that does not resolve, with the line and offset it sits at."""
    known = {str(sid).upper() for sid in known_ids}
    text = text or ""
    report: List[Dict[str, object]] = []
    for match in CITATION_MARKER.finditer(text):
        marker = match.group(1).upper()
        if marker in known:
            continue
        line = text.count("\n", 0, match.start()) + 1
        line_start = text.rfind("\n", 0, match.start()) + 1
        report.append({
            "marker": marker,
            "line": line,
            "column": match.start() - line_start + 1,
            "offset": match.start(),
            "end": match.end(),
        })
    return report


def fabricated_markers(text: str, known_source_ids: Iterable[str]) -> List[str]:
    """Citation markers that point to unknown sources, in any scheme.

    A draft that cites ``[C9]`` is as broken as one that cites ``[S99]``: the
    marker does not resolve, whichever prefix the author invented.
    """
    markers = {entry["marker"] for entry in marker_report(text, known_source_ids)}
    markers |= {entry["marker"] for entry in unknown_marker_report(text)}
    return sorted(markers)


def numeric_claims(text: str) -> List[str]:
    """The numeric claims in a text, as written."""
    return [claim.raw for claim in _numeric_claims(text or "")]


def unsupported_numeric_claims(text: str, corpus: str) -> List[Dict[str, str]]:
    """Numbers in the narrative that no retrieved text supports.

    Used for user drafts and for model output, where the only available support
    is the retrieved corpus as a whole. Report level checks that know which
    evidence a sentence cites use :class:`rscholar.numbers.NumberAuditor`
    directly, so a number can be tied to the evidence that carries it.
    """
    auditor = NumberAuditor(corpus={"corpus": corpus or ""})
    missing: List[Dict[str, str]] = []
    for claim in auditor.audit(text or ""):
        if claim.origin != ORIGIN_UNSUPPORTED:
            continue
        missing.append({
            "claim": claim.raw,
            "normalized": normalize_for_match(claim.raw),
            "canonical": claim.canonical,
            "kind": claim.kind,
            "origin": claim.origin,
        })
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
