"""Numeric claim extraction and provenance classification.

The previous guard asked one question - "does this number appear somewhere in
the corpus?" - with a pattern that missed most real numbers (``9.7``, ``1 in 5``,
``٩٫٢``), split thousands separators (``18,300`` became ``18`` and ``300``) and
read ``kappa = 0.76`` as ``76``. A number that is absent is not the only
failure mode either: a correct number attached to the wrong source is just as
misleading.

This module answers a stricter question: what is the *origin* of this number,
and is that origin allowed to support it?

Origins
-------
``evidence``     the number occurs in the quote of the evidence cited on the
                 same line (the strongest support a sentence can have)
``source_text``  the number occurs in the retrieved text of the source cited on
                 the same line (matrix cells, notes taken from a document)
``source_meta``  the number is part of the source metadata (year, DOI, volume)
``system``       the number is produced by the system itself (counts, caps,
                 confidences, audit totals)
``structure``    the number is a heading number, a timestamp or an identifier
``quoted``       the number occurs in text the report quotes on purpose: the
                 user's draft under review, or a rejected model fragment that
                 the guard appendix shows verbatim
``corpus``       the number occurs in the retrieved corpus but not in the cited
                 source: weaker support, reported but not marked
``unsupported``  none of the above holds: the number is marked in the text

Only ``unsupported`` is a violation, and the caller decides what to do with it
(this project marks the number and keeps the report, see ``integrity.py``).
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "ORIGIN_EVIDENCE",
    "ORIGIN_SOURCE_TEXT",
    "ORIGIN_SOURCE_META",
    "ORIGIN_SYSTEM",
    "ORIGIN_STRUCTURE",
    "ORIGIN_QUOTED",
    "ORIGIN_CORPUS",
    "ORIGIN_UNSUPPORTED",
    "GROUNDED_ORIGINS",
    "NumberClaim",
    "NumberAuditor",
    "NUMBER_PATTERN",
    "canonical_number",
    "numeric_claims",
    "numbers_in_text",
]

ORIGIN_EVIDENCE = "evidence"
ORIGIN_SOURCE_TEXT = "source_text"
ORIGIN_SOURCE_META = "source_meta"
ORIGIN_SYSTEM = "system"
ORIGIN_STRUCTURE = "structure"
ORIGIN_QUOTED = "quoted"
ORIGIN_CORPUS = "corpus"
ORIGIN_UNSUPPORTED = "unsupported"

GROUNDED_ORIGINS = (ORIGIN_EVIDENCE, ORIGIN_SOURCE_TEXT, ORIGIN_SOURCE_META,
                    ORIGIN_SYSTEM, ORIGIN_STRUCTURE, ORIGIN_QUOTED, ORIGIN_CORPUS)

ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
EASTERN_ARABIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
DECIMAL_SEPARATORS = ".\u066b"          # "." and the Arabic decimal separator
THOUSANDS_SEPARATORS = ",\u066c"        # "," and the Arabic thousands separator
PERCENT_SIGNS = "%٪\u066a"

_DIGIT_TRANSLATION = {ord(c): str(i) for i, c in enumerate(ARABIC_INDIC_DIGITS)}
_DIGIT_TRANSLATION.update({ord(c): str(i) for i, c in enumerate(EASTERN_ARABIC_DIGITS)})

# One pattern, four shapes, longest alternative first. ``\d`` already matches
# Arabic-Indic and Eastern Arabic digits, so ``٩٫٢`` needs no special case.
NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z_0-9])"
    r"(?:"
    r"(?P<phrase>\d{1,3}\s+in\s+\d{1,4})"                       # 1 in 5
    r"|(?P<grouped>\d{1,3}(?:[,\u066c]\d{3})+)"               # 18,300
    r"|(?P<decimal>\d+[.\u066b]\d+)"                           # 9.7 / ٩٫٢ / 0.84
    r"|(?P<integer>\d+)"                                       # 42
    r")"
    r"(?P<percent>\s?[%٪\u066a])?"
)

_HEADING_NUMBER = re.compile(r"^\s*#{1,6}\s*(?P<num>\d+(?:\.\d+)*)")
_LIST_ORDINAL = re.compile(r"^\s*(?P<num>\d{1,3})[.)]\s")
_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?)?"
)
_IDENTIFIER = re.compile(
    r"\b(?:[A-Za-z]{1,5}\d+"                              # E12, S1, F2
    r"|[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+)"         # demo-001, ci.2022.0331
)
_URL = re.compile(r"(?:https?://|doi:)\S+", re.IGNORECASE)


def canonical_number(raw: str) -> str:
    """Normalise a numeric token so two spellings of the same number compare equal."""
    text = (raw or "").translate(_DIGIT_TRANSLATION)
    for sign in PERCENT_SIGNS:
        text = text.replace(sign, "")
    for sep in THOUSANDS_SEPARATORS:
        text = text.replace(sep, "")
    for sep in DECIMAL_SEPARATORS:
        if sep != ".":
            text = text.replace(sep, ".")
    text = text.replace("%", "").strip()
    return re.sub(r"\s+", " ", text)


@dataclass
class NumberClaim:
    """One numeric claim found in a text, with the span it occupies."""

    raw: str
    canonical: str
    start: int
    end: int
    kind: str
    origin: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "claim": self.raw,
            "canonical": self.canonical,
            "kind": self.kind,
            "origin": self.origin,
            "detail": self.detail,
            "start": self.start,
            "end": self.end,
        }


def numeric_claims(text: str) -> List[NumberClaim]:
    """Every numeric claim in the text, with its exact span."""
    claims: List[NumberClaim] = []
    for match in NUMBER_PATTERN.finditer(text or ""):
        raw = match.group(0)
        if match.group("percent"):
            kind = "percent"
        elif match.group("phrase"):
            kind = "count_phrase"
        elif match.group("grouped"):
            kind = "grouped_integer"
        elif match.group("decimal"):
            kind = "decimal"
        else:
            kind = "integer"
        canonical = canonical_number(raw)
        if not canonical:
            continue
        claims.append(NumberClaim(raw=raw.strip(), canonical=canonical,
                                  start=match.start(), end=match.end(), kind=kind))
    return claims


def numbers_in_text(text: str) -> Set[str]:
    """The canonical numbers of a text, used to build the support sets."""
    return {claim.canonical for claim in numeric_claims(text)}


def _value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class NumberAuditor:
    """Classify the origin of every number in a generated text.

    ``evidence`` and ``sources`` describe what was retrieved; ``system_values``
    is the set of numbers the system itself produced (counts, caps,
    confidences). The auditor never guesses: a number that matches none of the
    support sets is ``unsupported``.
    """

    def __init__(self, *, evidence: Sequence = (), sources: Sequence = (),
                 corpus: Optional[Dict[str, str]] = None,
                 system_values: Optional[Iterable] = None,
                 known_markers: Optional[Iterable[str]] = None,
                 extra_texts: Optional[Iterable[str]] = None):
        self.evidence_quotes: Dict[str, Set[str]] = {}
        self.evidence_sources: Dict[str, str] = {}
        self.source_numbers: Dict[str, Set[str]] = {}
        self.metadata_numbers: Dict[str, Set[str]] = {}
        self.system_numbers: Set[str] = set()
        self.known_markers: Set[str] = {str(m).upper() for m in (known_markers or [])}
        self._fallback_corpus: Set[str] = set()
        self.quoted_numbers: Set[str] = set()
        for text in extra_texts or ():
            self.quoted_numbers |= numbers_in_text(str(text or ""))

        for item in evidence or ():
            eid = str(_value(item, "evidence_id", "") or "").upper()
            if not eid:
                continue
            self.evidence_quotes[eid] = numbers_in_text(str(_value(item, "quote_excerpt", "")))
            self.evidence_sources[eid] = str(_value(item, "source_id", "") or "").upper()

        for source in sources or ():
            sid = str(_value(source, "source_id", "") or "").upper()
            if not sid:
                continue
            text = ""
            if corpus:
                text = corpus.get(sid, "") or corpus.get(str(_value(source, "source_id", "")), "")
            if not text:
                text = str(_value(source, "abstract", "") or "")
            self.source_numbers[sid] = numbers_in_text(text)
            meta = " ".join(str(_value(source, key, "") or "")
                            for key in ("title", "year", "venue", "doi", "url_or_path", "authors"))
            self.metadata_numbers[sid] = numbers_in_text(meta)

        if corpus:
            for text in corpus.values():
                self._fallback_corpus |= numbers_in_text(text or "")

        for value in system_values or ():
            canonical = canonical_number(str(value))
            if canonical:
                self.system_numbers.add(canonical)

    # -- support sets -----------------------------------------------------
    def _all_source_numbers(self) -> Set[str]:
        found: Set[str] = set()
        for numbers in self.source_numbers.values():
            found |= numbers
        return found

    def _all_metadata_numbers(self) -> Set[str]:
        found: Set[str] = set()
        for numbers in self.metadata_numbers.values():
            found |= numbers
        return found

    # -- structure --------------------------------------------------------
    @staticmethod
    def _structure_spans(line: str) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        for pattern in (_HEADING_NUMBER, _LIST_ORDINAL):
            match = pattern.match(line)
            if match:
                spans.append(match.span("num"))
        for pattern in (_TIMESTAMP, _IDENTIFIER, _URL):
            for match in pattern.finditer(line):
                spans.append(match.span())
        return spans

    @staticmethod
    def _line_index(text: str) -> Tuple[List[int], List[int]]:
        starts = [0]
        ends: List[int] = []
        for match in re.finditer(r"\n", text or ""):
            ends.append(match.start())
            starts.append(match.end())
        ends.append(len(text or ""))
        return starts, ends

    # -- the audit --------------------------------------------------------
    def audit(self, text: str) -> List[NumberClaim]:
        text = text or ""
        starts, ends = self._line_index(text)
        claims = numeric_claims(text)
        for claim in claims:
            index = max(0, bisect.bisect_right(starts, claim.start) - 1)
            line_start, line_end = starts[index], ends[index]
            line = text[line_start:line_end]
            offset = claim.start - line_start
            claim.origin, claim.detail = self._classify(claim, line, offset, line_start)
        return claims

    def _classify(self, claim: NumberClaim, line: str, offset: int,
                  line_start: int) -> Tuple[str, str]:
        for start, end in self._structure_spans(line):
            if start <= offset < end:
                return ORIGIN_STRUCTURE, "heading, timestamp or identifier"

        markers = self._markers_in_line(line)
        evidence_ids = [m for m in markers if m.startswith("E")]
        source_ids = [m for m in markers if m.startswith("S")]

        if evidence_ids:
            for eid in evidence_ids:
                if claim.canonical in self.evidence_quotes.get(eid, set()):
                    return ORIGIN_EVIDENCE, "quoted in " + eid
            # fall through: a number the cited evidence does not contain can
            # still be a source-level or system number, but it is never
            # reported as evidence.

        for sid in source_ids:
            if claim.canonical in self.source_numbers.get(sid, set()):
                return ORIGIN_SOURCE_TEXT, "retrieved text of " + sid
        for eid in evidence_ids:
            sid = self.evidence_sources.get(eid, "")
            if sid and claim.canonical in self.source_numbers.get(sid, set()):
                return ORIGIN_SOURCE_TEXT, "retrieved text of " + sid

        metadata = (self._all_metadata_numbers() if not source_ids
                    else set().union(*[self.metadata_numbers.get(sid, set()) for sid in source_ids]))
        if claim.canonical in metadata:
            return ORIGIN_SOURCE_META, "source metadata"

        if claim.canonical in self.system_numbers:
            return ORIGIN_SYSTEM, "system produced value"

        if claim.canonical in self.quoted_numbers:
            return ORIGIN_QUOTED, "quoted from the draft or from rejected model output"

        if claim.canonical in self._all_source_numbers():
            return ORIGIN_CORPUS, "present in the retrieved corpus, not in the cited source"
        if claim.canonical in self._fallback_corpus:
            return ORIGIN_CORPUS, "present in the retrieved corpus"

        return ORIGIN_UNSUPPORTED, "no retrieved text supports this number"

    def _markers_in_line(self, line: str) -> List[str]:
        found: List[str] = []
        for match in re.finditer(r"\[([SE]\d+)(?:[,\s][SE]\d+)*\]", line):
            found.extend(re.findall(r"[SE]\d+", match.group(0)))
        for match in re.finditer(r"\b([SE]\d+)\b", line):
            found.append(match.group(1))
        return [m.upper() for m in dict.fromkeys(found)]

    # -- convenience ------------------------------------------------------
    def unsupported(self, text: str) -> List[NumberClaim]:
        return [claim for claim in self.audit(text) if claim.origin == ORIGIN_UNSUPPORTED]

    def origin_counts(self, text: str) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for claim in self.audit(text):
            counts[claim.origin] = counts.get(claim.origin, 0) + 1
        return counts
