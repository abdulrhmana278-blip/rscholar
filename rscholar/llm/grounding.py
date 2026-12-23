"""The grounding guard: the deterministic layer the model cannot bypass.

It answers three questions about any model output:

* does this quote really occur in the text that may support it?
* does this number really occur in the text that may support it?
* does this citation marker point to something we retrieved?

"May support it" is the part that used to be missing: every check ran against
the concatenation of the whole corpus, so a quote or a number lifted from
source B passed a sentence that cites source A. The guard is now source aware:

* a sentence that carries [S#] markers is checked against the retrieved text of
  exactly those sources,
* a sentence that carries [E#] markers is checked against the evidence quote and
  the retrieved text of the source that evidence belongs to,
* a sentence that cites several sources is checked against all of them - the
  comparison of two sources is the point of a literature review, not an error,
* a sentence with no marker is still checked against the whole corpus, because
  a missing citation is not by itself a false claim: a transitional or
  organisational sentence carries nothing to ground and passes, while a quote
  or a number with no citation still has to exist somewhere in the retrieved
  material,
* a number that the system itself produced (counts, caps, confidences) is
  allowed anywhere, and a year is allowed only when it is part of the metadata
  of a source the sentence actually cites.

Offending sentences are removed and reported; they are never published.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..guardrails import citation_markers, quote_is_verbatim
from ..numbers import (
    ORIGIN_UNSUPPORTED,
    NumberAuditor,
    canonical_number,
    numbers_in_text,
)

__all__ = [
    "GroundingIssue",
    "GroundingGuard",
    "QUOTE_PATTERNS",
    "build_source_maps",
    "clean_theme_name",
]

# The quoting styles a generated sentence may use. Each pattern captures the
# quoted text; the pattern itself is a real expression, which the previous
# version was not: it carried a literal "%s", so no pattern ever matched, no
# quote was ever checked, and the quote half of this guard was dead code.
# Typographic single quotes are included because a model writes ‘like this’;
# the plain apostrophe is not, because it sits inside words ("the model's").
QUOTE_PATTERNS = (
    re.compile(r"«([^«»]{1,600})»"),
    re.compile(r"“([^“”]{1,600})”"),
    re.compile(r"‘([^‘’]{1,600})’"),
    re.compile(r"\"([^\"]{1,600})\""),
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")

MAX_THEME_NAME_CHARS = 80


@dataclass
class GroundingIssue:
    kind: str            # quote | number | marker | structure
    detail: str
    excerpt: str = ""
    sentence: str = ""


def build_source_maps(corpus: Optional[Dict[str, str]], evidence: Sequence = (),
                      sources: Sequence = ()) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """``(evidence_map, source_meta, evidence_sources)`` for a source-aware guard.

    ``evidence_map`` is what an [E#] marker may support a sentence with: the
    evidence quote itself, plus the retrieved text of the source it came from.
    ``source_meta`` is the metadata a year may legitimately come from, and
    ``evidence_sources`` ties an evidence id to the source that owns it so the
    metadata rule also works for a sentence that cites only [E#].
    """
    corpus = corpus or {}
    evidence_map: Dict[str, str] = {}
    evidence_sources: Dict[str, str] = {}
    for item in evidence or ():
        eid = str(getattr(item, "evidence_id", "") or "").upper()
        if not eid:
            continue
        sid = str(getattr(item, "source_id", "") or "").upper()
        quote = str(getattr(item, "quote_excerpt", "") or "")
        source_text = corpus.get(sid, "") or corpus.get(str(getattr(item, "source_id", "")), "")
        evidence_map[eid] = (quote + "\n" + (source_text or "")).strip()
        if sid:
            evidence_sources[eid] = sid
    source_meta: Dict[str, str] = {}
    for source in sources or ():
        sid = str(getattr(source, "source_id", "") or "").upper()
        if not sid:
            continue
        authors = getattr(source, "authors", "") or ""
        if isinstance(authors, (list, tuple)):
            authors = " ".join(str(name) for name in authors)
        source_meta[sid] = " ".join(str(value) for value in (
            getattr(source, "title", "") or "", getattr(source, "year", "") or "",
            getattr(source, "venue", "") or "", getattr(source, "doi", "") or "", authors) if value)
    return evidence_map, source_meta, evidence_sources


def clean_theme_name(value) -> str:
    """A model written theme name, reduced to something a report can print.

    Only the shape is cleaned here: control characters and markdown emphasis
    are dropped, whitespace is collapsed, and the length is capped. The name is
    a label the model offered for a paragraph; the report's own theme names
    still come from the deterministic pass, and this one only has to be safe to
    store and to match against them.
    """
    if not isinstance(value, str):
        return ""
    text = re.sub(r"[\x00-\x1f\x7f]", " ", value)
    text = re.sub(r"[*_`#>\[\]{}|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -:;.")
    return text[:MAX_THEME_NAME_CHARS].strip()


class GroundingGuard:
    def __init__(self, corpus: Optional[Dict[str, str]] = None,
                 known_markers: Optional[Iterable[str]] = None,
                 extra_text: str = "",
                 evidence_map: Optional[Dict[str, str]] = None,
                 source_meta: Optional[Dict[str, str]] = None,
                 evidence_sources: Optional[Dict[str, str]] = None,
                 system_values: Optional[Iterable] = None):
        self.corpus = {str(key).upper(): (value or "") for key, value in (corpus or {}).items()}
        self.known_markers: Set[str] = {m.upper() for m in (known_markers or [])}
        self.extra_text = extra_text or ""
        self.evidence_map = {str(key).upper(): (value or "") for key, value in (evidence_map or {}).items()}
        self.source_meta = {str(key).upper(): (value or "") for key, value in (source_meta or {}).items()}
        self.evidence_sources = {str(key).upper(): str(value).upper()
                                 for key, value in (evidence_sources or {}).items()}
        self.system_values: Set[str] = {canonical_number(str(value))
                                        for value in (system_values or ()) if str(value).strip()}

    # -- helpers ---------------------------------------------------------
    def full_text(self) -> str:
        parts = list(self.corpus.values())
        if self.extra_text:
            parts.append(self.extra_text)
        return "\n\n".join(parts)

    def _quote_candidates(self, text: str) -> List[str]:
        found = []
        for pattern in QUOTE_PATTERNS:
            for match in pattern.finditer(text or ""):
                found.append(match.group(1))
        return found

    def _texts_for_markers(self, markers: Sequence[str]) -> List[str]:
        texts: List[str] = []
        for marker in markers:
            if marker.startswith("S"):
                text = self.corpus.get(marker, "")
            elif marker.startswith("E"):
                text = self.evidence_map.get(marker, "")
            else:
                text = ""
            if text:
                texts.append(text)
        return texts

    def _meta_numbers_for(self, markers: Sequence[str]) -> Set[str]:
        """Metadata numbers (a year, a volume) of the sources a sentence cites."""
        found: Set[str] = set()
        for marker in markers:
            source_id = marker if marker.startswith("S") else self.evidence_sources.get(marker, "")
            if source_id:
                found |= numbers_in_text(self.source_meta.get(source_id, ""))
        return found

    def _haystack(self, sentence: str) -> Tuple[str, List[str]]:
        """The text that may support this sentence, and the markers it names."""
        markers = sorted(citation_markers(sentence or ""))
        if markers:
            texts = self._texts_for_markers(markers)
            if texts:
                return "\n\n".join(texts), markers
        # no marker, or a marker that resolves to nothing we hold: fall back to
        # the corpus, and let check_markers report the marker itself
        return self.full_text(), markers

    # -- checks ----------------------------------------------------------
    def check_quotes(self, text: str, corpus: Optional[str] = None) -> List[GroundingIssue]:
        issues = []
        if corpus is not None:
            for quote in self._quote_candidates(text):
                if not quote_is_verbatim(quote, corpus):
                    issues.append(GroundingIssue(kind="quote", detail="quote not found in retrieved text",
                                                 excerpt=quote[:160]))
            return issues
        for sentence in SENTENCE_SPLIT.split(text or ""):
            if not sentence.strip():
                continue
            haystack, markers = self._haystack(sentence)
            for quote in self._quote_candidates(sentence):
                if quote_is_verbatim(quote, haystack):
                    continue
                detail = ("quote not found in the cited sources" if markers
                          else "quote not found in retrieved text")
                issues.append(GroundingIssue(kind="quote", detail=detail, excerpt=quote[:160]))
        return issues

    def check_numbers(self, text: str, corpus: Optional[str] = None) -> List[GroundingIssue]:
        issues = []
        if corpus is not None:
            return self._numbers_against(text, corpus, [])
        for sentence in SENTENCE_SPLIT.split(text or ""):
            if not sentence.strip():
                continue
            haystack, markers = self._haystack(sentence)
            issues.extend(self._numbers_against(sentence, haystack, markers))
        return issues

    def _numbers_against(self, sentence: str, haystack: str,
                         markers: Sequence[str]) -> List[GroundingIssue]:
        """Numbers in ``sentence`` that ``haystack`` (plus allowed values) cannot support."""
        auditor = NumberAuditor(corpus={"cited": haystack or ""}, system_values=self.system_values)
        allowed_meta = self._meta_numbers_for(markers) if markers else set()
        issues: List[GroundingIssue] = []
        for claim in auditor.audit(sentence):
            if claim.origin != ORIGIN_UNSUPPORTED:
                continue
            if claim.canonical in allowed_meta:
                continue
            detail = ("number not found in the cited sources" if markers
                      else "number not found in retrieved text")
            issues.append(GroundingIssue(kind="number", detail=detail, excerpt=claim.raw))
        return issues

    def check_markers(self, text: str) -> List[GroundingIssue]:
        issues = []
        for marker in sorted(citation_markers(text or "")):
            if self.known_markers and marker not in self.known_markers:
                issues.append(GroundingIssue(kind="marker", detail="marker does not resolve",
                                             excerpt="[" + marker + "]"))
        return issues

    def check_text(self, text: str, corpus: Optional[str] = None) -> List[GroundingIssue]:
        return self.check_quotes(text, corpus) + self.check_numbers(text, corpus) + self.check_markers(text)

    # -- enforcement -----------------------------------------------------
    def sanitize(self, text: str, corpus: Optional[str] = None) -> Tuple[str, List[GroundingIssue]]:
        """Drop every sentence that contains an ungrounded claim."""
        kept = []
        issues: List[GroundingIssue] = []
        for block in (text or "").split("\n"):
            if not block.strip():
                kept.append(block)
                continue
            for sentence in SENTENCE_SPLIT.split(block):
                if not sentence.strip():
                    continue
                sentence_issues = self.check_text(sentence, corpus)
                if sentence_issues:
                    for issue in sentence_issues:
                        issue.sentence = sentence.strip()[:240]
                        issues.append(issue)
                    continue
                kept.append(sentence)
        return "\n".join(kept).strip(), issues

    def verify_quote(self, quote: str, corpus: Optional[str] = None) -> bool:
        haystack = corpus if corpus is not None else self.full_text()
        return quote_is_verbatim(quote, haystack)
