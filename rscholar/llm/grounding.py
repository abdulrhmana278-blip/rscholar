"""The grounding guard: the deterministic layer the model cannot bypass.

It answers three questions about any model output:

* does this quote really occur in the retrieved text?
* does this number really occur in the retrieved text?
* does this citation marker point to something we retrieved?

Offending sentences are removed and reported; they are never published.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..guardrails import (
    citation_markers,
    normalize_for_match,
    quote_is_verbatim,
    unsupported_numeric_claims,
)

__all__ = ["GroundingIssue", "GroundingGuard"]

QUOTE_PATTERNS = ("«%s»", "“%s”", "\"%s\"")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")


@dataclass
class GroundingIssue:
    kind: str            # quote | number | marker | structure
    detail: str
    excerpt: str = ""
    sentence: str = ""


class GroundingGuard:
    def __init__(self, corpus: Optional[Dict[str, str]] = None,
                 known_markers: Optional[Iterable[str]] = None,
                 extra_text: str = ""):
        self.corpus = corpus or {}
        self.known_markers: Set[str] = {m.upper() for m in (known_markers or [])}
        self.extra_text = extra_text or ""

    # -- helpers ---------------------------------------------------------
    def full_text(self) -> str:
        parts = list(self.corpus.values())
        if self.extra_text:
            parts.append(self.extra_text)
        return "\n\n".join(parts)

    def _quote_candidates(self, text: str) -> List[str]:
        found = []
        for pattern in QUOTE_PATTERNS:
            for match in re.finditer(pattern, text or ""):
                found.append(match.group(1))
        return found

    # -- checks ----------------------------------------------------------
    def check_quotes(self, text: str, corpus: Optional[str] = None) -> List[GroundingIssue]:
        haystack = corpus if corpus is not None else self.full_text()
        issues = []
        for quote in self._quote_candidates(text):
            if not quote_is_verbatim(quote, haystack):
                issues.append(GroundingIssue(kind="quote", detail="quote not found in retrieved text",
                                             excerpt=quote[:160]))
        return issues

    def check_numbers(self, text: str, corpus: Optional[str] = None) -> List[GroundingIssue]:
        haystack = corpus if corpus is not None else self.full_text()
        issues = []
        for missing in unsupported_numeric_claims(text or "", haystack):
            issues.append(GroundingIssue(kind="number", detail="number not found in retrieved text",
                                         excerpt=missing["claim"]))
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
        haystack = corpus if corpus is not None else self.full_text()
        kept = []
        issues: List[GroundingIssue] = []
        for block in (text or "").split("\n"):
            if not block.strip():
                kept.append(block)
                continue
            for sentence in SENTENCE_SPLIT.split(block):
                if not sentence.strip():
                    continue
                sentence_issues = (self.check_quotes(sentence, haystack)
                                   + self.check_numbers(sentence, haystack)
                                   + self.check_markers(sentence))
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
