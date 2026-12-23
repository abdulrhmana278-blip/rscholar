"""Report integrity: the four checks that must hold before a report is saved.

1. every evidence item that is not verbatim in its source is moved to its own
   "unverified" section instead of being printed as if it were supported,
2. every citation marker is written in a scheme this system issues ([S#] for
   sources, [E#] for evidence); a marker in any other scheme is counted,
   removed, and reported, because a guard that only looks for the shapes it
   knows reads "clean" while an invented scheme passes through untouched,
3. every number in the report has a provenance (evidence quote, source text,
   source metadata, system value, structure) and the ones that do not are
   marked in place. Only ``unsupported`` is marked: a number that is in the
   retrieved text of the cited source but not in the evidence quote
   (``source_text``) stays unmarked in the body, because matrix cells and notes
   are taken from the source text and marking them would raise a false alarm on
   every table. It is recorded per number in ``number_audit`` (written to
   ``number_provenance.csv``) so a reader can still see that the support is the
   source, not the quote,
4. every [S#]/[E#] marker resolves, and the markers that do not are removed and
   listed with their position.

A clean report keeps its ``completed`` status; a report with any of these
findings is written as ``partial`` - it is still produced, because the user
asked for a marked report rather than a hard stop, but it can never be mistaken
for a fully verified one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .guardrails import marker_report, unknown_marker_report
from .numbers import NumberAuditor, ORIGIN_UNSUPPORTED

__all__ = ["IntegrityReport", "check_report", "dangling_finding_refs"]


def _value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def dangling_finding_refs(findings: Sequence, known_evidence: Iterable[str]) -> List[Dict[str, str]]:
    """Findings that cite evidence ids which do not exist in the run state."""
    known = {str(eid).upper() for eid in known_evidence}
    found: List[Dict[str, str]] = []
    for finding in findings or ():
        cited = [str(eid) for eid in (_value(finding, "evidence_ids", ()) or ())]
        missing = [eid for eid in cited if eid.upper() not in known]
        if missing:
            found.append({
                "finding_id": str(_value(finding, "finding_id", "")),
                "evidence_ids": ", ".join(missing),
            })
    return found


@dataclass
class IntegrityReport:
    """What the guard found, and what it changed in the text."""

    unverified_evidence: List[Dict] = field(default_factory=list)
    unresolved_markers: List[Dict] = field(default_factory=list)
    # markers written in a scheme this system never issues: [C9], [R2], [12].
    # They cannot resolve, so they are counted and removed - never ignored.
    unknown_markers: List[Dict] = field(default_factory=list)
    unknown_schemes: Dict[str, int] = field(default_factory=dict)
    flagged_numbers: List[Dict] = field(default_factory=list)
    dangling_finding_refs: List[Dict] = field(default_factory=list)
    numbers_scanned: int = 0
    numbers_by_origin: Dict[str, int] = field(default_factory=dict)
    # every number the auditor saw, with the origin that was found for it:
    # this is the record that keeps ``source_text`` visible without marking it
    number_audit: List[Dict] = field(default_factory=list)

    # -- shape ------------------------------------------------------------
    def issue_count(self) -> int:
        return (len(self.unverified_evidence) + len(self.unresolved_markers)
                + len(self.unknown_markers)
                + len(self.flagged_numbers) + len(self.dangling_finding_refs))

    def clean(self) -> bool:
        return self.issue_count() == 0

    def counts(self) -> Dict[str, int]:
        return {
            "unverified_evidence": len(self.unverified_evidence),
            "unresolved_markers": len(self.unresolved_markers),
            "unknown_markers": len(self.unknown_markers),
            "flagged_numbers": len(self.flagged_numbers),
            "dangling_finding_refs": len(self.dangling_finding_refs),
            "numbers_scanned": self.numbers_scanned,
        }

    def as_dict(self) -> Dict:
        return {
            "clean": self.clean(),
            "issues": self.issue_count(),
            "counts": self.counts(),
            "numbers_by_origin": dict(self.numbers_by_origin),
            "number_audit": list(self.number_audit),
            "unverified_evidence": list(self.unverified_evidence),
            "unresolved_markers": list(self.unresolved_markers),
            "unknown_markers": list(self.unknown_markers),
            "unknown_schemes": dict(self.unknown_schemes),
            "flagged_numbers": list(self.flagged_numbers),
            "dangling_finding_refs": list(self.dangling_finding_refs),
        }

    # -- enforcement ------------------------------------------------------
    def apply(self, markdown: str, number_mark: str = " (unsupported)") -> str:
        """Remove unresolved markers and mark unsupported numbers in place."""
        text = markdown or ""
        edits: List[tuple] = []
        for entry in list(self.unresolved_markers) + list(self.unknown_markers):
            start, end = int(entry["offset"]), int(entry["end"])
            # a removed marker leaves a double space behind; take the second one
            # with it so the sentence still reads correctly
            if text[start - 1:start] == " " and text[end:end + 1] == " ":
                end += 1
            elif text[start - 1:start] == " " and text[end:end + 1] in (".", ",", ";", ":", "!", "?", "؟"):
                # "points [C9]." must not become "points ."
                start -= 1
            edits.append((start, end, ""))
        for entry in self.flagged_numbers:
            end = int(entry["end"])
            edits.append((end, end, number_mark))
        for start, end, replacement in sorted(edits, key=lambda item: (item[0], item[1]), reverse=True):
            text = text[:start] + replacement + text[end:]
        return text


def check_report(markdown: str, *, evidence: Sequence = (), sources: Sequence = (),
                 corpus: Optional[Dict[str, str]] = None,
                 system_values: Optional[Iterable] = None,
                 known_markers: Optional[Iterable[str]] = None,
                 findings: Sequence = (),
                 extra_texts: Optional[Iterable[str]] = None,
                 number_mark: str = " (unsupported)") -> IntegrityReport:
    """Run the three checks over a finished report and describe what it needs."""
    markdown = markdown or ""
    report = IntegrityReport()

    for item in evidence or ():
        if bool(_value(item, "verified", False)):
            continue
        match = _value(item, "quote_match", {}) or {}
        report.unverified_evidence.append({
            "evidence_id": str(_value(item, "evidence_id", "")),
            "source_id": str(_value(item, "source_id", "")),
            "verification": str(_value(item, "verification", "") or "unverified"),
            "matched_chars": int(match.get("matched_chars", 0) or 0),
            "quote_length": int(match.get("length", 0) or 0),
            "quote": str(_value(item, "quote_excerpt", ""))[:240],
        })

    known = list(known_markers or ()) or ([str(_value(e, "evidence_id", "")) for e in evidence or ()]
                                          + [str(_value(s, "source_id", "")) for s in sources or ()])
    report.unresolved_markers = marker_report(markdown, known)
    report.unknown_markers = unknown_marker_report(markdown)
    for entry in report.unknown_markers:
        scheme = str(entry["scheme"])
        report.unknown_schemes[scheme] = report.unknown_schemes.get(scheme, 0) + 1

    auditor = NumberAuditor(evidence=evidence, sources=sources, corpus=corpus,
                            system_values=system_values, known_markers=known,
                            extra_texts=extra_texts)
    claims = auditor.audit(markdown)
    report.numbers_scanned = len(claims)
    for claim in claims:
        report.numbers_by_origin[claim.origin] = report.numbers_by_origin.get(claim.origin, 0) + 1
        line = markdown.count("\n", 0, claim.start) + 1
        report.number_audit.append({
            "claim": claim.raw,
            "canonical": claim.canonical,
            "kind": claim.kind,
            "origin": claim.origin,
            "detail": claim.detail,
            "line": line,
        })
        if claim.origin != ORIGIN_UNSUPPORTED:
            continue
        report.flagged_numbers.append({
            "claim": claim.raw,
            "canonical": claim.canonical,
            "kind": claim.kind,
            "line": line,
            "offset": claim.start,
            "end": claim.end,
            "detail": claim.detail,
        })

    report.dangling_finding_refs = dangling_finding_refs(
        findings, [str(_value(e, "evidence_id", "")) for e in evidence or ()])
    return report
