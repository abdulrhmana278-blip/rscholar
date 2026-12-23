"""Typed data contracts shared between every agent.

Design rules enforced here:

* No third-party dependencies (the target runtime is a minimal Linux/Android box).
* Every payload is validated at the boundary: a malformed message raises
  SchemaError instead of propagating silently into a later stage.
* Identifiers are content-addressed where possible (content_hash) so the
  auditor can prove a quote really came from a retrieved document.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

__all__ = [
    "SchemaError",
    "TaskMode",
    "TaskStatus",
    "VerificationStatus",
    "Severity",
    "FindingCategory",
    "CitationStyle",
    "RiskLevel",
    "ApprovalStatus",
    "ResearchConstraints",
    "ResearchTask",
    "SourceRecord",
    "EvidenceItem",
    "ReviewFinding",
    "AuditEvent",
    "RunState",
    "utc_now",
    "sha256_text",
    "normalize_hash",
]


class SchemaError(ValueError):
    """Raised when an agent message violates its contract."""


class _StrEnum(str, Enum):
    def __str__(self) -> str:  # pragma: no cover - trivial
        return str(self.value)


class TaskMode(_StrEnum):
    LITERATURE_REVIEW = "literature_review"
    PAPER_REVIEW = "paper_review"


class TaskStatus(_StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    # The report was produced, but the integrity guard had something to mark:
    # an unverified evidence item, an unsupported number, a citation marker
    # that does not resolve. It is never equal to "completed".
    PARTIAL = "partial"
    BLOCKED = "blocked"
    FAILED = "failed"


class VerificationStatus(_StrEnum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    PARTIAL = "partial"
    UNVERIFIABLE = "unverifiable"


class Severity(_StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class FindingCategory(_StrEnum):
    METHODOLOGY = "methodology"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    GAP = "gap"
    CLARITY = "clarity"
    CITATION_ERROR = "citation_error"


class CitationStyle(_StrEnum):
    APA = "apa"
    CHICAGO = "chicago"
    MLA = "mla"
    BIBTEX = "bibtex"


class RiskLevel(_StrEnum):
    SAFE = "safe"
    SENSITIVE = "sensitive"
    RESTRICTED = "restricted"


class ApprovalStatus(_StrEnum):
    NOT_REQUIRED = "not_required"
    AUTO_APPROVED = "auto_approved"
    APPROVED = "approved"
    DENIED = "denied"
    PENDING = "pending"


def utc_now() -> str:
    """ISO-8601 UTC timestamp (second precision, stable for audit diffs)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def normalize_hash(text: str) -> str:
    """Whitespace-insensitive hash used to detect duplicated documents."""
    return sha256_text(re.sub(r"\s+", " ", text or "").strip().lower())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaError(message)


def _serialize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [_serialize(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {f: _serialize(getattr(value, f)) for f in value.__dataclass_fields__}
    return value


@dataclass
class ResearchConstraints:
    """Hard limits that the orchestrator must never exceed."""

    max_steps: int = 12
    max_sources: int = 8
    max_pages: int = 12
    max_fetch_bytes: int = 6_000_000
    request_timeout_s: float = 25.0
    min_poll_interval_s: float = 1.0
    allowed_domains: tuple = (
        "api.crossref.org",
        "export.arxiv.org",
        "arxiv.org",
        "www.semanticscholar.org",
        "api.semanticscholar.org",
        "doi.org",
        "www.doi.org",
    )
    citation_style: str = "apa"
    languages: tuple = ("en", "ar")
    language: str = "ar"            # report language: ar | en
    offline: bool = False
    require_human_approval: bool = True

    def __post_init__(self) -> None:
        _require(self.max_steps > 0, "constraints.max_steps must be > 0")
        _require(self.max_sources > 0, "constraints.max_sources must be > 0")
        _require(self.max_pages > 0, "constraints.max_pages must be > 0")
        _require(self.request_timeout_s > 0, "constraints.request_timeout_s must be > 0")
        _require(
            self.citation_style in {s.value for s in CitationStyle},
            "unsupported citation_style: " + str(self.citation_style),
        )
        _require(
            str(self.language).lower()[:2] in ("ar", "en"),
            "unsupported report language: " + str(self.language),
        )


@dataclass
class ResearchTask:
    """The unit of work handed to the orchestrator."""

    task_id: str
    topic_or_paper: str
    mode: TaskMode
    constraints: ResearchConstraints = field(default_factory=ResearchConstraints)
    status: TaskStatus = TaskStatus.PENDING
    created_at: str = field(default_factory=utc_now)
    notes: str = ""
    target_path: Optional[str] = None
    draft_path: Optional[str] = None

    def __post_init__(self) -> None:
        _require(bool(self.task_id.strip()), "task_id must not be empty")
        _require(bool(self.topic_or_paper.strip()), "topic_or_paper must not be empty")
        _require(isinstance(self.mode, TaskMode), "mode must be a TaskMode")
        _require(isinstance(self.constraints, ResearchConstraints), "constraints must be ResearchConstraints")
        _require(self.status in set(TaskStatus), "invalid status: " + str(self.status))


@dataclass
class SourceRecord:
    """A retrieved academic source, with provenance kept intact (never rewritten)."""

    source_id: str
    title: str
    authors: tuple = ()
    year: Optional[int] = None
    url_or_path: str = ""
    doi: str = ""
    venue: str = ""
    abstract: str = ""
    source_type: str = "unknown"
    language: str = "en"
    retrieved_at: str = field(default_factory=utc_now)
    content_hash: str = ""
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    verification_notes: str = ""
    local_path: str = ""
    locator: str = ""

    def __post_init__(self) -> None:
        # The source_id is assigned by the orchestrator when the record enters the
        # shared state; a backend may therefore return a record without one.
        _require(isinstance(self.source_id, str), "source_id must be a string")
        _require(bool(self.title.strip()), "source title must not be empty")
        _require(self.verification_status in set(VerificationStatus), "invalid verification_status")
        if self.year is not None:
            _require(1900 <= int(self.year) <= 2100, "year out of range: " + str(self.year))
        if not self.content_hash:
            self.content_hash = normalize_hash(self.title + " " + self.abstract)

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass
class EvidenceItem:
    """A verifiable excerpt extracted from exactly one source."""

    evidence_id: str
    source_id: str
    section_or_page: str = ""
    quote_excerpt: str = ""
    extracted_claim: str = ""
    methodology_note: str = ""
    dataset_note: str = ""
    result_note: str = ""
    limitation_note: str = ""
    confidence: float = 0.5
    locator: dict = field(default_factory=dict)
    verified: bool = False
    # How the quote was verified: "verified" when the whole quote is verbatim in
    # its source, "quote_mismatch" when it is not, "unverified" when the guard
    # has not run yet.
    verification: str = ""
    # Measurement behind the verdict: {"quality": "exact"|"none",
    # "matched_chars": int, "length": int, "offset": int, "reason": str}.
    quote_match: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(bool(self.evidence_id.strip()), "evidence_id must not be empty")
        _require(bool(self.source_id.strip()), "evidence must reference a source_id")
        _require(0.0 <= float(self.confidence) <= 1.0, "confidence must be within [0, 1]")
        _require(
            bool(self.quote_excerpt.strip()) or bool(self.extracted_claim.strip()),
            "evidence must carry either a quote_excerpt or an extracted_claim",
        )
        _require(isinstance(self.locator, dict), "locator must be a dict")


@dataclass
class ReviewFinding:
    """A critical-review note, always linked back to evidence when possible."""

    finding_id: str
    target_ref: str
    category: FindingCategory
    severity: Severity
    rationale: str
    recommendation: str = ""
    evidence_ids: tuple = ()
    supported: bool = False
    detected_by: str = ""

    def __post_init__(self) -> None:
        _require(bool(self.finding_id.strip()), "finding_id must not be empty")
        _require(bool(self.target_ref.strip()), "target_ref must not be empty")
        _require(self.category in set(FindingCategory), "invalid category")
        _require(self.severity in set(Severity), "invalid severity")
        _require(bool(self.rationale.strip()), "rationale must not be empty")
        for ev in self.evidence_ids:
            _require(bool(ev.strip()), "evidence_ids must not contain empty ids")


@dataclass
class AuditEvent:
    """One immutable line in the audit trail."""

    agent_name: str
    action: str
    timestamp: str = field(default_factory=utc_now)
    input_hash: str = ""
    output_summary: str = ""
    approval_required: bool = False
    approval_status: str = ApprovalStatus.NOT_REQUIRED.value
    duration_ms: int = 0
    error: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(bool(self.agent_name.strip()), "agent_name must not be empty")
        _require(bool(self.action.strip()), "action must not be empty")

    def to_dict(self) -> dict:
        return _serialize(self)


@dataclass
class RunState:
    """Shared, mutable state passed between agents (single source of truth)."""

    task: ResearchTask
    sources: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    findings: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    approvals: list = field(default_factory=list)
    steps_used: int = 0
    budget_steps: int = 12
    status: TaskStatus = TaskStatus.PENDING
    started_at: str = field(default_factory=utc_now)
    finished_at: str = ""
    diagnostics: list = field(default_factory=list)
    # Output of the integrity guard: unverified evidence, unsupported numbers,
    # unresolved markers, findings that cite evidence which does not exist.
    integrity: dict = field(default_factory=dict)

    def add_source(self, source: SourceRecord) -> SourceRecord:
        _require(isinstance(source, SourceRecord), "add_source expects a SourceRecord")
        if source.source_id in self.sources:
            return self.sources[source.source_id]
        self.sources[source.source_id] = source
        return source

    def add_evidence(self, item: EvidenceItem) -> EvidenceItem:
        _require(isinstance(item, EvidenceItem), "add_evidence expects an EvidenceItem")
        if item.evidence_id in self.evidence:
            return self.evidence[item.evidence_id]
        self.evidence[item.evidence_id] = item
        return item

    def add_finding(self, finding: ReviewFinding) -> ReviewFinding:
        _require(isinstance(finding, ReviewFinding), "add_finding expects a ReviewFinding")
        if finding.finding_id in self.findings:
            return self.findings[finding.finding_id]
        self.findings[finding.finding_id] = finding
        return finding

    def to_dict(self) -> dict:
        return {
            "task": _serialize(self.task),
            "sources": {k: v.to_dict() for k, v in self.sources.items()},
            "evidence": {k: _serialize(v) for k, v in self.evidence.items()},
            "findings": {k: _serialize(v) for k, v in self.findings.items()},
            "artifacts": list(self.artifacts),
            "approvals": _serialize(self.approvals),
            "steps_used": self.steps_used,
            "budget_steps": self.budget_steps,
            "status": self.status.value,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "diagnostics": list(self.diagnostics),
            "integrity": dict(self.integrity),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
