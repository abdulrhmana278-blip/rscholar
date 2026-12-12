"""Contract tests: malformed agent messages must be rejected at the boundary."""

from __future__ import annotations

import pytest

from rscholar.schemas import (
    AuditEvent,
    EvidenceItem,
    FindingCategory,
    ResearchConstraints,
    ResearchTask,
    ReviewFinding,
    SchemaError,
    Severity,
    SourceRecord,
    TaskMode,
)


def test_research_task_requires_identity_and_topic():
    with pytest.raises(SchemaError):
        ResearchTask(task_id="", topic_or_paper="topic", mode=TaskMode.LITERATURE_REVIEW)
    with pytest.raises(SchemaError):
        ResearchTask(task_id="x", topic_or_paper="   ", mode=TaskMode.LITERATURE_REVIEW)


def test_constraints_reject_unsupported_citation_style():
    with pytest.raises(SchemaError):
        ResearchConstraints(citation_style="ieee-random")


def test_constraints_reject_non_positive_limits():
    with pytest.raises(SchemaError):
        ResearchConstraints(max_steps=0)
    with pytest.raises(SchemaError):
        ResearchConstraints(max_sources=-1)


def test_source_record_requires_title_and_valid_year():
    with pytest.raises(SchemaError):
        SourceRecord(source_id="S1", title="")
    with pytest.raises(SchemaError):
        SourceRecord(source_id="S1", title="T", year=1500)


def test_evidence_item_validates_confidence_and_payload():
    with pytest.raises(SchemaError):
        EvidenceItem(evidence_id="E1", source_id="S1", confidence=1.4)
    with pytest.raises(SchemaError):
        EvidenceItem(evidence_id="E1", source_id="S1")


def test_review_finding_validates_enums_and_rationale():
    with pytest.raises(SchemaError):
        ReviewFinding(finding_id="F1", target_ref="S1", category="nope", severity=Severity.HIGH,
                      rationale="x")
    with pytest.raises(SchemaError):
        ReviewFinding(finding_id="F1", target_ref="S1", category=FindingCategory.GAP,
                      severity=Severity.HIGH, rationale=" ")


def test_audit_event_requires_agent_and_action():
    with pytest.raises(SchemaError):
        AuditEvent(agent_name="", action="do")
    with pytest.raises(SchemaError):
        AuditEvent(agent_name="a", action="")


def test_state_rejects_wrong_types():
    task = ResearchTask(task_id="t", topic_or_paper="topic", mode=TaskMode.LITERATURE_REVIEW)
    from rscholar.schemas import RunState
    state = RunState(task=task)
    with pytest.raises(SchemaError):
        state.add_source({"title": "not a dataclass"})
    with pytest.raises(SchemaError):
        state.add_evidence("not a dataclass")
    with pytest.raises(SchemaError):
        state.add_finding(42)


def test_content_hash_is_stable_and_whitespace_insensitive():
    first = SourceRecord(source_id="S1", title="T", abstract="a b c")
    second = SourceRecord(source_id="S2", title="T", abstract="a  b   c")
    assert first.content_hash == second.content_hash
