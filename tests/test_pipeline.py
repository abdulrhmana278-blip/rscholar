"""The two reference scenarios from the specification, end to end.

Scenario A: critical review of a submitted paper (PDF) with a draft.
Scenario B: literature review around a topic, producing a matrix and references.
"""

from __future__ import annotations

import json
import os
import re

from reportlab.pdfgen import canvas

from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode


def _make_pdf(path: str) -> str:
    pdf = canvas.Canvas(path)
    lines = [
        "A Small Study of Prompt Templates",
        "Abstract",
        "We compare two prompt templates on a small internal benchmark.",
        "1 Introduction",
        "Prompt templates are widely believed to affect accuracy of generated answers.",
        "2 Method",
        "We collected answers from the internal tool and asked two reviewers to score them.",
        "3 Results",
        "The second template scored higher on most reviewed items.",
        "4 Conclusion",
        "Prompt selection matters and should be reported in evaluations.",
    ]
    y = 780
    for line in lines:
        pdf.drawString(60, y, line)
        y -= 22
    pdf.save()
    return path


def _state(config: RunConfig, task_id: str) -> dict:
    with open(os.path.join(config.task_dir(task_id), "state.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _report(config: RunConfig, task_id: str) -> str:
    with open(os.path.join(config.task_dir(task_id), "report.md"), "r", encoding="utf-8") as handle:
        return handle.read()


# -- scenario B: literature review -----------------------------------------
def test_offline_literature_review_is_fully_attributable(tmp_path, corpus_dir):
    task = ResearchTask(
        task_id="e2e-lit",
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=3, max_pages=4, max_steps=10, offline=True),
    )
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(task, config, corpus_dir=corpus_dir)
    assert outcome["status"] == "completed"

    report = _report(config, "e2e-lit")
    state = _state(config, "e2e-lit")

    assert "## 1. الملخص التنفيذي" in report
    assert "## 4. جدول المقارنة" in report
    assert "## 9. ملحق أ: سجل التحقق من الإسناد" in report

    known = set(state["sources"].keys()) | set(state["evidence"].keys())
    markers = set(re.findall(r"\[((?:S|E)\d+)\]", report))
    assert markers, "the report must cite its sources"
    assert markers <= known, "every marker must resolve to a retrieved source"

    assert state["evidence"], "evidence must be extracted"
    assert all(item["verified"] for item in state["evidence"].values()), \
        "every extracted quote must be verbatim in its source"
    for item in state["evidence"].values():
        assert item["source_id"] in state["sources"]

    artefacts = {a["kind"] for a in state["artifacts"]}
    assert "literature-matrix" in artefacts
    assert "references" in artefacts
    assert "attribution-audit" in artefacts
    assert "human-checklist" in artefacts

    with open(os.path.join(config.task_dir("e2e-lit"), "literature_matrix.csv"), encoding="utf-8") as handle:
        rows = handle.read().strip().splitlines()
    assert len(rows) >= 2

    audit_events = []
    with open(os.path.join(config.task_dir("e2e-lit"), "audit.jsonl"), encoding="utf-8") as handle:
        audit_events = [json.loads(line) for line in handle if line.strip()]
    agents = {event["agent_name"] for event in audit_events}
    assert {"OrchestratorAgent", "BrowserResearchAgent", "ReaderEvidenceAgent",
            "CriticalReviewerAgent", "SynthesisCitationAgent"} <= agents
    assert any(event["action"] == "publish_artifact" for event in audit_events)


def test_arabic_corpus_is_supported(tmp_path, corpus_dir):
    task = ResearchTask(
        task_id="e2e-arabic",
        topic_or_paper="التوليد المعزز بالاسترجاع",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=10, offline=True),
    )
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(task, config, corpus_dir=corpus_dir)
    assert outcome["status"] == "completed"
    state = _state(config, "e2e-arabic")
    titles = [source["title"] for source in state["sources"].values()]
    assert any("تقييم" in title for title in titles), titles
    assert state["evidence"]
    assert all(item["verified"] for item in state["evidence"].values())


# -- scenario A: paper review -----------------------------------------------
def test_paper_review_produces_critical_findings(tmp_path, corpus_dir):
    pdf_path = _make_pdf(os.path.join(str(tmp_path), "submitted.pdf"))
    task = ResearchTask(
        task_id="e2e-paper",
        topic_or_paper="A Small Study of Prompt Templates",
        mode=TaskMode.PAPER_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=10, offline=True),
        target_path=pdf_path,
    )
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(task, config, corpus_dir=corpus_dir)
    assert outcome["status"] == "completed"

    state = _state(config, "e2e-paper")
    assert state["sources"], "the submitted paper must be registered as a source"
    assert state["evidence"], "evidence must be extracted from the paper"
    categories = {finding["category"] for finding in state["findings"].values()}
    assert "methodology" in categories
    report = _report(config, "e2e-paper")
    assert "## 5. المراجعة النقدية" in report


def test_draft_with_fabricated_citation_and_unverified_number_is_flagged(tmp_path, corpus_dir):
    pdf_path = _make_pdf(os.path.join(str(tmp_path), "submitted.pdf"))
    draft_path = os.path.join(str(tmp_path), "draft.md")
    with open(draft_path, "w", encoding="utf-8") as handle:
        handle.write(
            "As reported by the authors, the system reaches 97% accuracy on the internal benchmark [S9].\n"
            "The improvement was confirmed by an independent team [S9] and by our own replication.\n"
            "The second template scored higher on most reviewed items.\n"
        )
    task = ResearchTask(
        task_id="e2e-draft",
        topic_or_paper="A Small Study of Prompt Templates",
        mode=TaskMode.PAPER_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=10, offline=True),
        target_path=pdf_path,
        draft_path=draft_path,
    )
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(task, config, corpus_dir=corpus_dir)
    assert outcome["status"] == "completed"
    state = _state(config, "e2e-draft")
    findings = list(state["findings"].values())
    categories = {finding["category"] for finding in findings}
    assert "citation_error" in categories, "fabricated citation must be detected"
    assert "unsupported_claim" in categories, "unsupported numeric claim must be detected"
    severities = {finding["severity"] for finding in findings if finding["category"] == "citation_error"}
    assert severities == {"high"}


# -- governance -------------------------------------------------------------
def test_step_budget_blocks_the_run(tmp_path, corpus_dir):
    task = ResearchTask(
        task_id="e2e-budget",
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=3, max_pages=4, max_steps=2, offline=True),
    )
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(task, config, corpus_dir=corpus_dir)
    assert outcome["status"] == "blocked"
    state = _state(config, "e2e-budget")
    assert any("budget" in diagnostic for diagnostic in state["diagnostics"])


def test_publish_gate_block_marks_run_as_blocked(tmp_path, corpus_dir):
    from rscholar.approval import ApprovalPolicy, DenyApprover, HumanApprovalGate
    from rscholar.audit import AuditLog
    from rscholar.agents.base import AgentContext
    from rscholar.agents.orchestrator import OrchestratorAgent
    from rscholar.state import SharedState
    from rscholar.tools.browser import BrowserTool, UrllibFetcher
    from rscholar.tools.retrieval import LocalIndex
    from rscholar.tools.sources import build_backends

    config = RunConfig(root=str(tmp_path))
    config.ensure_task_dir("e2e-gate")
    audit = AuditLog(os.path.join(config.task_dir("e2e-gate"), "audit.jsonl"))
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=DenyApprover(), audit=audit,
                             workspace_root=config.root)
    task = ResearchTask(
        task_id="e2e-gate",
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=10, offline=True),
    )
    shared = SharedState(task, config, audit, gate)
    browser = BrowserTool(fetcher=UrllibFetcher(), config=config, gate=gate, audit=audit,
                          allowed_domains=task.constraints.allowed_domains, max_pages=4)
    ctx = AgentContext(shared=shared, config=config, audit=audit, gate=gate, browser=browser,
                       backends=build_backends(offline=True, corpus_dir=corpus_dir), index=LocalIndex())
    outcome = OrchestratorAgent(config, audit).run(ctx)
    assert outcome["status"] == "blocked"
    assert os.path.exists(os.path.join(config.task_dir("e2e-gate"), "approval_request.json"))


def test_report_limitations_have_no_stray_foreign_script(tmp_path, corpus_dir):
    task = ResearchTask(
        task_id="e2e-text",
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=3, max_pages=4, max_steps=10, offline=True),
    )
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(task, config, corpus_dir=corpus_dir)
    assert outcome["status"] == "completed"
    report = _report(config, "e2e-text")
    assert "出自" not in report
    assert "كل نص في التقرير مستخرج من المستندات المسترجعة." in report
