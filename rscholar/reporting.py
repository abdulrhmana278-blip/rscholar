"""Artefact writers: report, references, matrix, checklist, run summary.

All functions take the agent context and write inside the run workspace only.
"""

from __future__ import annotations

import csv
import json
from typing import Dict, List, Sequence

from .citations import format_all, format_bibtex
from .schemas import EvidenceItem, ReviewFinding, Severity, SourceRecord


def write_report(ctx, markdown: str) -> str:
    path = ctx.shared.artifact_path("report.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(markdown)
    ctx.shared.register_artifact(path, kind="report")
    return path


def write_references(ctx, sources: Sequence[SourceRecord], style: str) -> Dict[str, str]:
    refs = format_all(sources, style)
    text_path = ctx.shared.artifact_path("references_" + style + ".txt")
    with open(text_path, "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(refs) + "\n")
    ctx.shared.register_artifact(text_path, kind="references")
    if style == "bibtex":
        bib_path = text_path
    else:
        bib_path = ctx.shared.artifact_path("references.bib")
        with open(bib_path, "w", encoding="utf-8") as handle:
            handle.write("\n\n".join(format_bibtex(source) for source in sources) + "\n")
        ctx.shared.register_artifact(bib_path, kind="references-bibtex")
    return {"style": text_path, "bibtex": bib_path}


def write_matrix(ctx, rows: List[dict]) -> str:
    path = ctx.shared.artifact_path("literature_matrix.csv")
    fields = ["source_id", "title", "year", "venue", "doi", "method", "dataset",
              "key_finding", "limitation", "evidence_count", "verification"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    ctx.shared.register_artifact(path, kind="literature-matrix")
    return path


def write_evidence_audit(ctx, items: Sequence[EvidenceItem]) -> str:
    path = ctx.shared.artifact_path("attribution_audit.csv")
    fields = ["evidence_id", "source_id", "locator", "verified", "confidence", "quote_excerpt"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in items:
            writer.writerow({
                "evidence_id": item.evidence_id,
                "source_id": item.source_id,
                "locator": item.section_or_page,
                "verified": str(item.verified),
                "confidence": item.confidence,
                "quote_excerpt": item.quote_excerpt[:300],
            })
    ctx.shared.register_artifact(path, kind="attribution-audit")
    return path


def human_review_checklist(ctx, findings: Sequence[ReviewFinding]) -> str:
    """The hand-off list a human researcher must sign off before publication."""
    high = [f for f in findings if f.severity == Severity.HIGH]
    lines = [
        "# قائمة المراجعة البشرية (Human-in-the-Loop sign-off)",
        "",
        "المهمة: " + ctx.shared.task.task_id,
        "",
        "## بنود لا يجوز نشر التقرير قبل مراجعتها",
        "",
    ]
    if not high:
        lines.append("- لا توجد ملاحظات عالية الخطورة.")
    for finding in high:
        lines.append("- [" + finding.finding_id + "] (" + finding.severity.value + ") "
                     + finding.target_ref + ": " + finding.rationale)
    lines.extend([
        "",
        "## تحققات إلزامية قبل الاعتماد النهائي",
        "",
        "- [ ] التحقق من أن كل اقتباس في التقرير موجود حرفيًا في المصدر (سجل الإسناد).",
        "- [ ] مراجعة الاستعلامات المستخدمة وتوسيعها إن لزم.",
        "- [ ] التحقق من دقة أرقام النتائج في الجداول من مصادرها الأصلية.",
        "- [ ] اعتماد نمط التوثيق المطلوب (APA/Chicago/MLA/BibTeX).",
        "- [ ] مراجعة ما لم يتحقق منه النظام: صفحات لم تُفتح، مصادر بلا نص كامل.",
        "",
    ])
    path = ctx.shared.artifact_path("human_review_checklist.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    ctx.shared.register_artifact(path, kind="human-checklist")
    return path


def write_approval_request(ctx, reason: str) -> str:
    path = ctx.shared.artifact_path("approval_request.json")
    payload = {
        "task_id": ctx.shared.task.task_id,
        "topic": ctx.shared.task.topic_or_paper,
        "requested_at": ctx.shared.state.started_at,
        "reason": reason,
        "status": "pending_human_decision",
        "actions_requiring_approval": [
            {"action": "publish_artifact", "resource": "report.md", "risk": "sensitive"},
        ],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    ctx.shared.register_artifact(path, kind="approval-request")
    return path


def write_run_summary(ctx, extra: dict) -> str:
    path = ctx.shared.artifact_path("run_summary.json")
    shared = ctx.shared
    summary = {
        "task_id": shared.task.task_id,
        "topic_or_paper": shared.task.topic_or_paper,
        "mode": shared.task.mode.value,
        "status": shared.state.status.value,
        "steps_used": shared.state.steps_used,
        "budget_steps": shared.state.budget_steps,
        "sources": len(shared.state.sources),
        "evidence": len(shared.state.evidence),
        "findings": len(shared.state.findings),
        "artifacts": shared.state.artifacts,
        "diagnostics": shared.state.diagnostics,
        "approvals": shared.state.approvals,
    }
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    ctx.shared.register_artifact(path, kind="run-summary")
    return path
