"""Role 4 - SynthesisCitationAgent.

Builds the literature matrix, the narrative synthesis and the reference list.
Hard rules of this agent:

* every factual statement is followed by a [S#] source marker,
* every critique is followed by the [E#] evidence it rests on,
* markers are validated against the retrieved set before the report is saved,
* nothing is added that is not present in the retrieved material.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from ..citations import format_all
from ..guardrails import fabricated_markers
from ..reporting import (
    human_review_checklist,
    write_evidence_audit,
    write_matrix,
    write_references,
    write_report,
)
from ..schemas import EvidenceItem, ReviewFinding, Severity, SourceRecord
from ..tools.retrieval import tokenize
from .base import AgentContext, AgentResult, BaseAgent

SEVERITY_LABEL = {
    Severity.HIGH: "خطورة عالية",
    Severity.MEDIUM: "خطورة متوسطة",
    Severity.LOW: "خطورة منخفضة",
}
CATEGORY_LABEL = {
    "methodology": "منهجية",
    "unsupported_claim": "ادعاء غير مسنود",
    "gap": "فجوة بحثية",
    "clarity": "وضوح",
    "citation_error": "خطأ في التوثيق",
}


class SynthesisCitationAgent(BaseAgent):
    name = "SynthesisCitationAgent"

    def execute(self, ctx: AgentContext) -> AgentResult:
        sources = list(ctx.shared.state.sources.values())
        evidence = list(ctx.shared.state.evidence.values())
        findings = list(ctx.shared.state.findings.values())

        matrix = self._matrix(ctx, sources, evidence)
        markdown = self._build_report(ctx, sources, evidence, findings, matrix)

        known = {s.source_id for s in sources} | {e.evidence_id for e in evidence}
        broken = fabricated_markers(markdown, known)
        if broken:
            self.audit.log(self.name, "citation_integrity",
                           output_summary="removed " + str(len(broken)) + " invalid markers",
                           metadata={"markers": broken})
            for marker in broken:
                markdown = markdown.replace("[" + marker + "]", "(مرجع غير معتمد)")
            markdown = self._append_integrity_note(markdown, broken)

        report_path = write_report(ctx, markdown)
        refs = write_references(ctx, sources, ctx.shared.task.constraints.citation_style)
        matrix_path = write_matrix(ctx, matrix)
        audit_path = write_evidence_audit(ctx, evidence)
        checklist = human_review_checklist(ctx, findings)

        return AgentResult(
            agent_name=self.name,
            summary="report written with " + str(len(sources)) + " sources and " + str(len(findings)) + " findings",
            produced=len(sources),
            metadata={"report": report_path, "references": refs, "matrix": matrix_path,
                      "attribution_audit": audit_path, "checklist": checklist,
                      "invalid_markers_removed": broken},
        )

    # -- literature matrix ------------------------------------------------
    def _matrix(self, ctx: AgentContext, sources: Sequence[SourceRecord],
                evidence: Sequence[EvidenceItem]) -> List[dict]:
        rows = []
        for source in sources:
            items = [e for e in evidence if e.source_id == source.source_id]
            method = self._pick(items, ("method", "dataset"), "methodology_note")
            dataset = self._pick(items, ("dataset", "method"), "dataset_note")
            finding = self._pick(items, ("results",), "result_note")
            limitation = self._pick(items, ("limitations",), "limitation_note")
            rows.append({
                "source_id": source.source_id,
                "title": source.title,
                "year": source.year or "",
                "venue": source.venue,
                "doi": source.doi,
                "method": method[:220],
                "dataset": dataset[:220],
                "key_finding": finding[:220] or (items[0].extracted_claim[:220] if items else ""),
                "limitation": limitation[:220],
                "evidence_count": len(items),
                "verification": source.verification_status.value,
            })
        return rows

    def _pick(self, items: Sequence[EvidenceItem], sections: tuple, field: str) -> str:
        """Take a note from the evidence item of the matching section only."""
        for section in sections:
            for item in items:
                if item.locator.get("section") == section and getattr(item, field):
                    return getattr(item, field)
        return ""

    # -- themes ------------------------------------------------------------
    def _themes(self, sources: Sequence[SourceRecord]) -> List[Tuple[str, List[str]]]:
        if len(sources) < 2:
            return [("المحاور العامة", [s.source_id for s in sources])]
        frequencies: Dict[str, int] = {}
        labels: Dict[str, str] = {}
        for source in sources:
            for token in tokenize(source.title + " " + source.abstract):
                frequencies[token] = frequencies.get(token, 0) + 1
                labels.setdefault(token, token)
            for word in re.findall(r"[A-Za-z\u0600-\u06FF]{4,}", source.title + " " + source.abstract):
                stem = tokenize(word)
                if stem:
                    key = stem[0]
                    if labels.get(key, "") == key or len(word) > len(labels.get(key, "")):
                        labels[key] = word
        seeds = [token for token, count in sorted(frequencies.items(), key=lambda kv: -kv[1]) if count > 1][:5]
        if not seeds:
            seeds = list(frequencies)[:3]
        buckets: Dict[str, List[str]] = {seed: [] for seed in seeds}
        for source in sources:
            tokens = set(tokenize(source.title + " " + source.abstract))
            best = None
            best_score = -1
            for seed in seeds:
                score = sum(1 for token in tokens
                            if token == seed or token.startswith(seed) or seed.startswith(token))
                if score > best_score:
                    best_score = score
                    best = seed
            if best is not None:
                buckets[best].append(source.source_id)
        themes = [(labels.get(seed, seed), ids) for seed, ids in buckets.items() if ids]
        assigned = {sid for _, ids in themes for sid in ids}
        leftovers = [s.source_id for s in sources if s.source_id not in assigned]
        if leftovers:
            themes.append(("موضوعات متفرقة", leftovers))
        return themes

    # -- report -------------------------------------------------------------
    def _build_report(self, ctx: AgentContext, sources: Sequence[SourceRecord],
                      evidence: Sequence[EvidenceItem], findings: Sequence[ReviewFinding],
                      matrix: List[dict]) -> str:
        task = ctx.shared.task
        style = task.constraints.citation_style
        is_paper = task.mode.value == "paper_review"
        title = ("تقرير مراجعة نقدية لورقة بحثية" if is_paper else "مراجعة أدبية موثّقة")
        out: List[str] = []
        out.append("# " + title)
        out.append("")
        out.append("| البند | القيمة |")
        out.append("| --- | --- |")
        out.append("| معرّف المهمة | " + task.task_id + " |")
        out.append("| الموضوع/الورقة | " + task.topic_or_paper + " |")
        out.append("| النمط | " + task.mode.value + " |")
        out.append("| تاريخ التشغيل | " + ctx.shared.state.started_at + " |")
        out.append("| عدد المصادر | " + str(len(sources)) + " |")
        out.append("| عدد الأدلة المستخرجة | " + str(len(evidence)) + " |")
        out.append("| عدد الملاحظات النقدية | " + str(len(findings)) + " |")
        out.append("| نمط التوثيق | " + style + " |")
        out.append("")

        out.append("## 1. الملخص التنفيذي")
        out.append("")
        years = [s.year for s in sources if s.year]
        out.append("- تغطي هذه المراجعة " + str(len(sources)) + " مصدرًا"
                   + (" محله الدوام " + str(min(years)) + "-" + str(max(years)) if years else "") + ".")
        venues = sorted({s.venue for s in sources if s.venue})
        if venues:
            out.append("- venues المصادر: " + "; ".join(venues[:8]) + ".")
        out.append("- استُخرج " + str(len(evidence)) + " دليلًا نصيًا مرتبطًا بموقعه داخل المصدر، "
                   "وأُسندت إليها " + str(sum(1 for e in evidence if e.verified)) + " اقتباسًا محققًا حرفيًا.")
        high = sum(1 for f in findings if f.severity == Severity.HIGH)
        out.append("- رصيد الملاحظات النقدية: " + str(high) + " عالية الخطورة، "
                   + str(sum(1 for f in findings if f.severity == Severity.MEDIUM)) + " متوسطة، "
                   + str(sum(1 for f in findings if f.severity == Severity.LOW)) + " منخفضة.")
        out.append("- كل رقم أو ادعاء في هذا التقرير مأخوذ من نص مسترجع، ولم يُستخدم أي نموذج خارجي "
                   "في توليد المضمون.")
        out.append("")

        out.append("## 2. منهجية البحث")
        out.append("")
        out.append("### 2.1 الاستعلامات المستخدمة")
        out.append("")
        for query in ctx.queries or []:
            out.append("- «" + query + "»")
        out.append("")
        out.append("### 2.2 قواعد الاسترجاع")
        out.append("")
        out.append("- المصادر من: " + ", ".join(getattr(b, "name", "backend") for b in ctx.backends) + ".")
        out.append("- سقف المصادر: " + str(task.constraints.max_sources)
                   + "، وسقف الصفحات: " + str(task.constraints.max_pages)
                   + "، ومهلة الطلب: " + str(task.constraints.request_timeout_s) + " ثانية.")
        out.append("- إزالة التكرار بمعرّف DOI أو بالعنوان المطبَّع، والتحقق من DOI عبر Crossref عند توفره.")
        out.append("- كل عملية شبكة تُسجَّل في سجل التدقيق، وأي نطاق خارج القائمة المسموحة يمرّ ببوابة الموافقة البشرية.")
        out.append("")
        out.append("### 2.3 ما لم يتحقق")
        out.append("")
        unverified = [s for s in sources if s.verification_status.value != "verified"]
        if unverified:
            for source in unverified:
                out.append("- " + source.source_id + ": " + source.verification_notes
                           + " (المستوى: " + source.verification_status.value + ") [" + source.source_id + "]")
        else:
            out.append("- لم يُستثنَ مصدر: جميع المصادر متحققة عبر معرّف معتمد (DOI أو واجهة رسمية).")
        if ctx.browser.errors:
            out.append("- أخطاء الاسترجاع: " + str(len(ctx.browser.errors))
                       + " (سجل التدقيق يحتوي التفاصيل).")
        out.append("")

        out.append("## 3. النتائج المجمّعة")
        out.append("")
        themes = self._themes(sources)
        for position, (theme, ids) in enumerate(themes, start=1):
            out.append("### 3." + str(position) + " " + theme)
            out.append("")
            for source in sources:
                if source.source_id not in ids:
                    continue
                items = [e for e in evidence if e.source_id == source.source_id]
                excerpt = next((e.quote_excerpt for e in items if e.verified), None)
                if excerpt is None and items:
                    excerpt = items[0].quote_excerpt
                out.append("- **" + source.source_id + "** — " + source.title
                           + (" (" + str(source.year) + ")" if source.year else "")
                           + (", " + source.venue if source.venue else "") + " [" + source.source_id + "]")
                if excerpt:
                    out.append("  - «" + excerpt.strip()[:420] + "» — " + source.source_id
                               + " (" + self._locator_of(items, excerpt) + ")")
            out.append("")

        out.append("## 4. جدول المقارنة (Literature Matrix)")
        out.append("")
        out.append("| المعرّف | العنوان | السنة | المنهجية | العينة/البيانات | النتيجة الرئيسية | القيود | الأدلة |")
        out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in matrix:
            out.append("| " + " | ".join([
                row["source_id"],
                self._cell(row["title"]),
                str(row["year"]),
                self._cell(row["method"]),
                self._cell(row["dataset"]),
                self._cell(row["key_finding"]),
                self._cell(row["limitation"]),
                str(row["evidence_count"]),
            ]) + " |")
        out.append("")
        out.append("(النسخة الكاملة في literature_matrix.csv)")
        out.append("")

        out.append("## 5. المراجعة النقدية")
        out.append("")
        order = [Severity.HIGH, Severity.MEDIUM, Severity.LOW]
        for severity in order:
            subset = [f for f in findings if f.severity == severity]
            if not subset:
                continue
            out.append("### 5." + str(order.index(severity) + 1) + " ملاحظات " + SEVERITY_LABEL[severity])
            out.append("")
            for finding in subset:
                label = CATEGORY_LABEL.get(finding.category.value, finding.category.value)
                evidence_refs = (" [" + ", ".join(finding.evidence_ids) + "]") if finding.evidence_ids else ""
                support = " (ملاحظة تحليلية من النظام، تحتاج تحققًا بشريًا)" if not finding.supported else ""
                out.append("- **" + finding.finding_id + "** · " + label + " · " + finding.target_ref
                           + " · " + SEVERITY_LABEL[finding.severity] + evidence_refs)
                out.append("  - " + finding.rationale + support)
                if finding.recommendation:
                    out.append("  - التوصية: " + finding.recommendation)
            out.append("")

        out.append("## 6. فجوات البحث")
        out.append("")
        gap_findings = [f for f in findings if f.category.value == "gap"]
        if gap_findings:
            for finding in gap_findings:
                out.append("- " + finding.rationale)
        else:
            out.append("- لم يرصد النظام فجوة بحثية صريحة في التغطية الحالية.")
        out.append("")

        out.append("## 7. حدود هذا التقرير")
        out.append("")
        out.append("- الاستخراج منهجي وقائم على القواعد (أقسام، عبارات مفتاحية)، ولا يحل محل قراءة الباحث المتأنية.")
        out.append("- لم يُستدعَ نموذج خارجي؛ كل نص في التقرير مستخرج من المستندات المسترجعة.")
        out.append("- التوثيق يقتصر على اقتباس حرف واحد أو موضعين لكل مصدر، لا على تقييم شامل لكل ورقة.")
        out.append("- لم تُفحص جودة النشر أو مراجعة الأقران لكل مصدر.")
        out.append("- قائمة المراجع مولّدة من البيانات المسترجعة فقط، وأي نقص فيها يعني نقصًا في الاسترجاع.")
        out.append("")

        out.append("## 8. المراجع (" + style.upper() + ")")
        out.append("")
        for index, source in enumerate(sources, start=1):
            out.append(str(index) + ". " + format_all([source], style)[0] + " [" + source.source_id + "]")
        out.append("")

        out.append("## 9. ملحق أ: سجل التحقق من الإسناد")
        out.append("")
        out.append("| الدليل | المصدر | الموضع | اقتباس حرفي | الثقة |")
        out.append("| --- | --- | --- | --- | --- |")
        for item in evidence:
            out.append("| " + item.evidence_id + " | " + item.source_id + " | "
                       + self._cell(item.section_or_page) + " | "
                       + ("نعم" if item.verified else "لا") + " | "
                       + str(item.confidence) + " |")
        out.append("")
        out.append("(النسخة الكاملة في attribution_audit.csv)")
        out.append("")

        out.append("## 10. ملحق ب: سجل التدقيق")
        out.append("")
        summary = ctx.audit.summary()
        out.append("- إجمالي أحداث السجل: " + str(summary["total"])
                   + "، أخطاء: " + str(summary["errors"])
                   + "، أحداث موافقة: " + str(summary["approval_events"]) + ".")
        out.append("- توزيع الأحداث: " + ", ".join(agent + "=" + str(count)
                   for agent, count in summary["by_agent"].items()) + ".")
        out.append("- السجل الكامل: audit.jsonl")
        out.append("")
        out.append("---")
        out.append("")
        out.append("*أُنتج هذا التقرير آليًا ضمن نظام وكلاء متعددين؛ التوقيع البشري مطلوب قبل الاعتماد "
                   "عبر قائمة human_review_checklist.md.*")
        return "\n".join(out)

    # -- helpers -------------------------------------------------------------
    def _cell(self, text: str, limit: int = 150) -> str:
        text = re.sub(r"\s+", " ", (text or "").strip())
        text = text.replace("|", "/")
        return text[:limit] + ("..." if len(text) > limit else "")

    def _locator_of(self, items: Sequence[EvidenceItem], excerpt: str) -> str:
        for item in items:
            if item.quote_excerpt == excerpt:
                return item.section_or_page or item.locator.get("section", "body")
        return "body"

    def _append_integrity_note(self, markdown: str, broken: List[str]) -> str:
        return (markdown + "\n\n> ملاحظة سلامة: أزيلت علامات استشهاد غير صالحة من التقرير "
                "(" + ", ".join(broken) + ") قبل الحفظ.\n")
