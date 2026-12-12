"""Role 3 - CriticalReviewerAgent.

Audits three things and never anything else:

1. Attribution    - is every claim traceable to retrieved text?
2. Methodology   - is the study designed well enough to support its claims?
3. Coverage      - what did the search miss?

Findings are always linked to evidence ids, and a finding that cannot be
linked is explicitly marked as unsupported.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

from ..guardrails import (
    fabricated_markers,
    quote_is_verbatim,
    sentences_without_citation,
    unsupported_numeric_claims,
)
from ..schemas import EvidenceItem, FindingCategory, ReviewFinding, Severity, SourceRecord
from ..tools.retrieval import tokenize
from .base import AgentContext, AgentResult, BaseAgent

STAT_TERMS = ("p <", "p-value", "confidence interval", "significance", "standard deviation",
              "std. dev", "variance", "t-test", "anova", "wilcoxon", "mann-whitney",
              "bootstrap", "effect size", "الاختبار الإحصائي", "القيمة الاحتمالية")

REPRO_TERMS = ("code available", "github", "data available", "dataset available",
               "reproducib", "open-source", "open source", "codebase", "الشيفرة المصدرية")

POSITIVE_TERMS = ("outperform", "improve", "superior", "higher accuracy", "best",
                  "تفوق", "تحسن", "أفضل", "ارتفاع")
NEGATIVE_TERMS = ("worse", "underperform", "lower than", "decline", "drop", "inferior",
                  "دون", "أقل", "انخفاض", "تدهور")
METRIC_TERMS = ("accuracy", "f1", "f-score", "bleu", "rouge", "rmse", "mae", "auc",
                "precision", "recall", "correlation", " perplexity", "دقة", "الدقة")


class CriticalReviewerAgent(BaseAgent):
    name = "CriticalReviewerAgent"

    def execute(self, ctx: AgentContext) -> AgentResult:
        findings: List[ReviewFinding] = []
        findings.extend(self._audit_attribution(ctx))
        findings.extend(self._audit_methodology(ctx))
        findings.extend(self._audit_contradictions(ctx))
        findings.extend(self._audit_coverage(ctx))
        findings.extend(self._audit_draft(ctx))

        for finding in findings:
            ctx.shared.add_finding(finding)
        order = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}
        findings.sort(key=lambda f: (order[f.severity], f.category.value))
        return AgentResult(
            agent_name=self.name,
            summary=str(len(findings)) + " findings (" + str(sum(1 for f in findings if f.severity == Severity.HIGH))
            + " high severity)",
            produced=len(findings),
            metadata={"high": sum(1 for f in findings if f.severity == Severity.HIGH),
                      "medium": sum(1 for f in findings if f.severity == Severity.MEDIUM),
                      "low": sum(1 for f in findings if f.severity == Severity.LOW)},
        )

    # -- 1. attribution --------------------------------------------------
    def _audit_attribution(self, ctx: AgentContext) -> List[ReviewFinding]:
        findings = []
        for item in ctx.shared.state.evidence.values():
            corpus = ctx.corpus.get(item.source_id, "")
            if quote_is_verbatim(item.quote_excerpt, corpus):
                item.verified = True
                continue
            item.verified = False
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref=item.source_id,
                category=FindingCategory.UNSUPPORTED_CLAIM,
                severity=Severity.HIGH,
                rationale=("الاقتباس المرتبط بالمصدر " + item.source_id + " لم يُعثر عليه نصيًا في المستند "
                           "المسترجع، ما يعني أن الاستخراج غير موثوق ويجوز أن يكون مفبركًا."),
                recommendation="إعادة استخراج الاقتباس من المستند الأصلي والتحقق منه يدويًا قبل الاعتماد عليه.",
                evidence_ids=(item.evidence_id,),
                supported=False,
                detected_by=self.name,
            ))
        return findings

    # -- 2. methodology ---------------------------------------------------
    def _audit_methodology(self, ctx: AgentContext) -> List[ReviewFinding]:
        findings = []
        for record in ctx.shared.state.sources.values():
            evidence = [e for e in ctx.shared.state.evidence.values() if e.source_id == record.source_id]
            corpus = ctx.corpus.get(record.source_id, "").lower()
            if not evidence:
                continue
            has_dataset = any(e.dataset_note for e in evidence)
            has_method = any(e.methodology_note for e in evidence)
            has_limits = any(e.limitation_note or e.section_or_page.startswith("limitations") for e in evidence)
            if not has_dataset:
                findings.append(self._finding(
                    ctx, record, FindingCategory.METHODOLOGY, Severity.MEDIUM,
                    "لا يوجد وصف واضح للعينة أو قاعدة البيانات المستخدمة في " + record.source_id
                    + "، وهو نقص يمنع الحكم على قابلية التعميم.",
                    "أضف وصفًا صريحًا لحجم العينة ومصدرها وتوزيعها.",
                    evidence))
            if not has_method:
                findings.append(self._finding(
                    ctx, record, FindingCategory.METHODOLOGY, Severity.MEDIUM,
                    "التصميم المنهجي في " + record.source_id + " غير موثق في الأدلة المستخرجة.",
                    "وضّح التصميم التجريبي أو التحليلي وقارن بخط الأساس.",
                    evidence))
            if not any(term in corpus for term in STAT_TERMS):
                findings.append(self._finding(
                    ctx, record, FindingCategory.METHODOLOGY, Severity.MEDIUM,
                    "لا يظهر في " + record.source_id + " أي معالجة إحصائية للنتائج (دلالة، فترات ثقة، أو حجم أثر).",
                    "أضف الفحص الإحصائي المناسب ومستوى الدلالة مع حجم الأثر.",
                    evidence))
            if not any(term in corpus for term in REPRO_TERMS):
                findings.append(self._finding(
                    ctx, record, FindingCategory.METHODOLOGY, Severity.LOW,
                    "لا يوجد مؤشر على إتاحة الشيفرة أو البيانات في " + record.source_id + ".",
                    "احفظ رابط الشيفرة والبيانات ونسخة من إعدادات التجريب.",
                    evidence))
            if not has_limits:
                findings.append(self._finding(
                    ctx, record, FindingCategory.METHODOLOGY, Severity.LOW,
                    "لم يُستخرج أي قيد أو محدودية من " + record.source_id + ".",
                    "أضف قسمًا صريحًا للقيود وحدود الصلاحية.",
                    evidence))
        return findings

    def _finding(self, ctx: AgentContext, record: SourceRecord, category: FindingCategory,
                 severity: Severity, rationale: str, recommendation: str,
                 evidence: List[EvidenceItem]) -> ReviewFinding:
        return ReviewFinding(
            finding_id=ctx.shared.next_finding_id(),
            target_ref=record.source_id,
            category=category,
            severity=severity,
            rationale=rationale,
            recommendation=recommendation,
            evidence_ids=tuple(e.evidence_id for e in evidence[:6]),
            supported=bool(evidence),
            detected_by=self.name,
        )

    # -- 3. contradictions ------------------------------------------------
    def _audit_contradictions(self, ctx: AgentContext) -> List[ReviewFinding]:
        findings = []
        results = []
        for item in ctx.shared.state.evidence.values():
            note = (item.result_note or item.quote_excerpt or "").lower()
            metrics = [metric for metric in METRIC_TERMS if metric in note]
            if not metrics:
                continue
            polarity = 0
            if any(term in note for term in POSITIVE_TERMS):
                polarity = 1
            elif any(term in note for term in NEGATIVE_TERMS):
                polarity = -1
            results.append((item, metrics[0], polarity))
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                first, metric_a, pol_a = results[i]
                second, metric_b, pol_b = results[j]
                if metric_a != metric_b or pol_a == 0 or pol_b == 0 or pol_a == pol_b:
                    continue
                findings.append(ReviewFinding(
                    finding_id=ctx.shared.next_finding_id(),
                    target_ref=first.source_id + " vs " + second.source_id,
                    category=FindingCategory.GAP,
                    severity=Severity.MEDIUM,
                    rationale=("تباين في النتائج حول المقياس (" + metric_a + ") بين " + first.source_id
                               + " و" + second.source_id + "؛ قد يعكس اختلافًا في الإعداد المنهجي "
                               "أو تعارضًا يستحق التوضيح."),
                    recommendation="قارن الإعدادات التجريبية (العينة، المقياس، خط الأساس) قبل تفسير التباين.",
                    evidence_ids=(first.evidence_id, second.evidence_id),
                    supported=True,
                    detected_by=self.name,
                ))
        return findings

    # -- 4. coverage -----------------------------------------------------
    def _audit_coverage(self, ctx: AgentContext) -> List[ReviewFinding]:
        findings = []
        topic_tokens = [t for t in tokenize(ctx.shared.task.topic_or_paper) if len(t) > 3]
        corpus = " ".join(ctx.corpus.values()).lower()
        missing = [t for t in dict.fromkeys(topic_tokens) if t not in corpus]
        if missing:
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref=ctx.shared.task.topic_or_paper,
                category=FindingCategory.GAP,
                severity=Severity.MEDIUM,
                rationale=("محاور من موضوع البحث لم تغطيها المصادر المسترجعة: "
                           + ", ".join(missing[:8]) + "."),
                recommendation="وسّع الاستعلامات لتشمل هذه المحاور وأعد البحث في قواعد بيانات إضافية.",
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        if len(ctx.shared.state.sources) <= 2 and ctx.shared.task.mode.value == "literature_review":
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref="search_coverage",
                category=FindingCategory.GAP,
                severity=Severity.LOW,
                rationale="عدد المصادر المسترجعة قليل (" + str(len(ctx.shared.state.sources))
                          + ")، ما يجعل التعميم في المراجعة الأدبية ضعيفًا.",
                recommendation="وسّع نطاق البحث وزدّ ميزانية المصادر والصفحات.",
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        return findings

    # -- 5. user draft ----------------------------------------------------
    def _audit_draft(self, ctx: AgentContext) -> List[ReviewFinding]:
        findings = []
        draft_path = ctx.shared.task.draft_path
        if not draft_path or not os.path.exists(draft_path):
            return findings
        with open(draft_path, "r", encoding="utf-8") as handle:
            draft = handle.read()
        known = list(ctx.shared.state.sources.keys()) + list(ctx.shared.state.evidence.keys())
        for marker in fabricated_markers(draft, known):
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref="draft:" + marker,
                category=FindingCategory.CITATION_ERROR,
                severity=Severity.HIGH,
                rationale="الاقتباس [" + marker + "] في المسودة يشير إلى مصدر غير موجود في قائمة المصادر المسترجعة.",
                recommendation="احذف الاقتباس أو أضف المصدر المقابل من المصادر المسترجعة.",
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        corpus = " ".join(ctx.corpus.values())
        for missing in unsupported_numeric_claims(draft, corpus):
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref="draft:" + missing["claim"],
                category=FindingCategory.UNSUPPORTED_CLAIM,
                severity=Severity.HIGH,
                rationale="الرقم (" + missing["claim"] + ") الوارد في المسودة لا يظهر في أي نص مسترجع.",
                recommendation="تحقق من الرقم من المصدر الأصلي أو أزله من المسودة.",
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        for sentence in sentences_without_citation(draft)[:12]:
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref="draft:uncited",
                category=FindingCategory.UNSUPPORTED_CLAIM,
                severity=Severity.MEDIUM,
                rationale="جملة رقمية في المسودة بلا استشهاد: " + sentence[:160],
                recommendation="أضف استشهادًا ([S#]) لكل ادعاء رقمي.",
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        return findings
