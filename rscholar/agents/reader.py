"""Role 2 - ReaderEvidenceAgent.

Reads the retrieved documents, chunks them, indexes them, and produces
EvidenceItem objects. Every evidence item carries a verbatim excerpt, so the
reviewer stage can verify that the wording really exists in the source.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from ..guardrails import quote_is_verbatim
from ..schemas import EvidenceItem, SourceRecord
from ..tools.retrieval import Chunk, Chunker
from .base import AgentContext, AgentResult, BaseAgent

SECTION_KEYWORDS = {
    "abstract": (r"abstract", r"ملخص", r"المستخلص"),
    "introduction": (r"introduction", r"مقدمة", r"المقدمة", r"مقدمه"),
    "related work": (r"related work", r"literature review", r"الأعمال السابقة", r"مراجعة الأدبيات"),
    "method": (r"method", r"methodolog", r"materials and methods", r"experimental setup",
               r"experimental design", r"approach", r"model architecture", r"المنهجية", r"الطريقة"),
    "dataset": (r"dataset", r"data collection", r"corpus", r"benchmark", r"البيانات", r"مجموعة البيانات"),
    "experiment": (r"experiment", r"evaluation", r"setup", r"implementation", r"التجربة", r"التجارب"),
    "results": (r"result", r"finding", r"performance", r"ablation", r"النتائج", r"نتائج"),
    "discussion": (r"discussion", r"analysis", r"implication", r"المناقشة"),
    "limitations": (r"limitation", r"threats to validity", r"caveat", r"القيود", r"حدود الدراسة"),
    "conclusion": (r"conclusion", r"future work", r"outlook", r"الخاتمة", r"الخلاصة"),
    "references": (r"^\s*references\s*$", r"^\s*bibliography\s*$", r"المراجع"),
}

METHOD_KEYWORDS = (
    "we used", "we train", "we collected", "we conduct", "we evaluate", "we compare",
    "we held", "we varied", "we measured", "we annotated", "we code", "we survey",
    "dataset", "sample", "participants", "cross-validation", "baseline", "hyperparameter",
    "statistical", "regression", "classifier", "interview", "survey", "protocol", "corpus",
    "استخدمنا", "استُخدِم", "جمعنا", "قمنا", "عينة", "منهجية", "اختبار", "حجم",
    "نموذج", "تقييم", "مقارنة", "أسئلة", "نصوص", "حالة", "انٱ",
)

DATASET_PATTERN = re.compile(
    r"(?:\bn\s*=\s*[\d,]{1,9}\b|\b[\d,]{3,9}\s+(?:participants|samples|documents|instances|records|"
    r"images|papers|patients|users|responses|articles|queries)\b|"
    r"(?:dataset|corpus|benchmark)\s+(?:of|with|containing)\s+[\d,]{1,9})",
    re.IGNORECASE,
)

RESULT_KEYWORDS = (
    "outperform", "improve", "accuracy", "precision", "recall", "f1", "bleu", "rouge",
    "significant", "p-value", "p <", "correlation", "accuracy of", "achiev", "reduce",
    "تفوق", "تحسن", "دقة", "ارتفاع", "انخفاض", "دلالة",
)

LIMITATION_KEYWORDS = (
    "limitation", "future work", "does not", "not evaluated", "assumption", "threats to validity",
    "we leave", "remains open", "small sample", "single dataset", "bias",
    "قيود", "محدودية", "لم نقيّم", "افتراض", "مستقبل",
)

HEADER_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+)?([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF \-]{1,48})\s*$")


class ReaderEvidenceAgent(BaseAgent):
    name = "ReaderEvidenceAgent"

    def execute(self, ctx: AgentContext) -> AgentResult:
        chunker = Chunker(chunk_size=ctx.config.chunk_size, chunk_overlap=ctx.config.chunk_overlap)
        created = 0
        indexed = 0
        for record in list(ctx.shared.state.sources.values()):
            document = ctx.documents.get(record.source_id)
            text = ctx.corpus.get(record.source_id, "") or record.abstract
            if not text.strip():
                self.audit.log(self.name, "skip_source", output_summary="no text available",
                               metadata={"source_id": record.source_id})
                continue
            pages = document.pages if document and document.pages else None
            chunks = ctx.index.add_document(record.source_id, text, pages=pages, chunker=chunker)
            ctx.chunk_count[record.source_id] = len(chunks)
            indexed += len(chunks)
            items = self._extract(ctx, record, text, pages=pages)
            for item in items:
                ctx.shared.add_evidence(item)
                self._save_evidence(ctx, item)
                created += 1
        ctx.notes.append("indexed " + str(indexed) + " chunks and extracted " + str(created) + " evidence items")
        return AgentResult(
            agent_name=self.name,
            summary="extracted " + str(created) + " evidence items from " + str(indexed) + " chunks",
            produced=created,
            metadata={"chunks": indexed},
        )

    # -- section detection ---------------------------------------------
    def _detect_sections(self, text: str) -> Dict[str, str]:
        sections: Dict[str, List[str]] = {}
        current = "body"
        for line in (text or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            header = self._as_header(stripped)
            if header:
                current = header
                sections.setdefault(current, [])
                continue
            sections.setdefault(current, []).append(stripped)
        return {name: "\n".join(lines) for name, lines in sections.items()}

    def _as_header(self, line: str) -> Optional[str]:
        if len(line) > 60 or line.endswith((".", ",", ";")):
            return None
        match = HEADER_RE.match(line)
        if not match:
            return None
        candidate = match.group(1).strip().lower()
        for name, patterns in SECTION_KEYWORDS.items():
            for pattern in patterns:
                if pattern.startswith("^"):
                    if re.search(pattern, line.lower()):
                        return name
                elif re.search(pattern, candidate):
                    return name
        return None

    # -- extraction -----------------------------------------------------
    def _extract(self, ctx: AgentContext, record: SourceRecord, text: str,
                 pages: Optional[List[tuple]]) -> List[EvidenceItem]:
        sections = self._detect_sections(text)
        items: List[EvidenceItem] = []
        wanted = ("abstract", "method", "dataset", "results", "limitations", "conclusion")
        for name in wanted:
            body = sections.get(name, "")
            if not body.strip():
                continue
            sentences = self._sentences(body)
            if not sentences:
                continue
            pick, kind = self._best_sentence(sentences, name)
            if not pick:
                continue
            evidence_id = ctx.shared.next_evidence_id()
            items.append(EvidenceItem(
                evidence_id=evidence_id,
                source_id=record.source_id,
                section_or_page=self._locator(name, pages),
                quote_excerpt=pick,
                extracted_claim=pick[:320],
                methodology_note=self._note(sentences, METHOD_KEYWORDS, name),
                dataset_note=self._dataset_note(sentences),
                result_note=self._note(sentences, RESULT_KEYWORDS, name),
                limitation_note=self._note(sentences, LIMITATION_KEYWORDS, name),
                confidence=self._confidence(kind, pick, text),
                locator={"section": name, "kind": kind, "chars": len(pick)},
            ))
        # A document that exposes no explicit section headings still deserves one
        # abstract-level evidence item taken from the opening paragraph.
        if not items and text.strip():
            opening = self._sentences(text)[:2]
            if opening:
                items.append(EvidenceItem(
                    evidence_id=ctx.shared.next_evidence_id(),
                    source_id=record.source_id,
                    section_or_page="body",
                    quote_excerpt=opening[0],
                    extracted_claim=opening[0][:320],
                    methodology_note=self._note(self._sentences(text), METHOD_KEYWORDS, "body"),
                    dataset_note=self._dataset_note(self._sentences(text)),
                    result_note=self._note(self._sentences(text), RESULT_KEYWORDS, "body"),
                    limitation_note=self._note(self._sentences(text), LIMITATION_KEYWORDS, "body"),
                    confidence=0.4,
                    locator={"section": "body", "kind": "fallback"},
                ))
        return items

    def _locator(self, section: str, pages: Optional[List[tuple]]) -> str:
        if pages:
            return section + " (PDF)"
        return section

    def _sentences(self, text: str) -> List[str]:
        from ..tools.text import split_sentences
        return split_sentences(text)

    def _best_sentence(self, sentences: List[str], section: str) -> Tuple[Optional[str], str]:
        keywords = {
            "method": METHOD_KEYWORDS,
            "dataset": METHOD_KEYWORDS + ("dataset", "corpus"),
            "results": RESULT_KEYWORDS,
            "limitations": LIMITATION_KEYWORDS,
            "conclusion": RESULT_KEYWORDS,
            "abstract": RESULT_KEYWORDS + METHOD_KEYWORDS,
        }.get(section, ())
        best = None
        best_score = 0.0
        for index, sentence in enumerate(sentences):
            if len(sentence) < 40:
                continue
            lowered = sentence.lower()
            score = sum(1 for keyword in keywords if keyword in lowered)
            score += max(0, 0.6 - index * 0.05)
            if score > best_score:
                best_score = score
                best = sentence
        kind = "section-sentence"
        if section == "limitations" and best_score < 1:
            best = sentences[0] if sentences else None
            kind = "section-first"
        return best, kind

    def _note(self, sentences: List[str], keywords: tuple, section: str) -> str:
        for sentence in sentences:
            lowered = sentence.lower()
            if any(keyword in lowered for keyword in keywords):
                return sentence[:320]
        return ""

    def _dataset_note(self, sentences: List[str]) -> str:
        for sentence in sentences:
            match = DATASET_PATTERN.search(sentence)
            if match:
                return (sentence[:120] + " ... " + match.group(0)) if len(sentence) > 140 else sentence[:320]
        return ""

    def _confidence(self, kind: str, pick: str, full_text: str) -> float:
        if not quote_is_verbatim(pick, full_text):
            return 0.2
        if kind == "section-sentence":
            return 0.75
        return 0.5

    def _save_evidence(self, ctx: AgentContext, item: EvidenceItem) -> str:
        base = ctx.config.ensure_task_dir(ctx.shared.task.task_id)
        path = os.path.join(base, "evidence", item.evidence_id + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({
                "evidence_id": item.evidence_id,
                "source_id": item.source_id,
                "section_or_page": item.section_or_page,
                "quote_excerpt": item.quote_excerpt,
                "extracted_claim": item.extracted_claim,
                "methodology_note": item.methodology_note,
                "dataset_note": item.dataset_note,
                "result_note": item.result_note,
                "limitation_note": item.limitation_note,
                "confidence": item.confidence,
                "locator": item.locator,
                "verified": item.verified,
            }, handle, ensure_ascii=False, indent=2)
        ctx.shared.register_artifact(path, kind="evidence")
        return path
