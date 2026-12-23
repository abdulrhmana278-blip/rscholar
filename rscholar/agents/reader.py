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

from ..guardrails import quote_is_verbatim, quote_match
from ..i18n import language_label, normalize_language
from ..llm.client import extract_json
from ..llm.context import BoundedContext
from ..schemas import EvidenceItem, SourceRecord
from ..tools.retrieval import Chunk, Chunker
from .base import AgentContext, AgentResult, BaseAgent

EXTRACT_SYSTEM_PROMPT = """You are an evidence extraction engine for an academic literature review.
Language: {language}. Write claim and notes in that language; quotes stay exactly as they appear.
You receive numbered chunks taken from one source. Return a single JSON object:
{"evidence": [{"section": "abstract|introduction|method|dataset|results|limitations|conclusion",
  "quote_excerpt": "...", "claim": "...", "methodology_note": "...",
  "dataset_note": "...", "result_note": "...", "limitation_note": "...", "confidence": 0.0}]}

Rules you must follow:
1. quote_excerpt must be copied character for character from the chunks you were given.
2. If a field is not supported by the chunks, return an empty string for it.
3. Never state a number, sample size or metric that does not appear in the chunks.
4. Do not add commentary, explanation or markdown outside the JSON object.
5. At most {max_items} evidence items, ordered by importance.
6. Keep every note under 160 characters and every quote under 400 characters: a short
   reply is what makes the JSON finish instead of being cut off."""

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

EVIDENCE_MODES = ("auto", "deterministic", "llm", "both")


def _quote_key(quote: str) -> str:
    """Whitespace and case insensitive identity for a quote, for de-duplication."""
    return re.sub(r"\s+", " ", (quote or "").strip().lower())


HEADER_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+)?([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF \-]{1,48})\s*$")


class ReaderEvidenceAgent(BaseAgent):
    name = "ReaderEvidenceAgent"

    def execute(self, ctx: AgentContext) -> AgentResult:
        chunker = Chunker(chunk_size=ctx.config.chunk_size, chunk_overlap=ctx.config.chunk_overlap)
        mode = (getattr(ctx.config, "llm_evidence_mode", "auto") or "auto").lower()
        if mode not in EVIDENCE_MODES:
            ctx.notes.append("unknown evidence mode " + mode + ", using auto")
            mode = "auto"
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
            items = self._evidence_items(ctx, record, text, pages, mode)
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

    # -- which extractor runs ---------------------------------------------
    def _evidence_items(self, ctx: AgentContext, record: SourceRecord, text: str,
                        pages, mode: str) -> List[EvidenceItem]:
        """Pick the extractor explicitly instead of falling back silently.

        ``auto``           the model when it is available, otherwise the rules
                           (the published behaviour)
        ``deterministic``  the rules only; the model is never asked
        ``llm``            the model only; if it is unavailable or returns
                           nothing usable this source contributes no evidence,
                           and that is recorded rather than replaced
        ``both``           the rules first, then whatever the model adds that
                           is not already there

        The old ``_llm_extract(...) or _extract(...)`` made a fair comparison
        impossible: one model item cancelled the deterministic pass for the
        whole source.
        """
        if mode == "deterministic":
            return self._extract(ctx, record, text, pages=pages)
        if mode == "llm":
            items = self._llm_extract(ctx, record, text)
            if not items:
                self.audit.log(self.name, "llm_extraction_empty",
                               output_summary="mode llm: the model produced no usable evidence",
                               metadata={"source_id": record.source_id})
            return items
        if mode == "both":
            # The deterministic pass is the original: its quote is the one the
            # guard measured, so a model item for the same quote enriches that
            # item instead of replacing it. De-duplicating by quote alone used to
            # throw the enrichment away, which is the one thing the model adds.
            base = self._extract(ctx, record, text, pages=pages)
            by_quote = {_quote_key(item.quote_excerpt): item for item in base
                        if _quote_key(item.quote_excerpt)}
            merged = list(base)
            enriched = 0
            for item in self._llm_extract(ctx, record, text):
                key = _quote_key(item.quote_excerpt)
                if not key:
                    self.audit.log(self.name, "llm_evidence_rejected",
                                   output_summary="the model returned an item without a quote",
                                   metadata={"source_id": record.source_id,
                                             "evidence_id": item.evidence_id})
                    continue
                existing = by_quote.get(key)
                if existing is not None:
                    fields = self._merge_evidence(ctx, record, existing, item)
                    enriched += 1 if fields else 0
                    continue
                by_quote[key] = item
                merged.append(item)
            if enriched:
                self.audit.log(self.name, "evidence_merged",
                               output_summary=str(enriched) + " deterministic items enriched by the model",
                               metadata={"source_id": record.source_id, "enriched": enriched})
            return merged
        return self._llm_extract(ctx, record, text) or self._extract(ctx, record, text, pages=pages)

    # fields the model may fill in on an item the rules already produced
    MERGE_FIELDS = ("methodology_note", "dataset_note", "result_note", "limitation_note")

    def _merge_evidence(self, ctx: AgentContext, record: SourceRecord,
                        target: EvidenceItem, extra: EvidenceItem) -> List[str]:
        """Add what the model found to the deterministic item, without replacing it.

        Only empty fields are filled. The quote stays the one the guard
        measured, the verification verdict stays the one the reviewer will
        reach, and the confidence is not raised on the model's word: the item
        is the rules' item with more of its notes written. What was filled, and
        which model item filled it, is recorded in the audit trail.
        """
        fields: List[str] = []
        for field in self.MERGE_FIELDS:
            if getattr(target, field, "") or not getattr(extra, field, ""):
                continue
            setattr(target, field, getattr(extra, field))
            fields.append(field)
        if not target.extracted_claim and extra.extracted_claim:
            target.extracted_claim = extra.extracted_claim
            fields.append("extracted_claim")
        if not fields:
            self.audit.log(self.name, "llm_evidence_rejected",
                           output_summary="the model item added nothing to the existing one",
                           metadata={"source_id": record.source_id,
                                     "evidence_id": target.evidence_id,
                                     "model_evidence_id": extra.evidence_id})
            return fields
        locator = dict(target.locator or {})
        locator.setdefault("model_evidence", []).append(extra.evidence_id)
        target.locator = locator
        self.audit.log(self.name, "evidence_merged",
                       output_summary="model notes added to a deterministic item",
                       metadata={"source_id": record.source_id,
                                 "evidence_id": target.evidence_id,
                                 "model_evidence_id": extra.evidence_id,
                                 "fields": fields})
        return fields

    # -- model assisted extraction ---------------------------------------
    def _llm_extract(self, ctx: AgentContext, record: SourceRecord, text: str) -> List[EvidenceItem]:
        """Ask the model for deeper evidence, then keep only what is verbatim.

        The model proposes; the guard disposes. A proposed quote that does not
        occur in the source text is dropped and logged, never published.
        """
        if ctx.llm is None or not ctx.llm.available():
            return []
        bundle = BoundedContext(ctx.index, max_chars=ctx.config.llm_context_chars,
                                max_items=10).build(
            query=record.title + " " + (record.abstract or ""),
            source_ids=[record.source_id])
        if not bundle.items:
            return []
        payload = ("SOURCE " + record.source_id + ": " + record.title + "\n\n"
                   + "CHUNKS:\n" + bundle.render())
        lang = normalize_language(ctx.shared.task.constraints.language)
        max_items = max(1, int(getattr(ctx.config, "llm_max_evidence_per_source", 8) or 8))
        prompt = (EXTRACT_SYSTEM_PROMPT.replace("{language}", language_label(lang))
                  .replace("{max_items}", str(max_items)))
        response = ctx.ask_llm(self.name, prompt, payload, response_format="json")
        if not response.ok:
            ctx.notes.append("llm extraction unavailable for " + record.source_id + ": " + response.error)
            return []
        parsed = extract_json(response.text)
        if not isinstance(parsed, (dict, list)):
            self.audit.log(self.name, "llm_parse_failed", output_summary="response was not a JSON object",
                           metadata={"source_id": record.source_id})
            return []
        items: List[EvidenceItem] = []
        rejected = 0
        # a model may answer with the bare array the schema asked to be wrapped,
        # and may answer with more items than asked for: both are handled
        proposed = parsed if isinstance(parsed, list) else (parsed.get("evidence") or [])
        if not isinstance(proposed, list):
            proposed = []
        for raw in proposed[:max_items]:
            if not isinstance(raw, dict):
                continue
            quote = str(raw.get("quote_excerpt", "")).strip()
            if not quote:
                continue
            if not quote_is_verbatim(quote, text):
                rejected += 1
                self.audit.log(self.name, "llm_quote_rejected",
                               output_summary="proposed quote absent from source",
                               metadata={"source_id": record.source_id, "quote": quote[:140]})
                continue
            try:
                confidence = float(raw.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            section = str(raw.get("section", "") or "llm")
            items.append(EvidenceItem(
                evidence_id=ctx.shared.next_evidence_id(),
                source_id=record.source_id,
                section_or_page=section,
                quote_excerpt=quote,
                extracted_claim=str(raw.get("claim", ""))[:320],
                methodology_note=str(raw.get("methodology_note", ""))[:320],
                dataset_note=str(raw.get("dataset_note", ""))[:320],
                result_note=str(raw.get("result_note", ""))[:320],
                limitation_note=str(raw.get("limitation_note", ""))[:320],
                confidence=max(0.0, min(confidence, 0.85)),
                locator={"section": section, "kind": "llm",
                         "context_refs": [i.ref for i in bundle.items]},
                verified=True,
                verification="verified",
                quote_match={"quality": "exact", "matched_chars": len(quote),
                             "length": len(quote), "offset": -1, "reason": ""},
            ))
        if rejected:
            ctx.notes.append("llm evidence rejected (" + str(rejected) + ") for " + record.source_id)
        return items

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
            match = quote_match(pick, text)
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
                verification="verified" if match["quality"] == "exact" else "quote_mismatch",
                quote_match=match,
            ))
        # A document that exposes no explicit section headings still deserves one
        # abstract-level evidence item taken from the opening paragraph.
        if not items and text.strip():
            opening = self._sentences(text)[:2]
            if opening:
                match = quote_match(opening[0], text)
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
                    verification="verified" if match["quality"] == "exact" else "quote_mismatch",
                    quote_match=match,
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
        # A quote that is not fully verbatim is not "less confident", it is
        # unverified: it gets no confidence at all and never reaches the body.
        if not quote_is_verbatim(pick, full_text):
            return 0.0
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
                "verification": item.verification,
                "quote_match": item.quote_match,
            }, handle, ensure_ascii=False, indent=2)
        ctx.shared.register_artifact(path, kind="evidence")
        return path
