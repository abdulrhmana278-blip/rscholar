"""Role 4 - SynthesisCitationAgent.

Builds the literature matrix, the narrative synthesis and the reference list.
Hard rules of this agent:

* every factual statement is followed by a [S#] source marker,
* every critique is followed by the [E#] evidence it rests on,
* markers are validated against the retrieved set before the report is saved,
* nothing is added that is not present in the retrieved material.

The report language (Arabic or English) is a task level setting; the model is
asked for the same language the deterministic text uses.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..citations import format_all
from ..i18n import language_label, normalize_language, t, t_list
from ..guardrails import unknown_marker_counts
from ..integrity import check_report
from ..numbers import canonical_number, numbers_in_text
from ..llm.client import extract_json
from ..llm.context import BoundedContext, ContextItem
from ..llm.grounding import GroundingGuard, build_source_maps, clean_theme_name
from ..reporting import (
    human_review_checklist,
    write_evidence_audit,
    write_matrix,
    write_number_provenance,
    write_references,
    write_report,
)
from ..schemas import EvidenceItem, ReviewFinding, Severity, SourceRecord
from ..tools.retrieval import tokenize
from .base import AgentContext, AgentResult, BaseAgent
from .reviewer import finding_body, text_similarity

SEVERITY_LABEL = {
    Severity.HIGH: "sev_high",
    Severity.MEDIUM: "sev_medium",
    Severity.LOW: "sev_low",
}
REVIEW_MODE_LINE = {
    "llm": "review_mode_llm",
    "both": "review_mode_both",
    "deterministic": "review_mode_deterministic",
}
CATEGORY_LABEL = {
    "methodology": "cat_methodology",
    "unsupported_claim": "cat_unsupported_claim",
    "gap": "cat_gap",
    "clarity": "cat_clarity",
    "citation_error": "cat_citation_error",
}

SYNTHESIS_SYSTEM_PROMPT = """You write an academic synthesis for a literature review.
Language: {language}. Write the narrative, the bullets and the theme paragraphs in that language.
You receive the retrieved sources and the verbatim evidence items. Return one JSON object:
{"executive_bullets": ["..."], "themes": [{"theme": "...", "paragraph": "..."}], "gaps": ["..."]}

Rules you must follow:
1. Keep every statement tied to the sources: cite them as [S1] and the evidence as [E1].
   The only permitted citation forms are [S#] and [E#]. Never write any other marker form -
   no [C1], no [R2], no [1], no bare numbers in brackets: a marker in another form is removed
   from the report and counted as an error.
2. Use only the sources and evidence ids you were given; never invent one.
3. Use a number only if it appears in the evidence text.
4. If you quote, quote character for character from the evidence text.
5. Compare the sources objectively, including where they disagree.
6. Return no markdown fences and no text outside the JSON object."""


# Bounds on what the model may put into the narrative. A JSON field is not a
# list because the prompt asked for one: a model answers with a string, a dict,
# a list of dicts where strings were asked for, or forty bullets. Each shape is
# checked, each rejection is recorded with its reason, and the caps keep a
# runaway reply out of the report.
MAX_NARRATIVE_BULLETS = 8
MAX_NARRATIVE_THEMES = 8
MAX_NARRATIVE_GAPS = 8
MAX_BULLET_CHARS = 400
MAX_PARAGRAPH_CHARS = 1600


class SynthesisCitationAgent(BaseAgent):
    name = "SynthesisCitationAgent"

    def execute(self, ctx: AgentContext) -> AgentResult:
        sources = list(ctx.shared.state.sources.values())
        evidence = list(ctx.shared.state.evidence.values())
        findings = list(ctx.shared.state.findings.values())
        lang = normalize_language(ctx.shared.task.constraints.language)

        matrix = self._matrix(ctx, sources, evidence)
        # The numbers the report prints about itself (counts, caps, confidences,
        # audit totals) are collected before anything else is logged, so the
        # guard and the report agree on them. The narrative is written after
        # this point, so it gets its own pass: its audit events move the totals
        # the report will print, and a stale set would flag the report's own
        # count as an unsupported number.
        narrative_values = self._system_values(ctx, sources, evidence, findings)
        narrative = self._llm_narrative(ctx, sources, evidence, narrative_values)
        markdown = self._build_report(ctx, sources, evidence, findings, matrix, narrative)
        # Collected from the finished report, not from a state before it: the
        # report prints its own audit totals, and building it writes events.
        # A set captured earlier than the text it describes is how a report's
        # own count ends up flagged as an unsupported number.
        system_values = self._system_values(ctx, sources, evidence, findings)

        known = {s.source_id for s in sources} | {e.evidence_id for e in evidence}
        number_mark = t("number_unsupported_mark", lang)
        integrity = check_report(markdown, evidence=evidence, sources=sources, corpus=ctx.corpus,
                                 system_values=system_values, known_markers=known,
                                 findings=findings, extra_texts=self._quoted_texts(ctx, narrative),
                                 number_mark=number_mark)
        markdown = integrity.apply(markdown, number_mark=number_mark)
        if not integrity.clean():
            markdown = self._insert_integrity_banner(markdown, integrity, lang)
            self.audit.log(self.name, "citation_integrity",
                           output_summary="report marked partial: "
                           + str(integrity.issue_count()) + " integrity issues",
                           metadata=integrity.counts())
        else:
            self.audit.log(self.name, "citation_integrity",
                           output_summary="every marker resolves, every number has a provenance",
                           metadata=integrity.counts())
        ctx.shared.record_integrity(integrity)

        report_path = write_report(ctx, markdown)
        refs = write_references(ctx, sources, ctx.shared.task.constraints.citation_style)
        matrix_path = write_matrix(ctx, matrix)
        audit_path = write_evidence_audit(ctx, evidence)
        provenance_path = write_number_provenance(ctx, integrity.number_audit)
        checklist = human_review_checklist(ctx, findings)

        return AgentResult(
            agent_name=self.name,
            summary="report written with " + str(len(sources)) + " sources and " + str(len(findings)) + " findings",
            produced=len(sources),
            metadata={"report": report_path, "references": refs, "matrix": matrix_path,
                      "attribution_audit": audit_path, "number_provenance": provenance_path,
                      "checklist": checklist,
                      "integrity": integrity.counts(),
                      "unverified_evidence": len(integrity.unverified_evidence),
                      "language": lang},
        )

    # -- model assisted narrative -------------------------------------------
    def _llm_narrative(self, ctx: AgentContext, sources: Sequence[SourceRecord],
                       evidence: Sequence[EvidenceItem],
                       system_values: Optional[Iterable] = None) -> dict:
        """Narrative written by the model, sanitised by the grounding guard.

        Every sentence that carries an ungrounded quote, number or citation
        marker is removed before the text can reach the report; the removals
        are counted and listed for the human reviewer. The check is source
        aware: a sentence that cites [S2] is grounded against S2, not against
        whatever else happened to be retrieved. The shape of the JSON is
        checked too - a field the prompt described as a list of short strings
        is not trusted to be one.
        """
        empty = {"bullets": [], "themes": {}, "gaps": [], "issues": [], "used": False}
        if ctx.llm is None or not ctx.llm.available():
            return empty
        if not evidence:
            return empty
        lang = normalize_language(ctx.shared.task.constraints.language)
        known = {s.source_id for s in sources} | {e.evidence_id for e in evidence}
        evidence_map, source_meta, evidence_sources = build_source_maps(ctx.corpus, evidence, sources)
        # A year is metadata of the source a sentence cites, and nothing else:
        # it used to be handed to the guard as free text, which let a year from
        # any source support any sentence. The numbers the system produced stay
        # a separate set.
        guard = GroundingGuard(ctx.corpus, known, evidence_map=evidence_map,
                               source_meta=source_meta, evidence_sources=evidence_sources,
                               system_values=system_values or ())
        items = [ContextItem(ref=e.evidence_id, source_id=e.source_id, locator=e.section_or_page,
                             text=e.quote_excerpt) for e in evidence[:24]]
        bundle = BoundedContext(ctx.index, max_chars=ctx.config.llm_context_chars,
                                max_items=24).build(query=ctx.shared.task.topic_or_paper,
                                                    extra_items=items)
        payload = ("TOPIC: " + ctx.shared.task.topic_or_paper + "\n\nSOURCES:\n"
                   + "\n".join(s.source_id + " | " + s.title + " | " + str(s.year or "") for s in sources)
                   + "\n\nEVIDENCE:\n" + bundle.render())
        prompt = SYNTHESIS_SYSTEM_PROMPT.replace("{language}", language_label(lang))
        response = ctx.ask_llm(self.name, prompt, payload, response_format="json")
        if not response.ok:
            ctx.notes.append("llm narrative unavailable: " + response.error)
            return empty
        parsed = extract_json(response.text)
        if not isinstance(parsed, dict):
            self.audit.log(self.name, "llm_parse_failed", output_summary="narrative was not a JSON object")
            return empty
        issues: List = []
        rejected: List[dict] = []

        def reject(reason: str, index: int, **fields) -> None:
            """Record a rejected item with the reason, so the rule can be judged."""
            entry = {"reason": reason, "item_index": index}
            entry.update({key: value for key, value in fields.items() if value not in (None, "")})
            rejected.append(entry)
            self.audit.log(self.name, "llm_narrative_rejected",
                           output_summary="narrative item rejected: " + reason, metadata=entry)

        def clean(value, kind: str, index: int) -> str:
            if not isinstance(value, str):
                reject(kind + "_not_text", index, value=str(value)[:120])
                return ""
            cleaned, found = guard.sanitize(value)
            issues.extend(found)
            return cleaned.strip()

        def items_of(field: str, limit: int) -> list:
            raw = parsed.get(field, [])
            if raw is None:
                return []
            if not isinstance(raw, list):
                reject(field + "_not_a_list", 0, value=str(raw)[:120])
                return []
            if len(raw) > limit:
                reject(field + "_over_cap", limit, value=str(len(raw)))
            return raw[:limit]

        bullets = []
        for index, raw in enumerate(items_of("executive_bullets", MAX_NARRATIVE_BULLETS)):
            text_value = clean(raw, "bullet", index)
            if not text_value:
                if isinstance(raw, str):
                    reject("bullet_ungrounded", index)
                continue
            bullets.append(text_value[:MAX_BULLET_CHARS])

        themes = {}
        for index, raw in enumerate(items_of("themes", MAX_NARRATIVE_THEMES)):
            if not isinstance(raw, dict):
                reject("theme_not_an_object", index, value=str(raw)[:120])
                continue
            name = clean_theme_name(raw.get("theme"))
            if not name:
                reject("theme_name_invalid", index, value=str(raw.get("theme", ""))[:120])
                continue
            paragraph = clean(raw.get("paragraph", ""), "theme_paragraph", index)
            if not paragraph:
                if isinstance(raw.get("paragraph"), str):
                    reject("theme_paragraph_ungrounded", index, theme=name)
                continue
            if name in themes:
                reject("theme_name_duplicate", index, theme=name)
                continue
            themes[name] = paragraph[:MAX_PARAGRAPH_CHARS]

        gaps = []
        for index, raw in enumerate(items_of("gaps", MAX_NARRATIVE_GAPS)):
            text_value = clean(raw, "gap", index)
            if not text_value:
                if isinstance(raw, str):
                    reject("gap_ungrounded", index)
                continue
            gaps.append(text_value[:MAX_BULLET_CHARS])

        if rejected:
            self.audit.log(self.name, "llm_narrative_filtered",
                           output_summary=str(len(rejected)) + " narrative items rejected by the shape check",
                           metadata={"rejected": len(rejected),
                                     "by_reason": sorted({entry["reason"] for entry in rejected})})
        if issues:
            self.audit.log(self.name, "llm_grounding_violations",
                           output_summary=str(len(issues)) + " ungrounded fragments removed",
                           metadata={"kinds": sorted({issue.kind for issue in issues})})
        return {"bullets": bullets, "themes": themes, "gaps": gaps, "issues": issues,
                "rejected": rejected, "used": bool(bullets or themes or gaps)}

    # -- literature matrix ------------------------------------------------
    def _matrix(self, ctx: AgentContext, sources: Sequence[SourceRecord],
                evidence: Sequence[EvidenceItem]) -> List[dict]:
        rows = []
        for source in sources:
            # Unverified evidence never feeds the matrix: it is listed in its own
            # section, not presented as a finding of the source.
            items = [e for e in evidence if e.source_id == source.source_id and e.verified]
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
            return [("general themes", [s.source_id for s in sources])]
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
            themes.append(("scattered topics", leftovers))
        return themes

    # -- report -------------------------------------------------------------
    def _gaps_section(self, findings: Sequence[ReviewFinding], matrix: List[dict],
                      evidence: Sequence[EvidenceItem], narrative: dict, lang: str):
        """The three things section 6 can say that section 5 has not said.

        Section 5 prints every finding, so re-printing the ones labelled "gap"
        repeated it word for word - the first five bullets of section 6 were the
        five high-severity findings, character for character. What is left here
        is what section 5 cannot say:

        * gaps the model wrote that are not one of its findings (deduplicated
          against the findings and against each other, not rephrased),
        * what the retrieved set itself cannot settle: a source no verified
          evidence came from, a matrix dimension no source fills,
        * and one line pointing at the findings that *are* labelled a gap, so
          the reader is not left wondering where they went.

        Returns ``(new_gaps, unsettled, pointer)``.
        """
        printed_bodies = [finding_body(f.rationale) for f in findings]
        new_gaps: List[str] = []
        for gap in narrative.get("gaps", []) or []:
            body = finding_body(gap)
            if not body:
                continue
            if any(body == other or text_similarity(body, other) >= 0.9 for other in printed_bodies):
                continue                     # already a finding above, word for word
            if any(body == finding_body(done) or text_similarity(body, finding_body(done)) >= 0.9
                   for done in new_gaps):
                continue                     # the model repeated itself
            new_gaps.append(gap)

        verified_count: Dict[str, int] = {}
        for item in evidence:
            verified_count.setdefault(item.source_id, 0)
            if item.verified:
                verified_count[item.source_id] += 1
        unsettled = [t("gaps_source_no_evidence", lang, sid=sid)
                     for sid, count in sorted(verified_count.items()) if count == 0]
        for label_key, field in (("mx_method", "method"), ("mx_dataset", "dataset"),
                                 ("mx_finding", "key_finding"), ("mx_limitation", "limitation")):
            if matrix and all(not str(row.get(field, "")).strip() for row in matrix):
                unsettled.append(t("gaps_dimension_empty", lang, dimension=t(label_key, lang)))

        pointer = any(f.category.value == "gap" for f in findings)
        return new_gaps, unsettled, pointer

    def _build_report(self, ctx: AgentContext, sources: Sequence[SourceRecord],
                      evidence: Sequence[EvidenceItem], findings: Sequence[ReviewFinding],
                      matrix: List[dict], narrative: Optional[dict] = None) -> str:
        narrative = narrative or {}
        task = ctx.shared.task
        style = task.constraints.citation_style
        lang = normalize_language(task.constraints.language)
        is_paper = task.mode.value == "paper_review"
        title = t("report_title_paper" if is_paper else "report_title_review", lang)
        out: List[str] = []
        out.append("# " + title)
        out.append("")
        out.append("| " + t("th_item", lang) + " | " + t("th_value", lang) + " |")
        out.append("| --- | --- |")
        out.append("| " + t("lbl_task_id", lang) + " | " + task.task_id + " |")
        out.append("| " + t("lbl_topic", lang) + " | " + task.topic_or_paper + " |")
        out.append("| " + t("lbl_mode", lang) + " | " + task.mode.value + " |")
        out.append("| " + t("lbl_started", lang) + " | " + ctx.shared.state.started_at + " |")
        out.append("| " + t("lbl_language", lang) + " | " + language_label(lang) + " |")
        out.append("| " + t("lbl_sources", lang) + " | " + str(len(sources)) + " |")
        out.append("| " + t("lbl_evidence", lang) + " | " + str(len(evidence)) + " |")
        out.append("| " + t("lbl_findings", lang) + " | " + str(len(findings)) + " |")
        out.append("| " + t("lbl_citation_style", lang) + " | " + style + " |")
        out.append("")

        # 1 executive summary
        out.append("## 1. " + t("sec_exec", lang))
        out.append("")
        years = [s.year for s in sources if s.year]
        span = ""
        if years:
            span = t("exec_span", lang, **{"from": min(years), "to": max(years)})
        out.append("- " + t("exec_cover", lang, count=len(sources), span=span))
        venues = sorted({s.venue for s in sources if s.venue})
        if venues:
            out.append("- " + t("exec_venues", lang, venues="; ".join(venues[:8])))
        out.append("- " + t("exec_evidence", lang, count=len(evidence),
                             verified=sum(1 for e in evidence if e.verified)))
        out.append("- " + t("exec_findings", lang,
                             high=sum(1 for f in findings if f.severity == Severity.HIGH),
                             medium=sum(1 for f in findings if f.severity == Severity.MEDIUM),
                             low=sum(1 for f in findings if f.severity == Severity.LOW)))
        for bullet in narrative.get("bullets", []) or []:
            out.append("- " + bullet)
        out.append("- " + t("exec_claims", lang))
        if narrative.get("used"):
            out.append("- " + t("exec_model_used", lang))
        else:
            out.append("- " + t("exec_no_model", lang))
        out.append("")

        # 2 methodology
        out.append("## 2. " + t("sec_method", lang))
        out.append("")
        out.append("### 2.1 " + t("sec_queries", lang))
        out.append("")
        for query in ctx.queries or []:
            out.append("- «" + query + "»")
        out.append("")
        out.append("### 2.2 " + t("sec_retrieval", lang))
        out.append("")
        out.append("- " + t("method_backends", lang,
                             backends=", ".join(getattr(b, "name", "backend") for b in ctx.backends)))
        out.append("- " + t("method_caps", lang, sources=task.constraints.max_sources,
                             pages=task.constraints.max_pages,
                             timeout=task.constraints.request_timeout_s))
        out.append("- " + t("method_dedupe", lang))
        out.append("- " + t("method_audit", lang))
        out.append("")
        out.append("### 2.3 " + t("sec_unverified", lang))
        out.append("")
        unverified = [s for s in sources if s.verification_status.value != "verified"]
        if unverified:
            for source in unverified:
                out.append("- " + t("unverified_item", lang, sid=source.source_id,
                                     notes=source.verification_notes,
                                     level=source.verification_status.value))
        else:
            out.append("- " + t("unverified_none", lang))
        if ctx.browser.errors:
            out.append("- " + t("fetch_errors", lang, count=len(ctx.browser.errors)))
        out.append("")

        # 3 synthesis
        out.append("## 3. " + t("sec_synthesis", lang))
        out.append("")
        themes = self._themes(sources)
        # the deterministic pass names the themes; a model name is only a key
        # used to attach its paragraph to one of them, and a name that matches
        # none of them means the paragraph is not printed. Say so in the audit
        # trail instead of dropping it silently.
        unmatched = self._unmatched_model_themes(narrative, themes)
        if unmatched:
            self.audit.log(self.name, "llm_theme_unmatched",
                           output_summary=str(len(unmatched)) + " model theme names matched no report theme",
                           metadata={"themes": unmatched,
                                     "model_themes": sorted((narrative.get("themes") or {}).keys())})
        for position, (theme, ids) in enumerate(themes, start=1):
            out.append("### 3." + str(position) + " " + theme)
            out.append("")
            for source in sources:
                if source.source_id not in ids:
                    continue
                items = [e for e in evidence if e.source_id == source.source_id]
                verified = [e for e in items if e.verified]
                excerpt = verified[0].quote_excerpt if verified else None
                out.append("- **" + source.source_id + "** — " + source.title
                           + (" (" + str(source.year) + ")" if source.year else "")
                           + (", " + source.venue if source.venue else "") + " [" + source.source_id + "]")
                if excerpt:
                    out.append("  - «" + excerpt.strip()[:420] + "» — " + source.source_id
                               + " (" + self._locator_of(items, excerpt) + ")")
            paragraph = self._theme_paragraph(narrative, theme)
            if paragraph:
                # the analysis is its own paragraph under its own heading; it
                # used to be an indented list item, so it read as part of the
                # last source's bullet
                out.append("")
                out.append("#### 3." + str(position) + ".1 " + t("synthesis_para", lang))
                out.append("")
                out.append(paragraph)
            out.append("")

        # unverified evidence gets its own labelled section instead of being
        # printed in the body as if it were supported
        unverified = [e for e in evidence if not e.verified]
        out.append("### 3." + str(len(themes) + 1) + " " + t("sec_unverified_evidence", lang))
        out.append("")
        if unverified:
            for item in unverified:
                out.append("- " + t("unverified_evidence_item", lang,
                                    eid=item.evidence_id, sid=item.source_id,
                                    reason=self._mismatch_reason(item, lang),
                                    quote=item.quote_excerpt.strip()[:300]))
        else:
            out.append("- " + t("unverified_evidence_none", lang))
        out.append("")

        # 4 matrix
        out.append("## 4. " + t("sec_matrix", lang))
        out.append("")
        out.append("| " + " | ".join([t("mx_id", lang), t("mx_title", lang), t("mx_year", lang),
                                      t("mx_method", lang), t("mx_dataset", lang),
                                      t("mx_finding", lang), t("mx_limitation", lang),
                                      t("mx_evidence", lang)]) + " |")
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
        out.append(t("full_copy_matrix", lang))
        out.append("")

        # 5 critical review
        out.append("## 5. " + t("sec_critical", lang))
        out.append("")
        # what produced this critique, said before the findings: in the llm arm
        # the model writes it and only two rule checks run beside it
        mode = getattr(ctx.shared, "review_mode", "") or "deterministic"
        if mode not in REVIEW_MODE_LINE:
            mode = "deterministic"
        out.append("- " + t(REVIEW_MODE_LINE[mode], lang))
        # why a model was in play at all: the automatic pick and the variable it
        # recognised, by name only, so the report never carries a key
        selection = getattr(ctx.llm, "selection", None) or {}
        if selection.get("mode") == "auto":
            if selection.get("provider"):
                out.append("- " + t("review_provider_auto", lang,
                                    provider=selection.get("provider", ""),
                                    model=selection.get("model", "") or "default",
                                    key_env=selection.get("key_env", "")))
            else:
                out.append("- " + t("review_provider_none", lang))
        if findings:
            # the categories actually in use, commonest first; the counts live in
            # run_summary.json (findings_by_category) rather than here, because
            # every digit printed in the report is a number the guard has to
            # account for, and the frozen baseline counts them
            used = sorted({f.category.value for f in findings},
                          key=lambda value: (-sum(1 for f in findings if f.category.value == value),
                                             value))
            out.append("- " + t("review_category_dist", lang,
                                dist=" · ".join(t(CATEGORY_LABEL.get(value, "cat_clarity"), lang)
                                                for value in used)))
        corrections = getattr(ctx.shared, "category_corrections", None) or {}
        if corrections:
            out.append("- " + t("review_category_corrected", lang, count=len(corrections)))
        out.append("")
        order = [Severity.HIGH, Severity.MEDIUM, Severity.LOW]
        position = 0
        if not findings:
            out.append("- " + t("findings_none", lang))
            out.append("")
        for severity in order:
            subset = [f for f in findings if f.severity == severity]
            if not subset:
                continue
            # numbered by the subsections that are actually printed: a report
            # with no high and no medium findings starts at 5.1, not 5.3
            position += 1
            out.append("### 5." + str(position) + " "
                       + t("findings_of", lang) + " " + t(SEVERITY_LABEL[severity], lang))
            out.append("")
            for finding in subset:
                label = t(CATEGORY_LABEL.get(finding.category.value, "cat_clarity"), lang)
                # a merged finding can rest on a lot of evidence; the full list
                # is in state.json, the report shows enough to check the first few
                shown = list(finding.evidence_ids)[:8]
                more = "" if len(finding.evidence_ids) <= len(shown) else ", ..."
                evidence_refs = (" [" + ", ".join(shown) + more + "]") if shown else ""
                support = t("note_system_analytic", lang) if not finding.supported else ""
                out.append("- **" + finding.finding_id + "** · " + label + " · " + finding.target_ref
                           + " · " + t(SEVERITY_LABEL[finding.severity], lang) + evidence_refs)
                out.append("  - " + finding.rationale + support)
                if finding.recommendation:
                    out.append("  - " + t("rec_label", lang) + finding.recommendation)
            out.append("")

        # 6 gaps - only what section 5 does not already say
        out.append("## 6. " + t("sec_gaps", lang))
        out.append("")
        new_gaps, unsettled, pointer = self._gaps_section(findings, matrix, evidence, narrative, lang)
        printed = False
        if new_gaps:
            out.append("- **" + t("gaps_new_label", lang) + "**")
            for gap in new_gaps:
                out.append("  - " + gap)
            printed = True
        if unsettled:
            out.append("- **" + t("gaps_unsettled_label", lang) + "**")
            for line in unsettled:
                out.append("  - " + line)
            printed = True
        if pointer:
            out.append("- " + t("gaps_pointer", lang))
            printed = True
        if not printed:
            out.append("- " + t("gaps_nothing_new", lang))
        out.append("")

        # 7 limits
        out.append("## 7. " + t("sec_limits", lang))
        out.append("")
        # what was written before this point is what the guard will see, so the
        # unknown schemes are counted here and named in the limits
        unknown_schemes = unknown_marker_counts("\n".join(out))
        for item in t_list("limits_list", lang):
            out.append("- " + item)
        if unknown_schemes:
            named = ", ".join(scheme + " (" + str(count) + ")"
                              for scheme, count in sorted(unknown_schemes.items()))
            out.append("- " + t("limits_unknown_markers", lang, schemes=named))
        out.append("")

        # 8 references
        out.append("## 8. " + t("sec_refs", lang) + " (" + style.upper() + ")")
        out.append("")
        for index, source in enumerate(sources, start=1):
            out.append(str(index) + ". " + format_all([source], style)[0] + " [" + source.source_id + "]")
        out.append("")

        # 9 attribution appendix
        out.append("## 9. " + t("sec_attr", lang))
        out.append("")
        out.append("| " + " | ".join([t("attr_id", lang), t("attr_source", lang), t("attr_place", lang),
                                      t("attr_verbatim", lang), t("attr_status", lang),
                                      t("attr_confidence", lang)]) + " |")
        out.append("| --- | --- | --- | --- | --- | --- |")
        for item in evidence:
            out.append("| " + item.evidence_id + " | " + item.source_id + " | "
                       + self._cell(item.section_or_page) + " | "
                       + (t("yes", lang) if item.verified else t("no", lang)) + " | "
                       + self._cell(self._mismatch_reason(item, lang), 90) + " | "
                       + str(item.confidence) + " |")
        out.append("")
        out.append(t("full_copy_attr", lang))
        out.append("")

        # 10 audit appendix
        out.append("## 10. " + t("sec_audit", lang))
        out.append("")
        summary = ctx.audit.summary()
        out.append("- " + t("audit_total", lang, total=summary["total"], errors=summary["errors"],
                             approvals=summary["approval_events"]))
        out.append("- " + t("audit_dist", lang, dist=", ".join(
            agent + "=" + str(count) for agent, count in summary["by_agent"].items())))
        out.append("- " + t("audit_file", lang))
        out.append("")

        # 11 model guard appendix
        out.append("## 11. " + t("sec_model_guard", lang))
        out.append("")
        issues = narrative.get("issues", []) or []
        if narrative.get("used"):
            out.append("- " + t("guard_count", lang, count=len(issues)))
            if issues:
                out.append("- " + t("guard_kinds", lang, kinds=", ".join(
                    sorted({issue.kind for issue in issues}))))
                out.append("")
                out.append("| " + " | ".join([t("guard_type", lang), t("guard_excerpt", lang),
                                              t("guard_reason", lang)]) + " |")
                out.append("| --- | --- | --- |")
                for issue in issues[:40]:
                    out.append("| " + issue.kind + " | " + self._cell(issue.excerpt, 110) + " | "
                               + issue.detail + " |")
        else:
            out.append("- " + t("guard_none", lang))
        out.append("")
        out.append("---")
        out.append("")
        out.append(t("footer_auto", lang))
        return "\n".join(out)

    # -- helpers -------------------------------------------------------------
    def _unmatched_model_themes(self, narrative: dict, themes: Sequence[Tuple[str, List[str]]]) -> List[str]:
        """Report theme names the model wrote no paragraph for."""
        if not (narrative or {}).get("themes"):
            return []
        return [name for name, _ in themes if not self._theme_paragraph(narrative, name)]

    def _theme_paragraph(self, narrative: dict, theme: str) -> str:
        """Match a model written theme paragraph to a deterministic theme."""
        themes = narrative.get("themes", {}) or {}
        if not themes:
            return ""
        if theme in themes:
            return themes[theme]
        normalized = set(re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", theme.lower()))
        best = ""
        best_score = 0
        for name, paragraph in themes.items():
            words = set(re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", name.lower()))
            score = len(normalized & words)
            if score > best_score:
                best_score = score
                best = paragraph
        return best if best_score else ""

    def _cell(self, text: str, limit: int = 150) -> str:
        text = re.sub(r"\s+", " ", (text or "").strip())
        text = text.replace("|", "/")
        return text[:limit] + ("..." if len(text) > limit else "")

    def _locator_of(self, items: Sequence[EvidenceItem], excerpt: str) -> str:
        for item in items:
            if item.quote_excerpt == excerpt:
                return item.section_or_page or item.locator.get("section", "body")
        return "body"

    def _quoted_texts(self, ctx: AgentContext, narrative: dict) -> List[str]:
        """Text the report quotes on purpose: the draft under review and the
        rejected model fragments listed in the guard appendix."""
        texts: List[str] = []
        draft_path = ctx.shared.task.draft_path
        if draft_path and os.path.exists(draft_path):
            with open(draft_path, "r", encoding="utf-8") as handle:
                texts.append(handle.read())
        for issue in narrative.get("issues", []) or []:
            texts.append(getattr(issue, "sentence", "") or "")
            texts.append(getattr(issue, "excerpt", "") or "")
        return texts

    def _mismatch_reason(self, item: EvidenceItem, lang: str) -> str:
        """One line a human can act on: why this item is (not) verified."""
        if item.verified:
            return t("verified_word", lang)
        match = item.quote_match or {}
        if item.verification == "quote_mismatch":
            return t("reason_quote_mismatch", lang,
                     matched=int(match.get("matched_chars", 0) or 0),
                     length=int(match.get("length", 0) or 0))
        return t("reason_unverified", lang)

    def _system_values(self, ctx: AgentContext, sources: Sequence[SourceRecord],
                       evidence: Sequence[EvidenceItem],
                       findings: Sequence[ReviewFinding]) -> set:
        """Numbers the system itself produced, which need no evidence quote."""
        values = set()

        def add(value) -> None:
            if value is None:
                return
            canonical = canonical_number(str(value))
            if canonical:
                values.add(canonical)

        task = ctx.shared.task
        add(len(sources))
        add(len(evidence))
        add(len(findings))
        for severity in (Severity.HIGH, Severity.MEDIUM, Severity.LOW):
            add(sum(1 for f in findings if f.severity == severity))
        add(sum(1 for e in evidence if e.verified))
        add(sum(1 for e in evidence if not e.verified))
        add(task.constraints.max_sources)
        add(task.constraints.max_pages)
        add(task.constraints.max_steps)
        add(task.constraints.request_timeout_s)
        add(ctx.shared.state.steps_used)
        add(ctx.shared.state.budget_steps)
        add(len(ctx.queries))
        add(sum(ctx.chunk_count.values()))
        add(len(ctx.shared.state.artifacts))
        add(len(ctx.shared.state.approvals))
        # the provider line names a model, and a name such as gpt-oss-120b
        # carries a number the guard would otherwise call unsupported
        selection = getattr(ctx.llm, "selection", None) or {}
        for key in ("provider", "model", "key_env"):
            for number in numbers_in_text(str(selection.get(key, ""))):
                add(number)
        for source in sources:
            add(sum(1 for e in evidence if e.source_id == source.source_id))
        for item in evidence:
            add(item.confidence)
            # the guard's own measurements of a quote (reported in the unverified
            # section and in appendix A) are system numbers, not source claims
            match = item.quote_match or {}
            add(match.get("matched_chars"))
            add(match.get("length"))
            add(len(item.quote_excerpt))
        summary = ctx.audit.summary()
        add(summary.get("total"))
        add(summary.get("errors"))
        add(summary.get("approval_events"))
        for count in (summary.get("by_agent") or {}).values():
            add(count)
        return values

    def _insert_integrity_banner(self, markdown: str, integrity, lang: str) -> str:
        """Put the verdict in the report header, not in a footnote."""
        counts = integrity.counts()
        markers = ", ".join(dict.fromkeys(entry["marker"] for entry in integrity.unresolved_markers))
        lines = ["> **" + t("integrity_heading", lang) + "** " + t("integrity_status_partial", lang), ">",
                 "> - " + t("integrity_unverified", lang, count=counts["unverified_evidence"]),
                 "> - " + t("integrity_numbers", lang, scanned=counts["numbers_scanned"],
                            flagged=counts["flagged_numbers"]),
                 "> - " + t("integrity_markers", lang, count=counts["unresolved_markers"],
                            markers=markers or "-")]
        if counts.get("unknown_markers"):
            named = ", ".join(scheme + " (" + str(count) + ")"
                              for scheme, count in sorted(integrity.unknown_schemes.items()))
            lines.append("> - " + t("integrity_unknown_markers", lang,
                                    count=counts["unknown_markers"], schemes=named))
        if counts["dangling_finding_refs"]:
            lines.append("> - " + t("integrity_findings", lang, count=counts["dangling_finding_refs"]))
        banner = "\n".join(lines)
        index = markdown.find("\n## 1. ")
        if index < 0:
            return markdown + "\n\n" + banner + "\n"
        return markdown[:index] + "\n\n" + banner + "\n" + markdown[index:]
