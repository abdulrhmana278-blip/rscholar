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
    quote_match,
    sentences_without_citation,
)
from ..i18n import language_label, normalize_language, t
from ..llm.client import extract_json
from ..llm.context import BoundedContext, ContextItem
from ..llm.grounding import GroundingGuard, build_source_maps
from ..numbers import ORIGIN_CORPUS, ORIGIN_UNSUPPORTED, NumberAuditor
from ..schemas import EvidenceItem, FindingCategory, ReviewFinding, Severity, SourceRecord
from ..tools.retrieval import tokenize
from .base import AgentContext, AgentResult, BaseAgent

REVIEW_SYSTEM_PROMPT = """You are a critical reviewer of academic work.
Language: {language}. Write every rationale and recommendation in that language.
You receive the sources and the verbatim evidence items that were extracted from them.
Return a single JSON object:
{"findings": [{"category": "methodology|unsupported_claim|gap|clarity|citation_error",
  "severity": "high|medium|low", "target_ref": "S1", "rationale": "...",
  "recommendation": "...", "evidence_ids": ["E1"]}]}

Rules you must follow:
1. Base every finding on the evidence items you were given, and cite at least one of
   their ids. A finding with no [E#] will be dropped.
2. Use only source ids that appear in the source list, and cite evidence that belongs
   to the source you are writing about.
3. Never use a number that does not appear in the evidence text.
4. Report indirect methodological weaknesses (sampling, controls, generalisability,
   reproducibility, contradictory readings) that a rule based checker cannot see.
5. Write each finding about that one source: what it actually does, and what it actually
   fails to do. Never reuse one sentence for two different sources; a repeated sentence is
   rejected as a copy.
6. If a source has no defensible critical finding, return none for it. Saying nothing is
   correct; inventing a finding to fill the list is not.
7. Severity follows the paper type given in the source list: a survey is not expected to
   publish new code or run experiments, so missing code or missing statistics is minor
   there and serious in an empirical or benchmark paper.
8. Do not write anything outside the JSON object, and return at most eight findings.

CATEGORY - exactly one per finding, chosen by what the finding is about:
* methodology - the study's design, execution or reporting cannot support what it claims:
  the sampling, a control, a baseline that is held fixed, a setup or a parameter that is
  never described, reproducibility, external validity, a statistic that is not reported.
  The paper did something, and the finding judges how it did it.
  Example: "The generator is held fixed, so the comparison cannot separate chunking from
  the model." -> methodology.
* unsupported_claim - the paper states a conclusion its measured evidence does not support:
  a claim about real error reduction backed only by F1, or a relation drawn between two
  numbers that the source never connects.
* gap - the literature is missing something: no prior work covers the question, the set
  leaves a question for future research, a population or a setting that no source addresses.
  Use it only when the finding is about what the body of literature does not contain.
* clarity - the writing or the structure hides the content, and nothing else is wrong.
* citation_error - a reference is missing, wrong, or does not support the sentence it is
  attached to.

A flaw inside a paper is never a gap. Counter-example: "The chunk overlap is never
justified against the corpus size" is methodology, not gap - the paper did the work and
did not report it, so nothing is missing from the literature. Do not reach for gap because
the word fits; most defects in a single paper are methodology."""


def review_prompt(language: str) -> str:
    """The critique prompt with the report language filled in."""
    return REVIEW_SYSTEM_PROMPT.replace("{language}", language_label(language))

SURVEY_TERMS = ("survey", "systematic review", "literature review", "meta-analysis",
               "مراجعة", "مسح", "استعراض")
BENCHMARK_TERMS = ("benchmark", "evaluation of", "we evaluate", "empirical study",
                   "experimental study", "تقييم", "تجربة")
POSITION_TERMS = ("position paper", "perspective", "opinion", "commentary", "essay",
                  "رأي", "وجهة نظر")

# what a missing practice costs, by the kind of paper that is missing it: a survey
# is not expected to ship code or run experiments, an empirical paper is
SEVERITY_BY_KIND = {
    "no_repro": {"survey": Severity.LOW, "position": Severity.LOW,
                 "benchmark": Severity.MEDIUM, "empirical": Severity.MEDIUM},
    "no_stats": {"survey": Severity.LOW, "position": Severity.LOW,
                 "benchmark": Severity.MEDIUM, "empirical": Severity.MEDIUM},
    "no_dataset": {"survey": Severity.LOW, "position": Severity.LOW,
                   "benchmark": Severity.MEDIUM, "empirical": Severity.MEDIUM},
    "no_method": {"survey": Severity.LOW, "position": Severity.LOW,
                  "benchmark": Severity.MEDIUM, "empirical": Severity.MEDIUM},
    "no_limits": {"survey": Severity.LOW, "position": Severity.LOW,
                  "benchmark": Severity.LOW, "empirical": Severity.LOW},
}

SEVERITY_ORDER = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}


def paper_kind(record) -> str:
    """survey | benchmark | position | empirical, read off the source metadata.

    The kind decides what a missing practice is worth: a survey without code is
    normal, an empirical paper without code is a reproducibility problem.
    """
    text = " ".join(str(value or "") for value in
                    (getattr(record, "title", ""), getattr(record, "abstract", ""),
                     getattr(record, "venue", ""))).lower()
    if any(term in text for term in SURVEY_TERMS):
        return "survey"
    if any(term in text for term in POSITION_TERMS):
        return "position"
    if any(term in text for term in BENCHMARK_TERMS):
        return "benchmark"
    return "empirical"


def severity_for(rule: str, kind: str) -> Severity:
    return SEVERITY_BY_KIND.get(rule, {}).get(kind, Severity.MEDIUM)


def _normalised_finding(text: str) -> str:
    """A finding's body with the parts that only identify it removed."""
    text = (text or "").lower()
    text = re.sub(r"\b[se]\d+\b", " ", text)          # S1, E12
    text = re.sub(r"\d+([.,]\d+)?", " ", text)
    text = re.sub(r"[^\w\u0600-\u06ff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _similarity(first: str, second: str) -> float:
    a, b = set(first.split()), set(second.split())
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# A finding is about how the study was done, or about what the literature is
# missing. The model in run 7 called almost every defect a "research gap", which
# is the one category that says nothing about the paper. These two vocabularies
# let the code check that choice instead of trusting it.
METHOD_MARKERS = (
    "sample", "sample size", "dataset", "baseline", "ablation", "control", "held fixed",
    "generator", "chunk", "parameter", "hyperparameter", "statistic", "significance",
    "p-value", "confidence interval", "kappa", "inter-rater", "reproduc", "seed",
    "prompt", "template", "annotation", "annotator", "metric", "protocol", "design",
    "setup", "configuration", "not reported", "never reported", "does not report",
    "no description", "external validity", "generalis", "evaluation setup", "training",
    "fine-tun", "measurement", "regression", "selection", "excluded",
    "عينة", "حجم العينة", "خط الأساس", "الضبط", "المولد", "التجزئة", "المجزئات",
    "الإعداد", "التصميم", "المنهج", "الإحصاء", "الاختبار الإحصائي", "كابا",
    "الاتفاق بين المقيمين", "قابلية التكرار", "لم يوضح", "لا يوضح", "لم يذكر",
    "لم تُذكر", "التعميم", "المقياس", "القياس", "البروتوكول", "التدريب", "الضوابط",
)
LITERATURE_MARKERS = (
    "prior work", "previous work", "existing literature", "existing work", "no study",
    "no work has", "not been studied", "not been explored", "future research",
    "future work", "under-explored", "underexplored", "research gap", "literature lacks",
    "no published", "has not been addressed", "unaddressed", "no benchmark exists",
    "no dataset exists", "no source in this set", "body of literature",
    "الأدبيات", "الأعمال السابقة", "الدراسات السابقة", "لم تُدرس", "لم تبحث",
    "فجوة في الأدبيات", "أبحاث مستقبلية", "لم يتناولها", "لا توجد دراسة", "لا مصدر",
)


def corrected_category(category: str, text: str):
    """Reclassify a "gap" that is really a methodology defect.

    Returns ``(category, marker)``: the category to use and the word that
    justified the change, or the original category and an empty string. Only one
    direction is enforced - a finding about how the work was done is not a gap -
    because that is the error the model actually makes; the reverse (calling a
    missing area of the literature a design flaw) has no evidence behind it yet,
    and a silent wrong reclassification is worse than a label a reader can
    disagree with.
    """
    if category != "gap":
        return category, ""
    lowered = (text or "").lower()
    if any(marker in lowered for marker in LITERATURE_MARKERS):
        return category, ""
    for marker in METHOD_MARKERS:
        if marker in lowered:
            return "methodology", marker
    return category, ""


# the report writer uses the same two helpers to tell a repeated gap from a
# new one, so they are public here rather than copied there
finding_body = _normalised_finding
text_similarity = _similarity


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
        mode = (getattr(ctx.config, "llm_evidence_mode", "auto") or "auto").lower()
        if mode not in ("auto", "deterministic", "llm", "both"):
            mode = "auto"
        if mode == "auto":
            # auto is the default and resolves by what is available: with a
            # model configured the critique is the model's (the user's choice of
            # default arm), with none the run stays deterministic
            mode = "llm" if (ctx.llm is not None and ctx.llm.available()) else "deterministic"
        ctx.shared.review_mode = mode
        findings: List[ReviewFinding] = []
        # attribution and the user's draft are verification, not critique: they
        # run in every mode, including the one with no model at all
        findings.extend(self._audit_attribution(ctx))
        findings.extend(self._audit_draft(ctx))
        if mode == "llm":
            model_findings = self._llm_findings(ctx)
            if model_findings:
                findings.extend(model_findings)
            else:
                # the mode asked for the model, but an empty critique is not a
                # result: say so, and keep the two checks the user asked to keep
                self.audit.log(self.name, "llm_critique_fallback",
                               output_summary="the model returned no usable finding, the kept rule checks ran instead")
                ctx.notes.append("llm critique was empty, the kept rule checks ran instead")
            # the critique is the model's; the deterministic layer stays on the
            # two things the user kept beside it - contradictions between
            # sources and coverage of the search - and the methodology rules do
            # not run at all in this mode
            findings.extend(self._audit_contradictions(ctx))
            findings.extend(self._audit_coverage(ctx))
        elif mode == "deterministic":
            findings.extend(self._rule_findings(ctx))
        else:                                   # auto and both: rules and model
            findings.extend(self._rule_findings(ctx))
            findings.extend(self._llm_findings(ctx))

        findings, merged = self._drop_model_duplicates(ctx, findings)
        self._audit_finding_refs(ctx, findings)

        for finding in findings:
            ctx.shared.add_finding(finding)
        order = SEVERITY_ORDER
        findings.sort(key=lambda f: (order[f.severity], f.category.value))
        return AgentResult(
            agent_name=self.name,
            summary=str(len(findings)) + " findings (" + str(sum(1 for f in findings if f.severity == Severity.HIGH))
            + " high severity)",
            produced=len(findings),
            metadata={"high": sum(1 for f in findings if f.severity == Severity.HIGH),
                      "medium": sum(1 for f in findings if f.severity == Severity.MEDIUM),
                      "low": sum(1 for f in findings if f.severity == Severity.LOW),
                      "mode": mode, "duplicates_dropped": merged},
        )

    # -- the rules, as one call -------------------------------------------
    def _rule_findings(self, ctx: AgentContext) -> List[ReviewFinding]:
        findings: List[ReviewFinding] = []
        findings.extend(self._audit_methodology(ctx))
        findings.extend(self._audit_contradictions(ctx))
        findings.extend(self._audit_coverage(ctx))
        return findings

    # -- duplicates --------------------------------------------------------
    def _drop_model_duplicates(self, ctx: AgentContext, findings: List[ReviewFinding]):
        """A model that repeats one sentence across sources is not analysing them.

        The rules no longer produce copies - one finding per missing practice
        names every source it applies to - so this guard is about generated
        text: a model finding whose body (ignoring the ids and numbers) matches
        a finding already kept is dropped, whatever produced the other one.
        """
        kept: List[ReviewFinding] = []
        dropped = 0
        for finding in sorted(findings, key=lambda f: (SEVERITY_ORDER[f.severity],
                                                       f.detected_by.endswith("(llm)"))):
            from_model = finding.detected_by.endswith("(llm)")
            duplicate = self._duplicate_of(finding, kept)
            if from_model and duplicate is not None:
                dropped += 1
                self.audit.log(self.name, "llm_finding_duplicate",
                               output_summary="the model reused the same body for another source",
                               metadata={"finding_id": finding.finding_id,
                                         "same_as": duplicate.finding_id,
                                         "target": finding.target_ref})
                continue
            kept.append(finding)
        if dropped:
            self.audit.log(self.name, "duplicate_findings",
                           output_summary=str(dropped) + " repeated model findings dropped",
                           metadata={"count": dropped})
        return kept, dropped

    @staticmethod
    def _duplicate_of(finding: ReviewFinding, kept: List[ReviewFinding]):
        body = _normalised_finding(finding.rationale)
        for candidate in kept:
            if candidate.category != finding.category:
                continue
            other = _normalised_finding(candidate.rationale)
            if body == other or _similarity(body, other) >= 0.9:
                return candidate
        return None

    # -- model assisted critique ---------------------------------------
    def _llm_findings(self, ctx: AgentContext) -> List[ReviewFinding]:
        """Model critique, filtered by the deterministic layer.

        A finding survives only if it cites evidence that exists, points at a
        source that was retrieved, and states no number that is not in the
        retrieved text. Everything else is dropped or marked unverified.
        """
        if ctx.llm is None or not ctx.llm.available():
            return []
        evidence = list(ctx.shared.state.evidence.values())
        if not evidence:
            return []
        sources = list(ctx.shared.state.sources.values())
        items = [ContextItem(ref=e.evidence_id, source_id=e.source_id, locator=e.section_or_page,
                             text=e.quote_excerpt) for e in evidence[:24]]
        bundle = BoundedContext(ctx.index, max_chars=ctx.config.llm_context_chars,
                                max_items=24).build(query=ctx.shared.task.topic_or_paper,
                                                    extra_items=items)
        payload = ("TOPIC: " + ctx.shared.task.topic_or_paper + "\n\nSOURCES:\n"
                   + "\n".join(s.source_id + " | " + s.title + " | " + str(s.year or "")
                                + " | type: " + paper_kind(s) for s in sources)
                   + "\n\nEVIDENCE:\n" + bundle.render())
        lang = normalize_language(ctx.shared.task.constraints.language)
        response = ctx.ask_llm(self.name, review_prompt(lang), payload, response_format="json")
        if not response.ok:
            ctx.notes.append("llm critique unavailable: " + response.error)
            return []
        parsed = extract_json(response.text)
        if not isinstance(parsed, dict):
            self.audit.log(self.name, "llm_parse_failed", output_summary="critique was not a JSON object")
            return []
        known_ids = {e.evidence_id for e in evidence}
        known_sources = {s.source_id for s in sources}
        # a rationale that cites [E3] is grounded against E3, not against
        # whatever else the run happened to retrieve
        evidence_map, source_meta, evidence_sources = build_source_maps(ctx.corpus, evidence, sources)
        guard = GroundingGuard(ctx.corpus, known_ids | known_sources, evidence_map=evidence_map,
                               source_meta=source_meta, evidence_sources=evidence_sources)
        findings: List[ReviewFinding] = []
        dropped = 0
        by_reason: Dict[str, int] = {}
        # the model's own words, kept with every rejection: a count says a
        # finding was dropped, only the text says whether the rule was right
        raw_critique = (response.text or "")[:2000]
        categories = sorted(c.value for c in FindingCategory)
        severities = sorted(s.value for s in Severity)

        def reject(reason: str, index: int, **fields) -> None:
            nonlocal dropped
            dropped += 1
            by_reason[reason] = by_reason.get(reason, 0) + 1
            metadata = {"reason": reason, "item_index": index, "raw_critique": raw_critique}
            metadata.update({key: value for key, value in fields.items() if value not in (None, "")})
            self.audit.log(self.name, "llm_finding_rejected",
                           output_summary="model finding rejected: " + reason,
                           metadata=metadata)

        proposed = parsed.get("findings", []) or []
        if not isinstance(proposed, list):
            self.audit.log(self.name, "llm_critique_malformed",
                           output_summary="the findings field was not a list",
                           metadata={"raw_critique": raw_critique})
            return []
        if not proposed:
            self.audit.log(self.name, "llm_critique_empty",
                           output_summary="the model returned no finding",
                           metadata={"raw_critique": raw_critique})
            return []
        for index, raw in enumerate(proposed):
            if not isinstance(raw, dict):
                reject("not_an_object", index, value=str(raw)[:120])
                continue
            category = str(raw.get("category", "")).strip().lower()
            severity = str(raw.get("severity", "")).strip().lower()
            target = str(raw.get("target_ref", "")).strip()
            rationale = str(raw.get("rationale", "")).strip()
            if category not in categories:
                # the value the model actually sent is the whole point: a
                # reasonable word outside our five is a rule to widen, not a
                # finding to throw away
                reject("category_out_of_set", index, target=target,
                       value=str(raw.get("category", "")), allowed=categories)
                continue
            if severity not in severities:
                reject("severity_out_of_set", index, target=target,
                       value=str(raw.get("severity", "")), allowed=severities)
                continue
            if not rationale:
                reject("empty_rationale", index, target=target,
                       category=category, severity=severity)
                continue
            if target not in known_sources:
                reject("target_not_retrieved", index, target=target,
                       category=category, severity=severity)
                continue
            cited = [str(e).strip() for e in (raw.get("evidence_ids") or []) if str(e).strip()]
            valid = [e for e in cited if e in known_ids]
            if not valid:
                # every finding has to rest on an [E#] that exists; a finding
                # that cites nothing, or only ids that do not exist, is dropped
                reject("no_valid_evidence" if cited else "no_evidence_cited", index,
                       target=target, category=category, severity=severity,
                       evidence_ids=", ".join(cited))
                continue
            owner = {e: ctx.shared.state.evidence[e].source_id for e in valid}
            if not any(source == target for source in owner.values()):
                # it claims to be about this source but rests on another one's
                # evidence: that is a copy, not a finding
                reject("evidence_from_other_source", index, target=target,
                       category=category, severity=severity,
                       evidence_ids=", ".join(valid),
                       evidence_sources=", ".join(sorted(set(owner.values()))))
                continue
            grounded = guard.check_numbers(rationale)
            supported = True
            note = ""
            if grounded:
                supported = False
                note = t("llm_number_note", lang,
                         numbers=", ".join(issue.excerpt for issue in grounded[:3]))
            category, marker = corrected_category(category, rationale)
            new_finding_id = ctx.shared.next_finding_id()
            if marker:
                # the label is what section 6 keys on, so a "gap" that describes
                # the paper's own design is corrected here, not left to the
                # reader; the original value and the word that moved it are kept
                ctx.shared.category_corrections[new_finding_id] = {
                    "from": "gap", "to": category, "marker": marker,
                    "target": target, "rationale": rationale[:300]}
                self.audit.log(self.name, "finding_category_corrected",
                               output_summary="a model finding labelled gap was a methodology defect",
                               metadata={"from": "gap", "to": category, "marker": marker,
                                         "target": target, "rationale": rationale[:300]})
            findings.append(ReviewFinding(
                finding_id=new_finding_id,
                target_ref=target,
                category=FindingCategory(category),
                severity=Severity(severity),
                rationale=rationale + note,
                recommendation=str(raw.get("recommendation", "")).strip()[:400],
                evidence_ids=tuple(valid),
                supported=supported,
                detected_by=self.name + "(llm)",
            ))
        if dropped:
            self.audit.log(self.name, "llm_findings_filtered",
                           output_summary=str(dropped) + " model findings dropped by the guard",
                           metadata={"dropped": dropped, "by_reason": by_reason})
        return findings

    # -- 1. attribution --------------------------------------------------
    def _audit_attribution(self, ctx: AgentContext) -> List[ReviewFinding]:
        lang = normalize_language(ctx.shared.task.constraints.language)
        findings = []
        for item in ctx.shared.state.evidence.values():
            corpus = ctx.corpus.get(item.source_id, "")
            match = quote_match(item.quote_excerpt, corpus)
            item.quote_match = match
            if match["quality"] == "exact":
                item.verified = True
                item.verification = "verified"
                continue
            # Full verbatim match or nothing: a quote that agrees with the source
            # for its first N characters and then diverges is fabricated, and the
            # measurement is kept so a human sees how far it agreed.
            item.verified = False
            item.verification = "quote_mismatch"
            self.audit.log(self.name, "quote_mismatch",
                           output_summary="quote does not match the source text",
                           metadata={"evidence_id": item.evidence_id,
                                     "source_id": item.source_id,
                                     "matched_chars": match["matched_chars"],
                                     "quote_length": match["length"]})
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref=item.source_id,
                category=FindingCategory.UNSUPPORTED_CLAIM,
                severity=Severity.HIGH,
                rationale=t("attr_missing_rationale", lang, sid=item.source_id),
                recommendation=t("attr_missing_rec", lang),
                evidence_ids=(item.evidence_id,),
                supported=False,
                detected_by=self.name,
            ))
        return findings

    def _audit_finding_refs(self, ctx: AgentContext, findings: List[ReviewFinding]) -> None:
        """A finding may only cite evidence that exists in the run state."""
        known = set(ctx.shared.state.evidence.keys())
        for finding in findings:
            missing = [eid for eid in finding.evidence_ids if eid not in known]
            if not missing:
                continue
            finding.supported = False
            self.audit.log(self.name, "finding_ref_dangling",
                           output_summary="finding cites evidence that does not exist",
                           metadata={"finding_id": finding.finding_id, "missing": missing})
            ctx.shared.state.integrity.setdefault("dangling_finding_refs", []).append({
                "finding_id": finding.finding_id,
                "evidence_ids": ", ".join(missing),
            })

    # -- 2. methodology ---------------------------------------------------
    def _audit_methodology(self, ctx: AgentContext) -> List[ReviewFinding]:
        """One finding per missing practice, naming every source that misses it.

        The rule used to fire once per source, so four papers produced four
        copies of the same sentence. The same observation is now one finding
        whose target list names the sources, and the severity is the one the
        strictest kind of paper in that group earns.
        """
        lang = normalize_language(ctx.shared.task.constraints.language)
        groups: Dict[Tuple[str, Severity], Dict[str, list]] = {}
        for record in ctx.shared.state.sources.values():
            evidence = [e for e in ctx.shared.state.evidence.values()
                        if e.source_id == record.source_id]
            if not evidence:
                continue
            corpus = ctx.corpus.get(record.source_id, "").lower()
            kind = paper_kind(record)
            has_dataset = any(e.dataset_note for e in evidence)
            has_method = any(e.methodology_note for e in evidence)
            has_limits = any(e.limitation_note or e.section_or_page.startswith("limitations")
                             for e in evidence)
            missing = []
            if not has_dataset:
                missing.append("no_dataset")
            if not has_method:
                missing.append("no_method")
            if not any(term in corpus for term in STAT_TERMS):
                missing.append("no_stats")
            if not any(term in corpus for term in REPRO_TERMS):
                missing.append("no_repro")
            if not has_limits:
                missing.append("no_limits")
            for rule in missing:
                severity = severity_for(rule, kind)
                group = groups.setdefault((rule, severity), {"sources": [], "evidence": []})
                group["sources"].append(record.source_id)
                group["evidence"].extend(e.evidence_id for e in evidence[:6])

        rule_order = {"no_dataset": 0, "no_method": 1, "no_stats": 2, "no_repro": 3, "no_limits": 4}
        findings: List[ReviewFinding] = []
        for (rule, severity) in sorted(groups, key=lambda key: (SEVERITY_ORDER[key[1]],
                                                               rule_order.get(key[0], 9))):
            group = groups[(rule, severity)]
            sources = ", ".join(dict.fromkeys(group["sources"]))
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref=sources,
                category=FindingCategory.METHODOLOGY,
                severity=severity,
                rationale=t("m_" + rule + "_rationale", lang, sid=sources),
                recommendation=t("m_" + rule + "_rec", lang),
                evidence_ids=tuple(dict.fromkeys(group["evidence"])),
                supported=True,
                detected_by=self.name,
            ))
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
        lang = normalize_language(ctx.shared.task.constraints.language)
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
                    rationale=t("contradiction_rationale", lang, metric=metric_a,
                               a=first.source_id, b=second.source_id),
                    recommendation=t("contradiction_rec", lang),
                    evidence_ids=(first.evidence_id, second.evidence_id),
                    supported=True,
                    detected_by=self.name,
                ))
        return findings

    # -- 4. coverage -----------------------------------------------------
    def _audit_coverage(self, ctx: AgentContext) -> List[ReviewFinding]:
        lang = normalize_language(ctx.shared.task.constraints.language)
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
                rationale=t("coverage_missing_rationale", lang, terms=", ".join(missing[:8])),
                recommendation=t("coverage_missing_rec", lang),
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
                rationale=t("coverage_few_rationale", lang, count=len(ctx.shared.state.sources)),
                recommendation=t("coverage_few_rec", lang),
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        return findings

    # -- 5. user draft ----------------------------------------------------
    def _audit_draft(self, ctx: AgentContext) -> List[ReviewFinding]:
        lang = normalize_language(ctx.shared.task.constraints.language)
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
                rationale=t("draft_fabricated_rationale", lang, marker=marker),
                recommendation=t("draft_fabricated_rec", lang),
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        # The draft's numbers are checked against the sources its own sentences
        # cite, not against the concatenation of everything retrieved. A number
        # that exists somewhere in the corpus but not in the source the sentence
        # names used to pass silently; it is reported as undetermined instead,
        # because a citation that does not identify a source cannot clear it.
        auditor = NumberAuditor(evidence=list(ctx.shared.state.evidence.values()),
                                sources=list(ctx.shared.state.sources.values()),
                                corpus=ctx.corpus, known_markers=known)
        reported = set()
        for claim in auditor.audit(draft):
            if claim.canonical in reported:
                continue
            if claim.origin == ORIGIN_UNSUPPORTED:
                reported.add(claim.canonical)
                findings.append(ReviewFinding(
                    finding_id=ctx.shared.next_finding_id(),
                    target_ref="draft:" + claim.raw,
                    category=FindingCategory.UNSUPPORTED_CLAIM,
                    severity=Severity.HIGH,
                    rationale=t("draft_number_rationale", lang, claim=claim.raw),
                    recommendation=t("draft_number_rec", lang),
                    evidence_ids=(),
                    supported=False,
                    detected_by=self.name,
                ))
            elif claim.origin == ORIGIN_CORPUS:
                reported.add(claim.canonical)
                findings.append(ReviewFinding(
                    finding_id=ctx.shared.next_finding_id(),
                    target_ref="draft:" + claim.raw,
                    category=FindingCategory.UNSUPPORTED_CLAIM,
                    severity=Severity.MEDIUM,
                    rationale=t("draft_number_undetermined_rationale", lang, claim=claim.raw),
                    recommendation=t("draft_number_undetermined_rec", lang),
                    evidence_ids=(),
                    supported=False,
                    detected_by=self.name,
                ))
                self.audit.log(self.name, "draft_number_undetermined",
                               output_summary="the number is in the corpus but not in the cited source",
                               metadata={"claim": claim.raw, "detail": claim.detail})
        for sentence in sentences_without_citation(draft)[:12]:
            findings.append(ReviewFinding(
                finding_id=ctx.shared.next_finding_id(),
                target_ref="draft:uncited",
                category=FindingCategory.UNSUPPORTED_CLAIM,
                severity=Severity.MEDIUM,
                rationale=t("draft_uncited_rationale", lang, sentence=sentence[:160]),
                recommendation=t("draft_uncited_rec", lang),
                evidence_ids=(),
                supported=False,
                detected_by=self.name,
            ))
        return findings
