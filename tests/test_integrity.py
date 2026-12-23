"""The integrity guard, case by case.

Every test here corresponds to a hole that was measured in the v1 guard:

* a quote that agrees for its first 80 characters and then invents a tail,
* ``9.7``, ``1 in 5``, ``٩٫٢`` - numbers the old pattern never saw,
* ``18,300`` split into 18 and 300, ``kappa = 0.76`` read as 76,
* a citation marker that points at evidence or a source that does not exist.

The rule the project settled on: a quote that is not fully verbatim is moved to
its own unverified section; a number with no provenance is marked in place and
the report continues as ``partial``; a marker that does not resolve is removed
and listed with its position.
"""

from __future__ import annotations

import csv
import json
import os
from types import SimpleNamespace

import pytest

from rscholar.agents import reader as reader_module
from rscholar.agents.reviewer import CriticalReviewerAgent
from rscholar.agents.synthesis import SynthesisCitationAgent
from rscholar.audit import AuditLog
from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.guardrails import fabricated_markers, quote_is_verbatim, quote_match
from rscholar.integrity import check_report
from rscholar.numbers import NumberAuditor, canonical_number, numeric_claims
from rscholar.schemas import (
    EvidenceItem,
    FindingCategory,
    ResearchConstraints,
    ResearchTask,
    ReviewFinding,
    Severity,
    TaskMode,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "fixtures", "corpus")

SOURCE = ("We compare five chunking strategies on the same corpus and the same retriever, "
          "and we hold the generator fixed, so that the measured differences are attributable "
          "to the chunking decisions alone.")
FABRICATED_TAIL = " and every baseline was beaten by 40 points."


def _task(task_id: str) -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=3, max_pages=4, max_steps=12, offline=True),
    )


def _report(config: RunConfig, task_id: str) -> str:
    with open(os.path.join(config.task_dir(task_id), "report.md"), encoding="utf-8") as handle:
        return handle.read()


def _summary(config: RunConfig, task_id: str) -> dict:
    with open(os.path.join(config.task_dir(task_id), "run_summary.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _state(config: RunConfig, task_id: str) -> dict:
    with open(os.path.join(config.task_dir(task_id), "state.json"), encoding="utf-8") as handle:
        return json.load(handle)


# -- A. full verbatim matching ---------------------------------------------
def test_quote_that_diverges_after_eighty_characters_is_rejected():
    fabricated = SOURCE[:95] + FABRICATED_TAIL
    assert not quote_is_verbatim(fabricated, SOURCE)
    match = quote_match(fabricated, SOURCE)
    assert match["quality"] == "none"
    # the measurement is kept: how far did it agree before it diverged?
    assert 80 <= match["matched_chars"] < match["length"]


def test_quote_that_is_fully_verbatim_is_accepted():
    assert quote_is_verbatim(SOURCE, SOURCE)
    assert quote_match(SOURCE, SOURCE)["quality"] == "exact"


def test_diacritics_and_tatweel_still_match():
    corpus = "نتائج التقييم تُظهر تحسُّنًا في الدقة بنسبة 9.2 نقطة"
    assert quote_is_verbatim("نتائج التقييم تُظهر تحسنا في الدقة بنسبة 9.2 نقطة", corpus)


# -- B. number extraction ---------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("The gain is 9.7 points over the baseline.", ["9.7"]),
    ("1 in 5 systems publish their configuration.", ["1 in 5"]),
    ("بلغ التحسن ٩٫٢ نقطة في الدقة.", ["٩٫٢"]),
    ("The corpus holds 18,300 documents.", ["18,300"]),
    ("agreement of kappa = 0.76 across annotators.", ["0.76"]),
    ("significant at p < 0.01 with a 95% interval.", ["0.01", "95%"]),
])
def test_numeric_claim_extraction(text, expected):
    assert [claim.raw for claim in numeric_claims(text)] == expected


def test_thousands_separator_is_one_number_not_two():
    claims = numeric_claims("The corpus holds 18,300 documents.")
    assert len(claims) == 1
    assert claims[0].canonical == "18300"


def test_kappa_decimal_is_not_read_as_an_integer():
    claims = numeric_claims("agreement of kappa = 0.76")
    assert [claim.canonical for claim in claims] == ["0.76"]


def test_arabic_indic_digits_normalise_to_the_same_number():
    assert canonical_number("٩٫٢") == canonical_number("9.2") == "9.2"


def test_unsupported_decimal_against_the_cited_evidence_is_flagged():
    evidence = [{"evidence_id": "E1", "source_id": "S1",
                 "quote_excerpt": "The best configuration improves F1 by 12.4 points."}]
    auditor = NumberAuditor(evidence=evidence)
    claims = auditor.audit("- The gain is 9.7 points [E1].")
    assert [claim.origin for claim in claims] == ["unsupported"]


def test_number_inside_the_cited_evidence_quote_is_supported():
    evidence = [{"evidence_id": "E1", "source_id": "S1",
                 "quote_excerpt": "The best configuration improves F1 by 12.4 points."}]
    auditor = NumberAuditor(evidence=evidence)
    claims = auditor.audit("- The best configuration improves F1 by 12.4 points [E1].")
    assert [claim.origin for claim in claims] == ["evidence"]


def test_arabic_number_is_supported_by_its_latin_spelling_in_the_quote():
    evidence = [{"evidence_id": "E1", "source_id": "S1",
                 "quote_excerpt": "يتفوق المُجزِّئ على أساس الفقرات بنسبة 9.2 نقطة في دقة الإجابة."}]
    auditor = NumberAuditor(evidence=evidence)
    claims = auditor.audit("- يتفوق المُجزِّئ بنسبة ٩٫٢ نقطة [E1].")
    assert [claim.origin for claim in claims] == ["evidence"]


def test_system_numbers_are_classified_not_flagged():
    auditor = NumberAuditor(system_values=[4, 22, 0.75, 25.0])
    claims = auditor.audit("- عدد المصادر 4، والأدلة 22، والثقة 0.75، والمهلة 25.0 ثانية.")
    assert {claim.origin for claim in claims} == {"system"}


# -- B. report level: mark the number and keep going ------------------------
def test_report_marks_an_unsupported_number_and_keeps_the_rest():
    evidence = [{"evidence_id": "E1", "source_id": "S1",
                 "quote_excerpt": "The gain is 12.4 points."}]
    sources = [{"source_id": "S1", "title": "A study", "year": 2022, "venue": "V", "doi": "10.1/x"}]
    markdown = ("## 1. Summary\n\n"
                "- The gain is 9.7 points [E1].\n"
                "- The gain is 12.4 points [E1].\n")
    report = check_report(markdown, evidence=evidence, sources=sources,
                          corpus={"S1": "The gain is 12.4 points."},
                          known_markers={"S1", "E1"}, number_mark=" (unsupported)")
    assert [entry["claim"] for entry in report.flagged_numbers] == ["9.7"]
    marked = report.apply(markdown, number_mark=" (unsupported)")
    assert "9.7 (unsupported)" in marked
    assert "12.4 (unsupported)" not in marked
    assert "12.4 points [E1]" in marked


# -- D. number provenance: recorded, not marked -----------------------------
def test_source_text_number_is_recorded_in_the_audit_and_left_unmarked():
    """A number in the cited source's text but not in its quote stays unmarked.

    Matrix cells are read off the source text, so marking those numbers would
    raise a false alarm on every table. The origin is recorded per number
    instead, which is what keeps the distinction visible.
    """
    evidence = [{"evidence_id": "E1", "source_id": "S1",
                 "quote_excerpt": "The gain is 12.4 points."}]
    sources = [{"source_id": "S1", "title": "A study", "year": 2022, "venue": "V", "doi": "10.1/x"}]
    corpus = {"S1": "The gain is 12.4 points. The corpus holds 18,300 documents."}
    markdown = ("- The corpus holds 18,300 documents [S1].\n"
                "- The gain is 12.4 points [E1].\n")
    report = check_report(markdown, evidence=evidence, sources=sources, corpus=corpus,
                          known_markers={"S1", "E1"}, number_mark=" (unsupported)")
    assert report.flagged_numbers == []
    by_claim = {entry["claim"]: entry for entry in report.number_audit}
    assert by_claim["18,300"]["origin"] == "source_text"
    assert by_claim["12.4"]["origin"] == "evidence"
    assert report.as_dict()["number_audit"] == report.number_audit
    assert "18,300 (unsupported)" not in report.apply(markdown, number_mark=" (unsupported)")


def test_every_audited_number_has_a_line_and_an_origin():
    evidence = [{"evidence_id": "E1", "source_id": "S1",
                 "quote_excerpt": "The gain is 12.4 points."}]
    markdown = "## 1. Summary\n\n- The gain is 9.7 points [E1].\n"
    report = check_report(markdown, evidence=evidence, known_markers={"E1"},
                          number_mark=" (unsupported)")
    assert report.numbers_scanned == len(report.number_audit)
    for entry in report.number_audit:
        assert entry["origin"]
        assert entry["line"] >= 1


def test_number_provenance_csv_is_written_for_a_run(tmp_path):
    config = RunConfig(root=str(tmp_path))
    run_task(_task("integrity-provenance"), config, corpus_dir=CORPUS_DIR)
    path = os.path.join(config.task_dir("integrity-provenance"), "number_provenance.csv")
    assert os.path.exists(path)
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    origins = {row["origin"] for row in rows}
    assert "source_text" in origins
    state = _state(config, "integrity-provenance")
    assert len(rows) == state["integrity"]["counts"]["numbers_scanned"]
    assert len(rows) == len(state["integrity"]["number_audit"])
    kinds = {artifact["kind"] for artifact in state["artifacts"]}
    assert "number-provenance" in kinds


# -- C. markers -------------------------------------------------------------
@pytest.mark.parametrize("marker", ["S99", "E99"])
def test_marker_that_does_not_resolve_is_located_and_removed(marker):
    markdown = ("## 1. Summary\n\n"
                "- A claim [" + marker + "] that does not resolve.\n"
                "- A claim [S1] that does.\n")
    report = check_report(markdown, evidence=[], sources=[{"source_id": "S1", "title": "t"}],
                          known_markers={"S1", "E1"})
    assert [entry["marker"] for entry in report.unresolved_markers] == [marker]
    assert report.unresolved_markers[0]["line"] == 3
    cleaned = report.apply(markdown)
    assert "[" + marker + "]" not in cleaned
    assert "[S1]" in cleaned
    assert "  " not in cleaned


def test_fabricated_markers_reports_each_unknown_id_once():
    assert fabricated_markers("see [S1], [S9] and [S9] again", ["S1", "S2"]) == ["S9"]


def test_finding_that_cites_missing_evidence_is_downgraded(tmp_path):
    audit = AuditLog(os.path.join(str(tmp_path), "audit.jsonl"))
    agent = CriticalReviewerAgent(RunConfig(root=str(tmp_path)), audit)
    finding = ReviewFinding(
        finding_id="F1", target_ref="S1", category=FindingCategory.METHODOLOGY,
        severity=Severity.MEDIUM, rationale="r", evidence_ids=("E999",), supported=True)
    state = SimpleNamespace(evidence={"E1": object()}, integrity={})
    ctx = SimpleNamespace(shared=SimpleNamespace(state=state))
    agent._audit_finding_refs(ctx, [finding])
    assert finding.supported is False
    assert state.integrity["dangling_finding_refs"][0]["evidence_ids"] == "E999"


# -- A + C. end to end: the report itself ----------------------------------
def test_fabricated_evidence_moves_to_the_unverified_section(tmp_path, monkeypatch):
    original = reader_module.ReaderEvidenceAgent._extract
    injected = {}

    def patched(self, ctx, record, text, pages=None):
        items = original(self, ctx, record, text, pages=pages)
        if record.source_id == "S1" and items and "bad" not in injected:
            bad = EvidenceItem(
                evidence_id=ctx.shared.next_evidence_id(),
                source_id="S1",
                section_or_page="results",
                quote_excerpt=items[0].quote_excerpt[:95] + FABRICATED_TAIL,
                extracted_claim="fabricated claim",
                confidence=0.75,
                locator={"section": "results", "kind": "section-sentence"},
            )
            injected["bad"] = bad.evidence_id
            items.insert(0, bad)
        return items

    monkeypatch.setattr(reader_module.ReaderEvidenceAgent, "_extract", patched)
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("integrity-unverified"), config, corpus_dir=CORPUS_DIR)
    assert outcome["status"] == "partial"

    report = _report(config, "integrity-unverified")
    summary = _summary(config, "integrity-unverified")
    state = _state(config, "integrity-unverified")

    assert summary["integrity"]["unverified_evidence"], "the guard must list the fabricated item"
    entry = summary["integrity"]["unverified_evidence"][0]
    assert entry["evidence_id"] == injected["bad"]
    assert entry["verification"] == "quote_mismatch"
    assert entry["matched_chars"] >= 80

    item = state["evidence"][injected["bad"]]
    assert item["verified"] is False
    assert item["verification"] == "quote_mismatch"
    assert item["confidence"] == 0.75  # confidence is not the verdict

    heading = "الأدلة غير المتحققة"
    assert heading in report
    body, unverified_section = report.split(heading, 1)
    assert FABRICATED_TAIL.strip() not in body, "unverified evidence must not stay in the body"
    assert FABRICATED_TAIL.strip() in unverified_section
    assert "حالة التحقق" in report, "the header must carry the verdict"

    with open(os.path.join(config.task_dir("integrity-unverified"), "literature_matrix.csv"),
              encoding="utf-8") as handle:
        matrix = handle.read()
    assert FABRICATED_TAIL.strip() not in matrix


def test_unresolved_marker_makes_the_run_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(SynthesisCitationAgent, "_theme_paragraph",
                        lambda self, narrative, theme: "تدعم النتيجة كما في [S99] أن التقييم غير كافٍ.")
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("integrity-marker"), config, corpus_dir=CORPUS_DIR)
    assert outcome["status"] == "partial"

    report = _report(config, "integrity-marker")
    summary = _summary(config, "integrity-marker")
    assert "[S99]" not in report
    markers = summary["integrity"]["unresolved_markers"]
    assert markers, "the marker must be recorded"
    assert {entry["marker"] for entry in markers} == {"S99"}
    assert all(entry["line"] > 1 for entry in markers)
    assert "حالة التحقق" in report


def test_clean_run_stays_completed(tmp_path):
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("integrity-clean"), config, corpus_dir=CORPUS_DIR)
    assert outcome["status"] == "completed"
    summary = _summary(config, "integrity-clean")
    assert summary["integrity"]["clean"] is True
    assert "حالة التحقق" not in _report(config, "integrity-clean")
