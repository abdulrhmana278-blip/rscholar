"""Phase 2 hardening: grounding that knows which source a sentence cites.

The guard used to check every quote and every number against the concatenation
of the whole corpus, so a claim lifted from one source passed in a sentence that
cited another. These tests hold the line on the stricter rule, and on the shapes
of model output that used to reach the report unchecked.
"""

from __future__ import annotations

import json
import os
import types

import pytest

from rscholar.agents.reader import ReaderEvidenceAgent
from rscholar.agents.reviewer import CriticalReviewerAgent
from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.llm.grounding import (
    GroundingGuard,
    build_source_maps,
    clean_theme_name,
)
from rscholar.schemas import EvidenceItem, FindingCategory, SourceRecord
from tests.test_llm import CHUNKING_QUOTE, ScriptedClient, _task

CORPUS = {
    "S1": "We compare five chunking strategies on 18,300 documents in 2022.",
    "S2": "We evaluate four retrieval configurations in 2021.",
}
META = {"S1": "Chunking Strategies 2022", "S2": "Evaluation of RAG 2021"}
EVIDENCE = {"E1": CORPUS["S2"], "E2": CORPUS["S1"]}
EVIDENCE_SOURCES = {"E1": "S2", "E2": "S1"}


def _guard(**kwargs) -> GroundingGuard:
    options = dict(corpus=CORPUS, known_markers={"S1", "S2", "E1", "E2"},
                   evidence_map=EVIDENCE, source_meta=META, evidence_sources=EVIDENCE_SOURCES)
    options.update(kwargs)
    return GroundingGuard(**options)


# -- H. the quote patterns actually match ----------------------------------
def test_a_typographic_single_quote_is_checked():
    issues = _guard().check_quotes("The paper says ‘this sentence is not in any source’ plainly.")
    assert [issue.kind for issue in issues] == ["quote"]


def test_a_typographic_single_quote_that_is_verbatim_passes():
    assert _guard().check_quotes("It says ‘We evaluate four retrieval configurations in 2021’ [S2].") == []


def test_an_apostrophe_inside_a_word_is_not_a_quote():
    text = "The model's output isn't grounded in the paper's own results."
    assert _guard()._quote_candidates(text) == []


@pytest.mark.parametrize("wrapped", ["«%s»", "“%s”", "‘%s’", "\"%s\""])
def test_every_supported_quote_style_is_extracted(wrapped):
    text = "It says " + (wrapped % "a phrase nobody retrieved") + " here."
    assert _guard()._quote_candidates(text) == ["a phrase nobody retrieved"]


def test_a_fabricated_quote_removes_the_sentence_and_a_real_one_stays():
    text = ("We compare five chunking strategies on 18,300 documents in 2022 [S1].\n"
            "The authors claim «an invention that appears nowhere» [S1].")
    cleaned, issues = _guard().sanitize(text)
    assert "an invention" not in cleaned
    assert "18,300" in cleaned
    assert [issue.kind for issue in issues] == ["quote"]


# -- F. a claim is grounded against the source it cites --------------------
def test_a_quote_from_another_source_does_not_ground_the_sentence():
    issues = _guard().check_quotes("As shown, «We evaluate four retrieval configurations in 2021» [S1].")
    assert issues and issues[0].detail == "quote not found in the cited sources"


def test_the_same_quote_passes_when_the_sentence_cites_its_own_source():
    assert _guard().check_quotes("As shown, «We evaluate four retrieval configurations in 2021» [S2].") == []


def test_a_number_from_another_source_is_not_support():
    assert _guard().check_numbers("We compare 18,300 documents [S1].") == []
    issues = _guard().check_numbers("We compare 18,300 documents [S2].")
    assert issues and issues[0].excerpt == "18,300"


def test_a_comparison_of_two_sources_is_not_a_violation():
    assert _guard().check_numbers("18,300 documents [S1] against four configurations [S2].") == []
    assert _guard().check_numbers("It compares 18,300 documents [S1] with 18,300 items [S2].") == []


def test_an_evidence_marker_grounds_against_its_own_source():
    assert _guard().check_numbers("Four configurations were used [E1].") == []
    issues = _guard().check_numbers("18,300 documents were used [E1].")
    assert issues and issues[0].excerpt == "18,300"


def test_a_sentence_without_a_citation_still_falls_back_to_the_corpus():
    # documented behaviour: a missing citation is not by itself a false claim,
    # so the check is the whole corpus, not an automatic rejection
    assert _guard().check_numbers("Somewhere it reports 18,300 documents.") == []
    assert _guard().check_numbers("Somewhere it reports 77,777 documents.")


def test_an_organisational_sentence_is_never_removed_for_lacking_a_citation():
    text = "This section compares the sources.\nThe next part lists the gaps."
    cleaned, issues = _guard().sanitize(text)
    assert issues == []
    assert "This section compares the sources." in cleaned


# -- G. a year is metadata of the source the sentence cites ----------------
def test_a_year_of_the_cited_source_is_allowed():
    assert _guard().check_numbers("The study was published in 2022 [S1].") == []


def test_a_year_of_a_different_source_is_not_support():
    issues = _guard().check_numbers("The study was published in 2022 [S2].")
    assert issues and issues[0].excerpt == "2022"


def test_a_year_that_no_source_carries_is_not_support():
    assert _guard().check_numbers("The study was published in 1999 [S1].")


def test_a_year_behind_an_evidence_marker_uses_its_source_metadata():
    assert _guard().check_numbers("Published in 2021 [E1].") == []
    assert _guard().check_numbers("Published in 2021 [E2].")


def test_a_system_number_is_allowed_anywhere():
    guard = _guard(system_values={"3", "12"})
    assert guard.check_numbers("We kept 3 sources and 12 evidence items.") == []
    assert guard.check_numbers("We kept 4 sources.")


def test_build_source_maps_ties_evidence_to_its_source():
    evidence = [EvidenceItem(evidence_id="E1", source_id="S2", quote_excerpt="four retrieval configurations")]
    sources = [SourceRecord(source_id="S2", title="Evaluation of RAG", year=2021)]
    evidence_map, source_meta, evidence_sources = build_source_maps(CORPUS, evidence, sources)
    assert evidence_map["E1"].startswith("four retrieval configurations")
    assert "four retrieval configurations" in evidence_map["E1"]
    assert "2021" in source_meta["S2"]
    assert evidence_sources["E1"] == "S2"


# -- J. the narrative JSON is checked, not trusted -------------------------
def _narrative_run(tmp_path, corpus_dir, narrative, mode="llm"):
    client = ScriptedClient(extraction=json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]}),
        narrative=json.dumps(narrative))
    config = RunConfig(root=str(tmp_path))
    config.llm_evidence_mode = mode
    outcome = run_task(_task("shape-" + str(abs(hash(json.dumps(narrative))) % 100000)),
                       config, corpus_dir=corpus_dir, llm_client=client)
    task_id = "shape-" + str(abs(hash(json.dumps(narrative))) % 100000)
    with open(os.path.join(config.task_dir(task_id), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    with open(os.path.join(config.task_dir(task_id), "audit.jsonl"), encoding="utf-8") as handle:
        events = [json.loads(line) for line in handle if line.strip()]
    return outcome, report, events


def _source_years(config, task_id):
    with open(os.path.join(config.task_dir(task_id), "state.json"), encoding="utf-8") as handle:
        state = json.load(handle)
    return {source["source_id"]: source.get("year") for source in state["sources"].values()}


def test_a_bullet_that_is_not_text_is_rejected(tmp_path, corpus_dir):
    narrative = {"executive_bullets": ["A plain grounded sentence about the sources [S1].",
                                       {"text": "an object where a string was asked for"}]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    assert "A plain grounded sentence" in report
    assert "an object where a string" not in report
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "bullet_not_text" in reasons


def test_a_bullet_field_that_is_not_a_list_is_rejected(tmp_path, corpus_dir):
    narrative = {"executive_bullets": "one long paragraph instead of a list [S1]"}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    assert "one long paragraph instead of a list" not in report
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "executive_bullets_not_a_list" in reasons


def test_too_many_bullets_are_capped(tmp_path, corpus_dir):
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
             "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
             "sigma", "tau", "upsilon"]
    bullets = ["Grounded bullet " + word + " about the sources [S1]." for word in words]
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, {"executive_bullets": bullets})
    printed = [line for line in report.splitlines() if line.startswith("- Grounded bullet ")]
    assert len(printed) == 8
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "executive_bullets_over_cap" in reasons


def test_a_theme_that_is_not_an_object_is_rejected(tmp_path, corpus_dir):
    narrative = {"themes": ["a bare string where an object was asked for",
                            {"theme": "Retrieval", "paragraph": "The sources compare retrieval setups [S1]."}]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "theme_not_an_object" in reasons
    assert "The sources compare retrieval setups" in report


def test_a_theme_paragraph_that_is_not_text_is_rejected(tmp_path, corpus_dir):
    narrative = {"themes": [{"theme": "chunking", "paragraph": {"nested": "object"}}]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "theme_paragraph_not_text" in reasons


def test_a_gap_that_is_not_text_is_rejected(tmp_path, corpus_dir):
    narrative = {"gaps": ["A real gap about Arabic corpora [S1].", 7]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "gap_not_text" in reasons
    assert "A real gap about Arabic corpora" in report


# -- K. a model theme name is cleaned, and never becomes the report's name --
@pytest.mark.parametrize("raw,expected", [
    ("  chunking  ", "chunking"),
    ("**chunking**", "chunking"),
    ("`chunking`", "chunking"),
    ("# Chunking strategies", "Chunking strategies"),
    ("chunking\x00\x07", "chunking"),
    ("a|b", "a b"),
    ("", ""),
    (None, ""),
    (42, ""),
    (["not", "text"], ""),
])
def test_theme_names_are_cleaned_to_something_printable(raw, expected):
    assert clean_theme_name(raw) == expected


def test_a_theme_name_is_capped():
    assert len(clean_theme_name("x" * 500)) == 80


def test_a_theme_name_of_only_markup_is_rejected(tmp_path, corpus_dir):
    narrative = {"themes": [{"theme": "***", "paragraph": "The sources compare chunking [S1]."}]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "theme_name_invalid" in reasons


def test_a_repeated_theme_name_is_rejected_once(tmp_path, corpus_dir):
    narrative = {"themes": [
        {"theme": "chunking", "paragraph": "The sources compare chunking strategies [S1]."},
        {"theme": "chunking", "paragraph": "A second paragraph under the same name [S1]."},
    ]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    reasons = [event["metadata"]["reason"] for event in events
               if event["action"] == "llm_narrative_rejected"]
    assert "theme_name_duplicate" in reasons


def test_the_report_heading_still_comes_from_the_deterministic_pass(tmp_path, corpus_dir):
    narrative = {"themes": [{"theme": "***chunking***", "paragraph": "The sources compare chunking [S1]."}]}
    outcome, report, events = _narrative_run(tmp_path, corpus_dir, narrative)
    headings = [line for line in report.splitlines() if line.startswith("### 3.")]
    assert headings, "the report must still print its own themes"
    assert not any("***" in heading for heading in headings)


# -- F and G at the pipeline level -----------------------------------------
def _grounded_run(tmp_path, corpus_dir, narrative, task_id):
    client = ScriptedClient(extraction=json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]}),
        narrative=json.dumps(narrative))
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task(task_id), config, corpus_dir=corpus_dir, llm_client=client)
    with open(os.path.join(config.task_dir(task_id), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    years = _source_years(config, task_id)
    return outcome, report, years


def test_a_bullet_that_quotes_a_source_it_does_not_cite_is_removed(tmp_path, corpus_dir):
    outcome, report, years = _grounded_run(tmp_path, corpus_dir, {}, "ground-quote")
    with open(os.path.join(tmp_path, "ground-quote", "state.json"), encoding="utf-8") as handle:
        state = json.load(handle)
    other = next(source["source_id"] for source in state["sources"].values()
                 if "Chunking" not in source["title"])
    narrative = {"executive_bullets": [
        "As stated verbatim «" + CHUNKING_QUOTE + "» [" + other + "].",
    ]}
    outcome, report, years = _grounded_run(tmp_path, corpus_dir, narrative, "ground-quote2")
    # the quote itself is printed by the synthesis section, under its own
    # source; what must not survive is the model's sentence citing another one
    assert "As stated verbatim" not in report


def test_a_comparison_of_two_sources_survives_the_guard(tmp_path, corpus_dir):
    narrative = {"executive_bullets": [
        "One study compares 18,300 documents [S1] while another evaluates four retrieval "
        "configurations [S2].",
    ]}
    outcome, report, years = _grounded_run(tmp_path, corpus_dir, narrative, "ground-compare")
    assert "18,300 documents" in report
    assert "four retrieval configurations" in report
    assert outcome["status"] == "completed"


def test_a_bullet_carrying_another_sources_year_is_removed(tmp_path, corpus_dir):
    outcome, report, years = _grounded_run(tmp_path, corpus_dir, {}, "ground-year")
    ids = sorted(years)
    first, second = ids[0], ids[1]
    wrong_year = years[second]
    right_year = years[first]
    narrative = {"executive_bullets": [
        "The study appeared in " + str(wrong_year) + " [" + first + "].",
        "The study appeared in " + str(right_year) + " [" + first + "].",
    ]}
    outcome, report, years = _grounded_run(tmp_path, corpus_dir, narrative, "ground-year2")
    assert ("appeared in " + str(wrong_year) + " [" + first + "]") not in report
    assert ("appeared in " + str(right_year) + " [" + first + "]") in report


# -- I. the draft's numbers are checked against the source it cites --------
def _draft_ctx(tmp_path, draft_text, sources, evidence, corpus):
    draft_path = os.path.join(str(tmp_path), "draft.md")
    with open(draft_path, "w", encoding="utf-8") as handle:
        handle.write(draft_text)
    counter = {"n": 0}

    def next_id():
        counter["n"] += 1
        return "F" + str(counter["n"])

    shared = types.SimpleNamespace(
        task=types.SimpleNamespace(draft_path=draft_path,
                                   constraints=types.SimpleNamespace(language="en")),
        state=types.SimpleNamespace(sources={s.source_id: s for s in sources},
                                    evidence={e.evidence_id: e for e in evidence}),
        next_finding_id=next_id,
    )
    return types.SimpleNamespace(shared=shared, corpus=corpus)


def test_a_draft_number_from_another_source_is_undetermined_not_a_pass(tmp_path, audit):
    sources = [SourceRecord(source_id="S1", title="Chunking", year=2022),
               SourceRecord(source_id="S2", title="Evaluation", year=2021)]
    evidence = [EvidenceItem(evidence_id="E1", source_id="S1",
                             quote_excerpt="We compare five chunking strategies on 18,300 documents."),
                EvidenceItem(evidence_id="E2", source_id="S2",
                             quote_excerpt="We evaluate four retrieval configurations in 2021.")]
    corpus = {"S1": "We compare five chunking strategies on 18,300 documents.",
              "S2": "We evaluate four retrieval configurations in 2021."}
    ctx = _draft_ctx(tmp_path, "The authors report 18,300 documents [S2].\n", sources, evidence, corpus)
    findings = CriticalReviewerAgent(RunConfig(root=str(tmp_path)), audit)._audit_draft(ctx)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.category == FindingCategory.UNSUPPORTED_CLAIM
    assert finding.severity.value == "medium"
    assert "undetermined" in finding.rationale.lower()
    assert any(event["action"] == "draft_number_undetermined" for event in audit.read())


def test_a_draft_number_nobody_retrieved_is_still_high_severity(tmp_path, audit):
    sources = [SourceRecord(source_id="S1", title="Chunking", year=2022)]
    evidence = [EvidenceItem(evidence_id="E1", source_id="S1",
                             quote_excerpt="We compare five chunking strategies.")]
    corpus = {"S1": "We compare five chunking strategies."}
    ctx = _draft_ctx(tmp_path, "The system reaches 97% accuracy [S1].\n", sources, evidence, corpus)
    findings = CriticalReviewerAgent(RunConfig(root=str(tmp_path)), audit)._audit_draft(ctx)
    assert findings and findings[0].severity.value == "high"
    assert "97" in findings[0].rationale


def test_a_draft_number_in_the_cited_source_is_not_flagged(tmp_path, audit):
    sources = [SourceRecord(source_id="S1", title="Chunking", year=2022)]
    evidence = [EvidenceItem(evidence_id="E1", source_id="S1",
                             quote_excerpt="We compare five chunking strategies on 18,300 documents.")]
    corpus = {"S1": "We compare five chunking strategies on 18,300 documents."}
    ctx = _draft_ctx(tmp_path, "They compare 18,300 documents [S1].\n", sources, evidence, corpus)
    assert CriticalReviewerAgent(RunConfig(root=str(tmp_path)), audit)._audit_draft(ctx) == []


# -- L. the model enriches a deterministic item instead of replacing it ----
def _item(evidence_id, source_id, quote, **kwargs):
    return EvidenceItem(evidence_id=evidence_id, source_id=source_id, quote_excerpt=quote, **kwargs)


def test_merge_fills_empty_fields_and_keeps_the_original_quote(tmp_path, audit):
    agent = ReaderEvidenceAgent(RunConfig(root=str(tmp_path)), audit)
    target = _item("E1", "S1", "the deterministic quote", verified=False, confidence=0.75)
    extra = _item("E2", "S1", "the deterministic quote",
                  methodology_note="the model's method note",
                  result_note="the model's result note",
                  confidence=0.85, verified=True)
    record = SourceRecord(source_id="S1", title="Chunking")
    filled = agent._merge_evidence(None, record, target, extra)
    assert set(filled) == {"methodology_note", "result_note"}
    assert target.quote_excerpt == "the deterministic quote"
    assert target.methodology_note == "the model's method note"
    assert target.verified is False                  # never raised on the model's word
    assert target.confidence == 0.75                 # nor the confidence
    assert target.locator["model_evidence"] == ["E2"]
    assert any(event["action"] == "evidence_merged" for event in audit.read())


def test_merge_never_overwrites_a_field_the_rules_filled(tmp_path, audit):
    agent = ReaderEvidenceAgent(RunConfig(root=str(tmp_path)), audit)
    target = _item("E1", "S1", "the deterministic quote", methodology_note="the rules' note")
    extra = _item("E2", "S1", "the deterministic quote", methodology_note="the model's note",
                  dataset_note="the model's dataset note")
    filled = agent._merge_evidence(None, SourceRecord(source_id="S1", title="T"), target, extra)
    assert filled == ["dataset_note"]
    assert target.methodology_note == "the rules' note"


def test_merge_that_adds_nothing_is_recorded_as_a_rejection(tmp_path, audit):
    agent = ReaderEvidenceAgent(RunConfig(root=str(tmp_path)), audit)
    target = _item("E1", "S1", "the deterministic quote", methodology_note="already there")
    extra = _item("E2", "S1", "the deterministic quote")
    assert agent._merge_evidence(None, SourceRecord(source_id="S1", title="T"), target, extra) == []
    assert any(event["action"] == "llm_evidence_rejected" for event in audit.read())


def test_both_mode_keeps_one_item_per_quote(tmp_path, corpus_dir):
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c",
         "methodology_note": "The model notes the generator is held fixed."}]})
    client = ScriptedClient(extraction=extraction)
    config = RunConfig(root=str(tmp_path))
    config.llm_evidence_mode = "both"
    run_task(_task("both-merge"), config, corpus_dir=corpus_dir, llm_client=client)
    with open(os.path.join(config.task_dir("both-merge"), "state.json"), encoding="utf-8") as handle:
        state = json.load(handle)
    quotes = [item["quote_excerpt"].strip() for item in state["evidence"].values()]
    assert len(quotes) == len(set(quotes)), "one quote must not become two evidence items"
