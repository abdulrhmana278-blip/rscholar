"""Anti-hallucination guards: attribution, fabricated markers, numeric claims."""

from __future__ import annotations

from rscholar.guardrails import (
    fabricated_markers,
    quote_is_verbatim,
    sentences_without_citation,
    unsupported_numeric_claims,
)


def test_quote_is_verbatim_ignores_diacritics_and_tatweel():
    corpus = "نتائج التقييم تُظهر تحسُّنًا في الدقة بنسبة 9.2 نقطة"
    assert quote_is_verbatim("نتائج التقييم تُظهر تحسنا في الدقة بنسبة 9.2 نقطة", corpus)
    assert quote_is_verbatim("تحسُّنًا", corpus)


def test_quote_not_in_corpus_is_rejected():
    assert not quote_is_verbatim("the model improves by 40 points", "sample corpus text")


def test_fabricated_markers_are_detected():
    text = "As shown in [S1] and confirmed by [S9]."
    assert fabricated_markers(text, ["S1", "S2"]) == ["S9"]


def test_numeric_claims_absent_from_corpus_are_flagged():
    corpus = "accuracy improved from 41% to 63%"
    missing = unsupported_numeric_claims("the system reaches 95% accuracy [S1]", corpus)
    assert missing
    assert missing[0]["claim"].startswith("95")


def test_numeric_claims_present_in_corpus_pass():
    corpus = "accuracy improved from 41% to 63%"
    assert unsupported_numeric_claims("accuracy improved from 41% [S1]", corpus) == []


def test_sentences_with_numbers_and_no_citation_are_found():
    text = "The system reaches 95% accuracy on the held-out set without any further analysis."
    assert sentences_without_citation(text)
