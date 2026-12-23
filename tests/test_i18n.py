"""The report must be produced in the requested language, end to end."""

from __future__ import annotations

import json
import os

import pytest

from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.i18n import normalize_language, t, t_list
from rscholar.schemas import ResearchConstraints, ResearchTask, SchemaError, TaskMode


def _task(task_id: str, language: str) -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        topic_or_paper="retrieval aided generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=12, offline=True,
                                       language=language),
    )


def _run(tmp_path, corpus_dir, task_id: str, language: str):
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task(task_id, language), config, corpus_dir=corpus_dir)
    assert outcome["status"] == "completed"
    with open(os.path.join(config.task_dir(task_id), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    with open(os.path.join(config.task_dir(task_id), "state.json"), encoding="utf-8") as handle:
        state = json.load(handle)
    with open(os.path.join(config.task_dir(task_id), "human_review_checklist.md"), encoding="utf-8") as handle:
        checklist = handle.read()
    return report, state, checklist


def test_english_report_uses_english_structure(tmp_path, corpus_dir):
    report, state, checklist = _run(tmp_path, corpus_dir, "i18n-en", "en")
    assert "## 1. Executive summary" in report
    assert "## 4. Comparison matrix" in report
    assert "## 5. Critical review" in report
    assert "## 9. Appendix A: attribution audit" in report
    assert "الملخص التنفيذي" not in report
    assert "منهجية البحث" not in report
    # findings and their rationale are produced in the same language
    for finding in state["findings"].values():
        assert not any("\u0600" <= ch <= "\u06ff" for ch in finding["rationale"]), finding["rationale"]
    assert "Human-in-the-Loop sign-off" in checklist


def test_arabic_report_keeps_the_arabic_structure(tmp_path, corpus_dir):
    report, state, checklist = _run(tmp_path, corpus_dir, "i18n-ar", "ar")
    assert "## 1. الملخص التنفيذي" in report
    assert "## 4. جدول المقارنة" in report
    assert "## 5. المراجعة النقدية" in report
    assert "Executive summary" not in report
    assert "قائمة المراجعة البشرية" in checklist


def test_both_languages_keep_every_marker_resolvable(tmp_path, corpus_dir):
    for language, task_id in (("ar", "i18n-marker-ar"), ("en", "i18n-marker-en")):
        report, state, _ = _run(tmp_path, corpus_dir, task_id, language)
        known = set(state["sources"].keys()) | set(state["evidence"].keys())
        import re
        markers = set(re.findall(r"\[((?:S|E)\d+)\]", report))
        assert markers, language
        assert markers <= known, (language, markers - known)


def test_unsupported_language_is_rejected():
    with pytest.raises(SchemaError):
        ResearchConstraints(language="fr")


def test_language_helpers():
    assert normalize_language("EN") == "en"
    assert normalize_language("arabic") == "ar"
    assert normalize_language(None) == "ar"
    assert t("sec_exec", "en") == "Executive summary"
    assert t("sec_exec", "ar") == "الملخص التنفيذي"
    assert len(t_list("limits_list", "en")) == len(t_list("limits_list", "ar"))
