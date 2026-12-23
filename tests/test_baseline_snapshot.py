"""Stage 0 - the frozen baseline.

Every later change to the guard is measured against this file, not against
memory: the demo run over ``fixtures/corpus`` is reduced to the facts a reader
relies on (how many sources and evidence items, which markers the report cites,
how confident each item is, which findings exist) and compared to the snapshot
taken before the guard was tightened.

Deliberately not in the snapshot: timestamps, file paths, prose and section
numbering, all of which are allowed to change. If a change does move a number
in here, that is a regression until someone explains it.

Regenerate with::

    python -m tests.test_baseline_snapshot --write

and read the diff before committing it.
"""

from __future__ import annotations

import json
import os
import re
import sys

from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE_PATH = os.path.join(ROOT, "fixtures", "baseline", "demo_baseline.json")
CORPUS_DIR = os.path.join(ROOT, "fixtures", "corpus")
TASK_ID = "baseline-demo"

SEVERITIES = ("high", "medium", "low")


def baseline_task() -> ResearchTask:
    """The same task the ``demo`` command builds, with its default budgets."""
    return ResearchTask(
        task_id=TASK_ID,
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=5, max_pages=6, max_steps=12, offline=True),
    )


def snapshot(root: str) -> dict:
    """Run the offline demo and reduce it to the invariants worth freezing."""
    config = RunConfig(root=root)
    outcome = run_task(baseline_task(), config, corpus_dir=CORPUS_DIR)
    task_dir = config.task_dir(TASK_ID)
    with open(os.path.join(task_dir, "state.json"), "r", encoding="utf-8") as handle:
        state = json.load(handle)
    with open(os.path.join(task_dir, "report.md"), "r", encoding="utf-8") as handle:
        report = handle.read()
    with open(os.path.join(task_dir, "run_summary.json"), "r", encoding="utf-8") as handle:
        summary = json.load(handle)

    evidence = []
    for evidence_id, item in sorted(state["evidence"].items(), key=lambda pair: int(pair[0][1:])):
        evidence.append({
            "evidence_id": evidence_id,
            "source_id": item["source_id"],
            "section": item["locator"].get("section", ""),
            "verified": bool(item["verified"]),
            "confidence": item["confidence"],
        })

    findings = []
    for finding_id, finding in sorted(state["findings"].items(), key=lambda pair: int(pair[0][1:])):
        findings.append({
            "finding_id": finding_id,
            "category": finding["category"],
            "severity": finding["severity"],
            "target_ref": finding["target_ref"],
            "supported": bool(finding["supported"]),
        })

    integrity = state.get("integrity") or {}
    counts = integrity.get("counts") or {}

    return {
        "status": outcome["status"],
        "counts": {
            "sources": len(state["sources"]),
            "evidence": len(state["evidence"]),
            "findings": len(state["findings"]),
            "verified_evidence": sum(1 for item in state["evidence"].values() if item["verified"]),
            "findings_by_severity": {severity: sum(1 for f in state["findings"].values()
                                                   if f["severity"] == severity)
                                     for severity in SEVERITIES},
        },
        "sources": sorted(state["sources"].keys()),
        "evidence": evidence,
        "findings": findings,
        "markers": sorted(set(re.findall(r"\[((?:S|E)\d+)\]", report))),
        "headings": [line.split(".")[0] for line in report.splitlines() if line.startswith("## ")],
        "confidence_distribution": {
            str(value): sum(1 for item in state["evidence"].values() if item["confidence"] == value)
            for value in sorted({item["confidence"] for item in state["evidence"].values()})
        },
        "integrity": {
            "unverified_evidence": counts.get("unverified_evidence", 0),
            "unresolved_markers": counts.get("unresolved_markers", 0),
            "flagged_numbers": counts.get("flagged_numbers", 0),
            "dangling_finding_refs": counts.get("dangling_finding_refs", 0),
            "numbers_by_origin": integrity.get("numbers_by_origin", {}),
        },
        "run_summary_status": summary["status"],
    }


def test_baseline_snapshot_is_unchanged(tmp_path):
    with open(BASELINE_PATH, "r", encoding="utf-8") as handle:
        expected = json.load(handle)
    produced = snapshot(str(tmp_path))
    assert produced == expected, "the demo output moved away from the frozen baseline"


def test_baseline_has_no_unverified_evidence_and_every_marker_resolves(tmp_path):
    """The two properties the baseline already had, stated on their own."""
    with open(BASELINE_PATH, "r", encoding="utf-8") as handle:
        expected = json.load(handle)
    assert expected["counts"]["verified_evidence"] == expected["counts"]["evidence"]
    assert expected["integrity"]["unverified_evidence"] == 0
    assert expected["integrity"]["unresolved_markers"] == 0
    assert expected["integrity"]["flagged_numbers"] == 0
    assert set(expected["markers"]) <= set(expected["sources"]) | {item["evidence_id"]
                                                                  for item in expected["evidence"]}


if __name__ == "__main__":  # pragma: no cover - regeneration helper
    import tempfile

    if "--write" not in sys.argv:
        print("usage: python -m tests.test_baseline_snapshot --write")
        raise SystemExit(2)
    with tempfile.TemporaryDirectory() as directory:
        data = snapshot(directory)
    os.makedirs(os.path.dirname(BASELINE_PATH), exist_ok=True)
    with open(BASELINE_PATH, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print("wrote " + BASELINE_PATH)
