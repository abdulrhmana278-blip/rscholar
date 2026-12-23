"""Shared state container used by all agents."""

from __future__ import annotations

import json
import os
from typing import Optional

from .audit import AuditLog
from .config import RunConfig
from .schemas import ResearchTask, RunState, TaskStatus


class StepBudgetExceeded(RuntimeError):
    """Raised when the orchestrator tries to spend more steps than allowed."""


class SharedState:
    def __init__(self, task: ResearchTask, config: RunConfig, audit: AuditLog, gate=None):
        self.task = task
        self.config = config
        self.audit = audit
        self.gate = gate
        self.state = RunState(task=task, budget_steps=task.constraints.max_steps)
        self.state.integrity = {
            "clean": True,
            "issues": 0,
            "counts": {"unverified_evidence": 0, "unresolved_markers": 0,
                       "flagged_numbers": 0, "dangling_finding_refs": 0,
                       "numbers_scanned": 0},
            "numbers_by_origin": {},
            "unverified_evidence": [],
            "unresolved_markers": [],
            "flagged_numbers": [],
            "dangling_finding_refs": [],
        }
        # the arm the reviewer actually ran in, and the findings whose category
        # the code had to correct; both are read by the report writer
        self.review_mode = "deterministic"
        self.category_corrections = {}
        self._source_seq = 0
        self._evidence_seq = 0
        self._finding_seq = 0

    # -- budgets -------------------------------------------------------
    def spend(self, label: str) -> int:
        if self.state.steps_used >= self.state.budget_steps:
            message = "step budget exhausted while trying to run: " + label
            self.state.diagnostics.append(message)
            raise StepBudgetExceeded(message)
        self.state.steps_used += 1
        return self.state.steps_used

    def remaining_steps(self) -> int:
        return max(0, self.state.budget_steps - self.state.steps_used)

    # -- state delegation ------------------------------------------------
    def add_source(self, source):
        return self.state.add_source(source)

    def add_evidence(self, item):
        return self.state.add_evidence(item)

    def add_finding(self, finding):
        return self.state.add_finding(finding)

    # -- identifiers ----------------------------------------------------
    def next_source_id(self) -> str:
        self._source_seq += 1
        return "S" + str(self._source_seq)

    def next_evidence_id(self) -> str:
        self._evidence_seq += 1
        return "E" + str(self._evidence_seq)

    def next_finding_id(self) -> str:
        self._finding_seq += 1
        return "F" + str(self._finding_seq)

    # -- artifacts ------------------------------------------------------
    def artifact_path(self, name: str) -> str:
        base = self.config.ensure_task_dir(self.task.task_id)
        return os.path.join(base, name)

    def register_artifact(self, path: str, kind: str = "artifact") -> str:
        self.state.artifacts.append({"path": path, "kind": kind})
        return path

    # -- persistence ----------------------------------------------------
    def save(self, name: str = "state.json") -> str:
        path = self.artifact_path(name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.state.to_json())
        return path

    def mark(self, status: TaskStatus, diagnostic: str = "") -> None:
        self.state.status = status
        if diagnostic:
            self.state.diagnostics.append(diagnostic)

    # -- integrity ------------------------------------------------------
    def record_integrity(self, report) -> dict:
        """Store the guard's verdict on the run state (and in run_summary.json)."""
        self.state.integrity = report.as_dict()
        return self.state.integrity

    def integrity_summary(self) -> dict:
        counts = dict((self.state.integrity or {}).get("counts", {}))
        issues = int((self.state.integrity or {}).get("issues", 0))
        return {"issues": issues, "counts": counts}

    def digest(self) -> dict:
        return {
            "task_id": self.task.task_id,
            "status": self.state.status.value,
            "steps_used": self.state.steps_used,
            "budget_steps": self.state.budget_steps,
            "sources": len(self.state.sources),
            "evidence": len(self.state.evidence),
            "findings": len(self.state.findings),
            "artifacts": len(self.state.artifacts),
        }
