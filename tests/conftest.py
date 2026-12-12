"""Shared pytest fixtures."""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rscholar.approval import ApprovalPolicy, AutoApprover, DenyApprover, HumanApprovalGate
from rscholar.audit import AuditLog
from rscholar.config import RunConfig
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode
from rscholar.tools.browser import FetchResult


@pytest.fixture
def corpus_dir() -> str:
    return os.path.join(ROOT, "fixtures", "corpus")


@pytest.fixture
def config(tmp_path) -> RunConfig:
    return RunConfig(root=str(tmp_path))


@pytest.fixture
def audit(config) -> AuditLog:
    return AuditLog(os.path.join(config.root, "audit.jsonl"))


@pytest.fixture
def gate(config, audit) -> HumanApprovalGate:
    return HumanApprovalGate(policy=ApprovalPolicy(), approver=AutoApprover(), audit=audit,
                             workspace_root=config.root)


@pytest.fixture
def lit_task() -> ResearchTask:
    return ResearchTask(
        task_id="t-lit-001",
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=4, max_pages=6, max_steps=10, offline=True),
    )


@pytest.fixture
def paper_task(tmp_path) -> ResearchTask:
    return ResearchTask(
        task_id="t-paper-001",
        topic_or_paper="Evaluation of a submitted study",
        mode=TaskMode.PAPER_REVIEW,
        constraints=ResearchConstraints(max_sources=4, max_pages=6, max_steps=10, offline=True),
    )


class FakeFetcher:
    """Deterministic fetcher used instead of the network."""

    def __init__(self, pages: dict = None, fail: set = None):
        self.pages = pages or {}
        self.fail = fail or set()
        self.calls = []

    def fetch(self, url: str, timeout: float = 25.0, max_bytes: int = 6_000_000) -> FetchResult:
        self.calls.append(url)
        if url in self.fail:
            return FetchResult(url=url, status=500, error="boom")
        body = self.pages.get(url, "<html><head><title>Default</title></head><body>Nothing here.</body></html>")
        return FetchResult(url=url, final_url=url, status=200, content_type="text/html", text=body,
                           raw=body.encode("utf-8"))
