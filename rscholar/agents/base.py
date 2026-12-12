"""Base classes for agents and the shared execution context."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..approval import HumanApprovalGate
from ..audit import AuditLog
from ..config import RunConfig
from ..schemas import SourceRecord
from ..state import SharedState
from ..tools.browser import BrowserTool, Document
from ..tools.retrieval import Chunk, LocalIndex
from ..tools.sources import SearchBackend


@dataclass
class AgentContext:
    """Everything an agent is allowed to touch during a phase."""

    shared: SharedState
    config: RunConfig
    audit: AuditLog
    gate: HumanApprovalGate
    browser: BrowserTool
    backends: List[SearchBackend] = field(default_factory=list)
    index: LocalIndex = field(default_factory=LocalIndex)
    documents: Dict[str, Document] = field(default_factory=dict)
    corpus: Dict[str, str] = field(default_factory=dict)
    chunk_count: Dict[str, int] = field(default_factory=dict)
    queries: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class AgentResult:
    agent_name: str
    summary: str = ""
    produced: int = 0
    metadata: dict = field(default_factory=dict)


class BaseAgent:
    name = "BaseAgent"

    def __init__(self, config: RunConfig, audit: AuditLog):
        self.config = config
        self.audit = audit

    def execute(self, ctx: AgentContext) -> AgentResult:  # pragma: no cover - interface
        raise NotImplementedError

    def _timed(self, ctx: AgentContext, action: str, func):
        started = time.time()
        error = ""
        try:
            result = func()
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            self.audit.log(
                self.name,
                action,
                duration_ms=int((time.time() - started) * 1000),
                error=error,
                output_summary=result.summary if "result" in dir() else "",
            )
        return result
