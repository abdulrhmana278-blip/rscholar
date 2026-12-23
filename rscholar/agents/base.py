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
from ..llm.client import LLMClient, LLMRequest, LLMResponse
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
    llm: Optional[LLMClient] = None

    # -- governed model access -------------------------------------------
    def ask_llm(self, agent_name: str, system_prompt: str, user_payload: str,
                response_format: str = "json", temperature: Optional[float] = None,
                max_tokens: Optional[int] = None, timeout_s: Optional[float] = None) -> LLMResponse:
        """Call the model through the human gate and the audit trail.

        The gate and the audit stay in code: a model can never decide whether
        it is allowed to run, and every call is recorded.
        """
        if self.llm is None or not self.llm.available():
            return LLMResponse(available=False, error="no model provider available", provider="none")
        decision = self.gate.check(
            "llm_call_external",
            resource=getattr(self.llm, "model", "model"),
            reason="model assisted analysis by " + agent_name,
            details={"provider": getattr(self.llm, "name", "?")},
        )
        if decision.blocked:
            self.audit.log(agent_name, "llm_blocked", output_summary=decision.reason,
                           approval_required=True, approval_status=decision.status,
                           input_hash=str(hash(user_payload)))
            return LLMResponse(available=False, error="blocked by human gate", provider=getattr(self.llm, "name", "?"))
        request = LLMRequest(
            system_prompt=system_prompt,
            user_payload=user_payload,
            temperature=self.config.llm_temperature if temperature is None else temperature,
            max_tokens=self.config.llm_max_tokens if max_tokens is None else max_tokens,
            timeout_s=self.config.llm_timeout_s if timeout_s is None else timeout_s,
            response_format=response_format,
        )
        response = self.llm.complete(request)
        self.audit.log(
            agent_name,
            "llm:call",
            output_summary=(response.error if response.error
                            else response.text[:120].replace("\n", " ")),
            duration_ms=response.latency_ms,
            error=response.error,
            input_hash=str(hash(user_payload)),
            metadata={"provider": response.provider, "model": response.model,
                      "available": response.available, "usage": response.usage,
                      "approval_status": decision.status},
        )
        return response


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
