"""The orchestrator: plan -> dispatch -> verify -> synthesize -> human gate.

The orchestrator owns three things nobody else may touch:

* the phase order and the entry condition of every phase,
* the step budget (no agent can loop forever),
* the final human gate before anything is declared finished.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..audit import AuditLog
from ..config import RunConfig
from ..reporting import write_approval_request, write_run_summary
from ..schemas import TaskStatus
from ..state import SharedState, StepBudgetExceeded
from .base import AgentContext, AgentResult, BaseAgent
from .reader import ReaderEvidenceAgent
from .research import BrowserResearchAgent
from .reviewer import CriticalReviewerAgent
from .synthesis import SynthesisCitationAgent


class Phase:
    PLAN = "plan"
    RESEARCH = "research"
    READ = "read"
    REVIEW = "review"
    SYNTHESIZE = "synthesize"
    FINALIZE = "finalize"


PHASE_ORDER = [Phase.PLAN, Phase.RESEARCH, Phase.READ, Phase.REVIEW, Phase.SYNTHESIZE, Phase.FINALIZE]


@dataclass
class PhaseResult:
    phase: str
    ok: bool
    summary: str = ""
    produced: int = 0
    metadata: dict = field(default_factory=dict)


class OrchestratorAgent(BaseAgent):
    name = "OrchestratorAgent"

    def __init__(self, config: RunConfig, audit: AuditLog):
        super().__init__(config, audit)
        self.research = BrowserResearchAgent(config, audit)
        self.reader = ReaderEvidenceAgent(config, audit)
        self.reviewer = CriticalReviewerAgent(config, audit)
        self.synthesis = SynthesisCitationAgent(config, audit)

    # -- the run loop ------------------------------------------------------
    def run(self, ctx: AgentContext) -> Dict:
        ctx.shared.mark(TaskStatus.RUNNING)
        results: List[PhaseResult] = []
        try:
            results.append(self._plan(ctx))
            results.append(self._research(ctx))
            ok, blocked = self._check(ctx, Phase.RESEARCH, Phase.READ,
                                      lambda: len(ctx.shared.state.sources) > 0,
                                      "لم يُسترجع أي مصدر — لا يمكن المتابعة.")
            if not ok:
                raise _Abort(blocked)
            results.append(self._read(ctx))
            ok, blocked = self._check(ctx, Phase.READ, Phase.REVIEW,
                                      lambda: len(ctx.shared.state.evidence) > 0,
                                      "لم يُستخرج أي دليل نصي — لا يمكن المتابعة.")
            if not ok:
                raise _Abort(blocked)
            results.append(self._review(ctx))
            results.append(self._synthesize(ctx))
            results.append(self._finalize(ctx))
        except _Abort as abort:
            ctx.shared.mark(TaskStatus.BLOCKED, str(abort))
            self.audit.log(self.name, "run_blocked", output_summary=str(abort))
        except StepBudgetExceeded as exc:
            ctx.shared.mark(TaskStatus.BLOCKED, "budget: " + str(exc))
            self.audit.log(self.name, "budget_exhausted", output_summary=str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            ctx.shared.mark(TaskStatus.FAILED, type(exc).__name__ + ": " + str(exc))
            self.audit.log(self.name, "run_failed", output_summary=str(exc), error=str(exc))
        summary_path = write_run_summary(ctx, {"phases": [r.phase for r in results]})
        ctx.shared.register_artifact(summary_path, kind="run-summary")
        return {
            "status": ctx.shared.state.status.value,
            "phases": results,
            "summary": ctx.shared.digest(),
            "report": next((a["path"] for a in ctx.shared.state.artifacts if a["kind"] == "report"), ""),
        }

    # -- phases ------------------------------------------------------------
    def _plan(self, ctx: AgentContext) -> PhaseResult:
        ctx.shared.spend(Phase.PLAN)
        task = ctx.shared.task
        self.audit.log(self.name, "plan", output_summary=task.topic_or_paper,
                       metadata={"mode": task.mode.value, "budget": ctx.shared.state.budget_steps})
        return PhaseResult(Phase.PLAN, True, "خطة: " + task.topic_or_paper)

    def _research(self, ctx: AgentContext) -> PhaseResult:
        ctx.shared.spend(Phase.RESEARCH)
        result = self.research.execute(ctx)
        self._log_agent(result, Phase.RESEARCH)
        return PhaseResult(Phase.RESEARCH, True, result.summary, result.produced, result.metadata)

    def _read(self, ctx: AgentContext) -> PhaseResult:
        ctx.shared.spend(Phase.READ)
        result = self.reader.execute(ctx)
        self._log_agent(result, Phase.READ)
        return PhaseResult(Phase.READ, True, result.summary, result.produced, result.metadata)

    def _review(self, ctx: AgentContext) -> PhaseResult:
        ctx.shared.spend(Phase.REVIEW)
        result = self.reviewer.execute(ctx)
        self._log_agent(result, Phase.REVIEW)
        return PhaseResult(Phase.REVIEW, True, result.summary, result.produced, result.metadata)

    def _synthesize(self, ctx: AgentContext) -> PhaseResult:
        ctx.shared.spend(Phase.SYNTHESIZE)
        result = self.synthesis.execute(ctx)
        self._log_agent(result, Phase.SYNTHESIZE)
        return PhaseResult(Phase.SYNTHESIZE, True, result.summary, result.produced, result.metadata)

    def _log_agent(self, result: AgentResult, phase: str) -> None:
        self.audit.log(result.agent_name, "phase:" + phase, output_summary=result.summary,
                       metadata={"produced": result.produced, **result.metadata})

    def _finalize(self, ctx: AgentContext) -> PhaseResult:
        ctx.shared.spend(Phase.FINALIZE)
        decision = ctx.gate.check(
            "publish_artifact",
            resource=ctx.shared.task.task_id,
            reason="إعلان اكتمال المهمة ونشر المخرجات",
            details={"path": ctx.shared.artifact_path("report.md")},
        )
        ctx.shared.state.approvals.append({
            "action": "publish_artifact",
            "approved": decision.approved,
            "status": decision.status,
            "approver": decision.approver,
            "reason": decision.reason,
        })
        self.audit.log(self.name, "publish_artifact", output_summary=decision.status,
                       approval_required=True, approval_status=decision.status,
                       metadata={"approver": decision.approver})
        if decision.blocked:
            write_approval_request(ctx, decision.reason)
            ctx.shared.mark(TaskStatus.BLOCKED, "توقفت المهمة عند بوابة الموافقة البشرية: " + decision.reason)
            self.audit.log(self.name, "human_gate_blocked", output_summary=decision.reason,
                           approval_required=True, approval_status=decision.status)
            return PhaseResult(Phase.FINALIZE, False, "blocked at human gate")
        ctx.shared.mark(TaskStatus.COMPLETED)
        self.audit.log(self.name, "human_gate_approved", output_summary="approved",
                       approval_required=True, approval_status=decision.status)
        # A report the integrity guard had to mark is published, but never as a
        # clean "completed" run: the status is what a reader trusts first.
        integrity = ctx.shared.integrity_summary()
        if integrity["issues"] > 0:
            counts = integrity["counts"]
            message = ("integrity: " + str(counts.get("unverified_evidence", 0)) + " unverified evidence, "
                       + str(counts.get("flagged_numbers", 0)) + " unsupported numbers, "
                       + str(counts.get("unresolved_markers", 0)) + " unresolved markers")
            ctx.shared.mark(TaskStatus.PARTIAL, message)
            self.audit.log(self.name, "run_partial", output_summary=message, metadata=counts)
            return PhaseResult(Phase.FINALIZE, True, "published as partial")
        return PhaseResult(Phase.FINALIZE, True, "published")

    # -- transition checks --------------------------------------------------
    def _check(self, ctx: AgentContext, current: str, nxt: str, condition, message: str):
        index = PHASE_ORDER.index(current)
        if index + 1 >= len(PHASE_ORDER) or PHASE_ORDER[index + 1] != nxt:
            ctx.shared.state.diagnostics.append("invalid transition: " + current + " -> " + nxt)
            return False, "invalid transition"
        if not condition():
            ctx.shared.state.diagnostics.append(message)
            return False, message
        return True, ""


class _Abort(Exception):
    pass
