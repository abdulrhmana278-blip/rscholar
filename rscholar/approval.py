"""Human-in-the-loop approval gate.

Policy model
------------
Every side-effecting action is classified into a risk level:

* SAFE      - read-only network GET on an allow-listed domain, or a write
              inside the run workspace. Auto-approved, but still audited.
* SENSITIVE - network access outside the allow-list, writes that touch
              external services, or calls to external models. Needs a human.
* RESTRICTED- shell execution, writes outside the workspace, anything that
              mutates the host environment. Needs a human and is denied by
              default.

The gate never executes anything itself: it only returns a decision, and the
caller is responsible for honouring it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from .schemas import ApprovalStatus, AuditEvent, RiskLevel

ACTION_RISK = {
    "network_read_allowed_domain": RiskLevel.SAFE,
    "network_read_unknown_domain": RiskLevel.SENSITIVE,
    "file_write_workspace": RiskLevel.SAFE,
    "file_write_outside_workspace": RiskLevel.RESTRICTED,
    "shell_exec": RiskLevel.RESTRICTED,
    "external_post": RiskLevel.SENSITIVE,
    "external_account": RiskLevel.RESTRICTED,
    "llm_call_external": RiskLevel.SENSITIVE,
    "publish_artifact": RiskLevel.SENSITIVE,
}


@dataclass
class ApprovalRequest:
    action: str
    risk: RiskLevel
    resource: str = ""
    reason: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class ApprovalDecision:
    approved: bool
    status: str
    approver: str
    reason: str
    request: ApprovalRequest

    @property
    def blocked(self) -> bool:
        return not self.approved

    @property
    def risk(self) -> RiskLevel:
        return self.request.risk


@dataclass
class ApprovalPolicy:
    """Which actions are auto-approved, which always need a human."""

    safe_auto_approve: bool = True
    require_approval_actions: tuple = (
        "external_post",
        "external_account",
        "llm_call_external",
        "publish_artifact",
    )
    deny_actions: tuple = ("shell_exec",)


class Approver:
    name = "base"

    def decide(self, request: ApprovalRequest, risk: RiskLevel) -> ApprovalDecision:
        raise NotImplementedError


class AutoApprover(Approver):
    """Approves everything that the policy did not explicitly deny.

    Used for unattended batch runs; every decision is still written to the
    audit trail so a human can replay the reasoning afterwards.
    """

    name = "auto"

    def decide(self, request: ApprovalRequest, risk: RiskLevel) -> ApprovalDecision:
        return ApprovalDecision(
            approved=True,
            status=ApprovalStatus.AUTO_APPROVED.value,
            approver="policy:auto",
            reason="auto-approved under the run policy (risk=" + str(risk) + ")",
            request=request,
        )


# Exactly these answers approve. Everything else - "n", "no", "لا", an empty line
# (the [y/N] default), EOF on a closed stdin, and an interrupt - denies. The gate
# used to list "n" among the approving answers, so answering "no" approved the
# action; a gate that can read a refusal as consent is worse than no gate at all.
APPROVING_ANSWERS = frozenset({"y", "yes", "نعم"})


def parse_answer(answer: str) -> bool:
    """True only for an explicit yes; every other answer is a refusal."""
    return (answer or "").strip().lower() in APPROVING_ANSWERS


class ConsoleApprover(Approver):
    """Interactive approver: asks the operator on stdin.

    The default is refusal: an empty line, an unreadable answer, a closed stdin
    and Ctrl-C all deny, and ``status`` always agrees with ``approved``.
    """

    name = "console"

    def __init__(self, ask=None):
        # injectable for tests; the default is the real prompt
        self._ask = ask or input

    def decide(self, request: ApprovalRequest, risk: RiskLevel) -> ApprovalDecision:
        prompt = (
            "[human-gate] action={action} risk={risk} resource={resource}\n"
            "          approve? [y/N] ".format(
                action=request.action, risk=risk, resource=request.resource
            )
        )
        try:
            answer = self._ask(prompt)
        except (EOFError, KeyboardInterrupt):
            answer = ""
        approved = parse_answer(answer)
        return ApprovalDecision(
            approved=approved,
            status=ApprovalStatus.APPROVED.value if approved else ApprovalStatus.DENIED.value,
            approver="human:console",
            reason="interactive console decision (" + ("approved" if approved else "denied") + ")",
            request=request,
        )


class DenyApprover(Approver):
    """Denies every action that requires approval (safe-lockdown mode)."""

    name = "deny"

    def decide(self, request: ApprovalRequest, risk: RiskLevel) -> ApprovalDecision:
        return ApprovalDecision(
            approved=False,
            status=ApprovalStatus.DENIED.value,
            approver="policy:deny",
            reason="approval required but no approver granted it",
            request=request,
        )


class HumanApprovalGate:
    def __init__(self, policy: Optional[ApprovalPolicy] = None, approver: Optional[Approver] = None,
                 audit=None, workspace_root: Optional[str] = None):
        self.policy = policy or ApprovalPolicy()
        self.approver = approver or AutoApprover()
        self.audit = audit
        self.workspace_root = workspace_root

    # -- classification ------------------------------------------------
    def classify(self, action: str, path: Optional[str] = None) -> RiskLevel:
        risk = ACTION_RISK.get(action)
        if risk is None:
            risk = RiskLevel.SENSITIVE
        if path is not None and risk == RiskLevel.SAFE:
            if self.workspace_root and not self._inside_workspace(path):
                risk = RiskLevel.RESTRICTED
        return risk

    def _inside_workspace(self, path: str) -> bool:
        """Containment against the real path, not the written one.

        ``abspath`` only removes "." and ".." textually, so a symlink inside the
        workspace that points outside it passed the old ``startswith`` test and a
        write through it landed outside the approved envelope. Both sides are
        resolved with ``realpath`` and compared component-wise with
        ``commonpath``; a path that cannot be resolved (a broken link loop, a
        permission error, a different drive) counts as outside, because the gate
        fails closed.
        """
        try:
            root = os.path.realpath(self.workspace_root)
            target = os.path.realpath(path)
            return os.path.commonpath([root, target]) == root
        except (ValueError, OSError):
            return False

    # -- the gate itself -----------------------------------------------
    def check(self, action: str, resource: str = "", reason: str = "", details: Optional[dict] = None,
              risk: Optional[RiskLevel] = None) -> ApprovalDecision:
        details = details or {}
        resolved_risk = risk or self.classify(action, details.get("path"))
        request = ApprovalRequest(action=action, risk=resolved_risk, resource=resource,
                                  reason=reason, details=details)

        if action in self.policy.deny_actions:
            decision = ApprovalDecision(False, ApprovalStatus.DENIED.value, "policy:deny",
                                        "action is denied by policy", request)
        elif resolved_risk == RiskLevel.SAFE and self.policy.safe_auto_approve:
            decision = ApprovalDecision(True, ApprovalStatus.AUTO_APPROVED.value, "policy:auto",
                                        "read-only action inside the approved envelope", request)
        elif action in self.policy.require_approval_actions or resolved_risk != RiskLevel.SAFE:
            decision = self.approver.decide(request, resolved_risk)
        else:
            decision = ApprovalDecision(True, ApprovalStatus.AUTO_APPROVED.value, "policy:auto",
                                        "no approval required", request)

        self._audit(decision)
        return decision

    def _audit(self, decision: ApprovalDecision) -> None:
        if self.audit is None:
            return
        self.audit.record(
            AuditEvent(
                agent_name="human-gate",
                action="approval:" + decision.request.action,
                output_summary=decision.status + " (" + decision.reason + ")",
                approval_required=True,
                approval_status=decision.status,
                metadata={
                    "risk": str(decision.request.risk),
                    "resource": decision.request.resource,
                    "approver": decision.approver,
                },
            )
        )
