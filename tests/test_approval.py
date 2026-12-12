"""The human-in-the-loop gate must block what it promises to block."""

from __future__ import annotations

from rscholar.approval import (
    ApprovalPolicy,
    AutoApprover,
    DenyApprover,
    HumanApprovalGate,
)
from rscholar.schemas import RiskLevel


def test_safe_actions_are_auto_approved_and_audited(audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=AutoApprover(), audit=audit,
                             workspace_root="/workspace")
    decision = gate.check("network_read_allowed_domain", resource="https://api.crossref.org/works")
    assert decision.approved is True
    assert decision.status == "auto_approved"
    assert any(event["action"].startswith("approval:") for event in audit.read())


def test_unknown_domain_is_sensitive_and_needs_a_human(audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=DenyApprover(), audit=audit)
    decision = gate.check("network_read_unknown_domain", resource="https://example.org")
    assert decision.approved is False
    assert decision.status == "denied"
    assert decision.risk == RiskLevel.SENSITIVE


def test_shell_execution_is_denied_by_policy(audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=AutoApprover(), audit=audit)
    decision = gate.check("shell_exec", resource="rm -rf /")
    assert decision.approved is False
    assert decision.approver == "policy:deny"


def test_publish_requires_approval_and_is_denied_without_approver(audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=DenyApprover(), audit=audit)
    decision = gate.check("publish_artifact", resource="report.md")
    assert decision.approved is False


def test_write_outside_workspace_is_restricted(config, audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=AutoApprover(), audit=audit,
                             workspace_root=config.root)
    decision = gate.check("file_write_workspace", resource="x", details={"path": "/etc/passwd"})
    assert decision.risk == RiskLevel.RESTRICTED


def test_write_inside_workspace_stays_safe(config, audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=AutoApprover(), audit=audit,
                             workspace_root=config.root)
    decision = gate.check("file_write_workspace", resource="x",
                          details={"path": config.root + "/report.md"})
    assert decision.risk == RiskLevel.SAFE
    assert decision.approved is True
