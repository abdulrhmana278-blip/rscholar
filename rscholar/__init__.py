"""rscholar - a multi-agent system for academic research and paper review.

Roles are strictly separated:

* OrchestratorAgent      - plans, dispatches, verifies transitions, controls budget.
* BrowserResearchAgent   - retrieves sources (Crossref / arXiv / local corpus).
* ReaderEvidenceAgent    - reads documents and extracts attributable evidence.
* CriticalReviewerAgent  - audits methodology, attribution and coverage.
* SynthesisCitationAgent - builds the literature matrix and formats references.

Every side-effecting action passes through HumanApprovalGate, and every action
is written to a JSONL audit trail.
"""

from .schemas import (
    AuditEvent,
    CitationStyle,
    EvidenceItem,
    FindingCategory,
    ResearchConstraints,
    ResearchTask,
    ReviewFinding,
    RiskLevel,
    Severity,
    SourceRecord,
    TaskMode,
    TaskStatus,
    VerificationStatus,
)
from .config import RunConfig
from .audit import AuditLog
from .approval import ApprovalPolicy, AutoApprover, ConsoleApprover, DenyApprover, HumanApprovalGate
from .state import SharedState, StepBudgetExceeded

__version__ = "2.0.0"

__all__ = [
    "AuditEvent",
    "CitationStyle",
    "EvidenceItem",
    "FindingCategory",
    "ResearchConstraints",
    "ResearchTask",
    "ReviewFinding",
    "RiskLevel",
    "Severity",
    "SourceRecord",
    "TaskMode",
    "TaskStatus",
    "VerificationStatus",
    "RunConfig",
    "AuditLog",
    "ApprovalPolicy",
    "AutoApprover",
    "ConsoleApprover",
    "DenyApprover",
    "HumanApprovalGate",
    "SharedState",
    "StepBudgetExceeded",
]
