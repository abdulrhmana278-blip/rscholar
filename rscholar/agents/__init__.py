"""Agent roles. Each role owns exactly one cognitive stage of the pipeline."""

from .base import AgentContext, AgentResult, BaseAgent
from .research import BrowserResearchAgent
from .reader import ReaderEvidenceAgent
from .reviewer import CriticalReviewerAgent
from .synthesis import SynthesisCitationAgent
from .orchestrator import OrchestratorAgent, Phase, PhaseResult

__all__ = [
    "AgentContext",
    "AgentResult",
    "BaseAgent",
    "BrowserResearchAgent",
    "ReaderEvidenceAgent",
    "CriticalReviewerAgent",
    "SynthesisCitationAgent",
    "OrchestratorAgent",
    "Phase",
    "PhaseResult",
]
