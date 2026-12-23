"""LLM integration layer.

The model is allowed to read bounded context and to propose structured
findings; it is never allowed to publish anything on its own. Every model
output passes through GroundingGuard, which checks quotes, numbers and
citation markers against the retrieved material before anything reaches the
report.
"""

from .client import LLMClient, LLMRequest, LLMResponse, LLMError, NullClient
from .context import BoundedContext, ContextBundle, ContextItem
from .grounding import GroundingGuard, GroundingIssue
from .providers import OpenAICompatibleClient, build_llm_client

__all__ = [
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "LLMError",
    "NullClient",
    "BoundedContext",
    "ContextBundle",
    "ContextItem",
    "GroundingGuard",
    "GroundingIssue",
    "OpenAICompatibleClient",
    "build_llm_client",
]
