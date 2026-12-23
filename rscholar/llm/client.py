"""The single interface every model provider has to implement."""

from __future__ import annotations

import abc
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

__all__ = ["LLMRequest", "LLMResponse", "LLMClient", "NullClient", "LLMError", "extract_json"]


def _balanced_value(text: str, start: int):
    """The balanced JSON value that starts at ``start``, or None.

    Braces inside a string do not count: a quote containing "}" used to close
    the object early and lose the whole reply.
    """
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


def extract_json(text: str):
    """Pull the first JSON value out of a model reply.

    Models wrap JSON in prose or code fences, or answer with the array the
    schema asked to be wrapped in an object. A strict json.loads on the whole
    reply is not a usable contract, so: try the whole thing, then the first
    balanced object or array, whichever comes first and parses.
    """
    if not text:
        return None
    fence = chr(96)
    stripped = text.strip()
    if stripped.startswith(fence):
        stripped = re.sub("^" + fence + r"{1,3}[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*" + fence + r"{1,3}$", "", stripped)
    try:
        return json.loads(stripped)
    except Exception:
        pass
    for match in re.finditer(r"[\[{]", stripped):
        candidate = _balanced_value(stripped, match.start())
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None


class LLMError(RuntimeError):
    """Raised for unrecoverable provider errors (timeouts, transport failures)."""


@dataclass
class LLMRequest:
    """One call: what the model is told, what it is shown, and the limits."""

    system_prompt: str
    user_payload: str
    temperature: float = 0.0
    max_tokens: int = 1200
    timeout_s: float = 60.0
    response_format: str = "json"     # json | text
    metadata: dict = field(default_factory=dict)


@dataclass
class LLMResponse:
    """What came back, including whether it can be trusted at all."""

    text: str = ""
    model: str = ""
    provider: str = ""
    available: bool = True
    error: str = ""
    latency_ms: int = 0
    usage: dict = field(default_factory=dict)
    parsed: Optional[object] = None
    # what the provider said when it refused, kept so a failure can be
    # diagnosed instead of guessed at: the HTTP status, the provider's request
    # id (what their support asks for) and the start of the error body
    status: int = 0
    request_id: str = ""
    error_body: str = ""
    # how many HTTP attempts this one logical call took (retries included)
    attempts: int = 1
    # set when a 400 forced the JSON mode off and the retry succeeded
    json_mode_dropped: bool = False

    @property
    def ok(self) -> bool:
        return self.available and not self.error and bool(self.text.strip())


class LLMClient(abc.ABC):
    """One clear entry point: system prompt + payload + limits -> response."""

    name = "base"

    @abc.abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError

    def available(self) -> bool:
        """Cheap check: is this provider usable right now?"""
        return True

    def describe(self) -> dict:
        return {"provider": self.name, "available": self.available()}


class NullClient(LLMClient):
    """Fallback provider: no model configured or model unreachable.

    Agents treat an unavailable model as a signal to use their deterministic
    (rule based) path, never as an error.
    """

    name = "null"

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(available=False, error="no model provider configured", provider=self.name)

    def available(self) -> bool:
        return False
