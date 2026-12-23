"""Concrete providers.

Two wire protocols are supported:

* openai-compatible  - Groq, OpenRouter, OpenAI, Ollama, vLLM, LM Studio and
                       any other server that speaks /chat/completions.
* gemini             - the native Google Generative Language protocol
                       (POST /v1beta/models/{model}:generateContent).

The base URL is always explicit for custom endpoints and defaults to the
documented one for the named providers. API keys are read from a file or an
environment variable, never from the command line.

The transport is injectable, so every provider is unit tested without a
network.

What a refusal has to carry
---------------------------
A non-2xx answer used to collapse into ``HTTPError 400``, which says nothing
about what was wrong. Every refusal now keeps the provider's own message, the
start of the body and the request id, because that is the only thing that turns
"400" into a fix. Rate limits and server errors are retried with exponential
backoff (``Retry-After`` respected when the provider sends it), and two known
400 causes are repaired once each: a JSON mode the provider will not take (it
is dropped and the JSON is read from the text), and the ``max_tokens`` /
``max_completion_tokens`` naming difference.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Dict, Optional, Tuple

from .client import LLMClient, LLMRequest, LLMResponse, NullClient

Transport = Callable[[str, dict, dict, float], Tuple[int, dict]]

# statuses worth trying again: rate limits, server errors and the transient
# ones a load balancer returns
RETRY_STATUSES = (408, 409, 425, 429, 500, 502, 503, 504)
RETRY_AFTER_CAP_S = 60.0

# JSON mode on OpenAI-compatible servers requires the word "json" to appear in
# the messages; this is the instruction appended when it does not.
JSON_INSTRUCTION = ('Reply with one JSON object and nothing else: no prose, no '
                    'markdown fences, valid json.')

# gpt-oss models spend tokens on reasoning before they answer, and reject very
# small output budgets
GPT_OSS_MIN_MAX_TOKENS = 1024

PROVIDERS: Dict[str, dict] = {
    "openai": {
        "protocol": "openai",
        "base": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model_hint": "gpt-4o-mini",
    },
    "groq": {
        "protocol": "openai",
        "base": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        # Experiment build: pinned to the model the user actually runs.
        "model_hint": "openai/gpt-oss-120b",
    },
    "openrouter": {
        "protocol": "openai",
        "base": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model_hint": "anthropic/claude-sonnet-4",
        "headers": {"HTTP-Referer": "https://example.org/rscholar", "X-OpenRouter-Title": "rscholar"},
    },
    "gemini": {
        "protocol": "gemini",
        "base": "https://generativelanguage.googleapis.com/v1beta",
        "key_env": "GEMINI_API_KEY",
        "model_hint": "gemini-2.0-flash",
    },
    "ollama": {
        "protocol": "openai",
        "base": "http://127.0.0.1:11434/v1",
        "key_env": "",
        "model_hint": "qwen2.5:7b",
    },
    "vllm": {
        "protocol": "openai",
        "base": "http://127.0.0.1:8000/v1",
        "key_env": "",
        "model_hint": "Qwen/Qwen2.5-7B-Instruct",
    },
    "lmstudio": {
        "protocol": "openai",
        "base": "http://127.0.0.1:1234/v1",
        "key_env": "",
        "model_hint": "local-model",
    },
    "openai-compatible": {
        "protocol": "openai",
        "base": "",
        "key_env": "",
        "model_hint": "",
    },
}


# Providers that can be picked automatically, in the order they are tried: the
# first one whose key is present in the environment wins. The order is the
# declaration order above, and the run records which one it picked and why.
AUTO_ORDER = ("openai", "groq", "openrouter", "gemini")


def detect_provider(environ=None):
    """The first supported provider whose key is present, and its variable name.

    Only the name of the variable is returned, never its value: the name is what
    the report and the audit trail carry, so a reader can see why a model was
    called without the key ever being written down.
    """
    env = os.environ if environ is None else environ
    for backend in AUTO_ORDER:
        key_env = str((PROVIDERS.get(backend) or {}).get("key_env", ""))
        if key_env and env.get(key_env):
            return backend, key_env
    return "", ""


def read_api_key_file(path: str) -> str:
    """The API key stored in ``path``, or a clear error.

    Experiment build only: a key file lets a local run use a key that is never
    exported to the environment. The key is read at run time and never printed
    or written anywhere.
    """
    if not path:
        return ""
    try:
        with open(os.path.expanduser(path), "r", encoding="utf-8") as handle:
            key = handle.read().strip()
    except OSError as exc:
        raise ValueError("cannot read the API key file " + path + ": " + str(exc)) from exc
    if not key:
        raise ValueError("the API key file " + path + " is empty")
    return key


def _http_transport(url: str, payload: dict, headers: dict, timeout: float) -> Tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
        return response.status, json.loads(raw)


# -- reading a refusal ----------------------------------------------------
def _header(exc, name: str) -> str:
    headers = getattr(exc, "headers", None)
    if headers is None:
        return ""
    try:
        return str(headers.get(name, "") or "")
    except Exception:
        return ""


def error_detail(exc) -> dict:
    """What the provider said about a refusal, in a shape the caller can use.

    ``str(exc)`` throws the body away; the body is where the provider names the
    actual problem ("response_format is not supported", "max_tokens too small",
    a rate-limit window). The request id is kept separately because that is
    what the provider's support asks for.
    """
    status = int(getattr(exc, "code", 0) or 0)
    body = ""
    try:
        raw = exc.read()
        body = (raw.decode("utf-8", errors="replace")
                if isinstance(raw, (bytes, bytearray)) else str(raw))
    except Exception:
        body = ""
    body = (body or "").strip()
    request_id = _header(exc, "x-request-id") or _header(exc, "request-id")
    message = ""
    if body:
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                message = str(error.get("message", "") or "")
                request_id = request_id or str(error.get("request_id", "") or "")
            elif isinstance(error, str):
                message = error
            request_id = request_id or str(parsed.get("request_id", "") or "")
    snippet = body[:500]
    text = "HTTP " + str(status)
    if message:
        text += ": " + message[:300]
    if snippet and snippet not in text:
        text += " | body: " + snippet
    if request_id:
        text += " | request_id: " + request_id
    return {"status": status, "message": text, "body": snippet, "request_id": request_id,
            "retry_after": _header(exc, "retry-after")}


def retry_after_seconds(value: str, cap: float = RETRY_AFTER_CAP_S) -> float:
    """Seconds to wait, from a ``Retry-After`` header in either of its forms."""
    if not value:
        return 0.0
    text = str(value).strip()
    try:
        return max(0.0, min(float(text), cap))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
        if when is not None:
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, min((when - datetime.now(timezone.utc)).total_seconds(), cap))
    except Exception:
        pass
    return 0.0


def post_with_retries(transport: Transport, url: str, payload: dict, headers: dict,
                      timeout: float, retries: int = 0, backoff_s: float = 1.0,
                      sleeper: Callable[[float], None] = time.sleep):
    """POST once, and again after a rate limit or a server error.

    Returns ``((status, data), None, attempts)`` on an answer, or
    ``(None, detail, attempts)`` when every attempt failed. The wait starts at ``backoff_s`` and doubles, unless
    the provider sent a ``Retry-After`` that says otherwise.
    """
    attempt = 0
    last: dict = {}
    while attempt <= max(0, int(retries)):
        attempt += 1
        try:
            status, data = transport(url, payload, headers, timeout)
        except urllib.error.HTTPError as exc:
            detail = error_detail(exc)
            last = detail
            if detail["status"] in RETRY_STATUSES and attempt <= retries:
                wait = retry_after_seconds(detail.get("retry_after", "")) or backoff_s * (2 ** (attempt - 1))
                sleeper(wait)
                continue
            return None, detail, attempt
        except Exception as exc:                    # timeouts, resets, DNS
            last = {"status": 0, "message": type(exc).__name__ + ": " + str(exc),
                    "body": "", "request_id": "", "retry_after": ""}
            if attempt <= retries:
                sleeper(backoff_s * (2 ** (attempt - 1)))
                continue
            return None, last, attempt
        if status in RETRY_STATUSES and attempt <= retries:
            last = {"status": status, "message": "HTTP " + str(status),
                    "body": "", "request_id": "", "retry_after": ""}
            sleeper(backoff_s * (2 ** (attempt - 1)))
            continue
        return (status, data), None, attempt
    return None, last, attempt


def _lowered(detail: dict) -> str:
    return ((detail.get("body") or "") + " " + (detail.get("message") or "")).lower()


# how a provider says "the JSON mode you asked for did not produce JSON".
# Groq answers a truncated or invalid generation with code json_validate_failed
# and a failed_generation field, and never names response_format.
JSON_MODE_FAILURE_TOKENS = (
    "response_format", "json_object", "json mode", "structured output", "json schema",
    "json_validate_failed", "failed_generation", "failed to generate json",
    "failed to validate json",
)


def _repair_json_mode(payload: dict, detail: dict, adapted: set) -> bool:
    """Drop ``response_format`` once when a 400 blames the JSON mode.

    The reply is read with ``extract_json`` anyway, so the request still works:
    the JSON is then taken from the text instead of being forced by the server.
    This has to fire even when the provider does not name ``response_format``:
    Groq reports a truncated generation as ``json_validate_failed`` with an
    empty or unhelpful ``failed_generation``.
    """
    if detail.get("status") != 400 or "json_mode" in adapted or "response_format" not in payload:
        return False
    lowered = _lowered(detail)
    if any(token in lowered for token in JSON_MODE_FAILURE_TOKENS):
        payload.pop("response_format", None)
        adapted.add("json_mode")
        return True
    return False


def _repair_token_key(payload: dict, detail: dict, adapted: set) -> bool:
    """Switch between ``max_tokens`` and ``max_completion_tokens`` once.

    Groq deprecated ``max_tokens`` in favour of ``max_completion_tokens`` and
    some servers accept only one of the two.
    """
    if detail.get("status") != 400 or "token_key" in adapted:
        return False
    sent = ("max_completion_tokens" if "max_completion_tokens" in payload
            else ("max_tokens" if "max_tokens" in payload else ""))
    if not sent:
        return False
    other = "max_tokens" if sent == "max_completion_tokens" else "max_completion_tokens"
    lowered = _lowered(detail)
    # word boundaries matter: "max_tokens" is a substring of
    # "max_completion_tokens", and reading it that way flips the fix backwards
    mentions_sent = re.search(r"\b" + sent + r"\b", lowered) is not None
    mentions_other = re.search(r"\b" + other + r"\b", lowered) is not None
    rejected = any(word in lowered for word in
                   ("not supported", "unsupported", "unknown", "unexpected", "invalid"))
    switch = (mentions_other and not mentions_sent) or (mentions_sent and not mentions_other and rejected)
    if not switch:
        return False
    payload[other] = payload.pop(sent, None)
    adapted.add("token_key")
    return True


class OpenAICompatibleClient(LLMClient):
    """Any endpoint that speaks the OpenAI chat completions protocol."""

    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_s: float = 60.0,
                 user_agent: str = "rscholar/1.0 (academic multi-agent researcher)",
                 extra_headers: Optional[dict] = None, provider: str = "",
                 transport: Optional[Transport] = None, max_retries: int = 2,
                 retry_backoff_s: float = 1.0,
                 sleeper: Callable[[float], None] = time.sleep):
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.user_agent = user_agent
        self.extra_headers = dict(extra_headers or {})
        self.provider = provider
        self.transport = transport or _http_transport
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.sleeper = sleeper

    def available(self) -> bool:
        return bool(self.base_url) and bool(self.model)

    def describe(self) -> dict:
        return {"provider": self.provider or self.name, "base_url": self.base_url,
                "model": self.model, "available": self.available(),
                "authenticated": bool(self.api_key), "max_retries": self.max_retries}

    # -- request shaping --------------------------------------------------
    def _max_tokens(self, requested: int) -> int:
        value = int(requested or 0)
        if "gpt-oss" in (self.model or "").lower():
            value = max(value, GPT_OSS_MIN_MAX_TOKENS)
        return value

    def _token_key(self) -> str:
        """Groq renamed the field; the reasoning models are the strict ones."""
        if "gpt-oss" in (self.model or "").lower() or (self.provider or "").lower() == "groq":
            return "max_completion_tokens"
        return "max_tokens"

    def _messages(self, request: LLMRequest) -> list:
        system_prompt = request.system_prompt
        if request.response_format == "json" and "json" not in (
                system_prompt + request.user_payload).lower():
            # JSON mode requires the word json to appear in the messages
            system_prompt = system_prompt.rstrip() + "\n\n" + JSON_INSTRUCTION
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": request.user_payload}]

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.available():
            return LLMResponse(available=False, error="provider not configured", provider=self.name)
        payload = {
            "model": self.model,
            "messages": self._messages(request),
            "temperature": request.temperature,
            self._token_key(): self._max_tokens(request.max_tokens),
            "stream": False,
        }
        if request.response_format == "json":
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", "User-Agent": self.user_agent}
        headers.update(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        url = self.base_url + "/chat/completions"
        timeout = request.timeout_s or self.timeout_s
        started = time.time()
        attempts = 0
        loop = 0
        adapted: set = set()
        while True:
            loop += 1
            result, detail, used = post_with_retries(self.transport, url, payload, headers, timeout,
                                                     retries=self.max_retries,
                                                     backoff_s=self.retry_backoff_s,
                                                     sleeper=self.sleeper)
            attempts += used
            if detail is None:
                break
            if loop <= self.max_retries + 1 and (
                    _repair_json_mode(payload, detail, adapted)
                    or _repair_token_key(payload, detail, adapted)):
                continue
            return LLMResponse(
                available=False, error=detail.get("message", "request failed"),
                provider=self.provider or self.name, model=self.model,
                latency_ms=int((time.time() - started) * 1000),
                status=int(detail.get("status", 0) or 0),
                request_id=str(detail.get("request_id", "") or ""),
                error_body=str(detail.get("body", "") or ""),
                attempts=attempts,
            )
        status, data = result
        latency_ms = int((time.time() - started) * 1000)
        if status != 200:
            body = ""
            try:
                body = json.dumps(data)[:500] if isinstance(data, dict) else str(data)[:500]
            except Exception:
                body = ""
            return LLMResponse(available=False, error="HTTP status " + str(status),
                               provider=self.provider or self.name, model=self.model,
                               latency_ms=latency_ms, status=int(status), error_body=body,
                               attempts=attempts)
        try:
            choices = data.get("choices") or []
            content = (choices[0].get("message") or {}).get("content", "") if choices else ""
        except Exception as exc:
            return LLMResponse(available=False, error="malformed response: " + str(exc),
                               provider=self.provider or self.name, model=self.model,
                               latency_ms=latency_ms, attempts=attempts)
        usage = data.get("usage") or {}
        return LLMResponse(text=content or "", model=self.model,
                           provider=self.provider or self.name, usage=usage,
                           latency_ms=latency_ms, attempts=attempts,
                           json_mode_dropped="json_mode" in adapted)


class GeminiClient(LLMClient):
    """Google Gemini, native generateContent protocol.

    POST {base}/models/{model}:generateContent
    body: systemInstruction + contents + generationConfig
    auth: x-goog-api-key header
    """

    name = "gemini"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_s: float = 60.0,
                 user_agent: str = "rscholar/1.0 (academic multi-agent researcher)",
                 transport: Optional[Transport] = None, max_retries: int = 2,
                 retry_backoff_s: float = 1.0,
                 sleeper: Callable[[float], None] = time.sleep):
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.user_agent = user_agent
        self.transport = transport or _http_transport
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.sleeper = sleeper

    def available(self) -> bool:
        return bool(self.base_url) and bool(self.model)

    def describe(self) -> dict:
        return {"provider": self.name, "base_url": self.base_url, "model": self.model,
                "available": self.available(), "authenticated": bool(self.api_key),
                "max_retries": self.max_retries}

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.available():
            return LLMResponse(available=False, error="provider not configured", provider=self.name)
        url = self.base_url + "/models/" + self.model + ":generateContent"
        generation = {
            "temperature": request.temperature,
            "maxOutputTokens": max(int(request.max_tokens or 0),
                                   GPT_OSS_MIN_MAX_TOKENS if "gpt-oss" in (self.model or "").lower() else 0),
        }
        if request.response_format == "json":
            generation["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": request.user_payload}]}],
            "generationConfig": generation,
        }
        headers = {"Content-Type": "application/json", "User-Agent": self.user_agent}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key
        started = time.time()
        attempts = 0
        loop = 0
        while True:
            loop += 1
            result, detail, used = post_with_retries(self.transport, url, payload, headers,
                                                     request.timeout_s or self.timeout_s,
                                                     retries=self.max_retries,
                                                     backoff_s=self.retry_backoff_s,
                                                     sleeper=self.sleeper)
            attempts += used
            if detail is None:
                break
            if (detail.get("status") == 400 and loop <= self.max_retries + 1
                    and "responseMimeType" in generation
                    and ("responsemimetype" in _lowered(detail)
                         or "response mime" in _lowered(detail)
                         or "json" in _lowered(detail))):
                generation.pop("responseMimeType", None)
                continue
            return LLMResponse(available=False, error=detail.get("message", "request failed"),
                               provider=self.name, model=self.model,
                               latency_ms=int((time.time() - started) * 1000),
                               status=int(detail.get("status", 0) or 0),
                               request_id=str(detail.get("request_id", "") or ""),
                               error_body=str(detail.get("body", "") or ""),
                               attempts=attempts)
        status, data = result
        latency_ms = int((time.time() - started) * 1000)
        if status != 200:
            body = ""
            try:
                body = json.dumps(data)[:500] if isinstance(data, dict) else str(data)[:500]
            except Exception:
                body = ""
            return LLMResponse(available=False, error="HTTP status " + str(status), provider=self.name,
                               model=self.model, latency_ms=latency_ms, status=int(status),
                               error_body=body, attempts=attempts)
        try:
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts)
        except Exception as exc:
            return LLMResponse(available=False, error="malformed response: " + str(exc),
                               provider=self.name, model=self.model,
                               latency_ms=latency_ms, attempts=attempts)
        usage = data.get("usageMetadata") or {}
        return LLMResponse(text=text, model=self.model, provider=self.name, usage=usage,
                           latency_ms=latency_ms, attempts=attempts)


def _with_selection(client, selection):
    """Carry the selection on the client, so the report can say what ran and why."""
    client.selection = dict(selection)
    return client


def _record_selection(audit, selection) -> None:
    """Write the automatic choice to the audit trail, the variable name only."""
    if audit is None or selection.get("mode") != "auto":
        return
    provider = selection.get("provider", "")
    if provider:
        audit.log("LLMProvider", "llm_provider_selected",
                  output_summary="provider chosen automatically: " + provider
                  + " (" + selection.get("key_env", "") + ")",
                  metadata={"mode": "auto", "provider": provider,
                            "key_env": selection.get("key_env", ""),
                            "model": selection.get("model", ""),
                            "reason": selection.get("reason", "")})
    # nothing is written when no provider was found: an audit trail records what
    # the run did, and a run that made no call has no action to record. The
    # report says it in a line instead.


def build_llm_client(config, gate=None, audit=None) -> LLMClient:
    """Build the client described by the run configuration.

    Backends: auto | none | openai | groq | openrouter | gemini | ollama | vllm |
    lmstudio | openai-compatible.

    ``auto`` is the default and never fails: it uses the first supported provider
    whose key is in the environment, and falls back to the deterministic path
    when there is none. A named backend always wins over ``auto``.
    """
    backend = (getattr(config, "llm_backend", "auto") or "auto").lower()
    selection = {"mode": "explicit", "provider": backend, "key_env": "",
                 "model": "", "reason": ""}
    if backend in ("", "none", "off", "disabled", "rule_based", "rules"):
        selection.update({"mode": "off", "provider": ""})
        return _with_selection(NullClient(), selection)
    key_file = getattr(config, "llm_api_key_file", "") or ""
    if backend == "auto":
        if key_file:
            # a key file names a key but not the provider it belongs to, so auto
            # cannot use it; saying so is better than sending it to a guess
            selection.update({"mode": "auto", "provider": "", "key_env": "",
                              "reason": "a key file was given but no provider was named"})
            _record_selection(audit, selection)
            return _with_selection(NullClient(), selection)
        detected, key_env = detect_provider()
        if not detected:
            selection.update({"mode": "auto", "provider": "", "key_env": "",
                              "reason": "no supported provider key in the environment"})
            _record_selection(audit, selection)
            return _with_selection(NullClient(), selection)
        backend = detected
        selection.update({"mode": "auto", "provider": detected, "key_env": key_env,
                          "reason": key_env + " is set"})
    spec = PROVIDERS.get(backend)
    if spec is None:
        selection.update({"mode": "explicit", "provider": backend, "reason": "unknown backend"})
        return _with_selection(NullClient(), selection)
    base_url = getattr(config, "llm_base_url", "") or spec["base"]
    model = getattr(config, "llm_model", "") or spec.get("model_hint", "")
    key_env = getattr(config, "llm_api_key_env", "") or spec.get("key_env", "")
    if key_file:
        # an explicit file wins over the environment, and a bad file is an
        # error now rather than a 401 halfway through a run
        api_key = read_api_key_file(key_file)
    else:
        api_key = os.environ.get(key_env, "") if key_env else ""
    if not base_url or not model:
        selection.update({"reason": "the backend has no base url or no model"})
        _record_selection(audit, selection)
        return _with_selection(NullClient(), selection)
    headers = dict(spec.get("headers", {}))
    referer = getattr(config, "llm_referer", "")
    title = getattr(config, "llm_title", "")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-OpenRouter-Title"] = title
    retries = int(getattr(config, "llm_max_retries", 2) or 0)
    backoff = float(getattr(config, "llm_retry_backoff_s", 1.0) or 0.0)
    selection.update({"provider": backend, "model": model,
                      "key_env": key_env if not key_file else key_env + " (from a file)"})
    if spec["protocol"] == "gemini":
        _record_selection(audit, selection)
        return _with_selection(GeminiClient(base_url=base_url, model=model, api_key=api_key,
                                            timeout_s=getattr(config, "llm_timeout_s", 60.0),
                                            user_agent=getattr(config, "user_agent", "rscholar/1.0"),
                                            max_retries=retries, retry_backoff_s=backoff),
                               selection)
    _record_selection(audit, selection)
    return _with_selection(OpenAICompatibleClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=getattr(config, "llm_timeout_s", 60.0),
        user_agent=getattr(config, "user_agent", "rscholar/1.0"),
        extra_headers=headers,
        provider=backend,
        max_retries=retries,
        retry_backoff_s=backoff,
    ), selection)
