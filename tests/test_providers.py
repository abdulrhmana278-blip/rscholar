"""Provider wiring: documented base URLs, key handling and wire protocols."""

from __future__ import annotations

import pytest

from rscholar.config import RunConfig
from rscholar.llm.client import LLMRequest, NullClient
from rscholar.llm.providers import (
    GeminiClient,
    OpenAICompatibleClient,
    build_llm_client,
)


def test_groq_uses_its_documented_endpoint_and_key_variable(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    client = build_llm_client(RunConfig(llm_backend="groq", llm_model="llama-3.3-70b-versatile"))
    assert isinstance(client, OpenAICompatibleClient)
    assert client.base_url == "https://api.groq.com/openai/v1"
    assert client.api_key == "gsk-test"
    assert client.available()


def test_openrouter_sends_referer_and_title_headers(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    client = build_llm_client(RunConfig(llm_backend="openrouter",
                                        llm_model="anthropic/claude-sonnet-4"))
    assert client.base_url == "https://openrouter.ai/api/v1"
    captured = {}

    def transport(url, payload, headers, timeout):
        captured.update({"url": url, "headers": headers, "payload": payload})
        return 200, {"choices": [{"message": {"content": "ok"}}]}

    client.transport = transport
    response = client.complete(LLMRequest(system_prompt="s", user_payload="u"))
    assert response.ok
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["HTTP-Referer"]
    assert captured["headers"]["X-OpenRouter-Title"]
    assert captured["headers"]["Authorization"] == "Bearer or-test"


def test_gemini_uses_the_native_generate_content_protocol(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    client = build_llm_client(RunConfig(llm_backend="gemini", llm_model="gemini-2.0-flash"))
    assert isinstance(client, GeminiClient)
    captured = {}

    def transport(url, payload, headers, timeout):
        captured.update({"url": url, "payload": payload, "headers": headers})
        return 200, {"candidates": [{"content": {"parts": [{"text": "hello"}]}}],
                     "usageMetadata": {"totalTokenCount": 11}}

    client.transport = transport
    response = client.complete(LLMRequest(system_prompt="sys", user_payload="usr",
                                          response_format="json"))
    assert response.text == "hello"
    assert response.usage["totalTokenCount"] == 11
    assert captured["url"] == ("https://generativelanguage.googleapis.com/v1beta/models/"
                               "gemini-2.0-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "gm-test"
    assert captured["payload"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert captured["payload"]["contents"][0]["parts"][0]["text"] == "usr"
    assert captured["payload"]["generationConfig"]["responseMimeType"] == "application/json"
    assert captured["payload"]["generationConfig"]["temperature"] == 0.0


def test_gemini_reports_transport_failures():
    client = GeminiClient(base_url="https://example.invalid/v1beta", model="m", api_key="k")

    def failing(url, payload, headers, timeout):
        raise OSError("no route to host")

    client.transport = failing
    response = client.complete(LLMRequest(system_prompt="s", user_payload="u"))
    assert not response.ok
    assert "no route to host" in response.error


def test_explicit_base_url_wins_over_the_default():
    client = build_llm_client(RunConfig(llm_backend="openai-compatible",
                                        llm_base_url="http://my.local/v1", llm_model="m"))
    assert client.base_url == "http://my.local/v1"


def test_unknown_or_disabled_backends_fall_back_to_null():
    assert isinstance(build_llm_client(RunConfig(llm_backend="none")), NullClient)
    assert isinstance(build_llm_client(RunConfig(llm_backend="not-a-provider")), NullClient)


def test_a_provider_without_an_explicit_model_uses_its_documented_default():
    config = RunConfig(llm_backend="groq")
    config.llm_model = ""
    client = build_llm_client(config)
    assert client.available()
    # experiment build: Groq is pinned to the model the local comparison runs
    assert client.model == "openai/gpt-oss-120b"


def test_a_custom_provider_without_base_url_is_not_usable():
    config = RunConfig(llm_backend="openai-compatible", llm_model="m")
    client = build_llm_client(config)
    assert not client.available()
