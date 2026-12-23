"""The experiment build: key from a file, the pinned model, the evidence mode.

These are the parts that exist only in the experiment version of the code and
never in the published patch: reading the API key from a file, the Groq model
pinned to gpt-oss-120b, the explicit extractor mode, and the comparison
harness that the user runs on his own machine.
"""

from __future__ import annotations

import io
import json
import os
import re
import urllib.error

import pytest

from rscholar.cli import run_task
from rscholar.config import RunConfig
from types import SimpleNamespace

from rscholar.agents import reviewer as reviewer_module
from rscholar.agents.base import AgentResult
from rscholar.guardrails import fabricated_markers, unknown_marker_counts, unknown_marker_report
from rscholar.integrity import check_report
from rscholar.llm.client import LLMClient, LLMRequest, LLMResponse, extract_json
from rscholar.llm.providers import (
    OpenAICompatibleClient,
    build_llm_client,
    read_api_key_file,
)
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "fixtures", "corpus")


class _StubClient(LLMClient):
    """A model stand-in that counts calls and can be told to fail."""

    name = "stub"

    def __init__(self, reply: str = "{}", fail: str = ""):
        self.calls = 0
        self.reply = reply
        self.fail = fail

    def available(self) -> bool:
        return True

    def describe(self) -> dict:
        return {"provider": self.name, "model": "stub", "available": True}

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self.fail:
            return LLMResponse(available=False, error=self.fail, provider=self.name, model="stub")
        return LLMResponse(text=self.reply, provider=self.name, model="stub",
                           usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def _task(task_id: str) -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=5, max_pages=6, max_steps=12, offline=True),
    )


def _state(config: RunConfig, task_id: str) -> dict:
    with open(os.path.join(config.task_dir(task_id), "state.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _audit_actions(config: RunConfig, task_id: str) -> list:
    path = os.path.join(config.task_dir(task_id), "audit.jsonl")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line)["action"] for line in handle if line.strip()]


# -- the key file ---------------------------------------------------------
def test_key_is_read_from_the_file_and_wins_over_the_environment(tmp_path, monkeypatch):
    key_file = tmp_path / "groq.key"
    key_file.write_text("gsk-from-file\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-from-env")
    client = build_llm_client(RunConfig(llm_backend="groq", llm_api_key_file=str(key_file)))
    assert client.api_key == "gsk-from-file"
    assert client.available()


def test_missing_key_file_is_an_error_before_any_call(tmp_path):
    missing = str(tmp_path / "nope.key")
    with pytest.raises(ValueError) as caught:
        build_llm_client(RunConfig(llm_backend="groq", llm_api_key_file=missing))
    assert missing in str(caught.value)


def test_empty_key_file_is_rejected(tmp_path):
    empty = tmp_path / "empty.key"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_api_key_file(str(empty))


def test_groq_default_model_is_pinned_to_gpt_oss_120b():
    client = build_llm_client(RunConfig(llm_backend="groq"))
    assert client.model == "openai/gpt-oss-120b"


# -- the extractor mode ---------------------------------------------------
def test_deterministic_mode_makes_no_model_call_at_all(tmp_path):
    key_file = tmp_path / "groq.key"
    key_file.write_text("gsk-test", encoding="utf-8")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq",
                       llm_api_key_file=str(key_file), llm_evidence_mode="deterministic")
    run_task(_task("mode-deterministic"), config, corpus_dir=CORPUS_DIR)
    state = _state(config, "mode-deterministic")
    assert len(state["evidence"]) == 22
    assert not [action for action in _audit_actions(config, "mode-deterministic")
                if action.startswith("llm")]


def test_llm_mode_with_a_failing_provider_does_not_crash_the_run(tmp_path):
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq",
                       llm_evidence_mode="llm")
    client = _StubClient(fail="simulated quota exhausted")
    outcome = run_task(_task("mode-llm-fail"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    assert outcome["status"] in ("completed", "partial", "blocked")
    assert len(_state(config, "mode-llm-fail")["evidence"]) == 0
    assert client.calls >= 1


def test_both_mode_keeps_the_rule_based_evidence(tmp_path):
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq",
                       llm_evidence_mode="both")
    client = _StubClient(reply="{}")
    run_task(_task("mode-both"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    assert len(_state(config, "mode-both")["evidence"]) == 22
    assert client.calls >= 4


def test_llm_mode_keeps_a_verbatim_model_quote_and_drops_a_fabricated_one(tmp_path):
    quote = ("We compare five chunking strategies on the same corpus and the same retriever, "
             "and we hold the generator fixed")
    reply = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": quote, "claim": "c1", "confidence": 0.7},
        {"section": "results", "quote_excerpt": "the model improved everything by 42 points",
         "claim": "fabricated", "confidence": 0.9},
    ]})
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    client = _StubClient(reply=reply)
    run_task(_task("mode-llm-quotes"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    state = _state(config, "mode-llm-quotes")
    quotes = [item["quote_excerpt"] for item in state["evidence"].values()]
    assert any(quote in value for value in quotes)
    assert not any("42 points" in value for value in quotes)


# -- the meter and the harness -------------------------------------------
def test_meter_stops_after_repeated_failures():
    from importlib import import_module
    harness = import_module("examples.llm_compare") if os.path.isdir(
        os.path.join(ROOT, "examples")) else None
    assert harness is not None
    meter = harness.MeteredClient(_StubClient(fail="401 unauthorized"),
                                  max_calls=10, max_consecutive_failures=2)
    request = LLMRequest(system_prompt="s", user_payload="u")
    meter.complete(request)
    assert meter.available()
    meter.complete(request)
    assert not meter.available()
    assert "401 unauthorized" in meter.stop_reason
    meter.complete(request)
    assert meter.calls == 2


def test_meter_sums_tokens_and_stops_at_the_call_budget():
    from importlib import import_module
    harness = import_module("examples.llm_compare")
    meter = harness.MeteredClient(_StubClient(), max_calls=2)
    request = LLMRequest(system_prompt="s", user_payload="u")
    for _ in range(4):
        meter.complete(request)
    data = meter.as_dict()
    assert data["calls"] == 2
    assert data["tokens"]["total_tokens"] == 30
    assert data["calls_that_reported_usage"] == 2
    assert "budget" in data["stopped_early"]


def test_harness_runs_both_arms_offline_and_writes_json(tmp_path):
    from importlib import import_module
    harness = import_module("examples.llm_compare")
    out = tmp_path / "compare.json"
    code = harness.main(["--scripted", "--out", str(out), "--root", str(tmp_path / "runs"),
                         "--corpus", CORPUS_DIR])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert set(payload["runs"]) == {"deterministic", "llm"}
    assert payload["runs"]["deterministic"]["counts"]["evidence"] == 22
    assert payload["runs"]["deterministic"]["integrity"]["flagged_numbers"] == 0
    assert payload["llm_usage"]["calls"] >= 1
    assert payload["comparison"]
    assert any(row["metric"] == "evidence items" for row in payload["comparison"])


# -- what a refusal has to carry ------------------------------------------
def _http_error(status: int, body: dict, headers: dict | None = None):
    payload = json.dumps(body).encode("utf-8")
    return urllib.error.HTTPError("https://example.invalid/v1/chat/completions", status,
                                  "error", headers or {}, io.BytesIO(payload))


def _client(script, sleeper=None, model="openai/gpt-oss-120b", provider="groq"):
    """A client whose transport answers from ``script`` and records payloads."""
    sent = []
    queue = list(script)

    def transport(url, payload, headers, timeout):
        # a copy: the client repairs its payload in place after a 400
        sent.append(json.loads(json.dumps(payload)))
        item = queue.pop(0) if queue else (200, {"choices": [{"message": {"content": "{}"}}]})
        if isinstance(item, Exception):
            raise item
        return item

    client = OpenAICompatibleClient(base_url="https://example.invalid/v1", model=model,
                                    api_key="k", provider=provider, transport=transport,
                                    max_retries=2, retry_backoff_s=1.0,
                                    sleeper=sleeper or (lambda seconds: None))
    return client, sent


def _request(max_tokens=200, response_format="json"):
    return LLMRequest(system_prompt="You are a critical reviewer.", user_payload="chunks",
                      max_tokens=max_tokens, response_format=response_format)


def test_error_body_and_request_id_survive_a_refusal():
    client, _ = _client([_http_error(400, {"error": {"message": "messages must contain the word json",
                                                    "request_id": "req_zzz999"}})])
    response = client.complete(_request())
    assert not response.ok
    assert response.status == 400
    assert "word json" in response.error
    assert response.request_id == "req_zzz999"
    assert "req_zzz999" in response.error
    assert response.error_body


def test_rate_limit_is_retried_and_retry_after_is_respected():
    slept = []
    client, sent = _client([_http_error(429, {"error": {"message": "rate limit"}},
                                       {"retry-after": "2"}),
                            (200, {"choices": [{"message": {"content": "{}"}}]})],
                           sleeper=slept.append)
    response = client.complete(_request())
    assert response.ok
    assert response.attempts == 2
    assert slept == [2.0]
    assert len(sent) == 2


def test_server_errors_are_retried_with_doubling_backoff():
    slept = []
    client, sent = _client([_http_error(500, {"error": {"message": "boom"}}),
                            _http_error(503, {"error": {"message": "busy"}}),
                            (200, {"choices": [{"message": {"content": "{}"}}]})],
                           sleeper=slept.append)
    response = client.complete(_request())
    assert response.ok
    assert response.attempts == 3
    assert slept == [1.0, 2.0]


def test_a_bad_request_is_not_retried():
    slept = []
    client, sent = _client([_http_error(400, {"error": {"message": "unknown field"}})],
                           sleeper=slept.append)
    response = client.complete(_request())
    assert not response.ok
    assert response.attempts == 1
    assert len(sent) == 1
    assert slept == []


def test_json_mode_is_dropped_once_when_the_provider_rejects_it():
    client, sent = _client([_http_error(400, {"error": {
                                "message": "response_format is not supported for this model"}}),
                            (200, {"choices": [{"message": {"content": "{\"ok\": true}"}}]})])
    response = client.complete(_request())
    assert response.ok
    assert response.attempts == 2
    assert "response_format" in sent[0]
    assert "response_format" not in sent[1]
    assert response.json_mode_dropped
    assert "json" in json.dumps(sent[1]["messages"]).lower()


def test_gpt_oss_gets_max_completion_tokens_and_a_minimum_budget():
    client, sent = _client([(200, {"choices": [{"message": {"content": "{}"}}]})])
    client.complete(_request(max_tokens=100))
    assert "max_tokens" not in sent[0]
    assert sent[0]["max_completion_tokens"] >= 1024


def test_json_instruction_is_added_when_the_prompt_has_none():
    client, sent = _client([(200, {"choices": [{"message": {"content": "{}"}}]})])
    client.complete(_request())
    assert "json" in sent[0]["messages"][0]["content"].lower()


def test_meter_waits_between_calls_and_counts_http_attempts():
    from importlib import import_module
    harness = import_module("examples.llm_compare")
    slept = []
    inner = _StubClient()
    inner.complete = lambda request: LLMResponse(text="{}", provider="stub", model="stub",
                                                attempts=2)
    meter = harness.MeteredClient(inner, max_calls=5, call_delay_s=2.0, sleeper=slept.append)
    meter.complete(_request())
    meter.complete(_request())
    data = meter.as_dict()
    assert slept == [2.0]              # a pause before the second call only
    assert data["calls"] == 2
    assert data["http_attempts"] == 4
    assert data["slept_s"] == 2.0


def test_meter_stops_at_the_http_attempt_budget():
    from importlib import import_module
    harness = import_module("examples.llm_compare")
    inner = _StubClient()
    inner.complete = lambda request: LLMResponse(text="{}", provider="stub", model="stub",
                                                attempts=3)
    meter = harness.MeteredClient(inner, max_calls=10, max_attempts=2, call_delay_s=0)
    meter.complete(_request())
    meter.complete(_request())
    data = meter.as_dict()
    assert data["calls"] == 1
    assert "attempt budget" in data["stopped_early"]


# -- the failure Groq actually returned -----------------------------------
GROQ_JSON_FAILURE = {"error": {
    "message": "Failed to generate JSON. Please adjust your prompt.",
    "type": "invalid_request_error",
    "code": "json_validate_failed",
    "failed_generation": "max completion tokens reached before generating a valid document",
}}


def test_json_validate_failed_triggers_the_fallback_without_naming_response_format():
    """Groq never says "response_format": it says json_validate_failed."""
    client, sent = _client([_http_error(400, GROQ_JSON_FAILURE),
                            (200, {"choices": [{"message": {"content": "{\"ok\": true}"}}]})])
    response = client.complete(_request())
    assert response.ok
    assert response.attempts == 2
    assert response.json_mode_dropped
    assert "response_format" in sent[0]
    assert "response_format" not in sent[1]


def test_empty_failed_generation_still_triggers_the_fallback():
    client, sent = _client([_http_error(400, {"error": {"message": "Failed to validate JSON.",
                                                      "code": "json_validate_failed",
                                                      "failed_generation": ""}}),
                            (200, {"choices": [{"message": {"content": "{}"}}]})])
    assert client.complete(_request()).json_mode_dropped


def test_json_wrapped_in_prose_and_fences_is_extracted():
    text = ("Here is the JSON you asked for:\n```json\n"
            "{\"evidence\": [{\"section\": \"abstract\"}]}\n```\nDone.")
    assert extract_json(text) == {"evidence": [{"section": "abstract"}]}


def test_a_bare_json_array_is_extracted():
    assert extract_json('prefix [{"x": 1}, {"y": 2}] suffix') == [{"x": 1}, {"y": 2}]


def test_braces_inside_a_string_do_not_end_the_object():
    assert extract_json('{"a": "} not the end", "b": 2}') == {"a": "} not the end", "b": 2}


# -- a smaller request ----------------------------------------------------
VERBATIM = ("We compare five chunking strategies on the same corpus and the same retriever, "
            "and we hold the generator fixed, so that the measured differences are attributable "
            "to the chunking decisions alone.")


def _item(quote=VERBATIM):
    return {"section": "abstract", "quote_excerpt": quote, "claim": "c", "confidence": 0.7}


def test_the_reader_asks_for_the_configured_number_of_items(tmp_path):
    seen = []

    class Recorder(_StubClient):
        def complete(self, request):
            seen.append(request.system_prompt)
            return LLMResponse(text="{}", provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm",
                       llm_max_evidence_per_source=4)
    run_task(_task("small-request"), config, corpus_dir=CORPUS_DIR, llm_client=Recorder())
    prompt = seen[0]
    assert "At most 4 evidence items" in prompt
    assert "under 160 characters" in prompt and "under 400 characters" in prompt


def test_the_reader_keeps_no_more_items_than_the_cap(tmp_path):
    reply = json.dumps({"evidence": [_item() for _ in range(10)]})
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm",
                       llm_max_evidence_per_source=8)
    run_task(_task("capped"), config, corpus_dir=CORPUS_DIR,
             llm_client=_StubClient(reply=reply))
    assert len(_state(config, "capped")["evidence"]) == 8


def test_the_reader_accepts_a_bare_array_from_the_model(tmp_path):
    reply = json.dumps([_item()])
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("bare-array"), config, corpus_dir=CORPUS_DIR,
             llm_client=_StubClient(reply=reply))
    assert len(_state(config, "bare-array")["evidence"]) >= 1


def test_the_default_completion_budget_is_4096():
    assert RunConfig().llm_max_tokens == 4096


def test_the_harness_reports_the_budget_and_the_three_failure_breaker(tmp_path):
    from importlib import import_module
    harness = import_module("examples.llm_compare")
    out = tmp_path / "compare.json"
    code = harness.main(["--scripted", "--out", str(out), "--root", str(tmp_path / "runs"),
                         "--corpus", CORPUS_DIR, "--max-completion-tokens", "2048"])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["environment"]["max_completion_tokens"] == 2048
    assert payload["environment"]["max_consecutive_failures"] == 3
    labels = [row["metric"] for row in payload["comparison"]]
    assert "max completion tokens" in labels


def test_the_meter_stops_after_three_failures_by_default():
    from importlib import import_module
    harness = import_module("examples.llm_compare")
    meter = harness.MeteredClient(_StubClient(fail="boom"), max_calls=10, call_delay_s=0)
    request = LLMRequest(system_prompt="s", user_payload="u")
    for _ in range(4):
        meter.complete(request)
    assert meter.calls == 3
    assert "3 consecutive failures" in meter.stop_reason


def test_the_whole_run_recovers_from_the_groq_json_failure(tmp_path):
    """The failure Groq returned, inside a real run: 400, fallback, evidence.

    The transport answers the way Groq did - 400 json_validate_failed while
    response_format is set, then the same request without it comes back as
    prose around a JSON object - and the run has to produce evidence anyway.
    """
    calls = {"failed": 0, "ok": 0}

    def transport(url, payload, headers, timeout):
        if "response_format" in payload:
            calls["failed"] += 1
            raise urllib.error.HTTPError(url, 400, "error", {},
                                         io.BytesIO(json.dumps(GROQ_JSON_FAILURE).encode("utf-8")))
        calls["ok"] += 1
        system = payload["messages"][0]["content"]
        if "evidence extraction engine" in system:
            body = {"evidence": [_item()]}
        else:
            body = {}
        text = "Here is the JSON:\n```json\n" + json.dumps(body) + "\n```\nDone."
        return 200, {"choices": [{"message": {"content": text}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}

    client = OpenAICompatibleClient(base_url="https://example.invalid/v1",
                                    model="openai/gpt-oss-120b", api_key="k", provider="groq",
                                    transport=transport, max_retries=2,
                                    retry_backoff_s=0.0, sleeper=lambda seconds: None)
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    outcome = run_task(_task("groq-failure"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    assert outcome["status"] in ("completed", "partial")
    assert len(_state(config, "groq-failure")["evidence"]) >= 1
    assert calls["failed"] >= 1 and calls["ok"] >= 1


# -- the reviewer, wired to the model -------------------------------------
def _critique(*findings):
    return json.dumps({"findings": list(findings)})


def _finding_payload(target="S1", rationale="The overlap is never justified.",
                     evidence_ids=("E1",), severity="medium"):
    return {"category": "methodology", "severity": severity, "target_ref": target,
            "rationale": rationale, "recommendation": "Report the sweep.",
            "evidence_ids": list(evidence_ids)}


def test_a_model_finding_repeated_for_two_sources_is_dropped(tmp_path):
    # the model adds no evidence, so the rule ids stay contiguous:
    # S1 is E1-E6 and S2 starts at E7
    critique = _critique(
        _finding_payload("S1", "The overlap is never justified.", ("E1",)),
        _finding_payload("S2", "The overlap is never justified.", ("E7",)),
    )
    client = _StubClient()
    client.complete = lambda request: LLMResponse(
        text=(critique if "critical reviewer" in request.system_prompt else "{}"),
        provider="stub", model="stub")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("dup-findings"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    state = _state(config, "dup-findings")
    model_findings = [f for f in state["findings"].values() if "llm" in f["detected_by"]]
    assert len(model_findings) == 1
    assert model_findings[0]["target_ref"] in ("S1", "S2")
    actions = [json.loads(line)["action"] for line in
               open(os.path.join(config.task_dir("dup-findings"), "audit.jsonl"), encoding="utf-8")]
    assert "llm_finding_duplicate" in actions


def test_a_model_finding_that_cites_another_sources_evidence_is_dropped(tmp_path):
    extraction = json.dumps({"evidence": [_item()]})
    critique = _critique(_finding_payload("S2", "The overlap is never justified.", ("E1",)))
    client = _StubClient(reply=extraction)
    client.complete = lambda request: LLMResponse(
        text=(critique if "critical reviewer" in request.system_prompt else extraction),
        provider="stub", model="stub")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("mis-targeted"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    state = _state(config, "mis-targeted")
    assert not [f for f in state["findings"].values() if "llm" in f["detected_by"]]


def test_llm_mode_uses_the_model_findings_and_skips_the_rule_critique(tmp_path):
    extraction = json.dumps({"evidence": [_item()]})
    critique = _critique(_finding_payload("S1", "The overlap is never justified.", ("E1",)))
    client = _StubClient(reply=extraction)
    client.complete = lambda request: LLMResponse(
        text=(critique if "critical reviewer" in request.system_prompt else extraction),
        provider="stub", model="stub")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("llm-only-review"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    findings = _state(config, "llm-only-review")["findings"].values()
    assert findings
    assert all("(llm)" in f["detected_by"] for f in findings)


def test_an_empty_model_critique_is_recorded_and_keeps_only_the_kept_checks(tmp_path):
    """The llm arm is the model's critique plus two rule checks, nothing more.

    When the model returns nothing the run says so in the audit trail; it does
    not quietly switch the methodology rules back on, because that would make the
    arm's output depend on a failure instead of on the setting.
    """
    extraction = json.dumps({"evidence": [_item()]})
    client = _StubClient(reply=extraction)
    client.complete = lambda request: LLMResponse(
        text=("{}" if "critical reviewer" in request.system_prompt else extraction),
        provider="stub", model="stub")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("llm-empty-review"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    findings = list(_state(config, "llm-empty-review")["findings"].values())
    assert all("(llm)" not in f["detected_by"] for f in findings)
    assert not [f for f in findings if f["category"] == "methodology"], \
        "the methodology rules stay off in this arm even when the model fails"
    actions = [json.loads(line)["action"] for line in
               open(os.path.join(config.task_dir("llm-empty-review"), "audit.jsonl"),
                    encoding="utf-8")]
    assert "llm_critique_fallback" in actions


def test_severity_follows_the_paper_kind():
    survey = SimpleNamespace(title="A Survey of Retrieval-Augmented Generation",
                             abstract="", venue="ACM Computing Surveys")
    empirical = SimpleNamespace(title="Chunking Strategies for Dense Retrieval",
                                abstract="We compare five strategies.", venue="Conference")
    assert reviewer_module.paper_kind(survey) == "survey"
    assert reviewer_module.paper_kind(empirical) == "empirical"
    assert reviewer_module.severity_for("no_repro", "survey").value == "low"
    assert reviewer_module.severity_for("no_repro", "empirical").value == "medium"


def test_the_survey_source_gets_only_low_findings(tmp_path):
    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("kinds"), config, corpus_dir=CORPUS_DIR)
    state = _state(config, "kinds")
    survey_id = next(sid for sid, src in state["sources"].items() if "Survey" in src["title"])
    for finding in state["findings"].values():
        if survey_id in [part.strip() for part in finding["target_ref"].split(",")]:
            assert finding["severity"] == "low", finding


# -- the report: numbering and the synthesis paragraph --------------------
def test_section_five_starts_at_five_one_when_there_is_no_high_finding(tmp_path):
    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("numbering"), config, corpus_dir=CORPUS_DIR)
    with open(os.path.join(config.task_dir("numbering"), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    assert "### 5.1" in report
    assert "### 5.3" not in report          # only two severity groups are printed


def test_section_five_says_so_in_one_line_when_there_are_no_findings(tmp_path, monkeypatch):
    monkeypatch.setattr(reviewer_module.CriticalReviewerAgent, "execute",
                        lambda self, ctx: AgentResult(agent_name="CriticalReviewerAgent",
                                                      summary="no findings", produced=0))
    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("no-findings"), config, corpus_dir=CORPUS_DIR)
    with open(os.path.join(config.task_dir("no-findings"), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    section = report.split("## 5.")[1].split("## 6.")[0]
    assert "### 5." not in section
    # the line naming the arm, the line saying no provider key was found, and the
    # one-line "no findings" statement
    assert section.strip().count("\n- ") == 3


def test_the_synthesis_paragraph_is_not_glued_into_a_source_bullet(tmp_path):
    narrative = json.dumps({"executive_bullets": [],
                            "themes": [{"theme": "Retrieval",
                                        "paragraph": "The sources agree that chunking dominates."}],
                            "gaps": []})

    class NarrativeClient(_StubClient):
        def complete(self, request):
            if "academic synthesis" in request.system_prompt:
                return LLMResponse(text=narrative, provider="stub", model="stub")
            return LLMResponse(text="{}", provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("paragraph"), config, corpus_dir=CORPUS_DIR, llm_client=NarrativeClient())
    with open(os.path.join(config.task_dir("paragraph"), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    lines = report.splitlines()
    headings = [i for i, line in enumerate(lines) if line.startswith("#### 3.")]
    assert headings, "the analysis needs its own subheading"
    for index in headings:
        body = lines[index + 2]
        assert body.strip()                      # a paragraph follows the heading
        assert not body.startswith("  - ")       # and it is not a bullet under a source
        assert not body.startswith("- ")


# -- a citation scheme the guard does not know is never "clean" -----------
def test_an_unknown_marker_scheme_is_never_clean():
    markdown = "## 1. Summary\n\n- The gain is 12.4 points [C9].\n"
    evidence = [{"evidence_id": "E1", "source_id": "S1", "verified": True,
                 "quote_excerpt": "The gain is 12.4 points."}]
    report = check_report(markdown, evidence=evidence, known_markers={"S1", "E1"},
                          number_mark=" (unsupported)")
    assert not report.clean()
    assert report.unknown_schemes == {"C": 1}
    assert report.counts()["unknown_markers"] == 1
    # the same text with a scheme the system issues is clean
    clean = check_report(markdown.replace("[C9]", "[E1]"), evidence=evidence,
                         known_markers={"S1", "E1"}, number_mark=" (unsupported)")
    assert clean.clean()


def test_unknown_markers_are_counted_per_scheme_and_located():
    text = "a [C9] b\n[C12] and [R2] and [S1] and [E3]"
    assert unknown_marker_counts(text) == {"C": 2, "R": 1}
    entries = unknown_marker_report(text)
    assert [entry["marker"] for entry in entries] == ["C9", "C12", "R2"]
    assert entries[1]["line"] == 2
    assert entries[0]["column"] == 3


def test_unknown_markers_are_removed_from_the_body():
    markdown = "- The gain is 12.4 points [C9].\n"
    report = check_report(markdown, known_markers={"S1", "E1"}, number_mark=" (unsupported)")
    # apply() strips both unresolved and unknown markers, and closes the gap
    assert report.apply(markdown, number_mark="") == "- The gain is 12.4 points.\n"


def test_a_draft_citing_an_unknown_scheme_is_a_citation_error():
    assert "C9" in fabricated_markers("See [C9] and [S1].", ["S1"])
    assert "S99" in fabricated_markers("See [S99].", ["S1"])


def test_the_report_names_the_unknown_scheme_in_its_limits(tmp_path):
    narrative = json.dumps({"executive_bullets": ["The gain is 12.4 points [C9]."],
                            "themes": [{"theme": "Retrieval",
                                        "paragraph": "Chunking explains the variance [C12]."}],
                            "gaps": []})

    class ForeignMarkerClient(_StubClient):
        def complete(self, request):
            if "academic synthesis" in request.system_prompt:
                return LLMResponse(text=narrative, provider="stub", model="stub")
            return LLMResponse(text="{}", provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    outcome = run_task(_task("foreign-markers"), config, corpus_dir=CORPUS_DIR,
                       llm_client=ForeignMarkerClient())
    assert outcome["status"] == "partial"
    with open(os.path.join(config.task_dir("foreign-markers"), "report.md"), encoding="utf-8") as handle:
        report = handle.read()
    assert "[C" not in report                       # nothing reaches the body
    limits = report.split("## 7.")[1].split("## 8.")[0]
    assert "C (2)" in limits, "the limits section has to name the scheme and its count"
    state = _state(config, "foreign-markers")
    assert state["integrity"]["unknown_schemes"] == {"C": 2}
    assert state["integrity"]["counts"]["unknown_markers"] == 2


def test_a_compliant_scheme_keeps_the_evidence_origin(tmp_path):
    """The same sentences, cited as [E#], resolve and support their numbers."""
    probe = _StubClient()
    config = RunConfig(root=str(tmp_path / "probe"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("probe"), config, corpus_dir=CORPUS_DIR, llm_client=probe)
    evidence = _state(config, "probe")["evidence"]
    carrier = next(eid for eid, item in evidence.items() if "12.4" in item["quote_excerpt"])
    narrative = json.dumps({"executive_bullets": ["The gain is 12.4 points [" + carrier + "]."],
                            "themes": [], "gaps": []})

    class CompliantClient(_StubClient):
        def complete(self, request):
            if "academic synthesis" in request.system_prompt:
                return LLMResponse(text=narrative, provider="stub", model="stub")
            return LLMResponse(text="{}", provider="stub", model="stub")

    config2 = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    outcome = run_task(_task("compliant"), config2, corpus_dir=CORPUS_DIR,
                       llm_client=CompliantClient())
    state = _state(config2, "compliant")
    assert outcome["status"] == "completed"
    assert state["integrity"]["numbers_by_origin"].get("evidence", 0) >= 1
    assert state["integrity"]["counts"].get("unknown_markers", 0) == 0


def test_the_synthesis_prompt_permits_only_the_two_known_marker_forms():
    from rscholar.agents.synthesis import SYNTHESIS_SYSTEM_PROMPT
    text = SYNTHESIS_SYSTEM_PROMPT.lower()
    assert "[s#]" in text and "[e#]" in text
    assert "no [c1]" in text and "no [r2]" in text
    assert "removed" in text and "counted as an error" in text


# -- every rejection says why, in the model's own words -------------------
def _audit_events(config, task_id):
    with open(os.path.join(config.task_dir(task_id), "audit.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_each_rejected_finding_records_its_reason_and_the_raw_critique(tmp_path):
    critique = json.dumps({"findings": [
        {"category": "reproducibility", "severity": "moderate", "target_ref": "S1",
         "rationale": "The overlap sweep is never reported.", "evidence_ids": ["E1"]},
        {"category": "methodology", "severity": "moderate", "target_ref": "S1",
         "rationale": "The overlap sweep is never justified.", "evidence_ids": ["E1"]},
        {"category": "gap", "severity": "low", "target_ref": "S3",
         "rationale": "", "recommendation": "Add coverage.", "evidence_ids": ["E13"]},
        {"category": "methodology", "severity": "low", "target_ref": "S9",
         "rationale": "Not a retrieved source.", "evidence_ids": ["E1"]},
        {"category": "clarity", "severity": "low", "target_ref": "S1",
         "rationale": "Wording is opaque.", "evidence_ids": []},
        {"category": "methodology", "severity": "low", "target_ref": "S2",
         "rationale": "The parametric baseline is not described.", "evidence_ids": ["E7"]},
    ]})
    client = _StubClient()
    client.complete = lambda request: LLMResponse(
        text=(critique if "critical reviewer" in request.system_prompt else "{}"),
        provider="stub", model="stub")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("rejections"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    events = [event for event in _audit_events(config, "rejections")
              if event["action"] == "llm_finding_rejected"]
    reasons = [event["metadata"]["reason"] for event in events]
    assert reasons == ["category_out_of_set", "severity_out_of_set", "empty_rationale",
                       "target_not_retrieved", "no_evidence_cited"]
    by_reason = {event["metadata"]["reason"]: event["metadata"] for event in events}
    # the value the model actually sent survives in the record
    assert by_reason["category_out_of_set"]["value"] == "reproducibility"
    assert "methodology" in by_reason["category_out_of_set"]["allowed"]
    assert by_reason["severity_out_of_set"]["value"] == "moderate"
    assert by_reason["target_not_retrieved"]["target"] == "S9"
    assert by_reason["no_evidence_cited"]["target"] == "S1"
    # and the model's own words are attached to every one of them
    for event in events:
        assert event["metadata"]["raw_critique"]
        assert "reproducibility" in event["metadata"]["raw_critique"]
    # the second finding is valid, so it is kept
    state = _state(config, "rejections")
    assert [f for f in state["findings"].values() if "llm" in f["detected_by"]]


def test_an_empty_critique_is_recorded_as_empty_not_as_a_rejection(tmp_path):
    client = _StubClient()
    client.complete = lambda request: LLMResponse(
        text=('{"findings": []}' if "critical reviewer" in request.system_prompt else "{}"),
        provider="stub", model="stub")
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("empty-critique"), config, corpus_dir=CORPUS_DIR, llm_client=client)
    actions = [event["action"] for event in _audit_events(config, "empty-critique")]
    assert "llm_critique_empty" in actions
    assert "llm_finding_rejected" not in actions


# -- the model is shown the ids it is checked against ---------------------
def _capture_bundles(monkeypatch):
    import rscholar.llm.context as context_module
    captured = []
    original = context_module.BoundedContext.build

    def build(self, *args, **kwargs):
        bundle = original(self, *args, **kwargs)
        captured.append(bundle)
        return bundle

    monkeypatch.setattr(context_module.BoundedContext, "build", build)
    return captured


def test_the_reviewer_is_shown_the_evidence_ids_it_is_checked_against(tmp_path, monkeypatch):
    captured = _capture_bundles(monkeypatch)
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("bundle-ids"), config, corpus_dir=CORPUS_DIR, llm_client=_StubClient())
    reviewer_bundle = captured[-2]          # reader, reviewer, synthesis
    labels = [item.ref for item in reviewer_bundle.items]
    evidence_ids = set(_state(config, "bundle-ids")["evidence"])
    assert labels[:6] == ["E1", "E2", "E3", "E4", "E5", "E6"]
    assert set(labels) & evidence_ids, "the model has to see the ids the validator checks"
    rendered = reviewer_bundle.render()
    assert "[E1] (source=S1, loc=abstract)" in rendered
    # a chunk has no evidence id, so it is labelled and is not citable
    assert any(label.startswith("C") for label in labels)


def test_a_gap_in_the_evidence_ids_does_not_shift_the_labels(tmp_path, monkeypatch):
    """A rejected extraction leaves a gap; labels must follow the real ids."""
    fabricated = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": VERBATIM, "claim": "c", "confidence": 0.7},
        {"section": "results", "quote_excerpt": "the retriever improved every metric by 42 points",
         "claim": "fabricated", "confidence": 0.9},
    ]})

    class Extractor(_StubClient):
        def complete(self, request):
            if "evidence extraction engine" in request.system_prompt:
                return LLMResponse(text=fabricated, provider="stub", model="stub")
            return LLMResponse(text="{}", provider="stub", model="stub")

    captured = _capture_bundles(monkeypatch)
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("bundle-gap"), config, corpus_dir=CORPUS_DIR, llm_client=Extractor())
    state = _state(config, "bundle-gap")
    assert "E7" not in state["evidence"]          # the gap the rejected quote left
    bundle = captured[-2]
    for item in bundle.items:
        if not item.ref.startswith("E"):
            continue
        evidence = state["evidence"][item.ref]
        assert evidence["source_id"] == item.source_id
        assert evidence["section_or_page"] == item.locator


def test_findings_citing_what_the_model_was_shown_are_kept(tmp_path):
    """The model cites the labels in its payload; that is what the guard checks."""
    pattern = re.compile(r"^\[(E\d+)\] \(source=(S\d+), loc=([^)]+)\)", re.M)

    class CitingClient(_StubClient):
        def complete(self, request):
            if "critical reviewer" in request.system_prompt:
                found = pattern.findall(request.user_payload)
                assert found, "the reviewer payload must label its evidence items"
                evidence_id, source_id, _ = found[0]
                body = json.dumps({"findings": [{
                    "category": "methodology", "severity": "medium",
                    "target_ref": source_id,
                    "rationale": "The generator is held fixed, so the interaction cannot be assessed.",
                    "recommendation": "Vary the generator scale.",
                    "evidence_ids": [evidence_id]}]})
                return LLMResponse(text=body, provider="stub", model="stub")
            if "evidence extraction engine" in request.system_prompt:
                return LLMResponse(text="{}", provider="stub", model="stub")
            return LLMResponse(text="{}", provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="both")
    run_task(_task("cites-shown"), config, corpus_dir=CORPUS_DIR, llm_client=CitingClient())
    state = _state(config, "cites-shown")
    kept = [f for f in state["findings"].values() if "(llm)" in f["detected_by"]]
    assert kept, "a finding that cites a shown id must survive"
    assert kept[0]["evidence_ids"]
    actions = [event["action"] for event in _audit_events(config, "cites-shown")]
    assert "llm_finding_rejected" not in actions


# -- section 6: gaps, not a second copy of the findings --------------------
def _report_text(config, task_id):
    with open(os.path.join(config.task_dir(task_id), "report.md"), encoding="utf-8") as handle:
        return handle.read()


def _report_section(report, number):
    """The lines of one numbered section, by heading - not by substring.

    Splitting on "## 5." also splits inside "### 5.1", which silently returned
    the four lines between the two headings.
    """
    lines = report.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith("## " + str(number) + "."):
            start = index
        elif start is not None and line.startswith("## "):
            return "\n".join(lines[start:index])
    assert start is not None, "the report has no section " + str(number)
    return "\n".join(lines[start:])


def test_section_six_does_not_repeat_the_finding_it_points_at(tmp_path):
    """The five duplicated bullets in run 7 were the five findings, word for word.

    A gap the model already wrote as a finding belongs to the critical review;
    section 6 keeps only the gaps that are not a finding there, and says where
    the finding-classified ones are.
    """
    extraction = json.dumps({"evidence": [_item()]})
    repeated = "No study in this set evaluates Arabic corpora."
    distinct = "No source reports a human evaluation of fluency."
    critique = _critique({"category": "gap", "severity": "medium", "target_ref": "S1",
                          "rationale": repeated, "recommendation": "Search Arabic corpora.",
                          "evidence_ids": ["E1"]})
    narrative = json.dumps({"executive_bullets": [], "themes": [], "gaps": [repeated, distinct]})

    class Client(_StubClient):
        def complete(self, request):
            if "academic synthesis" in request.system_prompt:
                return LLMResponse(text=narrative, provider="stub", model="stub")
            if "critical reviewer" in request.system_prompt:
                return LLMResponse(text=critique, provider="stub", model="stub")
            return LLMResponse(text=extraction, provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("gaps-dedup"), config, corpus_dir=CORPUS_DIR, llm_client=Client())
    report = _report_text(config, "gaps-dedup")
    section_six = _report_section(report, 6)

    assert report.count(repeated) == 1, "the finding's sentence belongs to the critical review only"
    assert repeated not in section_six
    assert distinct in section_six, "a gap that is not a finding is what this section is for"
    assert ("not repeated here" in section_six) or ("لا تُعاد هنا" in section_six)


def test_section_six_names_a_dimension_no_source_fills(tmp_path, monkeypatch):
    from rscholar.agents import synthesis as synthesis_module

    original = synthesis_module.SynthesisCitationAgent._matrix

    def blank_limitations(self, ctx, sources, evidence):
        rows = original(self, ctx, sources, evidence)
        for row in rows:
            row["limitation"] = ""
        return rows

    monkeypatch.setattr(synthesis_module.SynthesisCitationAgent, "_matrix", blank_limitations)
    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("unsettled"), config, corpus_dir=CORPUS_DIR)
    section_six = _report_section(_report_text(config, "unsettled"), 6)
    from rscholar.i18n import t as translate
    assert translate("mx_limitation", "ar") in section_six, \
        "a dimension no source fills is what the review cannot compare on"


def test_section_six_says_so_when_there_is_nothing_new(tmp_path):
    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("no-new-gaps"), config, corpus_dir=CORPUS_DIR)
    section_six = _report_section(_report_text(config, "no-new-gaps"), 6)
    from rscholar.i18n import t as translate
    assert translate("gaps_nothing_new", "ar") in section_six
    assert translate("gaps_none", "ar") not in section_six


# -- the category, checked instead of trusted ------------------------------
def test_a_gap_label_on_a_design_defect_is_corrected_to_methodology(tmp_path):
    extraction = json.dumps({"evidence": [_item()]})
    critique = _critique({"category": "gap", "severity": "high", "target_ref": "S1",
                          "rationale": "The generator is held fixed, so the comparison cannot "
                                       "separate chunking from the model.",
                          "recommendation": "Vary the generator.", "evidence_ids": ["E1"]})

    class Client(_StubClient):
        def complete(self, request):
            if "critical reviewer" in request.system_prompt:
                return LLMResponse(text=critique, provider="stub", model="stub")
            return LLMResponse(text=extraction, provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("gap-corrected"), config, corpus_dir=CORPUS_DIR, llm_client=Client())
    state = _state(config, "gap-corrected")
    model_findings = [f for f in state["findings"].values() if "(llm)" in f["detected_by"]]
    assert model_findings
    assert all(f["category"] == "methodology" for f in model_findings)
    actions = [event["action"] for event in _audit_events(config, "gap-corrected")]
    assert "finding_category_corrected" in actions
    with open(os.path.join(config.task_dir("gap-corrected"), "run_summary.json"),
              encoding="utf-8") as handle:
        summary = json.load(handle)
    assert summary["category_corrections"] == 1
    assert summary["findings_by_category"].get("methodology") == 1


def test_a_real_literature_gap_keeps_its_label(tmp_path):
    extraction = json.dumps({"evidence": [_item()]})
    critique = _critique({"category": "gap", "severity": "medium", "target_ref": "S1",
                          "rationale": "No study in this set evaluates Arabic corpora.",
                          "recommendation": "Search Arabic corpora.", "evidence_ids": ["E1"]})

    class Client(_StubClient):
        def complete(self, request):
            if "critical reviewer" in request.system_prompt:
                return LLMResponse(text=critique, provider="stub", model="stub")
            return LLMResponse(text=extraction, provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("gap-kept"), config, corpus_dir=CORPUS_DIR, llm_client=Client())
    state = _state(config, "gap-kept")
    model_findings = [f for f in state["findings"].values() if "(llm)" in f["detected_by"]]
    assert model_findings and all(f["category"] == "gap" for f in model_findings)
    assert [event["action"] for event in _audit_events(config, "gap-kept")].count(
        "finding_category_corrected") == 0


def test_the_review_prompt_defines_each_category_and_gives_a_counter_example():
    prompt = reviewer_module.review_prompt("en").lower()
    for name in ("methodology", "unsupported_claim", "gap", "clarity", "citation_error"):
        assert name in prompt
    assert "counter-example" in prompt
    assert "a flaw inside a paper is never a gap" in prompt
    assert "methodology, not gap" in prompt


# -- the arm: what the model writes and what the rules still check ---------
def test_the_llm_arm_keeps_only_contradictions_and_coverage_from_the_rules(tmp_path):
    extraction = json.dumps({"evidence": [_item()]})
    critique = _critique(_finding_payload("S1", "The overlap is never justified against the corpus size.",
                                          ("E1",)))

    class Client(_StubClient):
        def complete(self, request):
            if "critical reviewer" in request.system_prompt:
                return LLMResponse(text=critique, provider="stub", model="stub")
            return LLMResponse(text=extraction, provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq", llm_evidence_mode="llm")
    run_task(_task("llm-arm"), config, corpus_dir=CORPUS_DIR, llm_client=Client())
    state = _state(config, "llm-arm")
    rule_findings = [f for f in state["findings"].values() if "(llm)" not in f["detected_by"]]
    assert not [f for f in rule_findings if f["category"] == "methodology"], \
        "the methodology rules are the model's job in this arm"
    with open(os.path.join(config.task_dir("llm-arm"), "run_summary.json"), encoding="utf-8") as handle:
        assert json.load(handle)["review_mode"] == "llm"


def test_the_report_says_which_arm_wrote_the_critique(tmp_path):
    from rscholar.i18n import t as translate
    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("arm-line"), config, corpus_dir=CORPUS_DIR)
    section_five = _report_section(_report_text(config, "arm-line"), 5)
    assert translate("review_mode_deterministic", "ar") in section_five
    assert translate("review_category_dist", "ar").split("{")[0].strip() in section_five


def test_auto_is_the_llm_arm_when_a_model_is_configured_and_deterministic_when_not(tmp_path):
    extraction = json.dumps({"evidence": [_item()]})

    class Client(_StubClient):
        def complete(self, request):
            return LLMResponse(text=extraction, provider="stub", model="stub")

    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="groq")
    run_task(_task("auto-llm"), config, corpus_dir=CORPUS_DIR, llm_client=Client())
    with open(os.path.join(config.task_dir("auto-llm"), "run_summary.json"), encoding="utf-8") as handle:
        assert json.load(handle)["review_mode"] == "llm"

    offline = RunConfig(root=str(tmp_path / "runs2"))
    run_task(_task("auto-det"), offline, corpus_dir=CORPUS_DIR)
    with open(os.path.join(offline.task_dir("auto-det"), "run_summary.json"), encoding="utf-8") as handle:
        assert json.load(handle)["review_mode"] == "deterministic"


# -- auto: the provider is picked from the environment, and it says so ------
class _FakeProvider(LLMClient):
    """A provider that is built for real but never touches the network."""

    name = "fake"

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = kwargs.get("model", "")

    def available(self):
        return True

    def describe(self):
        return {"provider": self.name, "model": self.model, "available": True}

    def complete(self, request):
        return LLMResponse(text="{}", provider=self.name, model=self.model)


def _clear_provider_keys(monkeypatch):
    for variable in ("OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(variable, raising=False)


def test_auto_picks_the_provider_and_names_the_variable_it_used(tmp_path, monkeypatch):
    from rscholar.llm import providers as providers_module

    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "secret-value-not-to-be-printed")
    monkeypatch.setattr(providers_module, "OpenAICompatibleClient", _FakeProvider)

    config = RunConfig(root=str(tmp_path / "runs"))
    run_task(_task("auto-pick"), config, corpus_dir=CORPUS_DIR)
    report = _report_text(config, "auto-pick")
    section_five = _report_section(report, 5)

    assert "GROQ_API_KEY" in section_five, "the report has to say why a model was called"
    assert "groq" in section_five
    assert "secret-value-not-to-be-printed" not in report

    events = _audit_events(config, "auto-pick")
    selected = [event for event in events if event["action"] == "llm_provider_selected"]
    assert selected, "the automatic choice has to be in the audit trail"
    assert selected[0]["metadata"]["provider"] == "groq"
    assert selected[0]["metadata"]["key_env"] == "GROQ_API_KEY"
    assert "secret-value-not-to-be-printed" not in json.dumps(events)


def test_auto_with_no_key_stays_deterministic_and_says_so(tmp_path, monkeypatch):
    _clear_provider_keys(monkeypatch)
    config = RunConfig(root=str(tmp_path / "runs"))
    outcome = run_task(_task("auto-none"), config, corpus_dir=CORPUS_DIR)
    assert outcome["status"] == "completed"
    section_five = _report_section(_report_text(config, "auto-none"), 5)
    from rscholar.i18n import t as translate
    assert translate("review_provider_none", "ar") in section_five
    assert translate("review_mode_deterministic", "ar") in section_five
    assert not [event for event in _audit_events(config, "auto-none")
                if event["action"].startswith("llm:call")]


def test_a_named_backend_wins_over_auto(tmp_path, monkeypatch):
    from rscholar.llm import providers as providers_module

    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(providers_module, "OpenAICompatibleClient", _FakeProvider)
    config = RunConfig(root=str(tmp_path / "runs"), llm_backend="ollama")
    run_task(_task("named"), config, corpus_dir=CORPUS_DIR)
    from rscholar.i18n import t as translate
    section_five = _report_section(_report_text(config, "named"), 5)
    assert translate("review_provider_auto", "ar").split("{")[0].strip() not in section_five
    assert not [event for event in _audit_events(config, "named")
                if event["action"] == "llm_provider_selected"]


def test_a_key_file_does_not_let_auto_guess_the_provider(tmp_path, monkeypatch):
    _clear_provider_keys(monkeypatch)
    key_file = tmp_path / "groq.key"
    key_file.write_text("k\n", encoding="utf-8")
    config = RunConfig(root=str(tmp_path / "runs"), llm_api_key_file=str(key_file))
    outcome = run_task(_task("auto-keyfile"), config, corpus_dir=CORPUS_DIR)
    assert outcome["status"] == "completed"
    section_five = _report_section(_report_text(config, "auto-keyfile"), 5)
    from rscholar.i18n import t as translate
    assert translate("review_provider_none", "ar") in section_five


def test_the_auto_order_is_the_declaration_order():
    from rscholar.llm.providers import AUTO_ORDER, detect_provider
    assert AUTO_ORDER == ("openai", "groq", "openrouter", "gemini")
    assert detect_provider({"OPENAI_API_KEY": "a", "GROQ_API_KEY": "b"}) == ("openai", "OPENAI_API_KEY")
    assert detect_provider({"GEMINI_API_KEY": "c"}) == ("gemini", "GEMINI_API_KEY")
    assert detect_provider({}) == ("", "")
