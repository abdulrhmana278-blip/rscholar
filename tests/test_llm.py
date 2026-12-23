"""The LLM layer: the model may propose, the guard decides.

These tests use a scripted provider, so they never touch the network and stay
deterministic. They cover the four invariants:

1. a model quote that is not in the source text never becomes evidence,
2. a model finding that cites evidence which does not exist is dropped,
3. a model sentence that carries an ungrounded number or marker is removed,
4. when the model is unavailable or not approved, the deterministic path runs.
"""

from __future__ import annotations

import json
import os

from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.llm.client import LLMClient, LLMRequest, LLMResponse, NullClient, extract_json
from rscholar.llm.context import BoundedContext
from rscholar.llm.grounding import GroundingGuard
from rscholar.llm.providers import OpenAICompatibleClient
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode

CHUNKING_QUOTE = ("We compare five chunking strategies on the same corpus and the same retriever, "
                   "and we hold the generator fixed, so that the measured differences are "
                   "attributable to the chunking decisions alone.")
RAGEVAL_QUOTE = ("In this paper we evaluate four retrieval configurations and one parametric baseline "
                  "on a fixed question set.")


class ScriptedClient(LLMClient):
    """Test double: answers per prompt family and records every call."""

    name = "scripted"

    def __init__(self, extraction: str = None, critique: str = None, narrative: str = None,
                 available: bool = True):
        self.extraction = extraction
        self.critique = critique
        self.narrative = narrative
        self._available = available
        self.calls = []

    def available(self) -> bool:
        return self._available

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if not self._available:
            return LLMResponse(available=False, error="scripted provider offline")
        if "evidence extraction engine" in request.system_prompt:
            return LLMResponse(text=self.extraction or "{}", model="scripted", provider=self.name)
        if "critical reviewer" in request.system_prompt:
            return LLMResponse(text=self.critique or "{}", model="scripted", provider=self.name)
        if "academic synthesis" in request.system_prompt:
            return LLMResponse(text=self.narrative or "{}", model="scripted", provider=self.name)
        return LLMResponse(text="{}", model="scripted", provider=self.name)


def _task(task_id: str) -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=12, offline=True),
    )


def _state(config: RunConfig, task_id: str) -> dict:
    with open(os.path.join(config.task_dir(task_id), "state.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _report(config: RunConfig, task_id: str) -> str:
    with open(os.path.join(config.task_dir(task_id), "report.md"), encoding="utf-8") as handle:
        return handle.read()


def _audit(config: RunConfig, task_id: str) -> list:
    path = os.path.join(config.task_dir(task_id), "audit.jsonl")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# -- 1. the reader keeps only verbatim model evidence -----------------------
def test_model_quote_absent_from_source_is_dropped(tmp_path, corpus_dir):
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "chunking is the variable"},
        {"section": "results", "quote_excerpt": "The system outperforms every baseline by 42 points.",
         "claim": "fabricated", "confidence": 0.9},
    ]})
    client = ScriptedClient(extraction=extraction)
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("llm-reader"), config, corpus_dir=corpus_dir, llm_client=client)
    assert outcome["status"] == "completed"

    state = _state(config, "llm-reader")
    quotes = [item["quote_excerpt"] for item in state["evidence"].values()]
    assert "The system outperforms every baseline by 42 points." not in quotes
    assert any(item["locator"].get("kind") == "llm" for item in state["evidence"].values())

    events = _audit(config, "llm-reader")
    assert any(event["action"] == "llm_quote_rejected" for event in events)
    assert any(event["action"] == "llm:call" for event in events)


# -- 2. the reviewer drops findings that cite nothing -----------------------
def test_model_findings_without_existing_evidence_are_dropped(tmp_path, corpus_dir):
    """A model finding must rest on an [E#] that exists, or it does not exist.

    Two ways to fail that: cite an id nobody issued, or cite nothing at all.
    Both are dropped; a finding that does cite the source's evidence survives.
    """
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]})
    critique = json.dumps({"findings": [
        {"category": "methodology", "severity": "medium", "target_ref": "S1",
         "rationale": "The design does not control for the retriever quality.",
         "recommendation": "Hold the retriever fixed.", "evidence_ids": ["E999"]},
        {"category": "gap", "severity": "low", "target_ref": "S1",
         "rationale": "Generalisability to other domains is not discussed.",
         "recommendation": "Add a second domain.", "evidence_ids": []},
        {"category": "methodology", "severity": "low", "target_ref": "S1",
         "rationale": "The chunk overlap is never justified against the corpus size.",
         "recommendation": "Report the overlap sweep.", "evidence_ids": ["E1"]},
    ]})
    client = ScriptedClient(extraction=extraction, critique=critique)
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("llm-reviewer"), config, corpus_dir=corpus_dir, llm_client=client)
    assert outcome["status"] == "completed"

    state = _state(config, "llm-reviewer")
    model_findings = [f for f in state["findings"].values() if "llm" in f["detected_by"]]
    assert model_findings, "the cited model finding must reach the report"
    assert all(f["evidence_ids"] for f in model_findings)
    assert not any(f["evidence_ids"] == ("E999",) for f in state["findings"].values())
    assert not any("Generalisability" in f["rationale"] for f in state["findings"].values())
    events = _audit(config, "llm-reviewer")
    assert any(event["action"] == "llm_finding_rejected" for event in events)


def test_model_finding_with_ungrounded_number_is_marked_unverified(tmp_path, corpus_dir):
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]})
    critique = json.dumps({"findings": [
        {"category": "methodology", "severity": "medium", "target_ref": "S1",
         "rationale": "The reported gain of 97% is not reproducible.",
         "recommendation": "Publish the seeds.", "evidence_ids": ["E1"]},
    ]})
    client = ScriptedClient(extraction=extraction, critique=critique)
    config = RunConfig(root=str(tmp_path))
    run_task(_task("llm-unverified"), config, corpus_dir=corpus_dir, llm_client=client)
    state = _state(config, "llm-unverified")
    model_findings = [f for f in state["findings"].values() if "llm" in f["detected_by"]]
    assert model_findings
    assert model_findings[0]["supported"] is False
    assert "97%" in model_findings[0]["rationale"]


# -- 3. the synthesis drops ungrounded sentences ----------------------------
def test_ungrounded_model_sentence_is_removed_from_the_report(tmp_path, corpus_dir):
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]})
    narrative = json.dumps({
        "executive_bullets": [
            "يتفق المصدران على أن إعداد المُجزِّئات هو المتغير الأهم [S1].",
            "The corpus reached 99% coverage and every baseline was beaten [S1].",
        ],
        "themes": [{"theme": "chunking", "paragraph": "تقارن الدراسات أثر المُجزِّئات [S1]."}],
        "gaps": ["لا يوجد تغطية لقطاعات عربية [S1]."],
    })
    client = ScriptedClient(extraction=extraction, narrative=narrative)
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("llm-synthesis"), config, corpus_dir=corpus_dir, llm_client=client)
    assert outcome["status"] == "completed"

    report = _report(config, "llm-synthesis")
    assert "99% coverage" not in report
    assert "يتفق المصدران" in report
    assert "ملحق ج" in report
    assert "رقابة مخرجات النموذج" in report


def test_model_marker_that_does_not_resolve_is_removed(tmp_path, corpus_dir):
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]})
    narrative = json.dumps({
        "executive_bullets": [
            "تدعم النتيجة كما في [S99] أن التقييم غير كافٍ.",
            "تدعم النتيجة كما في [S1] أن التقييم غير كافٍ.",
        ],
    })
    client = ScriptedClient(extraction=extraction, narrative=narrative)
    config = RunConfig(root=str(tmp_path))
    run_task(_task("llm-marker"), config, corpus_dir=corpus_dir, llm_client=client)
    report = _report(config, "llm-marker")
    assert "[S99]" not in report


# -- 4. governance ---------------------------------------------------------
def test_model_call_is_gated_and_audited(tmp_path, corpus_dir):
    extraction = json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]})
    client = ScriptedClient(extraction=extraction)
    config = RunConfig(root=str(tmp_path))
    run_task(_task("llm-gate"), config, corpus_dir=corpus_dir, llm_client=client)
    events = _audit(config, "llm-gate")
    approvals = [e for e in events if e["action"] == "approval:llm_call_external"]
    assert approvals
    assert approvals[0]["approval_required"] is True
    assert any(e["action"] == "llm:call" for e in events)


def test_blocked_model_call_falls_back_to_the_deterministic_path(tmp_path, corpus_dir):
    from rscholar.agents.base import AgentContext
    from rscholar.agents.orchestrator import OrchestratorAgent
    from rscholar.approval import ApprovalDecision, ApprovalPolicy, Approver, HumanApprovalGate
    from rscholar.audit import AuditLog
    from rscholar.state import SharedState
    from rscholar.tools.browser import BrowserTool, UrllibFetcher
    from rscholar.tools.retrieval import LocalIndex
    from rscholar.tools.sources import build_backends

    config = RunConfig(root=str(tmp_path))
    config.ensure_task_dir("llm-denied")
    audit = AuditLog(os.path.join(config.task_dir("llm-denied"), "audit.jsonl"))
    class DenyModelApprover(Approver):
        """Denies model calls only; everything else is approved."""

        name = "deny-model"

        def decide(self, request, risk):
            if request.action == "llm_call_external":
                return ApprovalDecision(False, "denied", "test", "model use denied", request)
            return ApprovalDecision(True, "approved", "test", "ok", request)

    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=DenyModelApprover(), audit=audit,
                             workspace_root=config.root)
    task = ResearchTask(
        task_id="llm-denied",
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=2, max_pages=4, max_steps=12, offline=True),
    )
    shared = SharedState(task, config, audit, gate)
    browser = BrowserTool(fetcher=UrllibFetcher(), config=config, gate=gate, audit=audit,
                          allowed_domains=task.constraints.allowed_domains, max_pages=4)
    client = ScriptedClient(extraction=json.dumps({"evidence": [
        {"section": "abstract", "quote_excerpt": CHUNKING_QUOTE, "claim": "c"}]}))
    ctx = AgentContext(shared=shared, config=config, audit=audit, gate=gate, browser=browser,
                       backends=build_backends(offline=True, corpus_dir=corpus_dir),
                       index=LocalIndex(), llm=client)
    outcome = OrchestratorAgent(config, audit).run(ctx)
    assert outcome["status"] == "completed"
    state = shared.state.to_dict()
    assert state["evidence"], "the deterministic path must still produce evidence"
    assert all(item["locator"].get("kind") != "llm" for item in state["evidence"].values())
    events = _audit(config, "llm-denied")
    assert any(event["action"] == "llm_blocked" for event in events)
    assert not any(event["action"] == "llm:call" for event in events)


def test_unavailable_model_falls_back_to_the_deterministic_path(tmp_path, corpus_dir):
    client = ScriptedClient(available=False)
    config = RunConfig(root=str(tmp_path))
    outcome = run_task(_task("llm-offline"), config, corpus_dir=corpus_dir, llm_client=client)
    assert outcome["status"] == "completed"
    state = _state(config, "llm-offline")
    assert state["evidence"]
    assert all(item["locator"].get("kind") != "llm" for item in state["evidence"].values())


# -- 5. the bounded context and the guard in isolation ---------------------
def test_bounded_context_respects_the_character_budget(corpus_dir):
    from rscholar.tools.retrieval import LocalIndex
    index = LocalIndex()
    index.add_document("S1", "chunking strategies decide what the retriever sees. " * 40)
    index.add_document("S2", "evaluation of retrieval augmented generation systems. " * 40)
    bundle = BoundedContext(index, max_chars=400, max_items=4).build("retrieval evaluation")
    assert bundle.chars <= 400
    assert len(bundle.items) <= 4
    assert [item.ref for item in bundle.items] == ["C" + str(i + 1) for i in range(len(bundle.items))]


def test_grounding_guard_flags_quotes_numbers_and_markers():
    corpus = {"S1": "the corpus contains 18,300 technical documents"}
    guard = GroundingGuard(corpus, {"S1", "E1"})
    issues = guard.check_text("The corpus holds 18,300 documents [S1] and 99% coverage [S9]")
    kinds = {issue.kind for issue in issues}
    assert "number" in kinds
    assert "marker" in kinds
    clean, found = guard.sanitize("The corpus holds 18,300 documents [S1] and 99% coverage [S1].")
    assert "99%" not in clean
    # a sentence that carries one ungrounded claim is dropped as a whole,
    # never patched: partial edits would create new unverified text
    assert clean == ""
    assert found


def test_extract_json_handles_fenced_and_wrapped_replies():
    assert extract_json('{"a": 1}') == {"a": 1}
    fence = chr(96)
    assert extract_json(fence + "json\n{\"a\": 2}\n" + fence) == {"a": 2}
    assert extract_json('sure, here you go: {"a": 3} done') == {"a": 3}
    assert extract_json("not json at all") is None


# -- 6. the provider protocol ----------------------------------------------
def test_openai_compatible_provider_parses_a_response():
    def transport(url, payload, headers, timeout):
        assert url.endswith("/chat/completions")
        assert payload["temperature"] == 0.0
        assert payload["messages"][0]["role"] == "system"
        return 200, {"choices": [{"message": {"content": '{"evidence": []}'}}],
                     "usage": {"total_tokens": 42}}

    client = OpenAICompatibleClient(base_url="http://127.0.0.1:1234/v1", model="m", transport=transport)
    response = client.complete(LLMRequest(system_prompt="s", user_payload="u"))
    assert response.ok
    assert response.text == '{"evidence": []}'
    assert response.usage["total_tokens"] == 42


def test_openai_compatible_provider_reports_failures():
    def failing(url, payload, headers, timeout):
        raise OSError("connection refused")

    client = OpenAICompatibleClient(base_url="http://127.0.0.1:1234/v1", model="m", transport=failing)
    response = client.complete(LLMRequest(system_prompt="s", user_payload="u"))
    assert not response.ok
    assert "connection refused" in response.error


def test_null_client_is_never_available():
    assert NullClient().available() is False
    assert not NullClient().complete(LLMRequest(system_prompt="s", user_payload="u")).ok
