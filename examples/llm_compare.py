"""Deterministic vs model-assisted: one measured comparison on the fixtures.

The same offline demo is run twice over ``fixtures/corpus``:

  * ``deterministic`` - the rule based reader only, the model is never called
  * ``llm``           - the model extracts the evidence and writes the narrative

and the difference is printed as a table and written to JSON. Nothing is
committed, published or sent anywhere.

    python3 examples/llm_compare.py --api-key-file ~/groq.key --out compare.json

The key is read from that file at run time and never printed, logged or written
into the result. A provider that refuses (bad key, exhausted quota, no network)
is a result, not a crash: the error is recorded, the script stops calling after
a few consecutive failures or after ``--max-llm-calls``, and the table says the
model run was degraded instead of quietly presenting it as a fair comparison.

  # check the harness itself with no network and no key at all
  python3 examples/llm_compare.py --scripted --out compare-scripted.json

  # one small call, to see whether the key works and what it costs
  python3 examples/llm_compare.py --api-key-file ~/groq.key --probe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.llm.client import LLMClient, LLMRequest, LLMResponse
from rscholar.llm.providers import build_llm_client, read_api_key_file
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_PROVIDER = "groq"
DEMO_TOPIC = "retrieval augmented generation evaluation"


# -- usage ---------------------------------------------------------------
def usage_numbers(usage: dict) -> dict:
    """Prompt / completion / total tokens, in either provider's spelling.

    OpenAI-compatible servers answer ``prompt_tokens`` / ``completion_tokens`` /
    ``total_tokens``; Gemini answers ``promptTokenCount`` /
    ``candidatesTokenCount`` / ``totalTokenCount``. Anything else is reported as
    absent rather than guessed at.
    """
    usage = usage or {}
    prompt = usage.get("prompt_tokens", usage.get("promptTokenCount"))
    completion = usage.get("completion_tokens", usage.get("candidatesTokenCount"))
    total = usage.get("total_tokens", usage.get("totalTokenCount"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


class MeteredClient(LLMClient):
    """Wraps the real client: counts calls and tokens, and fails cleanly.

    Two limits, both of which the caller can see in the result:

    * ``max_calls`` - a hard cap on model calls for the whole arm, so a first
      experiment cannot spend a quota by accident;
    * ``max_consecutive_failures`` - after that many failures in a row the
      wrapper stops calling the provider altogether. A rejected key would
      otherwise be retried once per source and per phase.
    """

    name = "metered"

    def __init__(self, inner: LLMClient, max_calls: int = 8, max_consecutive_failures: int = 3,
                 call_delay_s: float = 2.0, max_attempts: int = 0,
                 sleeper=time.sleep):
        self.inner = inner
        self.max_calls = max(1, int(max_calls))
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        # a free tier is limited per minute, not per run: the pause between
        # calls is what keeps a small experiment under the quota
        self.call_delay_s = max(0.0, float(call_delay_s))
        self.max_attempts = int(max_attempts or 0)
        self.sleeper = sleeper
        self.calls = 0
        self.http_attempts = 0
        self.slept_s = 0.0
        self.ok_calls = 0
        self.failed_calls = 0
        self.consecutive_failures = 0
        self.json_mode_dropped = 0
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.usage_reported_calls = 0
        self.latency_ms = 0
        self.errors = []
        self.stop_reason = ""

    # -- interface -------------------------------------------------------
    def available(self) -> bool:
        return not self.stop_reason and self.inner.available()

    def describe(self) -> dict:
        described = dict(self.inner.describe())
        described.update({"metered_calls": self.calls, "stop_reason": self.stop_reason})
        return described

    def complete(self, request: LLMRequest) -> LLMResponse:
        model = getattr(self.inner, "model", "")
        if self.stop_reason:
            return LLMResponse(available=False, error=self.stop_reason, provider=self.name, model=model)
        if self.calls >= self.max_calls:
            self.stop_reason = "call budget reached (" + str(self.max_calls) + " calls)"
            return LLMResponse(available=False, error=self.stop_reason, provider=self.name, model=model)
        if self.max_attempts and self.http_attempts >= self.max_attempts:
            self.stop_reason = "HTTP attempt budget reached (" + str(self.max_attempts) + " attempts)"
            return LLMResponse(available=False, error=self.stop_reason, provider=self.name, model=model)
        if self.calls and self.call_delay_s:
            # a pause before every call after the first
            self.sleeper(self.call_delay_s)
            self.slept_s += self.call_delay_s
        self.calls += 1
        response = self.inner.complete(request)
        self.http_attempts += max(1, int(getattr(response, "attempts", 1) or 1))
        self._record(response)
        return response

    # -- bookkeeping -----------------------------------------------------
    def _record(self, response: LLMResponse) -> None:
        self.latency_ms += int(response.latency_ms or 0)
        if getattr(response, "json_mode_dropped", False):
            self.json_mode_dropped += 1
        numbers = usage_numbers(response.usage)
        if any(value is not None for value in numbers.values()):
            self.usage_reported_calls += 1
            for key, value in numbers.items():
                if value:
                    self.tokens[key] += int(value)
        if response.ok:
            self.ok_calls += 1
            self.consecutive_failures = 0
            return
        self.failed_calls += 1
        self.consecutive_failures += 1
        self.errors.append({
            "call": self.calls,
            "status": int(getattr(response, "status", 0) or 0),
            "error": response.error or "empty response",
            "request_id": str(getattr(response, "request_id", "") or ""),
            "body": str(getattr(response, "error_body", "") or "")[:300],
            "model": response.model,
        })
        if self.consecutive_failures >= self.max_consecutive_failures:
            self.stop_reason = ("stopped after " + str(self.consecutive_failures)
                                + " consecutive failures: "
                                + (response.error or "empty response"))

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "http_attempts": self.http_attempts,
            "ok_calls": self.ok_calls,
            "failed_calls": self.failed_calls,
            "calls_that_reported_usage": self.usage_reported_calls,
            "tokens": dict(self.tokens),
            "latency_ms": self.latency_ms,
            "call_delay_s": self.call_delay_s,
            "slept_s": round(self.slept_s, 2),
            "json_mode_dropped": self.json_mode_dropped,
            "errors": self.errors[:5],
            "stopped_early": self.stop_reason,
            "model": getattr(self.inner, "model", ""),
            "provider": getattr(self.inner, "provider", getattr(self.inner, "name", "")),
        }


# -- one arm -------------------------------------------------------------
def build_task(task_id: str, language: str, sources: int) -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        topic_or_paper=DEMO_TOPIC,
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=sources, max_pages=6, max_steps=12,
                                        language=language, offline=True),
    )


def _read_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def collect(config: RunConfig, task_id: str, elapsed_s: float) -> dict:
    """The facts a reader compares, taken from the artefacts of one run."""
    task_dir = config.task_dir(task_id)
    state = _read_json(os.path.join(task_dir, "state.json"))
    summary = _read_json(os.path.join(task_dir, "run_summary.json"))
    report_path = os.path.join(task_dir, "report.md")
    report = ""
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as handle:
            report = handle.read()
    integrity = state.get("integrity") or {}
    counts = integrity.get("counts") or {}
    evidence = state.get("evidence") or {}
    confidences = sorted({item.get("confidence") for item in evidence.values()})
    return {
        "task_id": task_id,
        "status": summary.get("status", ""),
        "report_path": report_path,
        "task_dir": task_dir,
        "counts": {
            "sources": len(state.get("sources") or {}),
            "evidence": len(evidence),
            "verified_evidence": sum(1 for item in evidence.values() if item.get("verified")),
            "findings": len(state.get("findings") or {}),
            "report_words": len(report.split()),
            "confidence_values": confidences,
        },
        "integrity": {
            "numbers_scanned": counts.get("numbers_scanned", 0),
            "numbers_by_origin": integrity.get("numbers_by_origin", {}),
            "flagged_numbers": counts.get("flagged_numbers", 0),
            "unverified_evidence": counts.get("unverified_evidence", 0),
            "unresolved_markers": counts.get("unresolved_markers", 0),
            "issues": integrity.get("issues", 0),
        },
        "wall_seconds": round(elapsed_s, 2),
    }


def run_arm(name: str, config: RunConfig, task_id: str, corpus: str, language: str,
            sources: int, client: LLMClient | None) -> dict:
    """One run. A crash is captured and reported, never raised past the caller."""
    started = time.time()
    try:
        outcome = run_task(build_task(task_id, language, sources), config,
                           corpus_dir=corpus, llm_client=client)
        result = collect(config, task_id, time.time() - started)
        result["phases"] = [{"phase": phase.phase, "summary": phase.summary}
                            for phase in outcome["phases"]]
        result["error"] = ""
    except Exception as exc:                      # noqa: BLE001 - a result, not a crash
        result = collect(config, task_id, time.time() - started)
        result["error"] = type(exc).__name__ + ": " + str(exc)
        result["traceback"] = traceback.format_exc(limit=6)
    result["arm"] = name
    return result


# -- reporting -----------------------------------------------------------
def comparison_rows(deterministic: dict, llm: dict, settings: dict | None = None) -> list:
    def value(run, *keys, default=0):
        node = run
        for key in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(key, default)
        return node

    specs = [
        ("status", ("status",), None),
        ("sources", ("counts", "sources"), "num"),
        ("evidence items", ("counts", "evidence"), "num"),
        ("verified evidence", ("counts", "verified_evidence"), "num"),
        ("findings", ("counts", "findings"), "num"),
        ("report words", ("counts", "report_words"), "num"),
        ("numbers scanned", ("integrity", "numbers_scanned"), "num"),
        ("numbers: evidence quote", ("integrity", "numbers_by_origin", "evidence"), "num"),
        ("numbers: source text", ("integrity", "numbers_by_origin", "source_text"), "num"),
        ("numbers: system", ("integrity", "numbers_by_origin", "system"), "num"),
        ("numbers: unsupported", ("integrity", "flagged_numbers"), "num"),
        ("unverified evidence", ("integrity", "unverified_evidence"), "num"),
        ("unresolved markers", ("integrity", "unresolved_markers"), "num"),
        ("wall seconds", ("wall_seconds",), "num"),
    ]
    rows = []
    for label, setting in (settings or {}).items():
        rows.append({"metric": label, "deterministic": "", "llm": setting, "delta": None})
    for label, keys, kind in specs:
        left = value(deterministic, *keys)
        right = value(llm, *keys)
        row = {"metric": label, "deterministic": left, "llm": right}
        if kind == "num":
            try:
                row["delta"] = round(float(right) - float(left), 2)
            except (TypeError, ValueError):
                row["delta"] = None
        else:
            row["delta"] = None
        rows.append(row)
    return rows


def _delta_text(row: dict) -> str:
    if row["delta"] in (None, 0):
        return ""
    return ("+" + str(row["delta"])) if row["delta"] > 0 else str(row["delta"])


def print_table(rows: list) -> None:
    labels = [str(row["metric"]) for row in rows] + ["metric"]
    left = [str(row["deterministic"]) for row in rows] + ["deterministic"]
    right = [str(row["llm"]) for row in rows] + ["llm"]
    deltas = [_delta_text(row) for row in rows] + ["delta"]
    w0, w1, w2, w3 = (max(len(value) for value in column) + 1
                      for column in (labels, left, right, deltas))
    print("")
    print("| " + "metric".ljust(w0) + "| " + "deterministic".ljust(w1)
          + "| " + "llm".ljust(w2) + "| " + "delta".ljust(w3) + "|")
    print("|" + "-" * (w0 + 2) + "|" + "-" * (w1 + 2) + "|" + "-" * (w2 + 2)
          + "|" + "-" * (w3 + 2) + "|")
    for row, delta in zip(rows, deltas[:-1]):
        print("| " + str(row["metric"]).ljust(w0)
              + "| " + str(row["deterministic"]).ljust(w1)
              + "| " + str(row["llm"]).ljust(w2)
              + "| " + delta.ljust(w3) + "|")


def print_usage(meter: MeteredClient) -> None:
    data = meter.as_dict()
    print("")
    print("model calls: " + str(data["calls"]) + " (" + str(data["ok_calls"]) + " ok, "
          + str(data["failed_calls"]) + " failed), HTTP attempts: " + str(data["http_attempts"]))
    if data["call_delay_s"]:
        print("call delay: " + str(data["call_delay_s"]) + " s (waited "
              + str(data["slept_s"]) + " s in total)")
    if data["json_mode_dropped"]:
        print("json mode dropped after a 400: " + str(data["json_mode_dropped"]) + " call(s)")
    if data["calls_that_reported_usage"]:
        tokens = data["tokens"]
        print("tokens: prompt " + str(tokens["prompt_tokens"])
              + ", completion " + str(tokens["completion_tokens"])
              + ", total " + str(tokens["total_tokens"])
              + " (over " + str(data["calls_that_reported_usage"]) + " calls)")
    else:
        print("tokens: the provider did not return usage for any call")
    print("model time: " + str(round(data["latency_ms"] / 1000.0, 2)) + " s")
    if data["stopped_early"]:
        print("stopped early: " + data["stopped_early"])
    for error in data["errors"]:
        line = "  call " + str(error["call"]) + " failed"
        if error.get("status"):
            line += " (HTTP " + str(error["status"]) + ")"
        line += ": " + str(error["error"])
        print(line)
        if error.get("request_id"):
            print("    request id: " + str(error["request_id"]))


# -- probe ---------------------------------------------------------------
def probe(config: RunConfig) -> int:
    """One small call: does the key work, and what does a call cost?"""
    client = build_llm_client(config)
    described = client.describe()
    print("provider: " + str(described.get("provider")) + "  model: " + str(described.get("model")))
    print("base url: " + str(described.get("base_url")))
    print("key present: " + str(bool(described.get("authenticated"))))
    meter = MeteredClient(client, max_calls=1, max_consecutive_failures=1, call_delay_s=0)
    request = LLMRequest(system_prompt='Answer with one JSON object: {"ok": true}',
                         user_payload="Reply with that object and nothing else.",
                         max_tokens=32, response_format="json")
    started = time.time()
    response = meter.complete(request)
    print("round trip: " + str(round((time.time() - started) * 1000)) + " ms")
    if response.ok:
        print("reply: " + response.text.strip()[:120])
    else:
        print("failed: " + (response.error or "empty response"))
    print_usage(meter)
    return 0 if response.ok else 1


# -- main ----------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="run the deterministic and the model-assisted demo on the same fixtures")
    parser.add_argument("--api-key-file", default="",
                        help="file holding the API key (read at run time, never printed)")
    parser.add_argument("--llm", default=DEFAULT_PROVIDER, help="provider name (default: groq)")
    parser.add_argument("--llm-model", default=DEFAULT_MODEL, help="model name")
    parser.add_argument("--llm-base-url", default="", help="override the provider base URL")
    parser.add_argument("--llm-mode", default="llm", choices=["llm", "both"],
                        help="llm arm extraction mode: llm only, or rules + model")
    parser.add_argument("--corpus", default=os.path.join(ROOT, "fixtures", "corpus"))
    parser.add_argument("--out", default="compare.json", help="where the JSON result is written")
    parser.add_argument("--root", default=os.path.join(ROOT, "runs", "compare"),
                        help="output root for the two runs")
    parser.add_argument("--lang", default="en", choices=["en", "ar"])
    parser.add_argument("--sources", type=int, default=5)
    parser.add_argument("--max-llm-calls", type=int, default=8,
                        help="hard cap on model calls in the llm arm")
    parser.add_argument("--max-consecutive-failures", type=int, default=3,
                        help="stop calling the provider after this many failures in a row")
    parser.add_argument("--max-completion-tokens", type=int, default=4096,
                        help="output token budget per call; a reasoning model spends part of it "
                             "before the JSON starts, so a small budget truncates the reply")
    parser.add_argument("--max-evidence-per-source", type=int, default=8,
                        help="how many evidence items the model may return per source "
                             "(fewer items, shorter reply)")
    parser.add_argument("--call-delay", type=float, default=None,
                        help="seconds to wait between model calls (free tiers are limited per minute; "
                             "default 2.0, or 0 with --scripted)")
    parser.add_argument("--max-retries", type=int, default=2,
                        help="retries per call on a rate limit or a server error (attempts = retries + 1)")
    parser.add_argument("--retry-backoff", type=float, default=1.0,
                        help="first backoff in seconds; it doubles on each retry unless Retry-After says otherwise")
    parser.add_argument("--max-http-attempts", type=int, default=0,
                        help="cap on HTTP attempts for the llm arm, retries included "
                             "(0 = max-llm-calls x (max-retries + 1))")
    parser.add_argument("--scripted", action="store_true",
                        help="use the offline scripted model instead of a real provider")
    parser.add_argument("--probe", action="store_true",
                        help="make one small call and exit, to check the key and its cost")
    args = parser.parse_args(argv)

    if args.call_delay is None:
        args.call_delay = 0.0 if args.scripted else 2.0

    config = RunConfig(root=args.root)
    config.llm_backend = args.llm
    config.llm_model = args.llm_model
    config.llm_base_url = args.llm_base_url
    config.llm_evidence_mode = args.llm_mode
    config.llm_max_retries = max(0, args.max_retries)
    config.llm_max_tokens = max(1, args.max_completion_tokens)
    config.llm_max_evidence_per_source = max(1, args.max_evidence_per_source)
    config.llm_retry_backoff_s = max(0.0, args.retry_backoff)
    if args.api_key_file:
        config.llm_api_key_file = args.api_key_file

    if not args.scripted:
        if not args.api_key_file:
            print("no key: pass --api-key-file PATH (or --scripted to check the harness offline)")
            return 2
        try:
            read_api_key_file(args.api_key_file)
        except ValueError as exc:
            print(str(exc))
            return 2

    if args.probe:
        return probe(config)

    print("rscholar comparison: deterministic vs " + args.llm + "/" + args.llm_model)
    print("corpus: " + args.corpus)
    print("runs: " + args.root)
    warnings = []

    # arm 1 - deterministic only
    det_config = RunConfig(root=args.root)
    det_config.llm_backend = "none"
    det_config.llm_evidence_mode = "deterministic"
    deterministic = run_arm("deterministic", det_config, "compare-deterministic",
                            args.corpus, args.lang, args.sources, client=None)

    # arm 2 - the model in the loop
    meter = None
    if args.scripted:
        if HERE not in sys.path:                       # run as a module, not as a script
            sys.path.insert(0, HERE)
        from llm_assisted_run import ScriptedModel     # noqa: WPS433 - sibling example
        inner = ScriptedModel()
    else:
        try:
            inner = build_llm_client(config)
        except ValueError as exc:
            print(str(exc))
            return 2
    if not inner.available():
        warnings.append("the model client is not configured, the llm arm would run empty")
    max_attempts = args.max_http_attempts or args.max_llm_calls * (args.max_retries + 1)
    meter = MeteredClient(inner, max_calls=args.max_llm_calls,
                          max_consecutive_failures=args.max_consecutive_failures,
                          call_delay_s=args.call_delay, max_attempts=max_attempts)
    llm = run_arm("llm", config, "compare-llm", args.corpus, args.lang, args.sources, client=meter)

    if llm.get("error"):
        warnings.append("the llm arm raised: " + llm["error"])
    if meter.failed_calls:
        warnings.append(str(meter.failed_calls) + " model call(s) failed"
                        + ("; " + meter.stop_reason if meter.stop_reason else ""))
    if args.scripted:
        warnings.append("scripted model: these numbers test the harness, not a real model")
    if not meter.calls:
        warnings.append("the llm arm made no model call at all")
    llm_degraded = bool(meter.failed_calls) or not meter.calls
    if llm_degraded:
        warnings.append("the llm arm is degraded: read the deltas as a failure report, "
                        "not as a comparison of quality")

    rows = comparison_rows(deterministic, llm, settings={
        "max completion tokens": config.llm_max_tokens,
        "max evidence / source": config.llm_max_evidence_per_source,
        "max retries": config.llm_max_retries,
        "call delay (s)": args.call_delay,
    })
    print_table(rows)
    if meter is not None:
        print_usage(meter)
    if warnings:
        print("")
        print("warnings:")
        for warning in warnings:
            print("  - " + warning)
    print("")
    print("deterministic report: " + deterministic.get("report_path", ""))
    print("llm report:           " + llm.get("report_path", ""))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "provider": "scripted" if args.scripted else args.llm,
            "model": args.llm_model,
            "base_url": args.llm_base_url or "(provider default)",
            "corpus": os.path.abspath(args.corpus),
            "language": args.lang,
            "llm_evidence_mode": args.llm_mode,
            "max_llm_calls": args.max_llm_calls,
            "max_http_attempts": max_attempts,
            "max_retries": args.max_retries,
            "retry_backoff_s": args.retry_backoff,
            "call_delay_s": args.call_delay,
            "max_completion_tokens": config.llm_max_tokens,
            "max_evidence_per_source": config.llm_max_evidence_per_source,
            "max_consecutive_failures": args.max_consecutive_failures,
            "key_from_file": bool(args.api_key_file),
        },
        "runs": {"deterministic": deterministic, "llm": llm},
        "llm_usage": meter.as_dict() if meter is not None else {},
        "llm_degraded": llm_degraded,
        "comparison": rows,
        "warnings": warnings,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("")
    print("written: " + os.path.abspath(args.out))
    return 0 if not (deterministic.get("error") or llm.get("error")) else 1


if __name__ == "__main__":
    sys.exit(main())
