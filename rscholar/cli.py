"""Command line entry point.

Examples
--------
  python -m rscholar.cli lit-review --topic "retrieval augmented generation" --sources 6
  python -m rscholar.cli review-paper --paper paper.pdf --draft draft.md
  python -m rscholar.cli demo --corpus fixtures/corpus
  python -m rscholar.cli audit --task-id demo-001
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from .agents.base import AgentContext
from .agents.orchestrator import OrchestratorAgent
from .approval import ApprovalPolicy, AutoApprover, ConsoleApprover, DenyApprover, HumanApprovalGate
from .audit import AuditLog
from .config import RunConfig
from .schemas import ResearchConstraints, ResearchTask, TaskMode
from .state import SharedState
from .tools.browser import BrowserTool, UrllibFetcher
from .tools.retrieval import LocalIndex
from .tools.sources import build_backends


def _make_approver(mode: str):
    if mode == "interactive":
        return ConsoleApprover()
    if mode == "deny":
        return DenyApprover()
    return AutoApprover()


def run_task(task: ResearchTask, config: RunConfig, corpus_dir: Optional[str] = None,
             approver_mode: str = "auto") -> dict:
    config.ensure_task_dir(task.task_id)
    audit = AuditLog(os.path.join(config.task_dir(task.task_id), "audit.jsonl"))
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=_make_approver(approver_mode),
                             audit=audit, workspace_root=config.root)
    shared = SharedState(task, config, audit, gate)
    browser = BrowserTool(
        fetcher=UrllibFetcher(config.user_agent),
        config=config,
        gate=gate,
        audit=audit,
        allowed_domains=task.constraints.allowed_domains,
        max_pages=task.constraints.max_pages,
    )
    backends = build_backends(offline=task.constraints.offline, corpus_dir=corpus_dir,
                              user_agent=config.user_agent)
    ctx = AgentContext(shared=shared, config=config, audit=audit, gate=gate,
                       browser=browser, backends=backends, index=LocalIndex())
    orchestrator = OrchestratorAgent(config, audit)
    outcome = orchestrator.run(ctx)
    shared.save()
    return outcome


def _build_task(args, mode: TaskMode) -> ResearchTask:
    constraints = ResearchConstraints(
        max_steps=args.steps,
        max_sources=args.sources,
        max_pages=args.pages,
        citation_style=args.style,
        offline=getattr(args, "offline", False),
    )
    paper = getattr(args, "paper", None)
    topic = getattr(args, "topic", None) or (paper or "")
    return ResearchTask(
        task_id=args.task_id,
        topic_or_paper=topic,
        mode=mode,
        constraints=constraints,
        target_path=paper,
        draft_path=getattr(args, "draft", None),
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="rscholar", description="Multi-agent academic research and paper review")
    parser.add_argument("--root", default=None, help="output root for run artefacts")
    parser.add_argument("--approval", default="auto", choices=["auto", "interactive", "deny"])
    sub = parser.add_subparsers(dest="command", required=True)

    lit = sub.add_parser("lit-review", help="literature review on a topic")
    lit.add_argument("--topic", required=True)
    lit.add_argument("--task-id", default=None)
    lit.add_argument("--sources", type=int, default=6)
    lit.add_argument("--pages", type=int, default=12)
    lit.add_argument("--steps", type=int, default=12)
    lit.add_argument("--style", default="apa")
    lit.add_argument("--offline", action="store_true")
    lit.add_argument("--corpus", default=None)

    paper = sub.add_parser("review-paper", help="critical review of a submitted paper")
    paper.add_argument("--paper", required=True)
    paper.add_argument("--draft", default=None)
    paper.add_argument("--task-id", default=None)
    paper.add_argument("--sources", type=int, default=4)
    paper.add_argument("--pages", type=int, default=8)
    paper.add_argument("--steps", type=int, default=12)
    paper.add_argument("--style", default="apa")
    paper.add_argument("--offline", action="store_true")
    paper.add_argument("--corpus", default=None)

    demo = sub.add_parser("demo", help="run the offline reference scenario")
    demo.add_argument("--task-id", default="demo-001")
    demo.add_argument("--corpus", default="fixtures/corpus")
    demo.add_argument("--sources", type=int, default=5)
    demo.add_argument("--pages", type=int, default=6)
    demo.add_argument("--steps", type=int, default=12)
    demo.add_argument("--style", default="apa")

    audit = sub.add_parser("audit", help="show the audit trail of a run")
    audit.add_argument("--task-id", required=True)
    audit.add_argument("--tail", type=int, default=20)

    args = parser.parse_args(argv)
    config = RunConfig(root=args.root or RunConfig.root)

    if args.command == "audit":
        path = os.path.join(config.task_dir(args.task_id), "audit.jsonl")
        log = AuditLog(path)
        events = log.read()
        print("events: " + str(len(events)))
        for event in events[-args.tail:]:
            print(event["timestamp"], "|", event["agent_name"], "|", event["action"], "|",
                  event.get("output_summary", "")[:90], "|", event.get("approval_status", ""))
        return 0

    if args.command == "lit-review":
        task = _build_task(args, TaskMode.LITERATURE_REVIEW)
    elif args.command == "review-paper":
        task = _build_task(args, TaskMode.PAPER_REVIEW)
    else:
        args.offline = True
        args.topic = "retrieval augmented generation evaluation"
        task = _build_task(args, TaskMode.LITERATURE_REVIEW)
    if getattr(args, "task_id", None) is None:
        task.task_id = ("lit-" if task.mode == TaskMode.LITERATURE_REVIEW else "paper-") + str(abs(hash(task.topic_or_paper)) % 100000)

    outcome = run_task(task, config, corpus_dir=getattr(args, "corpus", None),
                       approver_mode=args.approval)
    print("status: " + outcome["status"])
    for phase in outcome["phases"]:
        print("  phase " + phase.phase + ": " + phase.summary)
    print("report: " + outcome["report"])
    print("artifacts: " + str(config.task_dir(task.task_id)))
    return 0 if outcome["status"] in ("completed", "blocked") else 1


if __name__ == "__main__":
    sys.exit(main())
