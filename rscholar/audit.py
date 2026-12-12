"""Append-only JSONL audit trail.

Every agent action lands here with its inputs hashed and its approval status,
so a reviewer can reconstruct exactly what the system did and why.
"""

from __future__ import annotations

import json
import os
import threading
from typing import List

from .schemas import AuditEvent, utc_now


class AuditLog:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._events: List[dict] = []
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def record(self, event: AuditEvent) -> AuditEvent:
        payload = event.to_dict()
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._events.append(payload)
        return event

    def log(self, agent_name: str, action: str, **kwargs) -> AuditEvent:
        return self.record(AuditEvent(agent_name=agent_name, action=action, **kwargs))

    def read(self) -> List[dict]:
        with self._lock:
            events = list(self._events)
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as handle:
                events = [json.loads(line) for line in handle if line.strip()]
        return events

    def tail(self, n: int = 20) -> List[dict]:
        return self.read()[-n:]

    def count(self) -> int:
        return len(self.read())

    def summary(self) -> dict:
        events = self.read()
        by_agent = {}
        for event in events:
            by_agent[event["agent_name"]] = by_agent.get(event["agent_name"], 0) + 1
        errors = [e for e in events if e.get("error")]
        approvals = [e for e in events if e.get("approval_required")]
        return {
            "total": len(events),
            "by_agent": by_agent,
            "errors": len(errors),
            "approval_events": len(approvals),
            "first": events[0]["timestamp"] if events else "",
            "last": events[-1]["timestamp"] if events else "",
            "generated_at": utc_now(),
        }
