"""Runtime configuration for a research run (no external dependency on file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_ROOT = os.environ.get("RSCHOLAR_RUNS_DIR", "/workspace/research-agent/runs")


@dataclass
class RunConfig:
    """Everything the system needs that is not part of the task contract."""

    root: str = DEFAULT_ROOT
    user_agent: str = "rscholar/1.0 (academic multi-agent researcher; contact: researcher@example.org)"
    request_timeout_s: float = 25.0
    max_fetch_bytes: int = 6_000_000
    chunk_size: int = 1400
    chunk_overlap: int = 180
    top_k: int = 6
    retrieval_backend: str = "bm25"
    llm_backend: str = "none"          # none | minimax | openai
    approval_mode: str = "auto"         # auto | interactive | deny
    politeness_delay_s: float = 1.0
    extra: dict = field(default_factory=dict)

    def task_dir(self, task_id: str) -> str:
        return os.path.join(self.root, task_id)

    def ensure_task_dir(self, task_id: str) -> str:
        path = self.task_dir(task_id)
        os.makedirs(path, exist_ok=True)
        os.makedirs(os.path.join(path, "sources"), exist_ok=True)
        os.makedirs(os.path.join(path, "evidence"), exist_ok=True)
        return path
