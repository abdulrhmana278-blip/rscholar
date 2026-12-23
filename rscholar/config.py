"""Runtime configuration for a research run (no external dependency on file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_ROOT = os.environ.get("RSCHOLAR_RUNS_DIR", "runs")


@dataclass
class RunConfig:
    """Everything the system needs that is not part of the task contract."""

    root: str = DEFAULT_ROOT
    user_agent: str = "rscholar/1.0 (academic multi-agent researcher; contact: researcher@example.org)"
    request_timeout_s: float = 25.0
    max_fetch_bytes: int = 6_000_000
    # a response body may be compressed: this is the cap on what it becomes
    # after decompression, which is a different (and larger) number
    max_decompressed_bytes: int = 12_000_000
    # how many redirects one request may follow before it is refused
    max_redirects: int = 5
    # a PDF is read up to these caps; the extraction is marked partial beyond
    # them instead of silently reading only the first pages
    max_pdf_pages: int = 60
    max_pdf_chars: int = 400_000
    chunk_size: int = 1400
    chunk_overlap: int = 180
    top_k: int = 6
    retrieval_backend: str = "bm25"
    # auto | none | openai | groq | openrouter | gemini | ollama | vllm |
    # lmstudio | openai-compatible. "auto" uses the first supported provider
    # whose key is in the environment, and stays deterministic when there is none.
    llm_backend: str = "auto"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key_env: str = ""
    # Experiment build only: read the key from this file instead of the
    # environment. Kept out of the published patch.
    llm_api_key_file: str = ""
    # Which extractor produces evidence: auto | deterministic | llm | both.
    # "auto" is the published behaviour (model when available, else the rules).
    llm_evidence_mode: str = "auto"
    # how many evidence items the model may return per source: fewer items means
    # a shorter reply, which is what keeps a JSON answer inside the budget
    llm_max_evidence_per_source: int = 8
    llm_referer: str = ""
    llm_title: str = ""
    llm_timeout_s: float = 60.0
    # retries on a rate limit or a server error: attempts = llm_max_retries + 1
    llm_max_retries: int = 2
    llm_retry_backoff_s: float = 1.0
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096
    llm_context_chars: int = 6000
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
