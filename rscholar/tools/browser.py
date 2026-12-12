"""Controlled browser / network access layer.

Responsibilities:
* fetch pages and PDFs with explicit timeouts and byte caps,
* honour an allow-list of academic domains (everything else needs a human),
* respect robots.txt for crawls,
* never loop: every visited URL is tracked and the page budget is enforced,
* route every request through the HumanApprovalGate and the audit trail.
"""

from __future__ import annotations

import gzip
import io
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from ..approval import HumanApprovalGate
from ..audit import AuditLog
from ..config import RunConfig
from .text import html_to_text


@dataclass
class FetchResult:
    url: str
    final_url: str = ""
    status: int = 0
    content_type: str = ""
    text: str = ""
    raw: bytes = b""
    elapsed_ms: int = 0
    error: str = ""
    kind: str = "page"

    @property
    def ok(self) -> bool:
        return self.status == 200 and not self.error


@dataclass
class Document:
    """A retrieved document, page-aware when the source is a PDF."""

    url: str
    title: str = ""
    text: str = ""
    pages: List[tuple] = field(default_factory=list)
    kind: str = "page"
    content_type: str = ""
    error: str = ""

    def page_count(self) -> int:
        return len(self.pages)


class UrllibFetcher:
    """Minimal HTTP client built on the standard library."""

    def __init__(self, user_agent: str = "rscholar/1.0"):
        self.user_agent = user_agent

    def fetch(self, url: str, timeout: float = 25.0, max_bytes: int = 6_000_000) -> FetchResult:
        started = time.time()
        request = urllib.request.Request(url, headers={
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
            "Accept-Encoding": "gzip, deflate",
        })
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    return FetchResult(url=url, final_url=response.geturl(), status=response.status,
                                       content_type=response.headers.get("Content-Type", ""),
                                       elapsed_ms=int((time.time() - started) * 1000),
                                       error="response exceeded max_bytes limit")
                raw = _decompress(raw, response.headers.get("Content-Encoding", ""))
                content_type = response.headers.get("Content-Type", "")
                charset = response.headers.get_content_charset() or "utf-8"
                text = raw.decode(charset, errors="replace")
                return FetchResult(url=url, final_url=response.geturl(), status=response.status,
                                   content_type=content_type, text=text, raw=raw,
                                   elapsed_ms=int((time.time() - started) * 1000))
        except urllib.error.HTTPError as exc:
            return FetchResult(url=url, status=exc.code, error="HTTPError " + str(exc.code),
                               elapsed_ms=int((time.time() - started) * 1000))
        except urllib.error.URLError as exc:
            return FetchResult(url=url, error="URLError " + str(exc.reason),
                               elapsed_ms=int((time.time() - started) * 1000))
        except Exception as exc:  # pragma: no cover - defensive
            return FetchResult(url=url, error=type(exc).__name__ + ": " + str(exc),
                               elapsed_ms=int((time.time() - started) * 1000))


def _decompress(raw: bytes, encoding: str) -> bytes:
    encoding = (encoding or "").lower()
    try:
        if "gzip" in encoding:
            return gzip.decompress(raw)
        if "deflate" in encoding:
            return zlib.decompress(raw, -zlib.MAX_WBITS)
    except Exception:
        return raw
    return raw


class BrowserTool:
    """Bounded, audited, approval-aware browser."""

    def __init__(self, fetcher: UrllibFetcher, config: RunConfig, gate: HumanApprovalGate,
                 audit: AuditLog, allowed_domains: tuple = (), max_pages: int = 12,
                 respect_robots: bool = True):
        self.fetcher = fetcher
        self.config = config
        self.gate = gate
        self.audit = audit
        self.allowed_domains = tuple(d.lower() for d in allowed_domains)
        self.max_pages = max_pages
        self.respect_robots = respect_robots
        self.visited: Set[str] = set()
        self.pages_fetched = 0
        self.errors: List[str] = []
        self._robots_cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._last_request_at = 0.0
        self.min_interval_s = max(0.0, float(getattr(config, "politeness_delay_s", 1.0)))

    # -- domain policy -------------------------------------------------
    def domain_of(self, url: str) -> str:
        try:
            return urllib.parse.urlparse(url).netloc.lower()
        except Exception:
            return ""

    def is_allowed_domain(self, url: str) -> bool:
        domain = self.domain_of(url)
        if not self.allowed_domains:
            return False
        return any(domain == d or domain.endswith("." + d) for d in self.allowed_domains)

    def _robots_allows(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parsed = urllib.parse.urlparse(url)
        host = parsed.netloc
        if host not in self._robots_cache:
            parser = urllib.robotparser.RobotFileParser()
            parser.set_url(parsed.scheme + "://" + host + "/robots.txt")
            try:
                parser.read()
            except Exception:
                parser = None
            self._robots_cache[host] = parser
        parser = self._robots_cache.get(host)
        if parser is None:
            return True
        try:
            return parser.can_fetch(self.fetcher.user_agent, url)
        except Exception:
            return True

    # -- the actual fetch ----------------------------------------------
    def fetch(self, url: str, kind: str = "page", allow_unknown_domain: bool = False) -> FetchResult:
        if self.pages_fetched >= self.max_pages:
            result = FetchResult(url=url, error="page budget exhausted (" + str(self.max_pages) + ")")
            self.errors.append(result.error)
            self.audit.log("browser", "fetch_skipped", output_summary=result.error, input_hash=url)
            return result

        if url in self.visited:
            result = FetchResult(url=url, error="url already visited (loop guard)")
            self.audit.log("browser", "fetch_skipped", output_summary=result.error, input_hash=url)
            return result

        allowed = self.is_allowed_domain(url)
        action = "network_read_allowed_domain" if allowed else "network_read_unknown_domain"
        decision = self.gate.check(action, resource=url,
                                   reason="retrieve academic source",
                                   details={"url": url, "kind": kind},
                                   risk=None if allowed else None)
        if decision.blocked:
            self.errors.append("blocked by human gate: " + url)
            self.audit.log("browser", "fetch_blocked", output_summary=decision.reason,
                           approval_required=True, approval_status=decision.status, input_hash=url)
            return FetchResult(url=url, error="blocked by human gate")

        if not allowed and not allow_unknown_domain:
            self.errors.append("domain not allow-listed: " + url)
            self.audit.log("browser", "fetch_blocked", output_summary="domain not allow-listed",
                           input_hash=url)
            return FetchResult(url=url, error="domain not allow-listed")

        if not self._robots_allows(url):
            self.errors.append("robots.txt disallows: " + url)
            self.audit.log("browser", "fetch_blocked", output_summary="robots.txt disallows", input_hash=url)
            return FetchResult(url=url, error="robots.txt disallows this URL")

        if self.min_interval_s:
            wait = self.min_interval_s - (time.time() - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
        result = self.fetcher.fetch(url, timeout=self.config.request_timeout_s,
                                    max_bytes=self.config.max_fetch_bytes)
        self._last_request_at = time.time()
        self.visited.add(url)
        self.pages_fetched += 1
        self.audit.log("browser", "fetch:" + kind,
                       output_summary=str(result.status) + " " + (result.content_type or ""),
                       duration_ms=result.elapsed_ms,
                       input_hash=url,
                       error=result.error)
        if result.error:
            self.errors.append(result.error + " :: " + url)
        return result

    # -- document extraction --------------------------------------------
    def fetch_document(self, url: str, kind: str = "page") -> Document:
        result = self.fetch(url, kind=kind)
        if not result.ok:
            return Document(url=url, kind=kind, error=result.error)
        content_type = (result.content_type or "").lower()
        if "pdf" in content_type or url.lower().endswith(".pdf"):
            return self._pdf_to_document(result)
        title, text = html_to_text(result.text)
        return Document(url=result.final_url or url, title=title, text=text, kind="html",
                        content_type=content_type)

    def _pdf_to_document(self, result: FetchResult) -> Document:
        pages = []
        text_parts = []
        title = ""
        try:
            from pypdf import PdfReader  # optional dependency, guarded
            reader = PdfReader(io.BytesIO(result.raw))
            for index, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                pages.append((index, page_text))
                text_parts.append(page_text)
            meta = reader.metadata or {}
            title = str(meta.get("/Title", "") or "")
        except Exception as exc:
            return Document(url=result.final_url or result.url, kind="pdf",
                            error="pdf extraction failed: " + type(exc).__name__ + ": " + str(exc))
        full_text = "\n\n".join(text_parts)
        return Document(url=result.final_url or result.url, title=title.strip(), text=full_text,
                        pages=pages, kind="pdf", content_type=result.content_type)
