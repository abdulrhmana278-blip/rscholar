"""Controlled browser / network access layer.

Responsibilities:
* fetch pages and PDFs with explicit timeouts and byte caps,
* honour an allow-list of academic domains (everything else needs a human),
* respect robots.txt for crawls, through the same bounded path as any other read,
* never loop: every visited URL is tracked and the page budget is enforced,
* refuse redirects that leave the allowed envelope, and say so in the audit trail,
* route every request through the HumanApprovalGate and the audit trail.

The two places a fetch could escape its bounds without anyone noticing are the
redirect chain and the decompressor: urllib follows redirects on its own before
any domain check can run, and ``gzip.decompress`` expands whatever it is given.
Both are handled here by a redirect policy that inspects every hop, and by an
incremental inflater with its own output cap.
"""

from __future__ import annotations

import io
import ipaddress
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

from ..approval import HumanApprovalGate
from ..audit import AuditLog
from ..config import RunConfig
from .text import html_to_text

# A decompressed body larger than this is refused rather than materialised.
DEFAULT_MAX_DECOMPRESSED_BYTES = 12_000_000
# robots.txt is a small file; reading more of it is never useful.
ROBOTS_MAX_BYTES = 262_144
# how many redirects one request may follow before it is refused
DEFAULT_MAX_REDIRECTS = 5
# how much PDF text is read by default: enough for a full paper, small enough
# that a 900-page thesis cannot fill memory
DEFAULT_MAX_PDF_PAGES = 60
DEFAULT_MAX_PDF_CHARS = 400_000

ALLOWED_SCHEMES = ("http", "https")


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
    # every URL the request was redirected through, in order
    redirect_chain: List[str] = field(default_factory=list)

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
    # True when only part of the document was read (page or character cap)
    partial: bool = False
    # which cap stopped the extraction, for the audit trail and the report
    truncation_note: str = ""

    def page_count(self) -> int:
        return len(self.pages)


# -- url policy ----------------------------------------------------------
def _is_local_host(host: str) -> bool:
    """True for a loopback, private, link-local or otherwise reserved host."""
    host = (host or "").strip().strip("[]").lower().rstrip(".")
    if not host:
        return True
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None) is not None:
        address = address.ipv4_mapped
    return (address.is_private or address.is_loopback or address.is_link_local
            or address.is_reserved or address.is_multicast or address.is_unspecified)


def url_problem(url: str) -> str:
    """Why this URL must not be requested, or "" when it may be.

    One check, used by the browser and by the research agent, so a URL is
    judged the same way wherever it enters the system: http/https only, a real
    host, no embedded credentials, and no address that points back inside the
    machine or the local network.
    """
    if not str(url or "").strip():
        return "empty url"
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError as exc:
        return "unparsable url (" + str(exc) + ")"
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        return "scheme not allowed: " + (scheme or "(none)")
    if parts.username or parts.password or "@" in (parts.netloc or ""):
        return "embedded credentials are not allowed"
    host = parts.hostname or ""
    if not host:
        return "url has no host"
    if _is_local_host(host):
        return "host is local, private or reserved: " + host
    return ""


def validate_url(url: str) -> Tuple[bool, str]:
    """``(ok, reason)`` for a URL this system may request."""
    reason = url_problem(url)
    return (not reason), reason


class RedirectRejected(Exception):
    """A redirect the policy refused; the message carries the reason."""


class RedirectPolicy:
    """Inspects every hop of a redirect chain before it is followed.

    urllib follows redirects inside ``urlopen``, before the caller can look at
    the target: an allow-listed URL could redirect anywhere and the allow-list
    would never see it. This policy is installed in the opener, so each hop is
    checked as it happens - scheme, host, credentials, private addresses, the
    domain allow-list, the gate, and a hard cap on how many hops there are.
    """

    def __init__(self, max_redirects: int = DEFAULT_MAX_REDIRECTS,
                 is_allowed: Optional[Callable[[str], bool]] = None,
                 on_hop: Optional[Callable[[str, str], bool]] = None):
        self.max_redirects = max(0, int(max_redirects))
        self.is_allowed = is_allowed or (lambda url: True)
        self.on_hop = on_hop
        self.chain: List[str] = []
        self.hops = 0

    def reset(self) -> None:
        self.chain = []
        self.hops = 0

    def check_hop(self, previous: str, new: str) -> bool:
        self.hops += 1
        if self.hops > self.max_redirects:
            raise RedirectRejected("more than " + str(self.max_redirects) + " redirects")
        problem = url_problem(new)
        if problem:
            raise RedirectRejected("redirect target refused: " + problem)
        allowed = bool(self.is_allowed(new))
        if not allowed and self.on_hop is not None:
            # a hop to a domain outside the allow-list is a decision, not a
            # detail: it goes to the human gate, which may refuse it
            allowed = bool(self.on_hop(previous, new))
        if not allowed:
            raise RedirectRejected("redirect to a domain outside the allow-list was not approved: " + new)
        self.chain.append(new)
        return allowed


class _PolicyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """The stock redirect handler with a policy check on every hop."""

    def __init__(self, policy: RedirectPolicy):
        super().__init__()
        self.policy = policy

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.policy.check_hop(req.full_url, newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# -- bounded decompression ----------------------------------------------
class DecompressionLimit(Exception):
    """The decompressed body would exceed the configured cap."""


def _inflate(raw: bytes, wbits: int, limit: int) -> bytes:
    """Inflate ``raw`` incrementally, refusing to produce more than ``limit``."""
    engine = zlib.decompressobj(wbits)
    out = bytearray()
    step = 65536
    for start in range(0, len(raw), step):
        out += engine.decompress(raw[start:start + step], max(1, limit + 1 - len(out)))
        if len(out) > limit:
            raise DecompressionLimit()
    out += engine.flush()
    if len(out) > limit:
        raise DecompressionLimit()
    return bytes(out)


def _decompress_bounded(raw: bytes, encoding: str, limit: int) -> Tuple[bytes, str]:
    """``(body, error)``: the decoded body, or an empty body and why it failed.

    A partial body is never returned: a half-inflated page would read as a
    complete one downstream.
    """
    encoding = (encoding or "").lower()
    if "gzip" in encoding:
        schemes = [16 + zlib.MAX_WBITS]
    elif "deflate" in encoding:
        # servers send both zlib-wrapped and raw deflate under this name
        schemes = [zlib.MAX_WBITS, -zlib.MAX_WBITS]
    else:
        return raw, ""
    last = "unknown error"
    for wbits in schemes:
        try:
            return _inflate(raw, wbits, max(0, int(limit))), ""
        except DecompressionLimit:
            return b"", ("decompressed body exceeded the " + str(int(limit)) + " byte limit")
        except zlib.error as exc:
            last = str(exc)
            continue
    return b"", "decompression failed: " + last


def _decompress(raw: bytes, encoding: str) -> bytes:
    """Backwards compatible helper: the body, or the original bytes on failure."""
    body, error = _decompress_bounded(raw, encoding, DEFAULT_MAX_DECOMPRESSED_BYTES)
    return raw if error else body


class UrllibFetcher:
    """Minimal HTTP client built on the standard library."""

    def __init__(self, user_agent: str = "rscholar/1.0",
                 max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES):
        self.user_agent = user_agent
        self.max_decompressed_bytes = int(max_decompressed_bytes)
        # structural checks only until a browser tool installs its own policy
        self.redirect_policy = RedirectPolicy()

    def set_redirect_policy(self, policy: Optional[RedirectPolicy]) -> None:
        if policy is not None:
            self.redirect_policy = policy

    def fetch(self, url: str, timeout: float = 25.0, max_bytes: int = 6_000_000) -> FetchResult:
        started = time.time()
        problem = url_problem(url)
        if problem:
            return FetchResult(url=url, error="refused: " + problem,
                               elapsed_ms=int((time.time() - started) * 1000))
        request = urllib.request.Request(url, headers={
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
            "Accept-Encoding": "gzip, deflate",
        })
        policy = self.redirect_policy
        if hasattr(policy, "reset"):
            policy.reset()
        opener = urllib.request.build_opener(_PolicyRedirectHandler(policy))
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(max_bytes + 1)
                chain = list(getattr(policy, "chain", []) or [])
                if len(raw) > max_bytes:
                    return FetchResult(url=url, final_url=response.geturl(), status=response.status,
                                       content_type=response.headers.get("Content-Type", ""),
                                       elapsed_ms=int((time.time() - started) * 1000),
                                       redirect_chain=chain,
                                       error="response exceeded max_bytes limit")
                raw, decompression_error = _decompress_bounded(
                    raw, response.headers.get("Content-Encoding", ""), self.max_decompressed_bytes)
                if decompression_error:
                    return FetchResult(url=url, final_url=response.geturl(), status=response.status,
                                       content_type=response.headers.get("Content-Type", ""),
                                       elapsed_ms=int((time.time() - started) * 1000),
                                       redirect_chain=chain, error=decompression_error)
                content_type = response.headers.get("Content-Type", "")
                charset = response.headers.get_content_charset() or "utf-8"
                text = raw.decode(charset, errors="replace")
                return FetchResult(url=url, final_url=response.geturl(), status=response.status,
                                   content_type=content_type, text=text, raw=raw,
                                   elapsed_ms=int((time.time() - started) * 1000),
                                   redirect_chain=chain)
        except RedirectRejected as exc:
            return FetchResult(url=url, error="redirect refused: " + str(exc),
                               elapsed_ms=int((time.time() - started) * 1000),
                               redirect_chain=list(getattr(policy, "chain", []) or []))
        except urllib.error.HTTPError as exc:
            return FetchResult(url=url, status=exc.code, error="HTTPError " + str(exc.code),
                               elapsed_ms=int((time.time() - started) * 1000),
                               redirect_chain=list(getattr(policy, "chain", []) or []))
        except urllib.error.URLError as exc:
            return FetchResult(url=url, error="URLError " + str(exc.reason),
                               elapsed_ms=int((time.time() - started) * 1000),
                               redirect_chain=list(getattr(policy, "chain", []) or []))
        except Exception as exc:  # pragma: no cover - defensive
            return FetchResult(url=url, error=type(exc).__name__ + ": " + str(exc),
                               elapsed_ms=int((time.time() - started) * 1000),
                               redirect_chain=list(getattr(policy, "chain", []) or []))


# -- pdf extraction with a cap ------------------------------------------
def extract_pdf_pages(reader, max_pages: int = 0, max_chars: int = 0) -> Tuple[List[tuple], str, int]:
    """Read at most ``max_pages`` pages and ``max_chars`` characters of a PDF.

    Returns ``(pages, truncation_note, characters_read)``. Page numbers are the
    ones the document itself carries, so a truncated extraction still points a
    reader at the right page. ``max_pages``/``max_chars`` of 0 mean no cap.
    """
    pages: List[tuple] = []
    total = 0
    note = ""
    for index, page in enumerate(reader.pages, start=1):
        if max_pages and index > max_pages:
            note = "page cap " + str(max_pages)
            break
        page_text = page.extract_text() or ""
        if max_chars and total + len(page_text) > max_chars:
            page_text = page_text[:max(0, max_chars - total)]
            pages.append((index, page_text))
            total += len(page_text)
            note = "text cap " + str(max_chars) + " characters"
            break
        pages.append((index, page_text))
        total += len(page_text)
    return pages, note, total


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
        # keyed by origin (scheme + host), so http and https are not mixed up
        self._robots_cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._robots_fetches = 0
        self._last_request_at = 0.0
        self.min_interval_s = max(0.0, float(getattr(config, "politeness_delay_s", 1.0)))
        self.max_redirects = int(getattr(config, "max_redirects", DEFAULT_MAX_REDIRECTS)
                                 or DEFAULT_MAX_REDIRECTS)
        self.max_pdf_pages = int(getattr(config, "max_pdf_pages", DEFAULT_MAX_PDF_PAGES)
                                 or DEFAULT_MAX_PDF_PAGES)
        self.max_pdf_chars = int(getattr(config, "max_pdf_chars", DEFAULT_MAX_PDF_CHARS)
                                 or DEFAULT_MAX_PDF_CHARS)
        self.redirect_policy = RedirectPolicy(max_redirects=self.max_redirects,
                                              is_allowed=self.is_allowed_domain,
                                              on_hop=self._approve_redirect_hop)
        if hasattr(self.fetcher, "set_redirect_policy"):
            self.fetcher.set_redirect_policy(self.redirect_policy)

    # -- domain policy -------------------------------------------------
    @property
    def user_agent(self) -> str:
        """The name robots.txt is matched against.

        It used to be read off the fetcher directly; a fetcher without that
        attribute raised AttributeError, the guard read that as "allowed", and
        robots.txt was silently ignored. The value is resolved here once.
        """
        return (getattr(self.fetcher, "user_agent", "")
                or getattr(self.config, "user_agent", "") or "rscholar")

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

    def _approve_redirect_hop(self, previous: str, new: str) -> bool:
        """A redirect that leaves the allow-list is a decision, not a detail."""
        decision = self.gate.check(
            "network_read_unknown_domain", resource=new,
            reason="redirect from " + previous + " to a domain outside the allow-list",
            details={"url": new, "from": previous, "kind": "redirect"},
        )
        self.audit.log("browser", "redirect_hop",
                       output_summary=decision.status + ": " + new,
                       approval_required=True, approval_status=decision.status,
                       input_hash=new, metadata={"from": previous, "approved": decision.approved})
        if decision.blocked:
            self.errors.append("redirect blocked by human gate: " + new)
        return bool(decision.approved)

    # -- robots.txt ----------------------------------------------------
    def _robots_allows(self, url: str) -> bool:
        """Whether robots.txt permits this URL.

        The parser used to fetch robots.txt itself, through a bare
        ``RobotFileParser.read()``: no project timeout, no size cap, no audit
        entry, and it could block the whole task on a slow server. It is read
        here through the same fetcher, gate and audit trail as everything else,
        once per origin, and an unreadable robots.txt allows the fetch instead
        of hanging the run.
        """
        if not self.respect_robots:
            return True
        parsed = urllib.parse.urlsplit(url)
        origin = ((parsed.scheme or "https").lower() + "://" + (parsed.netloc or "").lower())
        if origin not in self._robots_cache:
            self._robots_cache[origin] = self._load_robots(origin)
        parser = self._robots_cache.get(origin)
        if parser is None:
            return True
        try:
            return parser.can_fetch(self.user_agent, url)
        except Exception:
            return True

    def _load_robots(self, origin: str):
        robots_url = origin + "/robots.txt"
        # the same risk classification the page itself would get: reading the
        # policy file of a domain outside the allow-list is not a free action
        action = ("network_read_allowed_domain" if self.is_allowed_domain(robots_url)
                  else "network_read_unknown_domain")
        decision = self.gate.check(action, resource=robots_url,
                                   reason="robots.txt policy check for " + origin,
                                   details={"url": robots_url, "kind": "robots"})
        if decision.blocked:
            self.audit.log("browser", "robots_blocked", output_summary=decision.reason,
                           approval_required=True, approval_status=decision.status,
                           input_hash=robots_url)
            return None
        limit = min(int(getattr(self.config, "max_fetch_bytes", ROBOTS_MAX_BYTES)), ROBOTS_MAX_BYTES)
        result = self.fetcher.fetch(robots_url, timeout=self.config.request_timeout_s, max_bytes=limit)
        self._robots_fetches += 1
        self.audit.log("browser", "robots",
                       output_summary=str(result.status) + " " + (result.content_type or ""),
                       duration_ms=result.elapsed_ms, input_hash=robots_url, error=result.error)
        if not result.ok or not (result.text or "").strip():
            self.audit.log("browser", "robots_unavailable",
                           output_summary=result.error or "robots.txt was empty",
                           input_hash=robots_url)
            return None
        parser = urllib.robotparser.RobotFileParser()
        try:
            parser.parse(result.text.splitlines())
        except Exception:
            return None
        return parser

    # -- the actual fetch ----------------------------------------------
    def fetch(self, url: str, kind: str = "page", allow_unknown_domain: bool = False) -> FetchResult:
        problem = url_problem(url)
        if problem:
            result = FetchResult(url=url, error="refused: " + problem)
            self.errors.append(result.error + " :: " + url)
            self.audit.log("browser", "fetch_refused", output_summary=result.error, input_hash=url)
            return result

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
        # the target of a redirect is marked too, so it is not fetched twice
        # under its final address
        if result.final_url:
            self.visited.add(result.final_url)
        self.pages_fetched += 1
        if result.redirect_chain:
            self.audit.log("browser", "redirect_chain",
                           output_summary=" -> ".join([url] + list(result.redirect_chain)),
                           input_hash=url,
                           metadata={"hops": len(result.redirect_chain),
                                     "final": result.final_url})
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
        pages: List[tuple] = []
        title = ""
        try:
            from pypdf import PdfReader  # optional dependency, guarded
            reader = PdfReader(io.BytesIO(result.raw))
            pages, note, _ = extract_pdf_pages(reader, self.max_pdf_pages, self.max_pdf_chars)
            meta = reader.metadata or {}
            title = str(meta.get("/Title", "") or "")
        except Exception as exc:
            return Document(url=result.final_url or result.url, kind="pdf",
                            error="pdf extraction failed: " + type(exc).__name__ + ": " + str(exc))
        if note:
            self.audit.log("browser", "pdf_truncated",
                           output_summary="extraction stopped at the " + note,
                           input_hash=result.final_url or result.url,
                           metadata={"pages_read": len(pages), "note": note})
        full_text = "\n\n".join(text for _, text in pages)
        return Document(url=result.final_url or result.url, title=title.strip(), text=full_text,
                        pages=pages, kind="pdf", content_type=result.content_type,
                        partial=bool(note), truncation_note=note)
