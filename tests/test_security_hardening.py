"""Phase 1 hardening: the gate, the workspace boundary, the network edge.

Every test here exists because of a specific way the layer could be walked
past: a refusal read as consent, a symlink that leaves the workspace, a
redirect that leaves the allow-list, a body that expands past its cap, a
robots.txt read that nobody bounded, a URL that is only checked for its shape,
and a PDF that is read page for page until the process dies.
"""

from __future__ import annotations

import gzip
import types
import urllib.request

import pytest
from reportlab.pdfgen import canvas

from rscholar.agents.research import BrowserResearchAgent
from rscholar.approval import (
    ApprovalPolicy,
    ApprovalRequest,
    AutoApprover,
    ConsoleApprover,
    DenyApprover,
    HumanApprovalGate,
)
from rscholar.schemas import RiskLevel, SourceRecord
from rscholar.tools.browser import (
    BrowserTool,
    RedirectPolicy,
    RedirectRejected,
    UrllibFetcher,
    _PolicyRedirectHandler,
    _decompress_bounded,
    extract_pdf_pages,
    validate_url,
)
from tests.conftest import FakeFetcher

ALLOWED = ("api.crossref.org", "export.arxiv.org")


def _gate(audit, approver=None, workspace_root=None) -> HumanApprovalGate:
    return HumanApprovalGate(policy=ApprovalPolicy(), approver=approver or AutoApprover(),
                             audit=audit, workspace_root=workspace_root)


def _browser(config, audit, pages=None, approver=None, max_pages=3):
    return BrowserTool(fetcher=FakeFetcher(pages or {}), config=config,
                       gate=_gate(audit, approver, config.root), audit=audit,
                       allowed_domains=ALLOWED, max_pages=max_pages)


# -- A. the console gate cannot read a refusal as consent -------------------
def _ask(answer):
    return lambda prompt: answer


def test_only_an_explicit_yes_approves(audit):
    request = ApprovalRequest(action="publish_artifact", risk=RiskLevel.SENSITIVE)
    for answer in ("y", "Y", "yes", " YES ", "نعم"):
        decision = ConsoleApprover(ask=_ask(answer)).decide(request, RiskLevel.SENSITIVE)
        assert decision.approved is True, answer
        assert decision.status == "approved"
    for answer in ("n", "N", "no", "لا", "", "   ", "maybe", "0", "yep", "ن"):
        decision = ConsoleApprover(ask=_ask(answer)).decide(request, RiskLevel.SENSITIVE)
        assert decision.approved is False, repr(answer)
        assert decision.status == "denied", repr(answer)


def test_closed_stdin_and_interrupt_deny(audit):
    request = ApprovalRequest(action="publish_artifact", risk=RiskLevel.SENSITIVE)

    def raises(exc):
        def _inner(prompt):
            raise exc
        return _inner

    for exc in (EOFError(), KeyboardInterrupt()):
        decision = ConsoleApprover(ask=raises(exc)).decide(request, RiskLevel.SENSITIVE)
        assert decision.approved is False
        assert decision.status == "denied"


def test_console_gate_status_always_agrees_with_the_decision(audit):
    gate = HumanApprovalGate(policy=ApprovalPolicy(),
                             approver=ConsoleApprover(ask=_ask("n")), audit=audit)
    decision = gate.check("publish_artifact", resource="report.md")
    assert decision.approved is False
    assert decision.status == "denied"
    assert decision.blocked is True


# -- B. the workspace boundary is the real path -----------------------------
def test_write_inside_the_workspace_stays_safe(tmp_path, audit):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    gate = _gate(audit, workspace_root=str(workspace))
    decision = gate.check("file_write_workspace", resource="x",
                          details={"path": str(workspace / "runs" / "report.md")})
    assert decision.risk == RiskLevel.SAFE
    assert decision.approved is True


def test_workspace_root_itself_is_inside(tmp_path, audit):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    gate = _gate(audit, workspace_root=str(workspace))
    assert gate._inside_workspace(str(workspace)) is True


def test_parent_and_sibling_paths_are_outside(tmp_path, audit):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    gate = _gate(audit, workspace_root=str(workspace))
    for path in (str(tmp_path / "outside.txt"), str(sibling / "x.txt"),
                 str(workspace / ".." / "outside.txt"), "/etc/passwd"):
        assert gate._inside_workspace(path) is False, path
        decision = gate.check("file_write_workspace", resource="x", details={"path": path})
        assert decision.risk == RiskLevel.RESTRICTED, path


def test_symlink_that_points_outside_the_workspace_is_restricted(tmp_path, audit):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace / "escape"
    link.symlink_to(outside, target_is_directory=True)
    gate = _gate(audit, workspace_root=str(workspace))
    decision = gate.check("file_write_workspace", resource="x",
                          details={"path": str(link / "stolen.txt")})
    assert decision.risk == RiskLevel.RESTRICTED
    assert decision.approved is True          # an auto approver may grant it, but it is restricted


def test_nested_symlink_is_resolved_before_the_decision(tmp_path, audit):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    first = workspace / "a"
    first.symlink_to(outside, target_is_directory=True)
    second = workspace / "b"
    second.symlink_to(first, target_is_directory=True)
    gate = _gate(audit, workspace_root=str(workspace))
    assert gate._inside_workspace(str(second / "x.txt")) is False
    assert gate.check("file_write_workspace", resource="x",
                      details={"path": str(second / "x.txt")}).risk == RiskLevel.RESTRICTED


def test_symlink_that_stays_inside_the_workspace_is_still_safe(tmp_path, audit):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "real").mkdir()
    (workspace / "alias").symlink_to(workspace / "real", target_is_directory=True)
    gate = _gate(audit, workspace_root=str(workspace))
    assert gate.check("file_write_workspace", resource="x",
                      details={"path": str(workspace / "alias" / "f.md")}).risk == RiskLevel.SAFE


def test_a_path_that_cannot_be_resolved_fails_closed(tmp_path, audit, monkeypatch):
    """Any resolution error is a refusal, never a pass."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    gate = _gate(audit, workspace_root=str(workspace))

    def _boom(path, **kwargs):
        raise OSError("too many levels of symbolic links")

    monkeypatch.setattr("rscholar.approval.os.path.realpath", _boom)
    assert gate._inside_workspace(str(workspace / "x.txt")) is False
    assert gate.check("file_write_workspace", resource="x",
                      details={"path": str(workspace / "x.txt")}).risk == RiskLevel.RESTRICTED


# -- C. redirects are inspected hop by hop ----------------------------------
def test_redirect_off_the_allow_list_needs_the_gate(audit, config):
    browser = _browser(config, audit, approver=DenyApprover())
    with pytest.raises(RedirectRejected) as caught:
        browser.redirect_policy.check_hop("https://api.crossref.org/a", "https://evil.example/b")
    assert "not approved" in str(caught.value)
    assert any(event["action"] == "redirect_hop" for event in audit.read())


def test_redirect_off_the_allow_list_is_allowed_when_the_gate_approves(audit, config):
    browser = _browser(config, audit, approver=AutoApprover())
    assert browser.redirect_policy.check_hop("https://api.crossref.org/a",
                                             "https://mirror.example/b") is True
    events = [event for event in audit.read() if event["action"] == "redirect_hop"]
    assert events and events[-1]["metadata"]["from"] == "https://api.crossref.org/a"


def test_a_redirect_inside_the_allow_list_needs_no_gate(audit, config):
    browser = _browser(config, audit, approver=DenyApprover())
    assert browser.redirect_policy.check_hop("https://api.crossref.org/a",
                                             "https://export.arxiv.org/b") is True
    assert not [event for event in audit.read() if event["action"] == "redirect_hop"]


def test_redirect_chain_is_capped(audit, config):
    policy = RedirectPolicy(max_redirects=5, is_allowed=lambda url: True)
    for index in range(5):
        policy.check_hop("https://api.crossref.org/" + str(index),
                         "https://api.crossref.org/" + str(index + 1))
    with pytest.raises(RedirectRejected) as caught:
        policy.check_hop("https://api.crossref.org/5", "https://api.crossref.org/6")
    assert "more than 5 redirects" in str(caught.value)


@pytest.mark.parametrize("target", [
    "http://127.0.0.1/admin",
    "http://localhost/admin",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/internal",
    "file:///etc/passwd",
    "https://user:secret@api.crossref.org/x",
])
def test_redirect_to_a_refused_target_is_stopped(target):
    policy = RedirectPolicy(max_redirects=5, is_allowed=lambda url: True)
    with pytest.raises(RedirectRejected):
        policy.check_hop("https://api.crossref.org/a", target)


def test_the_redirect_handler_checks_before_the_request_is_followed():
    policy = RedirectPolicy(max_redirects=5, is_allowed=lambda url: "api.crossref.org" in url)
    handler = _PolicyRedirectHandler(policy)
    request = urllib.request.Request("https://api.crossref.org/a")
    followed = handler.redirect_request(request, None, 302, "Found", {},
                                        "https://api.crossref.org/b")
    assert followed.full_url == "https://api.crossref.org/b"
    with pytest.raises(RedirectRejected):
        handler.redirect_request(request, None, 302, "Found", {}, "https://evil.example/b")


def test_a_refused_redirect_surfaces_as_a_failed_fetch(monkeypatch):
    class _Opener:
        def __init__(self, *handlers):
            self.handlers = handlers

        def open(self, request, timeout=None):
            raise RedirectRejected("redirect target refused: host is local")

    monkeypatch.setattr("rscholar.tools.browser.urllib.request.build_opener", _Opener)
    result = UrllibFetcher().fetch("https://api.crossref.org/a")
    assert result.ok is False
    assert result.error.startswith("redirect refused")
    assert "local" in result.error


def test_the_fetcher_refuses_a_private_host_before_opening_a_socket(monkeypatch):
    def _explode(*handlers):
        raise AssertionError("no request may be opened for a refused url")

    monkeypatch.setattr("rscholar.tools.browser.urllib.request.build_opener", _explode)
    fetcher = UrllibFetcher()
    for url in ("http://127.0.0.1/", "http://localhost:8080/", "file:///etc/passwd",
                "https://user:pw@api.crossref.org/"):
        result = fetcher.fetch(url)
        assert result.ok is False
        assert result.error.startswith("refused"), url


def test_browser_fetch_refuses_an_unsafe_url_and_says_so(config, audit):
    browser = _browser(config, audit)
    result = browser.fetch("http://127.0.0.1/paper")
    assert result.ok is False
    assert "refused" in result.error
    assert any(event["action"] == "fetch_refused" for event in audit.read())


# -- D. a decompressed body cannot grow past its cap ------------------------
def test_decompression_stops_at_the_limit():
    bomb = gzip.compress(b"\0" * 4_000_000)
    body, error = _decompress_bounded(bomb, "gzip", 100_000)
    assert body == b""
    assert "exceeded" in error


def test_decompression_below_the_limit_returns_the_whole_body():
    payload = b"a paper body " * 500
    body, error = _decompress_bounded(gzip.compress(payload), "gzip", 10_000_000)
    assert error == ""
    assert body == payload


def test_decompression_of_a_broken_stream_is_an_error_not_a_body():
    body, error = _decompress_bounded(b"not gzip at all", "gzip", 10_000)
    assert body == b""
    assert "decompression failed" in error


def test_a_deflate_body_is_accepted_in_both_encodings():
    import zlib
    payload = b"deflated body " * 100
    for raw in (zlib.compress(payload), zlib.compress(payload)[2:-4]):
        body, error = _decompress_bounded(raw, "deflate", 10_000)
        assert error == "", error
        assert body == payload


def test_a_compressed_response_over_the_limit_is_a_failed_fetch(monkeypatch):
    class _Headers(dict):
        def get_content_charset(self):
            return "utf-8"

    class _Response:
        status = 200
        headers = _Headers({"Content-Type": "text/html", "Content-Encoding": "gzip"})

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return gzip.compress(b"\0" * 2_000_000)

        def geturl(self):
            return "https://api.crossref.org/a"

    class _Opener:
        def __init__(self, *handlers):
            pass

        def open(self, request, timeout=None):
            return _Response()

    monkeypatch.setattr("rscholar.tools.browser.urllib.request.build_opener", _Opener)
    result = UrllibFetcher(max_decompressed_bytes=1000).fetch("https://api.crossref.org/a")
    assert result.ok is False
    assert "decompressed body exceeded" in result.error
    assert result.text == ""


# -- E. robots.txt goes through the bounded path ----------------------------
def test_robots_txt_is_fetched_once_per_origin_and_audited(config, audit):
    pages = {
        "https://api.crossref.org/robots.txt": "User-agent: *\nDisallow: /private\n",
        "https://api.crossref.org/public": "<html><body>open</body></html>",
    }
    fetcher = FakeFetcher(pages)
    browser = BrowserTool(fetcher=fetcher, config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5)
    assert browser.fetch("https://api.crossref.org/public").ok
    assert browser.fetch("https://api.crossref.org/public?again=1").ok
    robots_calls = [call for call in fetcher.calls if call.endswith("/robots.txt")]
    assert len(robots_calls) == 1
    assert any(event["action"] == "robots" for event in audit.read())


def test_robots_txt_disallow_is_honoured(config, audit):
    pages = {
        "https://api.crossref.org/robots.txt": "User-agent: *\nDisallow: /private\n",
        "https://api.crossref.org/private/x": "<html><body>secret</body></html>",
    }
    browser = BrowserTool(fetcher=FakeFetcher(pages), config=config, gate=_gate(audit),
                          audit=audit, allowed_domains=ALLOWED, max_pages=5)
    result = browser.fetch("https://api.crossref.org/private/x")
    assert result.ok is False
    assert "robots.txt disallows" in result.error


def test_an_unreadable_robots_txt_allows_the_fetch_and_is_audited(config, audit):
    pages = {"https://api.crossref.org/open": "<html><body>open</body></html>"}
    browser = BrowserTool(fetcher=FakeFetcher(pages, fail={"https://api.crossref.org/robots.txt"}),
                          config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5)
    assert browser.fetch("https://api.crossref.org/open").ok
    actions = [event["action"] for event in audit.read()]
    assert "robots_unavailable" in actions


def test_robots_txt_is_not_read_when_it_is_switched_off(config, audit):
    fetcher = FakeFetcher({"https://api.crossref.org/a": "<html><body>x</body></html>"})
    browser = BrowserTool(fetcher=fetcher, config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5, respect_robots=False)
    assert browser.fetch("https://api.crossref.org/a").ok
    assert not [call for call in fetcher.calls if call.endswith("/robots.txt")]


# -- N. a URL is judged by its parts, not by its prefix ---------------------
@pytest.mark.parametrize("url", [
    "https://api.crossref.org/works?q=rag",
    "http://export.arxiv.org/pdf/2401.00001",
])
def test_a_real_https_url_is_accepted(url):
    ok, reason = validate_url(url)
    assert ok is True, reason


@pytest.mark.parametrize("url", [
    "",
    "   ",
    "httpstart://example.org/x",
    "httpx://example.org",
    "ftp://example.org/paper",
    "javascript:alert(1)",
    "file:///etc/passwd",
    "//example.org/no-scheme",
    "https://",
    "https://user:pw@example.org/x",
    "https://@example.org/x",
    "http://127.0.0.1/x",
    "http://localhost/x",
    "http://[::1]/x",
    "http://0.0.0.0/x",
    "http://192.168.1.10/x",
    "http://169.254.169.254/latest/meta-data/",
])
def test_a_url_that_is_not_a_public_http_address_is_refused(url):
    ok, reason = validate_url(url)
    assert ok is False
    assert reason


def test_research_does_not_fetch_a_url_the_browser_would_refuse(config, audit):
    agent = BrowserResearchAgent(config, audit)
    fetcher = FakeFetcher({})
    browser = BrowserTool(fetcher=fetcher, config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5)
    ctx = types.SimpleNamespace(browser=browser, notes=[])
    record = SourceRecord(source_id="S1", title="Internal", url_or_path="http://127.0.0.1/paper.pdf")
    assert agent._retrieve_document(ctx, record) is None
    assert fetcher.calls == []
    assert any(event["action"] == "url_refused" for event in audit.read())


def test_research_skips_a_non_http_locator_without_fetching(config, audit):
    agent = BrowserResearchAgent(config, audit)
    fetcher = FakeFetcher({})
    browser = BrowserTool(fetcher=fetcher, config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5)
    ctx = types.SimpleNamespace(browser=browser, notes=[])
    record = SourceRecord(source_id="S1", title="File", url_or_path="/etc/hosts")
    assert agent._retrieve_document(ctx, record) is None
    assert fetcher.calls == []


# -- M. a PDF is read to a cap, and the extraction says it is partial -------
def _make_pdf(path: str, pages: int = 5) -> str:
    pdf = canvas.Canvas(path)
    for index in range(1, pages + 1):
        pdf.drawString(60, 780, "Page " + str(index) + " of a long report about retrieval.")
        pdf.showPage()
    pdf.save()
    return path


def test_a_remote_pdf_stops_at_the_page_cap(tmp_path, config, audit):
    path = _make_pdf(str(tmp_path / "long.pdf"), pages=6)
    raw = open(path, "rb").read()
    config.max_pdf_pages = 2
    fetcher = FakeFetcher({})
    fetcher.pages = {}

    class _PdfFetcher(FakeFetcher):
        def fetch(self, url, timeout=25.0, max_bytes=6_000_000):
            from rscholar.tools.browser import FetchResult
            self.calls.append(url)
            return FetchResult(url=url, final_url=url, status=200,
                               content_type="application/pdf", raw=raw)

    browser = BrowserTool(fetcher=_PdfFetcher(), config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5)
    document = browser.fetch_document("https://api.crossref.org/paper.pdf")
    assert document.error == ""
    assert document.partial is True
    assert "page cap 2" in document.truncation_note
    assert [number for number, _ in document.pages] == [1, 2]
    assert any(event["action"] == "pdf_truncated" for event in audit.read())


def test_a_remote_pdf_stops_at_the_character_cap(tmp_path, config, audit):
    path = _make_pdf(str(tmp_path / "long.pdf"), pages=5)
    raw = open(path, "rb").read()
    config.max_pdf_chars = 40
    config.max_pdf_pages = 0

    class _PdfFetcher(FakeFetcher):
        def fetch(self, url, timeout=25.0, max_bytes=6_000_000):
            from rscholar.tools.browser import FetchResult
            self.calls.append(url)
            return FetchResult(url=url, final_url=url, status=200,
                               content_type="application/pdf", raw=raw)

    browser = BrowserTool(fetcher=_PdfFetcher(), config=config, gate=_gate(audit), audit=audit,
                          allowed_domains=ALLOWED, max_pages=5)
    document = browser.fetch_document("https://api.crossref.org/paper.pdf")
    assert document.partial is True
    assert "text cap" in document.truncation_note
    assert sum(len(text) for _, text in document.pages) <= 40
    assert document.pages[0][0] == 1          # the page number is still the document's


def test_a_local_pdf_stops_at_the_same_caps(tmp_path, config, audit):
    path = _make_pdf(str(tmp_path / "local.pdf"), pages=6)
    config.max_pdf_pages = 2
    agent = BrowserResearchAgent(config, audit)
    ctx = types.SimpleNamespace(config=config, notes=[])
    document = agent._read_local_pdf(ctx, path)
    assert document.error == ""
    assert document.partial is True
    assert [number for number, _ in document.pages] == [1, 2]
    assert any(event["action"] == "pdf_truncated" for event in audit.read())


def test_extract_pdf_pages_keeps_original_page_numbers(tmp_path):
    from pypdf import PdfReader
    path = _make_pdf(str(tmp_path / "pages.pdf"), pages=4)
    pages, note, total = extract_pdf_pages(PdfReader(path), max_pages=3, max_chars=0)
    assert note == "page cap 3"
    assert [number for number, _ in pages] == [1, 2, 3]
    assert total > 0


def test_a_pdf_within_the_caps_is_not_marked_partial(tmp_path, config, audit):
    path = _make_pdf(str(tmp_path / "short.pdf"), pages=2)
    agent = BrowserResearchAgent(config, audit)
    ctx = types.SimpleNamespace(config=config, notes=[])
    document = agent._read_local_pdf(ctx, path)
    assert document.partial is False
    assert document.truncation_note == ""
    assert document.page_count() == 2
