"""The browser layer must be bounded, allow-listed and loop-safe."""

from __future__ import annotations

import pytest

from rscholar.approval import ApprovalPolicy, AutoApprover, HumanApprovalGate
from rscholar.audit import AuditLog
from rscholar.config import RunConfig
from rscholar.tools.browser import BrowserTool
from tests.conftest import FakeFetcher

ALLOWED = ("api.crossref.org", "export.arxiv.org")


def _browser(config, audit, pages=None, max_pages=3):
    gate = HumanApprovalGate(policy=ApprovalPolicy(), approver=AutoApprover(), audit=audit,
                             workspace_root=config.root)
    return BrowserTool(fetcher=FakeFetcher(pages or {}), config=config, gate=gate, audit=audit,
                       allowed_domains=ALLOWED, max_pages=max_pages)


def test_allowed_domain_is_fetched(config, audit):
    pages = {"https://api.crossref.org/works?x=1": "<html><head><title>Works</title></head>"
                                        "<body><p>Crossref metadata body</p></body></html>"}
    browser = _browser(config, audit, pages)
    result = browser.fetch("https://api.crossref.org/works?x=1")
    assert result.ok
    assert "Crossref metadata body" in result.text


def test_domain_outside_allowlist_is_refused(config, audit):
    browser = _browser(config, audit)
    result = browser.fetch("https://example.org/paper")
    assert not result.ok
    assert "allow-listed" in result.error


def test_same_url_is_not_fetched_twice(config, audit):
    pages = {"https://api.crossref.org/a": "<html><body>hello</body></html>"}
    browser = _browser(config, audit, pages)
    browser.fetch("https://api.crossref.org/a")
    again = browser.fetch("https://api.crossref.org/a")
    assert not again.ok
    assert "already visited" in again.error


def test_page_budget_is_enforced(config, audit):
    pages = {"https://api.crossref.org/" + str(i): "<html><body>page " + str(i) + "</body></html>"
             for i in range(10)}
    browser = _browser(config, audit, pages, max_pages=2)
    browser.fetch("https://api.crossref.org/0")
    browser.fetch("https://api.crossref.org/1")
    third = browser.fetch("https://api.crossref.org/2")
    assert not third.ok
    assert "budget" in third.error


def test_every_fetch_is_audited(config, audit):
    pages = {"https://api.crossref.org/a": "<html><body>hello</body></html>"}
    browser = _browser(config, audit, pages)
    browser.fetch("https://api.crossref.org/a")
    actions = [event["action"] for event in audit.read()]
    assert "fetch:page" in actions


def test_html_document_extraction(config, audit):
    pages = {"https://export.arxiv.org/abs/1": "<html><head><title>A Paper</title></head>"
                                              "<body><h1>Abstract</h1><p>We propose a method.</p>"
                                              "<script>ignored()</script></body></html>"}
    browser = _browser(config, audit, pages)
    document = browser.fetch_document("https://export.arxiv.org/abs/1")
    assert document.title == "A Paper"
    assert "We propose a method." in document.text
    assert "ignored" not in document.text
