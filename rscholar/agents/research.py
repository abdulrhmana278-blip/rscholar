"""Role 1 - BrowserResearchAgent.

Responsibilities:
* turn the research question into concrete queries,
* query the academic backends (Crossref / arXiv / Semantic Scholar / local corpus),
* retrieve landing pages and, where allowed, the full-text PDF,
* emit SourceRecord objects with provenance that is never rewritten.
"""

from __future__ import annotations

import os
import re
from typing import List, Optional

from ..schemas import SourceRecord, TaskMode, VerificationStatus, normalize_hash
from ..tools.browser import Document, extract_pdf_pages, validate_url
from ..tools.text import looks_like_landing_page
from ..tools.sources import LocalCorpusBackend, SearchBackend
from .base import AgentContext, AgentResult, BaseAgent

QUERY_TEMPLATES = (
    "",
    "survey",
    "evaluation benchmark",
    "limitations",
)


class BrowserResearchAgent(BaseAgent):
    name = "BrowserResearchAgent"

    def execute(self, ctx: AgentContext) -> AgentResult:
        task = ctx.shared.task
        if task.mode == TaskMode.PAPER_REVIEW:
            return self._collect_target(ctx)
        return self._collect_literature(ctx)

    # -- literature mode ------------------------------------------------
    def _collect_literature(self, ctx: AgentContext) -> AgentResult:
        topic = ctx.shared.task.topic_or_paper
        queries = self._build_queries(topic)
        ctx.queries = queries
        self.audit.log(self.name, "plan_queries", output_summary=" | ".join(queries),
                       metadata={"count": len(queries)})

        merged = []
        seen = set()
        for query in queries:
            batches = []
            for backend in ctx.backends:
                try:
                    found = backend.search(query, limit=6)
                except Exception as exc:
                    self.audit.log(self.name, "search_error", output_summary=str(exc),
                                   metadata={"backend": getattr(backend, "name", "?"), "query": query})
                    found = []
                self.audit.log(self.name, "search:" + getattr(backend, "name", "backend"),
                               output_summary=str(len(found)) + " hits",
                               metadata={"query": query})
                batches.append(found)
            for record in self._round_robin(batches):
                key = (record.doi or "").lower().strip() or normalize_hash(record.title)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(record)

        limit = ctx.shared.task.constraints.max_sources
        selected = merged[:limit]
        kept = []
        for record in selected:
            source_id = ctx.shared.next_source_id()
            record.source_id = source_id
            ctx.shared.add_source(record)
            kept.append(record)

        retrieved = 0
        for record in kept:
            document = self._retrieve_document(ctx, record) or self._local_document(record)
            if document is not None:
                retrieved += 1
                ctx.documents[record.source_id] = document
                ctx.corpus[record.source_id] = document.text
                if document.title and document.title.lower() != record.title.lower():
                    record.title = record.title or document.title
                record.verification_status = VerificationStatus.VERIFIED
                record.verification_notes = (record.verification_notes + "; full text retrieved").strip("; ")
            elif record.abstract:
                ctx.corpus[record.source_id] = record.abstract
                record.verification_status = VerificationStatus.PARTIAL
                record.verification_notes = (record.verification_notes + "; abstract only").strip("; ")
            else:
                record.verification_status = VerificationStatus.UNVERIFIABLE
            self._save_snapshot(ctx, record)

        ctx.notes.append("searched " + str(len(queries)) + " queries across "
                         + str(len(ctx.backends)) + " backends; kept " + str(len(kept))
                         + " sources (" + str(retrieved) + " with full text)")
        return AgentResult(
            agent_name=self.name,
            summary="collected " + str(len(kept)) + " sources (" + str(retrieved) + " full text)",
            produced=len(kept),
            metadata={"queries": queries, "retrieved_full_text": retrieved},
        )

    def _round_robin(self, batches: List[List[SourceRecord]]) -> List[SourceRecord]:
        """Interleave the backends so no single registry fills the whole quota."""
        merged: List[SourceRecord] = []
        position = 0
        while any(position < len(batch) for batch in batches):
            for batch in batches:
                if position < len(batch):
                    merged.append(batch[position])
            position += 1
        return merged

    def _build_queries(self, topic: str) -> List[str]:
        queries = []
        for template in QUERY_TEMPLATES:
            candidate = topic if not template else topic + " " + template
            candidate = re.sub(r"\s+", " ", candidate).strip()
            if candidate and candidate not in queries:
                queries.append(candidate)
        return queries

    def _retrieve_document(self, ctx: AgentContext, record: SourceRecord) -> Optional[Document]:
        """Fetch a landing page or the PDF when the domain is allow-listed."""
        candidates = []
        if record.locator and record.locator.endswith(".pdf"):
            candidates.append(record.locator)
        if record.source_type == "preprint" and record.url_or_path:
            candidates.append(record.url_or_path.replace("/abs/", "/pdf/"))
        if record.url_or_path:
            candidates.append(record.url_or_path)
        for url in candidates:
            # the shape of a string is not the shape of a URL: a scheme, a real
            # host and no embedded credentials are checked here, and the browser
            # applies the same check again before it opens the socket
            ok, reason = validate_url(url)
            if not ok:
                self.audit.log(self.name, "url_refused", output_summary=reason, input_hash=url)
                ctx.notes.append("skipped url (" + reason + "): " + url)
                continue
            document = ctx.browser.fetch_document(url, kind="source")
            if document.error:
                ctx.notes.append("fetch failed (" + url + "): " + document.error)
                continue
            if len(document.text or "") < 400:
                continue
            if document.kind != "pdf" and looks_like_landing_page(document.text):
                ctx.notes.append("skipped landing/paywall page: " + url)
                self.audit.log(self.name, "skip_landing_page", output_summary="paywall or login shell",
                               input_hash=url)
                continue
            record.local_path = url
            return document
        return None

    def _local_document(self, record: SourceRecord) -> Optional[Document]:
        """Offline corpus fixtures carry their full text on disk."""
        path = record.local_path or record.url_or_path
        if not path or not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
        body = raw.split("\n", 1)[1] if "\n" in raw else raw
        return Document(url=path, title=record.title, text=body, kind="local", content_type="text/plain")

    # -- paper review mode ---------------------------------------------
    def _collect_target(self, ctx: AgentContext) -> AgentResult:
        task = ctx.shared.task
        target = task.target_path or task.topic_or_paper
        source_id = ctx.shared.next_source_id()
        document = None
        ok, reason = validate_url(target)
        if ok:
            document = ctx.browser.fetch_document(target, kind="paper")
        elif target.lower().startswith(("http://", "https://", "ftp://")):
            # it looks like a link but the browser would refuse it: say so
            # instead of reading it as a local path
            self.audit.log(self.name, "url_refused", output_summary=reason, input_hash=target)
            document = Document(url=target, error="url refused: " + reason)
        else:
            document = self._read_local_pdf(ctx, target)
        title = (document.title if document else "") or ""
        if title.strip().lower() in ("untitled", "unknown", "none", "microsoft word"):
            title = ""
        if not title and document is not None:
            for line in (document.text or "").splitlines():
                candidate = line.strip()
                if len(candidate) < 15:
                    continue
                if len(candidate.split()) > 18 or candidate.endswith("."):
                    continue
                title = candidate
                break
        title = title or os.path.basename(target)
        if title.lower().endswith(".pdf"):
            title = title[:-4]
        record = SourceRecord(
            source_id=source_id,
            title=re.sub(r"\s+", " ", title).strip() or "Target paper",
            url_or_path=target,
            source_type="paper-under-review",
            verification_status=VerificationStatus.VERIFIED if document else VerificationStatus.UNVERIFIABLE,
            verification_notes="full text parsed from the submitted document",
            local_path=target,
        )
        ctx.shared.add_source(record)
        if task.topic_or_paper.endswith(".pdf") or task.topic_or_paper.startswith("/"):
            task.topic_or_paper = record.title
        if document is not None:
            ctx.documents[source_id] = document
            ctx.corpus[source_id] = document.text
            self._save_snapshot(ctx, record, body=document.text)
        else:
            ctx.corpus[source_id] = ""
        return AgentResult(
            agent_name=self.name,
            summary="loaded target paper: " + record.title,
            produced=1,
            metadata={"pages": document.page_count() if document else 0,
                      "error": document.error if document else "no document"},
        )

    def _read_local_pdf(self, ctx: AgentContext, path: str) -> Optional[Document]:
        if not os.path.exists(path):
            return Document(url=path, error="file not found: " + path)
        try:
            from pypdf import PdfReader
            reader = PdfReader(path)
            # the same caps as a downloaded PDF: a local file is not trusted to
            # be small either
            pages, note, _ = extract_pdf_pages(
                reader,
                int(getattr(ctx.config, "max_pdf_pages", 0) or 0),
                int(getattr(ctx.config, "max_pdf_chars", 0) or 0),
            )
            meta = reader.metadata or {}
            title = str(meta.get("/Title", "") or "")
            if note:
                self.audit.log(self.name, "pdf_truncated",
                               output_summary="extraction stopped at the " + note,
                               input_hash=path, metadata={"pages_read": len(pages), "note": note})
            return Document(url=path, title=title, text="\n\n".join(t for _, t in pages),
                            pages=pages, kind="pdf", content_type="application/pdf",
                            partial=bool(note), truncation_note=note)
        except Exception as exc:
            return Document(url=path, error="pdf parse failed: " + type(exc).__name__ + ": " + str(exc))

    # -- artefacts -------------------------------------------------------
    def _save_snapshot(self, ctx: AgentContext, record: SourceRecord, body: str = "") -> str:
        base = ctx.config.ensure_task_dir(ctx.shared.task.task_id)
        path = os.path.join(base, "sources", record.source_id + ".txt")
        text = body or ctx.corpus.get(record.source_id, "")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("# " + record.title + "\n")
            handle.write("# authors: " + "; ".join(record.authors) + "\n")
            handle.write("# year: " + str(record.year or "") + "\n")
            handle.write("# doi: " + (record.doi or "") + "\n")
            handle.write("# url: " + (record.url_or_path or "") + "\n")
            handle.write("# hash: " + record.content_hash + "\n\n")
            handle.write(text or record.abstract or "")
        ctx.shared.register_artifact(path, kind="source-snapshot")
        return path
