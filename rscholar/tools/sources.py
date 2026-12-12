"""Search backends that turn queries into verified source records.

Backends
--------
Crossref        - DOI registry, richest bibliographic metadata + abstracts.
arXiv           - preprints with full text available as PDF.
Semantic Scholar- secondary index, useful for citation counts.
LocalCorpus     - offline corpus (fixtures) so the pipeline is testable
                  without network access and remains reproducible.

Every backend returns SourceRecord objects; the attribution of each field is
preserved (DOI stays a DOI, arXiv id stays an arXiv id).
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import List, Optional

from ..schemas import SourceRecord, VerificationStatus
from .text import strip_tags

ATOM = "{http://www.w3.org/2005/Atom}"


class SearchBackend:
    name = "base"

    def search(self, query: str, limit: int = 5) -> List[SourceRecord]:
        raise NotImplementedError


class _HttpJsonBackend(SearchBackend):
    def __init__(self, user_agent: str = "rscholar/1.0 (academic multi-agent researcher)",
                 timeout: float = 25.0):
        self.user_agent = user_agent
        self.timeout = timeout

    def _get(self, url: str) -> Optional[dict]:
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8", errors="replace"))
        except Exception:
            return None


class CrossrefBackend(_HttpJsonBackend):
    name = "crossref"

    def search(self, query: str, limit: int = 5) -> List[SourceRecord]:
        params = urllib.parse.urlencode({
            "query.bibliographic": query,
            "rows": str(max(1, min(limit, 20))),
            "select": "DOI,title,author,issued,container-title,abstract,URL,type,is-referenced-by-count",
        })
        payload = self._get("https://api.crossref.org/works?" + params)
        if not payload:
            return []
        records = []
        for item in payload.get("message", {}).get("items", []):
            titles = item.get("title") or []
            if not titles:
                continue
            authors = []
            for author in item.get("author", []) or []:
                family = author.get("family", "").strip()
                given = author.get("given", "").strip()
                name = (given + " " + family).strip() or family or "Unknown"
                authors.append(name)
            year = None
            issued = item.get("issued", {}).get("date-parts", [[None]])
            if issued and issued[0] and issued[0][0]:
                year = int(issued[0][0])
            venue = (item.get("container-title") or [""])[0]
            abstract = strip_tags(item.get("abstract", "") or "")
            records.append(SourceRecord(
                source_id="",
                title=re.sub(r"\s+", " ", titles[0]).strip(),
                authors=tuple(authors),
                year=year,
                url_or_path=item.get("URL", ""),
                doi=item.get("DOI", ""),
                venue=venue,
                abstract=abstract,
                source_type=item.get("type", "journal-article"),
                verification_status=VerificationStatus.VERIFIED,
                verification_notes="metadata resolved by Crossref REST API",
            ))
        return records


class SemanticScholarBackend(_HttpJsonBackend):
    name = "semanticscholar"

    def search(self, query: str, limit: int = 5) -> List[SourceRecord]:
        fields = "title,abstract,year,authors,venue,externalIds,url,publicationTypes,citationCount"
        params = urllib.parse.urlencode({
            "query": query,
            "limit": str(max(1, min(limit, 20))),
            "fields": fields,
        })
        payload = self._get("https://api.semanticscholar.org/graph/v1/paper/search?" + params)
        if not payload:
            return []
        records = []
        for item in payload.get("data", []) or []:
            title = (item.get("title") or "").strip()
            if not title:
                continue
            authors = tuple(a.get("name", "Unknown") for a in item.get("authors", []) or [])
            external = item.get("externalIds") or {}
            records.append(SourceRecord(
                source_id="",
                title=title,
                authors=authors,
                year=item.get("year"),
                url_or_path=item.get("url", ""),
                doi=external.get("DOI", ""),
                venue=item.get("venue", "") or "",
                abstract=(item.get("abstract") or "").strip(),
                source_type="paper",
                verification_status=VerificationStatus.PARTIAL,
                verification_notes="resolved by Semantic Scholar Graph API",
            ))
        return records


class ArxivBackend(_HttpJsonBackend):
    name = "arxiv"

    def search(self, query: str, limit: int = 5) -> List[SourceRecord]:
        params = urllib.parse.urlencode({
            "search_query": "all:" + query.replace(" ", "+"),
            "start": "0",
            "max_results": str(max(1, min(limit, 20))),
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
        request = urllib.request.Request("https://export.arxiv.org/api/query?" + params,
                                         headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
        except Exception:
            return []
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            return []
        records = []
        for entry in root.findall(ATOM + "entry"):
            title = (entry.findtext(ATOM + "title") or "").strip()
            if not title:
                continue
            title = re.sub(r"\s+", " ", title)
            summary = re.sub(r"\s+", " ", (entry.findtext(ATOM + "summary") or "").strip())
            authors = tuple(a.findtext(ATOM + "name") or "Unknown" for a in entry.findall(ATOM + "author"))
            published = entry.findtext(ATOM + "published") or ""
            year = int(published[:4]) if published[:4].isdigit() else None
            abs_url = entry.findtext(ATOM + "id") or ""
            pdf_url = ""
            for link in entry.findall(ATOM + "link"):
                if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                    pdf_url = link.get("href") or ""
            records.append(SourceRecord(
                source_id="",
                title=title,
                authors=authors,
                year=year,
                url_or_path=abs_url,
                doi=arxiv_to_doi(abs_url),
                venue="arXiv preprint",
                abstract=summary,
                source_type="preprint",
                verification_status=VerificationStatus.VERIFIED,
                verification_notes="resolved by arXiv Atom API",
                locator=pdf_url,
            ))
        return records


def arxiv_to_doi(abs_url: str) -> str:
    match = re.search(r"arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5}v?\d*)", abs_url or "")
    if not match:
        return ""
    return "10.48550/arXiv." + match.group(1)


class LocalCorpusBackend(SearchBackend):
    """Offline corpus of .txt / .json fixtures with full text available."""

    name = "local"

    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir

    def search(self, query: str, limit: int = 5) -> List[SourceRecord]:
        if not self.corpus_dir or not os.path.isdir(self.corpus_dir):
            return []
        terms = [t.lower() for t in re.split(r"[^\w\u0600-\u06FF]+", query or "") if len(t) > 2]
        scored = []
        for name in sorted(os.listdir(self.corpus_dir)):
            if not name.endswith(".txt"):
                continue
            path = os.path.join(self.corpus_dir, name)
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
            head = text.split("\n", 1)[0]
            meta = {}
            if head.startswith("#"):
                for chunk in head.lstrip("#").split("|"):
                    if ":" in chunk:
                        key, value = chunk.split(":", 1)
                        meta[key.strip()] = value.strip()
            body = text.split("\n", 1)[1] if "\n" in text else text
            score = sum(1 for term in terms if term in text.lower())
            scored.append((score, name, path, text, meta, body))
        scored.sort(key=lambda item: (-item[0], item[1]))
        records = []
        for score, name, path, text, meta, body in scored[:limit]:
            title = meta.get("title", name.replace(".txt", "").replace("_", " "))
            authors = tuple(a.strip() for a in meta.get("authors", "").split(";") if a.strip())
            year = int(meta["year"]) if meta.get("year", "").isdigit() else None
            records.append(SourceRecord(
                source_id="",
                title=title,
                authors=authors,
                year=year,
                url_or_path=path,
                doi=meta.get("doi", ""),
                venue=meta.get("venue", ""),
                abstract=meta.get("abstract", ""),
                source_type=meta.get("type", "preprint"),
                verification_status=VerificationStatus.VERIFIED,
                verification_notes="offline corpus fixture",
                local_path=path,
            ))
        return records

    def all_documents(self) -> List[tuple]:
        """Return [(metadata, body)] for every fixture, used by the offline mode."""
        out = []
        if not self.corpus_dir or not os.path.isdir(self.corpus_dir):
            return out
        for name in sorted(os.listdir(self.corpus_dir)):
            if not name.endswith(".txt"):
                continue
            path = os.path.join(self.corpus_dir, name)
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
            head = text.split("\n", 1)[0]
            meta = {}
            if head.startswith("#"):
                for chunk in head.lstrip("#").split("|"):
                    if ":" in chunk:
                        key, value = chunk.split(":", 1)
                        meta[key.strip()] = value.strip()
            body = text.split("\n", 1)[1] if "\n" in text else text
            out.append((meta, body, path))
        return out


class MultiBackend(SearchBackend):
    """Fans out to several backends, then de-duplicates by DOI / normalised title."""

    name = "multi"

    def __init__(self, backends: List[SearchBackend]):
        self.backends = backends

    def search(self, query: str, limit: int = 5) -> List[SourceRecord]:
        """Round-robin across backends so every source type is represented.

        Concatenating the backends would let the first one fill the whole
        quota, which in practice means a literature review made only of DOI
        landing pages. The round-robin keeps Crossref, arXiv and Semantic
        Scholar in balance.
        """
        seen = set()
        merged: List[SourceRecord] = []
        results: List[List[SourceRecord]] = []
        for backend in self.backends:
            try:
                results.append(backend.search(query, limit=limit))
            except Exception:
                results.append([])
        position = 0
        while len(merged) < limit and any(position < len(batch) for batch in results):
            for batch in results:
                if position >= len(batch):
                    continue
                record = batch[position]
                key = (record.doi or "").lower() or re.sub(r"\W+", "", record.title.lower())
                if key in seen:
                    continue
                seen.add(key)
                merged.append(record)
                if len(merged) >= limit:
                    return merged
            position += 1
        return merged


def build_backends(offline: bool = False, corpus_dir: Optional[str] = None,
                   user_agent: str = "rscholar/1.0 (academic multi-agent researcher)") -> List[SearchBackend]:
    if offline:
        backends = [LocalCorpusBackend(corpus_dir or "")]
        return backends
    backends = [CrossrefBackend(user_agent=user_agent), ArxivBackend(user_agent=user_agent)]
    backends.append(SemanticScholarBackend(user_agent=user_agent))
    if corpus_dir:
        backends.append(LocalCorpusBackend(corpus_dir))
    return backends
