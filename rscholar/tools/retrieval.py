"""Chunking and lexical retrieval (BM25) with Arabic support.

The point of this module is that agents never re-read a whole paper: they ask
the index for the few chunks that matter and every chunk keeps its provenance
(source_id, page, section), so an answer can always be traced to a page.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .text import normalize_arabic

ARABIC_RANGE = "\u0600-\u06FF"
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[" + ARABIC_RANGE + r"]+")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have",
    "which", "their", "there", "these", "those", "using", "used", "use", "our", "we", "can",
    "been", "than", "into", "over", "under", "such", "between", "also", "more", "most", "not",
    "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "التي", "الذي", "كان", "كانت", "أو",
    "أن", "إن", "ثم", "قد", "لم", "كما", "بين", "بعد", "قبل", "عند", "حيث", "وهو", "وهي",
}

ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و")
ARABIC_SUFFIXES = ("ات", "ون", "ين", "ان", "ها", "هم", "نا", "ه", "ية")


def tokenize(text: str) -> List[str]:
    """Tokenise Latin + Arabic text with light, conservative stemming."""
    normalized = normalize_arabic(text or "").lower()
    tokens: List[str] = []
    for raw in TOKEN_RE.findall(normalized):
        token = raw.strip()
        if len(token) <= 1 or token in STOPWORDS:
            continue
        if re.match(r"^[" + ARABIC_RANGE + r"]+$", token):
            if len(token) > 4:
                for prefix in ARABIC_PREFIXES:
                    if token.startswith(prefix) and len(token) - len(prefix) >= 3:
                        token = token[len(prefix):]
                        break
            if len(token) > 4:
                for suffix in ARABIC_SUFFIXES:
                    if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                        token = token[: -len(suffix)]
                        break
        else:
            if len(token) > 4:
                for suffix in ("ations", "ation", "ings", "ing", "ies", "ers", "ed", "es", "s"):
                    if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                        token = token[: -len(suffix)]
                        break
        if token not in STOPWORDS and len(token) > 1:
            tokens.append(token)
    return tokens


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    text: str
    index: int = 0
    page: Optional[int] = None
    section: str = ""
    token_count: int = 0

    def locator(self) -> str:
        if self.page:
            return "p." + str(self.page) + ((" / " + self.section) if self.section else "")
        return self.section or "body"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source_id: str


class Chunker:
    """Paragraph-aware splitter with overlap and page awareness."""

    def __init__(self, chunk_size: int = 1400, overlap: int = 180, chunk_overlap: int = None):
        self.chunk_size = max(200, chunk_size)
        overlap = overlap if chunk_overlap is None else chunk_overlap
        self.overlap = max(0, min(overlap, self.chunk_size // 2))

    def split(self, source_id: str, text: str, pages: Optional[Sequence[tuple]] = None) -> List[Chunk]:
        chunks: List[Chunk] = []
        if pages:
            for page_number, page_text in pages:
                for piece in self._split_text(page_text):
                    chunks.append(Chunk(
                        chunk_id=source_id + "-c" + str(len(chunks) + 1),
                        source_id=source_id,
                        text=piece,
                        index=len(chunks),
                        page=page_number,
                        token_count=len(tokenize(piece)),
                    ))
            return chunks
        for piece in self._split_text(text):
            chunks.append(Chunk(
                chunk_id=source_id + "-c" + str(len(chunks) + 1),
                source_id=source_id,
                text=piece,
                index=len(chunks),
                token_count=len(tokenize(piece)),
            ))
        return chunks

    def _split_text(self, text: str) -> List[str]:
        text = (text or "").strip()
        if not text:
            return []
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            paragraphs = [text]
        pieces: List[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = (current + "\n\n" + paragraph).strip() if current else paragraph
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue
            if current:
                pieces.append(current)
            if len(paragraph) > self.chunk_size:
                start = 0
                while start < len(paragraph):
                    end = min(start + self.chunk_size, len(paragraph))
                    pieces.append(paragraph[start:end].strip())
                    start = end - self.overlap if end < len(paragraph) else end
                current = ""
            else:
                current = paragraph
        if current:
            pieces.append(current)
        return [p for p in pieces if p]


class BM25:
    """Okapi BM25, implemented locally to avoid external dependencies."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: Dict[str, int] = {}
        self.doc_len: List[int] = []
        self.term_freqs: List[Dict[str, int]] = []
        self.avgdl: float = 0.0

    def fit(self, documents: Sequence[Sequence[str]]) -> "BM25":
        self.doc_freqs = {}
        self.doc_len = []
        self.term_freqs = []
        for tokens in documents:
            counts: Dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self.term_freqs.append(counts)
            self.doc_len.append(len(tokens))
            for token in counts:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        return self

    def score(self, query_tokens: Sequence[str]) -> List[float]:
        n = len(self.term_freqs)
        scores = [0.0] * n
        if n == 0:
            return scores
        for token in set(query_tokens):
            df = self.doc_freqs.get(token, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for index, counts in enumerate(self.term_freqs):
                tf = counts.get(token, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * (self.doc_len[index] / (self.avgdl or 1)))
                scores[index] += idf * (tf * (self.k1 + 1)) / denom
        return scores


class LocalIndex:
    """In-memory chunk store + BM25 ranking, per run."""

    def __init__(self):
        self.chunks: List[Chunk] = []
        self._by_source: Dict[str, List[int]] = {}

    def add_chunk(self, chunk: Chunk) -> Chunk:
        self.chunks.append(chunk)
        self._by_source.setdefault(chunk.source_id, []).append(len(self.chunks) - 1)
        return chunk

    def add_document(self, source_id: str, text: str, pages: Optional[Sequence[tuple]] = None,
                     chunker: Optional[Chunker] = None) -> List[Chunk]:
        chunker = chunker or Chunker()
        created = chunker.split(source_id, text, pages=pages)
        for chunk in created:
            self.add_chunk(chunk)
        return created

    def search(self, query: str, top_k: int = 6, source_ids: Optional[Sequence[str]] = None) -> List[Hit]:
        if not self.chunks:
            return []
        allowed = None
        if source_ids is not None:
            allowed = set(source_ids)
        candidate_positions = []
        corpus_tokens = []
        for position, chunk in enumerate(self.chunks):
            if allowed is not None and chunk.source_id not in allowed:
                continue
            candidate_positions.append(position)
            corpus_tokens.append(tokenize(chunk.text))
        bm25 = BM25().fit(corpus_tokens)
        scores = bm25.score(tokenize(query))
        hits = []
        for offset, position in enumerate(candidate_positions):
            score = scores[offset]
            if score <= 0:
                continue
            hits.append(Hit(chunk=self.chunks[position], score=round(score, 4), source_id=self.chunks[position].source_id))
        hits.sort(key=lambda hit: -hit.score)
        return hits[:top_k]

    def stats(self) -> dict:
        return {
            "chunks": len(self.chunks),
            "sources": len(self._by_source),
            "per_source": {k: len(v) for k, v in self._by_source.items()},
        }
