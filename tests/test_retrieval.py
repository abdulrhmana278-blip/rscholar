"""Chunking and BM25 retrieval, including Arabic tokenisation."""

from __future__ import annotations

from rscholar.tools.retrieval import Chunker, LocalIndex, tokenize


def test_arabic_tokens_are_normalised():
    tokens = tokenize("التوليد المعزز بالاسترجاع في الأنظمة")
    assert tokens
    assert all("ً" not in token and "ـ" not in token for token in tokens)


def test_arabic_article_prefix_is_stripped():
    assert "نظام" in tokenize("النظام العربي")


def test_chunker_keeps_provenance_and_respects_size():
    chunker = Chunker(chunk_size=300, overlap=50)
    text = "\n\n".join(["paragraph " + str(i) + " " + ("word " * 40) for i in range(12)])
    chunks = chunker.split("S1", text)
    assert chunks
    assert all(chunk.source_id == "S1" for chunk in chunks)
    assert all(len(chunk.text) <= 460 for chunk in chunks)


def test_pdf_pages_are_preserved_as_locators():
    chunker = Chunker(chunk_size=200, overlap=20)
    pages = [(1, "alpha " * 60), (2, "beta " * 60)]
    chunks = chunker.split("S2", "ignored", pages=pages)
    assert [chunk.page for chunk in chunks][:2] == [1, 1]


def test_bm25_ranks_the_relevant_chunk_first():
    index = LocalIndex()
    index.add_document("S1", "Retrieval augmented generation evaluation uses a question set. " * 6)
    index.add_document("S2", "Chunking strategies change what the retriever can observe. " * 6)
    hits = index.search("chunking strategy", top_k=2)
    assert hits
    assert hits[0].source_id == "S2"


def test_search_can_be_restricted_to_sources():
    index = LocalIndex()
    index.add_document("S1", "evaluation of retrieval systems " * 8)
    index.add_document("S2", "evaluation of retrieval systems " * 8)
    hits = index.search("evaluation retrieval", top_k=5, source_ids=["S2"])
    assert hits
    assert all(hit.source_id == "S2" for hit in hits)
