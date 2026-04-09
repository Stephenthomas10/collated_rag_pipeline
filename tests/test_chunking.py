"""Tests for chunking behaviour and metadata propagation."""

from pathlib import Path

from src.chunking.chunker import Chunk, chunk_document
from src.parsers.base import ParsedDocument


def _make_doc(text: str, meta: dict | None = None) -> ParsedDocument:
    return ParsedDocument(
        text=text,
        source_path=Path("test.txt"),
        parser_used="plaintext",
        metadata=meta or {},
    )


def test_basic_chunking_returns_chunks():
    doc = _make_doc("Para one.\n\nPara two.\n\nPara three.")
    chunks = chunk_document(doc, chunk_size=50, chunk_overlap=10)
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)


def test_chunk_ids_are_unique():
    text = "\n\n".join(f"Paragraph number {i}." for i in range(30))
    doc = _make_doc(text)
    chunks = chunk_document(doc, chunk_size=40, chunk_overlap=5)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_text_not_empty():
    doc = _make_doc("Some content.\n\nMore content here.")
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=64)
    assert all(c.text.strip() for c in chunks)


def test_metadata_inherited():
    doc = _make_doc("Content.", meta={"original_type": "pdf", "page_count": "3"})
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=64)
    assert chunks[0].metadata["original_type"] == "pdf"
    assert chunks[0].metadata["page_count"] == "3"


def test_chunk_index_in_metadata():
    doc = _make_doc("Short text.")
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=64)
    for i, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == i


def test_source_path_preserved():
    path = Path("my_docs/report.pdf")
    doc = ParsedDocument(text="Text.", source_path=path, parser_used="pymupdf4llm")
    chunks = chunk_document(doc)
    assert all(c.source_path == path for c in chunks)


def test_oversized_paragraph_split():
    # Single long paragraph — must be sliced character-by-character.
    long_para = "x" * 600
    doc = _make_doc(long_para)
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 100


def test_empty_text_produces_no_chunks():
    doc = _make_doc("   \n\n   ")
    chunks = chunk_document(doc, chunk_size=512, chunk_overlap=64)
    assert chunks == []
