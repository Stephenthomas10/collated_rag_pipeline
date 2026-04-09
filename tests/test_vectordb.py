"""Smoke tests for the ChromaDB vector store."""

import uuid
from pathlib import Path

import numpy as np
import pytest

from src.chunking.chunker import Chunk
from src.vectordb.store import ChromaVectorStore

_DIM = 64  # small fixed dimension for test embeddings


@pytest.fixture
def store(tmp_path) -> ChromaVectorStore:
    return ChromaVectorStore(
        db_path=tmp_path / "chroma",
        collection_name="test_col",
    )


def _random_embedding() -> list[float]:
    v = np.random.rand(_DIM).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


def _make_chunk(text: str, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid4()),
        text=text,
        source_path=Path("test.txt"),
        parser_used="plaintext",
        chunk_index=index,
        metadata={"original_type": "txt"},
    )


def test_empty_store_count_is_zero(store):
    assert store.count() == 0


def test_upsert_increases_count(store):
    chunks = [_make_chunk(f"Text {i}", i) for i in range(5)]
    embeddings = [_random_embedding() for _ in chunks]
    store.upsert_chunks(chunks, embeddings)
    assert store.count() == 5


def test_query_returns_correct_count(store):
    chunks = [_make_chunk(f"Document {i}", i) for i in range(10)]
    embeddings = [_random_embedding() for _ in chunks]
    store.upsert_chunks(chunks, embeddings)

    q = _random_embedding()
    results = store.query(q, top_k=3)
    assert len(results) == 3


def test_query_result_structure(store):
    chunk = _make_chunk("The sky is blue.")
    emb = _random_embedding()
    store.upsert_chunks([chunk], [emb])

    results = store.query(emb, top_k=1)
    assert len(results) == 1

    r = results[0]
    assert "text" in r
    assert "metadata" in r
    assert "score" in r
    assert r["text"] == "The sky is blue."
    assert 0.0 <= r["score"] <= 1.0


def test_upsert_is_idempotent(store):
    chunk = _make_chunk("Stable text.")
    emb = _random_embedding()
    store.upsert_chunks([chunk], [emb])
    store.upsert_chunks([chunk], [emb])  # second upsert with same ID
    assert store.count() == 1


def test_reset_clears_all_vectors(store):
    chunks = [_make_chunk(f"Item {i}", i) for i in range(3)]
    embeddings = [_random_embedding() for _ in chunks]
    store.upsert_chunks(chunks, embeddings)
    assert store.count() == 3

    store.reset()
    assert store.count() == 0


def test_metadata_persisted(store):
    chunk = _make_chunk("Metadata test.")
    chunk.metadata["custom_key"] = "hello"
    emb = _random_embedding()
    store.upsert_chunks([chunk], [emb])

    results = store.query(emb, top_k=1)
    assert results[0]["metadata"]["custom_key"] == "hello"


def test_mismatched_lengths_raise(store):
    chunks = [_make_chunk("A"), _make_chunk("B")]
    embeddings = [_random_embedding()]  # only one embedding for two chunks
    with pytest.raises(ValueError, match="same length"):
        store.upsert_chunks(chunks, embeddings)
