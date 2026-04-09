"""
Tests for FileSession (single-file QA session).

All tests are fully offline — no embedding model or reranker model is loaded.

Strategy
--------
- ``SentenceTransformerEmbedder`` is patched at ``src.session`` import level.
  The mock's ``embed()`` side-effect returns a correctly shaped numpy array
  based on ``len(texts)`` so both the upsert (N chunks) and the query
  (1 question) paths work without any dimension mismatch.
- Reranking is disabled in test Settings (``reranker_enabled=False``) so
  ``NoOpReranker`` is used — no cross-encoder model downloaded.
- ChromaDB uses ``tmp_path`` for a real (but temporary) persistent store.
- ``FileSession.close()`` calls ``store.drop()`` to delete the temp collection;
  this is tested by verifying the collection is absent from a fresh client.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.config.settings import Settings
from src.session import FileSession, _safe_stem

# ── ChromaDB name validation ───────────────────────────────────────────────────

# Mirrors the subset of ChromaDB's internal name constraints that we can
# verify without hitting the DB.
_CHROMA_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]$")


def _is_valid_chroma_name(name: str) -> bool:
    """Return True iff *name* satisfies ChromaDB collection naming rules."""
    return 3 <= len(name) <= 512 and bool(_CHROMA_NAME_RE.match(name))


# ── Shared test helpers ────────────────────────────────────────────────────────

_EMBED_DIM = 64
_SAMPLE_TEXT = (
    "Vector databases store high-dimensional embeddings.\n\n"
    "ChromaDB is a popular open-source vector database.\n\n"
    "Retrieval-augmented generation combines search with text generation.\n\n"
    "FAISS is a similarity search library by Facebook AI Research.\n\n"
    "Reranking improves retrieval precision with a cross-encoder model."
)


def _mock_embed(texts: list[str]) -> np.ndarray:
    """Return a unit-normalised random embedding matrix of shape (N, DIM)."""
    arr = np.random.rand(len(texts), _EMBED_DIM).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-9)


def _make_settings(tmp_path: Path) -> Settings:
    """Settings suitable for offline tests: no reranker, temp chroma path."""
    return Settings(
        chroma_db_path=tmp_path / "chroma",
        reranker_enabled=False,
        embedding_model="mock-embedding-model",  # never loaded; embedder is mocked
    )


def _make_txt(tmp_path: Path, name: str = "doc.txt", text: str = _SAMPLE_TEXT) -> Path:
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    return f


def _patched_session(tmp_path: Path, file_path: Path) -> "FileSession":
    """Create a FileSession with the embedder mocked out."""
    with patch("src.session.SentenceTransformerEmbedder") as mock_cls:
        mock_emb = MagicMock()
        mock_emb.embed.side_effect = _mock_embed
        mock_cls.return_value = mock_emb
        # The patch must stay active during __init__, but we need the object
        # afterwards.  Use object.__new__ trick is unnecessary here — the
        # patch context covers the entire __init__ call below.
        session = FileSession(file_path, _make_settings(tmp_path))
    return session


# ── _safe_stem ────────────────────────────────────────────────────────────────


def test_safe_stem_plain_alphanumeric():
    """A clean alphanumeric stem is returned unchanged."""
    assert _safe_stem(Path("report.pdf")) == "report"


def test_safe_stem_hyphens_preserved():
    """Hyphens are a valid character and must not be altered."""
    assert _safe_stem(Path("my-document.pdf")) == "my-document"


def test_safe_stem_underscores_replaced():
    """Underscores are replaced with hyphens (underscore not in middle of name)."""
    # ChromaDB allows underscores in the middle but our _safe_stem normalises
    # to hyphens for consistency.
    result = _safe_stem(Path("my_document.pdf"))
    assert "_" not in result
    assert "my" in result
    assert "document" in result


def test_safe_stem_mixed_separators():
    """Mixed hyphens, underscores, and dots are all normalised to hyphens."""
    result = _safe_stem(Path("my-document_v2.pdf"))
    assert result == "my-document-v2"


def test_safe_stem_spaces_replaced():
    """Spaces become hyphens; no raw spaces in the output."""
    result = _safe_stem(Path("Annual Report 2024.docx"))
    assert " " not in result
    assert "Annual" in result or "annual" in result.lower()


def test_safe_stem_collapses_multiple_hyphens():
    """Consecutive hyphens are collapsed to a single hyphen."""
    result = _safe_stem(Path("hello---world.txt"))
    assert "--" not in result
    assert result == "hello-world"


def test_safe_stem_strips_edge_hyphens():
    """Leading and trailing hyphens are stripped."""
    result = _safe_stem(Path("--hello--.txt"))
    assert not result.startswith("-")
    assert not result.endswith("-")
    assert "hello" in result


def test_safe_stem_truncation_respects_max_len():
    """Result never exceeds max_len characters."""
    result = _safe_stem(Path("a" * 100 + ".txt"))
    assert len(result) <= 20


def test_safe_stem_truncation_no_trailing_hyphen():
    """Truncation must not leave a trailing hyphen."""
    # Craft a stem whose 20th char would be a hyphen after replacement.
    # e.g. "aaaaaaaaaaaaaaaaaaaX_bbbbb" → truncated at pos 20 is 'a…X-'
    stem_name = "a" * 19 + "_" + "b" * 10
    result = _safe_stem(Path(f"{stem_name}.txt"), max_len=20)
    assert not result.endswith("-"), f"Trailing hyphen in: {result!r}"


def test_safe_stem_all_special_chars_fallback():
    """A stem made entirely of special characters falls back to 'file'."""
    result = _safe_stem(Path("___###___.txt"))
    assert result == "file"


def test_safe_stem_empty_stem_fallback():
    """An effectively empty stem (all non-alphanum) falls back to 'file'."""
    result = _safe_stem(Path("...txt"))  # stem = "...txt" → all dots → "file"
    assert result == "file" or result.replace("-", "") != ""


def test_safe_stem_dot_file_uses_name():
    """For dot-files with no meaningful stem, path.name is used as fallback."""
    # e.g. Path(".gitignore").stem == ".gitignore", suffix == ""
    result = _safe_stem(Path(".gitignore"))
    assert result  # non-empty
    assert result != "-"


def test_safe_stem_pure_numbers():
    """A numeric-only stem is valid (digits are alphanumeric)."""
    result = _safe_stem(Path("2024.txt"))
    assert result == "2024"


def test_safe_stem_unicode_stripped():
    """Non-ASCII characters are replaced; result is still safe."""
    result = _safe_stem(Path("café_report.txt"))
    assert result  # non-empty
    assert all(
        c
        in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"  # pragma: allowlist secret
        for c in result
    )


# ── Collection name validity ───────────────────────────────────────────────────


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_is_valid_for_chroma(mock_cls, tmp_path):
    """Generated collection name must satisfy ChromaDB naming rules."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert _is_valid_chroma_name(name), (
        f"Collection name {name!r} does not satisfy ChromaDB rules.\n"
        "Must be 3-512 chars, [a-zA-Z0-9._-], start/end with [a-zA-Z0-9]."
    )


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_starts_with_alphanumeric(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert name[0].isalnum(), f"Name {name!r} starts with non-alphanumeric char."


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_ends_with_alphanumeric(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert name[-1].isalnum(), f"Name {name!r} ends with non-alphanumeric char."


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_no_leading_underscore(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert not name.startswith("_"), f"Name {name!r} starts with underscore."


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_no_trailing_separator(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert not name.endswith("-"), f"Name {name!r} ends with hyphen."
    assert not name.endswith("_"), f"Name {name!r} ends with underscore."
    assert not name.endswith("."), f"Name {name!r} ends with period."


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_valid_chars_only(mock_cls, tmp_path):
    """Every character in the name must be in [a-zA-Z0-9._-]."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    invalid = [c for c in name if not re.match(r"[a-zA-Z0-9._-]", c)]
    assert not invalid, f"Name {name!r} contains invalid chars: {invalid}"


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_min_length(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert len(name) >= 3, f"Name {name!r} is too short ({len(name)} chars)."


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_valid_for_unusual_filename(mock_cls, tmp_path):
    """Collection name must be Chroma-valid even for unusual file stems."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    # A filename whose stem is all special characters.
    f = tmp_path / "___###___.txt"
    f.write_text(_SAMPLE_TEXT, encoding="utf-8")

    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert _is_valid_chroma_name(
        name
    ), f"Collection name {name!r} is invalid for Chroma."


@patch("src.session.SentenceTransformerEmbedder")
def test_collection_name_valid_for_spaced_filename(mock_cls, tmp_path):
    """Collection name must be valid when file stem contains spaces."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = tmp_path / "Annual Report 2024.txt"
    f.write_text(_SAMPLE_TEXT, encoding="utf-8")

    with FileSession(f, _make_settings(tmp_path)) as session:
        name = session._collection_name

    assert _is_valid_chroma_name(
        name
    ), f"Collection name {name!r} is invalid for Chroma."


# ── FileSession initialisation ────────────────────────────────────────────────


@patch("src.session.SentenceTransformerEmbedder")
def test_session_init_txt(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    session = FileSession(f, _make_settings(tmp_path))

    assert session.chunk_count >= 1
    assert session.file_path == f.resolve()
    session.close()


@patch("src.session.SentenceTransformerEmbedder")
def test_session_init_md(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = tmp_path / "notes.md"
    f.write_text(
        "# Title\n\nFirst section.\n\n## Section Two\n\nContent here.",
        encoding="utf-8",
    )

    session = FileSession(f, _make_settings(tmp_path))
    assert session.chunk_count >= 1
    session.close()


@patch("src.session.SentenceTransformerEmbedder")
def test_session_init_csv(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = tmp_path / "data.csv"
    f.write_text("name,score\nAlice,90\nBob,85\nCarol,92\n", encoding="utf-8")

    session = FileSession(f, _make_settings(tmp_path))
    assert session.chunk_count >= 1
    session.close()


@patch("src.session.SentenceTransformerEmbedder")
def test_session_collection_name_is_unique(mock_cls, tmp_path):
    """Two sessions on the same file get different collection names."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    settings = _make_settings(tmp_path)

    s1 = FileSession(f, settings)
    s2 = FileSession(f, settings)

    assert s1._collection_name != s2._collection_name

    s1.close()
    s2.close()


def test_session_unsupported_extension(tmp_path):
    f = tmp_path / "archive.zip"
    f.write_text("not a document")
    with pytest.raises(ValueError, match="Unsupported"):
        FileSession(f, _make_settings(tmp_path))


def test_session_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        FileSession(tmp_path / "ghost.txt", _make_settings(tmp_path))


@patch("src.session.SentenceTransformerEmbedder")
def test_session_empty_file_raises(mock_cls, tmp_path):
    """A file that produces zero chunks raises ValueError."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = tmp_path / "empty.txt"
    f.write_text("   \n\n   ", encoding="utf-8")

    with pytest.raises(ValueError, match="no text chunks"):
        FileSession(f, _make_settings(tmp_path))


# ── FileSession.retrieve ──────────────────────────────────────────────────────


@patch("src.session.SentenceTransformerEmbedder")
def test_session_retrieve_returns_list(mock_cls, tmp_path):
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        results = session.retrieve("What is ChromaDB?")

    assert isinstance(results, list)
    assert len(results) >= 1


@patch("src.session.SentenceTransformerEmbedder")
def test_session_retrieve_result_structure(mock_cls, tmp_path):
    """Each result must have 'text', 'metadata', and 'score' keys."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        results = session.retrieve("vector database")

    for r in results:
        assert "text" in r
        assert "metadata" in r
        assert "score" in r


@patch("src.session.SentenceTransformerEmbedder")
def test_session_retrieve_source_path_matches_file(mock_cls, tmp_path):
    """Metadata source_path must point back to the ingested file."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        results = session.retrieve("embedding")

    for r in results:
        assert str(f.resolve()) in r["metadata"]["source_path"]


# ── FileSession.close / context manager ──────────────────────────────────────


@patch("src.session.SentenceTransformerEmbedder")
def test_session_close_drops_collection(mock_cls, tmp_path):
    """After close(), the temporary collection must no longer exist in ChromaDB."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    settings = _make_settings(tmp_path)

    session = FileSession(f, settings)
    col_name = session._collection_name
    assert session._store.count() >= 1  # sanity: data was written

    session.close()

    assert session._store is None  # reference cleared

    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    existing = [c.name for c in client.list_collections()]
    assert col_name not in existing


@patch("src.session.SentenceTransformerEmbedder")
def test_session_close_is_idempotent(mock_cls, tmp_path):
    """Calling close() twice must not raise."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    session = FileSession(f, _make_settings(tmp_path))
    session.close()
    session.close()  # second call — must not raise


@patch("src.session.SentenceTransformerEmbedder")
def test_session_context_manager_closes_on_exit(mock_cls, tmp_path):
    """The context manager must call close() when the with-block exits normally."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    settings = _make_settings(tmp_path)

    with FileSession(f, settings) as session:
        col_name = session._collection_name

    assert session._store is None

    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    existing = [c.name for c in client.list_collections()]
    assert col_name not in existing


@patch("src.session.SentenceTransformerEmbedder")
def test_session_context_manager_closes_on_exception(mock_cls, tmp_path):
    """The context manager must call close() even if an exception is raised."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    settings = _make_settings(tmp_path)

    col_name = None
    with pytest.raises(RuntimeError, match="test error"):
        with FileSession(f, settings) as session:
            col_name = session._collection_name
            raise RuntimeError("test error")

    assert session._store is None

    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    existing = [c.name for c in client.list_collections()]
    assert col_name not in existing


# ── top_k override ────────────────────────────────────────────────────────────


@patch("src.session.SentenceTransformerEmbedder")
def test_session_top_k_respected(mock_cls, tmp_path):
    """Setting retriever.top_k to 1 must return at most 1 result."""
    mock_emb = MagicMock()
    mock_emb.embed.side_effect = _mock_embed
    mock_cls.return_value = mock_emb

    f = _make_txt(tmp_path)
    with FileSession(f, _make_settings(tmp_path)) as session:
        session._retriever.top_k = 1
        results = session.retrieve("database")

    assert len(results) <= 1
