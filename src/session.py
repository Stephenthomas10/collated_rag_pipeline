"""
Single-file QA session.

``FileSession`` ingests one document into a *temporary, isolated* ChromaDB
collection so the persistent multi-file index (``rag_documents``) is never
touched.  The temporary collection is deleted when the session closes.

Typical usage
-------------
::

    with FileSession(Path("report.pdf"), settings) as session:
        results = session.retrieve("What are the key findings?")

Or one-shot without a context manager::

    session = FileSession(path, settings)
    results = session.retrieve(question)
    session.close()  # deletes the temp collection
"""

import logging
import re
import uuid
from pathlib import Path
from typing import Any

from src.chunking.chunker import chunk_document
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.parsers.router import ParserRouter
from src.reranker.reranker import CrossEncoderReranker, NoOpReranker
from src.retrieval.retriever import Retriever
from src.vectordb.store import ChromaVectorStore

logger = logging.getLogger(__name__)

# ChromaDB collection name rules:
#   - characters: [a-zA-Z0-9._-]
#   - first and last character: [a-zA-Z0-9]
#   - length: 3–512
_CHROMA_INVALID = re.compile(r"[^a-zA-Z0-9-]")
_CHROMA_MULTI_HYPHEN = re.compile(r"-{2,}")


def _safe_stem(path: Path, max_len: int = 20) -> str:
    """
    Return a ChromaDB-safe, length-capped component derived from *path*'s stem.

    Rules applied
    -------------
    1. Replace every character outside ``[a-zA-Z0-9-]`` with a hyphen.
    2. Collapse runs of hyphens into a single hyphen.
    3. Strip leading and trailing hyphens.
    4. Truncate to *max_len* characters, then strip any trailing hyphen created
       by the truncation.
    5. Fall back to ``"file"`` if the result is empty (e.g. stem was all
       punctuation or the file is a dot-file with no alphanumeric stem).
    """
    stem = path.stem or path.name  # dot-files have no suffix, use full name
    cleaned = _CHROMA_INVALID.sub("-", stem)
    cleaned = _CHROMA_MULTI_HYPHEN.sub("-", cleaned)
    cleaned = cleaned.strip("-")
    cleaned = cleaned[:max_len].rstrip("-")
    return cleaned or "file"


class FileSession:
    """
    Encapsulates a single-file question-answering session.

    Parameters
    ----------
    file_path:
        Path to a single document (PDF, CSV, HTML, TXT, MD, DOCX).
    settings:
        Application ``Settings`` instance (model names, chunk params, …).

    Attributes
    ----------
    file_path:
        Resolved absolute path of the ingested file.
    chunk_count:
        Number of chunks produced and stored during initialisation.
    """

    def __init__(self, file_path: Path, settings) -> None:
        self.file_path = file_path.resolve()
        self._settings = settings

        # ── Validate ─────────────────────────────────────────────────────────
        supported = ParserRouter.supported_extensions()
        if self.file_path.suffix.lower() not in supported:
            raise ValueError(
                f"Unsupported file type '{self.file_path.suffix}'. "
                f"Supported extensions: {supported}"
            )
        if not self.file_path.is_file():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        # ── Isolated collection name ──────────────────────────────────────────
        # Format: session-{stem}-{hex8}
        # Starts with 's' (alphanumeric), ends with a hex char (alphanumeric).
        # All separators are hyphens — ChromaDB permits [a-zA-Z0-9._-] in the
        # middle and requires [a-zA-Z0-9] at both ends.
        short_id = uuid.uuid4().hex[:8]
        self._collection_name = f"session-{_safe_stem(self.file_path)}-{short_id}"
        logger.info(
            "Starting file session: '%s' → collection '%s'.",
            self.file_path.name,
            self._collection_name,
        )

        # ── Parse & chunk ────────────────────────────────────────────────────
        router = ParserRouter(pdf_strategy=settings.pdf_parser)
        doc = router.parse(self.file_path)
        chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)

        if not chunks:
            raise ValueError(
                f"File produced no text chunks: {self.file_path}. "
                "The file may be empty or contain only unsupported content."
            )

        self.chunk_count = len(chunks)

        # ── Embed & store ────────────────────────────────────────────────────
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        store = ChromaVectorStore(settings.chroma_db_path, self._collection_name)

        texts = [c.text for c in chunks]
        embeddings = embedder.embed(texts).tolist()
        store.upsert_chunks(chunks, embeddings)

        logger.info(
            "Session ready: %d chunk(s) indexed from '%s'.",
            self.chunk_count,
            self.file_path.name,
        )

        # ── Retrieval stack ───────────────────────────────────────────────────
        self._embedder = embedder
        self._store = store
        self._retriever = Retriever(embedder, store, top_k=settings.top_k)
        self._reranker = (
            CrossEncoderReranker(settings.reranker_model)
            if settings.reranker_enabled
            else NoOpReranker()
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        """
        Retrieve and rerank the top chunks for *question*.

        Returns
        -------
        list[dict]:
            Each dict has ``"text"``, ``"metadata"``, and ``"score"`` keys.
            Reranker score (if enabled) is available as ``"reranker_score"``.
        """
        results = self._retriever.retrieve(question)
        return self._reranker.rerank(
            question,
            results,
            top_k=(
                self._settings.reranker_top_k
                if self._settings.reranker_enabled
                else None
            ),
        )

    def close(self) -> None:
        """
        Delete the temporary collection and release resources.

        Safe to call more than once; subsequent calls log a warning and return.
        """
        if self._store is None:
            return
        try:
            self._store.drop()
            logger.info(
                "Session closed: collection '%s' deleted.", self._collection_name
            )
        except Exception as exc:
            logger.warning(
                "Could not delete session collection '%s': %s",
                self._collection_name,
                exc,
            )
        finally:
            self._store = None  # prevent double-drop

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "FileSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
