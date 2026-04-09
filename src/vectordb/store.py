"""
ChromaDB vector store wrapper.

Provides create-or-load, upsert, query, reset, and count operations.
All metadata values are coerced to strings before storage because ChromaDB
only accepts string metadata values.

Requires: ``uv add chromadb``
"""

import logging
from pathlib import Path
from typing import Any

from src.chunking.chunker import Chunk

logger = logging.getLogger(__name__)

# ChromaDB recommends batches of ≤ 256 during upsert.
_UPSERT_BATCH_SIZE = 256


class ChromaVectorStore:
    """Persistent ChromaDB collection with a clean CRUD interface."""

    def __init__(self, db_path: Path, collection_name: str) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Run: uv add chromadb"
            ) from exc

        db_path.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Opening ChromaDB at '%s', collection='%s'",
            db_path,
            collection_name,
        )
        self._client = chromadb.PersistentClient(path=str(db_path))
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """
        Upsert *chunks* and their pre-computed *embeddings* into the collection.

        Automatically batches to stay within ChromaDB's recommended size limit.
        Existing chunk IDs are overwritten (idempotent re-ingest).
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )

        for start in range(0, len(chunks), _UPSERT_BATCH_SIZE):
            batch_c = chunks[start : start + _UPSERT_BATCH_SIZE]
            batch_e = embeddings[start : start + _UPSERT_BATCH_SIZE]

            self._collection.upsert(
                ids=[c.chunk_id for c in batch_c],
                embeddings=batch_e,
                documents=[c.text for c in batch_c],
                metadatas=[
                    {
                        "source_path": str(c.source_path),
                        "parser_used": c.parser_used,
                        "chunk_index": str(c.chunk_index),
                        # Flatten extra metadata; coerce all values to str.
                        **{k: str(v) for k, v in c.metadata.items()},
                    }
                    for c in batch_c
                ],
            )

        logger.info(
            "Upserted %d chunk(s) into collection '%s'.",
            len(chunks),
            self._collection_name,
        )

    # ── Read ──────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the *top_k* nearest chunks to *query_embedding*.

        Returns
        -------
        list[dict]:
            Each dict has keys ``"text"``, ``"metadata"``, and ``"score"``
            (cosine similarity, higher = more similar).
        """
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        # ChromaDB returns cosine *distance* (0 = identical, 2 = opposite).
        # Convert to similarity score in [0, 1].
        return [
            {
                "text": doc,
                "metadata": meta,
                "score": round(1.0 - (dist / 2.0), 6),
            }
            for doc, meta, dist in zip(docs, metas, distances, strict=False)
        ]

    # ── Admin ─────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Delete and recreate the collection (clears all vectors)."""
        logger.warning(
            "Resetting collection '%s'. All existing vectors will be lost.",
            self._collection_name,
        )
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def drop(self) -> None:
        """
        Permanently delete this collection without recreating it.

        Used by ``FileSession`` to clean up temporary session collections.
        Unlike ``reset()``, the collection is gone after this call — do not
        call any other methods on this instance afterwards.
        """
        logger.info("Dropping collection '%s'.", self._collection_name)
        self._client.delete_collection(self._collection_name)

    def count(self) -> int:
        """Return the number of vectors currently in the collection."""
        return self._collection.count()
