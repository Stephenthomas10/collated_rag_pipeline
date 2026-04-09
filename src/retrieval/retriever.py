"""
Top-k retrieval from the vector store.

``Retriever`` owns the embed-then-query pipeline so callers never need to
handle embeddings directly.
"""

import logging
from typing import Any

from src.embeddings.embedder import EmbedderProtocol
from src.vectordb.store import ChromaVectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """Embeds a query string and retrieves the top-k matching chunks."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        vector_store: ChromaVectorStore,
        top_k: int = 5,
    ) -> None:
        self._embedder = embedder
        self._store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Embed *query* and return the top-k most similar chunks.

        Returns
        -------
        list[dict]:
            Dicts with ``"text"``, ``"metadata"``, and ``"score"`` keys.
        """
        logger.info("Retrieving top-%d chunk(s) for query: '%s'", self.top_k, query)
        embedding = self._embedder.embed([query])
        query_vector: list[float] = embedding[0].tolist()

        results = self._store.query(query_vector, top_k=self.top_k)
        logger.info("Retrieved %d chunk(s).", len(results))
        return results
