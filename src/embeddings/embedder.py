"""
Embedding interface and HuggingFace implementation.

The ``EmbedderProtocol`` defines the contract so that you can swap in any
embedding backend (OpenAI, Cohere, local ONNX, etc.) without touching the
retrieval or vector-store layers.
"""

import logging
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Structural interface for all embedders."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts.

        Parameters
        ----------
        texts:
            Input strings to embed.

        Returns
        -------
        np.ndarray:
            Float32 array of shape ``(len(texts), embedding_dim)``.
        """
        ...

    @property
    def dimension(self) -> int:
        """Dimensionality of the embedding vectors."""
        ...


class SentenceTransformerEmbedder:
    """
    Embedder backed by a ``sentence-transformers`` model.

    Embeddings are L2-normalised so that cosine similarity reduces to
    dot-product, which ChromaDB expects when configured with ``cosine`` space.
    Requires: ``uv add sentence-transformers``
    """

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        logger.info("Loading embedding model: '%s'", model_name)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Run: uv add sentence-transformers"
            ) from exc

        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()  # type: ignore[return-value]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        logger.info(
            "Embedding %d text(s) with '%s' (batch_size=%d)",
            len(texts),
            self._model_name,
            self._batch_size,
        )
        embeddings: np.ndarray = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=len(texts) > self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine-ready
        )
        return embeddings.astype(np.float32)
