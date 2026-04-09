"""
Reranking stage.

Two implementations are provided:

- ``CrossEncoderReranker`` — uses a HuggingFace cross-encoder to score each
  (query, chunk) pair jointly, which is significantly more accurate than
  bi-encoder similarity alone.
- ``NoOpReranker`` — pass-through for when reranking is disabled; keeps the
  call-site unchanged.

Both share the same ``rerank(query, results, top_k)`` signature so they are
trivially interchangeable.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Reranks retrieval results with a HuggingFace cross-encoder.

    Requires: ``uv add sentence-transformers``
    """

    def __init__(self, model_name: str) -> None:
        logger.info("Loading reranker model: '%s'", model_name)
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Run: uv add sentence-transformers"
            ) from exc

        self._model = CrossEncoder(model_name)
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Score every (query, chunk) pair and re-sort by cross-encoder score.

        Adds a ``"reranker_score"`` key to each result dict.
        Returns at most *top_k* results (all results if *top_k* is ``None``).
        """
        if not results:
            return results

        pairs = [(query, r["text"]) for r in results]
        scores: list[float] = self._model.predict(pairs).tolist()

        for result, score in zip(results, scores, strict=False):
            result["reranker_score"] = score

        reranked = sorted(results, key=lambda x: x["reranker_score"], reverse=True)

        if top_k is not None:
            reranked = reranked[:top_k]

        logger.info(
            "Reranked %d result(s) → returning %d (model='%s').",
            len(results),
            len(reranked),
            self._model_name,
        )
        return reranked


class NoOpReranker:
    """Pass-through reranker used when reranking is disabled."""

    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        return results[:top_k] if top_k is not None else results
