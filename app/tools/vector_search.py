"""
app/tools/vector_search.py
---------------------------
Vector Search Tool – semantic similarity search via Turbopuffer.

When to use this tool:
  - The query asks "what is X", "explain X", "tell me about X"
  - The query needs conceptual similarity, not exact keyword match
  - The route is 'vector' or 'hybrid' per the condition-check classifier
  - You want to retrieve document chunks ranked by relevance

When NOT to use this tool:
  - You need exact structured lookups (counts, IDs) → sql_lookup_tool
  - You need relationship traversal → graph_search_tool
  - Turbopuffer namespace has no vectors yet → returns empty results

Few-shot examples:
  1. {"query": "best practices for API security", "filters": {"top_k": 5}}
  2. {"query": "climate change impact on agriculture", "filters": {"document_type": "report", "top_k": 3}}
  3. {"query": "machine learning model training", "filters": {"tags": ["ml", "training"], "top_k": 5}}
  4. {"query": "data governance frameworks", "filters": {"confidence_threshold": 0.6}}
  5. {"query": "latest AI research", "filters": {"date_from": "2024-01-01T00:00:00Z", "top_k": 10}}

Input schema:  VectorSearchInput
Output schema: VectorSearchOutput
"""
from __future__ import annotations

import time
from typing import Any

import structlog
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

from app.core.config import get_settings
from app.core.logging import LogField
from app.models.query import RetrievalFilter, SourceCitation
from app.vector.turbopuffer_client import get_turbopuffer_client

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Tool Schemas
# ---------------------------------------------------------------------------
class VectorSearchInput(BaseModel):
    """Input to the vector search tool.

    Few-shot examples (query → expected behaviour)
    -----------------------------------------------
    1. General semantic search:
       {"query": "what is retrieval-augmented generation", "namespace": "agentic-rag-default"}

    2. Filtered by document type and date:
       {"query": "climate policy 2024", "filters": {"document_type": "policy", "date_from": "2024-01-01T00:00:00Z"}}

    3. High-precision search with score threshold:
       {"query": "zero-trust network architecture", "filters": {"confidence_threshold": 0.75, "top_k": 3}}

    4. Tenant-scoped search:
       {"query": "quarterly earnings report", "filters": {"tenant": "acme-corp", "top_k": 5}}

    5. Tag-based filter:
       {"query": "data lake architecture", "filters": {"tags": ["data-engineering", "storage"]}}
    """

    query: str = Field(..., min_length=1, description="Natural language query to embed and search")
    namespace: str | None = Field(None, description="Turbopuffer namespace; defaults to configured namespace")
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    embedding_override: list[float] | None = Field(
        None,
        description="Pre-computed query embedding (skip re-embedding if already computed)",
    )


class VectorSearchOutput(BaseModel):
    """Output from the vector search tool."""

    success: bool
    results: list[SourceCitation] = Field(default_factory=list)
    total_returned: int = 0
    namespace: str = ""
    error: str | None = None
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------
def _vector_retry():
    settings = get_settings()
    return retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(settings.retry_max_attempts),
        wait=wait_exponential(min=settings.retry_wait_min, max=settings.retry_wait_max) + wait_random(0, 1),
        reraise=True,
    )


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------
async def embed_query(query: str) -> list[float]:
    """Embed a query string using the configured embedding provider.

    Falls back to a zero vector if the provider is unavailable.
    This keeps the system functional in development without an API key.
    """
    settings = get_settings()
    provider = settings.embedding_provider
    dim = settings.embedding_dimension

    if provider == "anthropic":
        try:
            import anthropic  # type: ignore[import]
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key_value)
            # Voyage embeddings via Anthropic SDK
            response = client.embeddings.create(  # type: ignore[attr-defined]
                model=settings.embedding_model,
                input=[query],
            )
            return response.embeddings[0].values
        except Exception as exc:
            log.warning("embedding.anthropic_failed", error=str(exc), fallback="zeros")

    elif provider == "local":
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
            model = SentenceTransformer("all-MiniLM-L6-v2")
            vec = model.encode(query).tolist()
            return vec
        except Exception as exc:
            log.warning("embedding.local_failed", error=str(exc), fallback="zeros")

    # Fallback: zero vector (returns no useful results but doesn't crash)
    log.warning("embedding.fallback_zeros", dim=dim)
    return [0.0] * dim


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------
class VectorSearchTool:
    """Semantic search tool backed by Turbopuffer.

    Embeds the query, applies metadata filters, and returns ranked
    document chunk citations.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = get_turbopuffer_client()

    @_vector_retry()
    async def run(self, inp: VectorSearchInput, run_id: str = "") -> VectorSearchOutput:
        """Execute vector search.

        Args:
            inp: VectorSearchInput with query and filters.
            run_id: Trace ID for log correlation.

        Returns:
            VectorSearchOutput with ranked SourceCitation list.
        """
        start = time.perf_counter()
        namespace = inp.namespace or self.settings.turbopuffer_namespace

        log.info(
            "tool.vector_search.start",
            **{LogField.TOOL_NAME: "vector_search_tool", LogField.RUN_ID: run_id},
            namespace=namespace,
            query_preview=inp.query[:60],
        )

        try:
            # Embed the query (or use pre-computed embedding)
            if inp.embedding_override:
                query_vec = inp.embedding_override
            else:
                query_vec = await embed_query(inp.query)

            # Execute the search
            raw_results = self.client.query_vectors(
                namespace=namespace,
                query_vector=query_vec,
                filters=inp.filters,
                top_k=inp.filters.top_k,
            )

            # Convert to SourceCitation objects
            citations = []
            for r in raw_results:
                attrs = r.get("attributes", {})
                citations.append(
                    SourceCitation(
                        document_id=attrs.get("document_id", r["id"]),
                        chunk_id=r["id"],
                        source=attrs.get("source", "unknown"),
                        document_type=attrs.get("document_type"),
                        excerpt=attrs.get("content", attrs.get("text", "")),
                        relevance_score=r.get("score"),
                        retrieval_route="vector",
                        metadata={k: v for k, v in attrs.items() if k not in {"content", "text"}},
                    )
                )

            elapsed = (time.perf_counter() - start) * 1000
            log.info(
                "tool.vector_search.ok",
                **{LogField.TOOL_NAME: "vector_search_tool", LogField.RUN_ID: run_id},
                returned=len(citations),
                latency_ms=elapsed,
            )
            return VectorSearchOutput(
                success=True,
                results=citations,
                total_returned=len(citations),
                namespace=namespace,
                latency_ms=elapsed,
            )

        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            log.error(
                "tool.vector_search.failed",
                **{
                    LogField.TOOL_NAME: "vector_search_tool",
                    LogField.RUN_ID: run_id,
                    LogField.ERROR_CLASS: type(exc).__name__,
                    LogField.ERROR_MESSAGE: str(exc),
                },
            )
            return VectorSearchOutput(
                success=False,
                error=str(exc),
                namespace=namespace,
                latency_ms=elapsed,
            )


# Module-level singleton
_vector_search_tool: VectorSearchTool | None = None


def get_vector_search_tool() -> VectorSearchTool:
    global _vector_search_tool
    if _vector_search_tool is None:
        _vector_search_tool = VectorSearchTool()
    return _vector_search_tool
