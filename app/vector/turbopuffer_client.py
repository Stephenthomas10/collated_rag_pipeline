"""
app/vector/turbopuffer_client.py
---------------------------------
Turbopuffer vector database client.

Turbopuffer is a serverless vector database with:
- Fast ANN (approximate nearest-neighbour) search
- Metadata attribute filters applied server-side
- Namespaced data isolation (used for tenant separation)

This module provides:
- upsert_vectors()  – index embeddings with metadata
- query_vectors()   – semantic search with filter support
- delete_vectors()  – remove by ID
- get_namespace_info() – schema/stats for the namespace
- health check

All operations use tenacity for retry on transient failures.
"""
from __future__ import annotations

import time
from typing import Any

import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
    before_sleep_log,
    after_log,
)

from app.core.config import get_settings
from app.core.logging import LogField
from app.models.query import RetrievalFilter

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Retry policy for Turbopuffer API calls
# ---------------------------------------------------------------------------
def _tpuf_retry():
    """Retry decorator for Turbopuffer calls.

    Retries on generic Exception (covers network timeouts, rate limits, 5xx).
    Uses exponential backoff with full jitter to avoid thundering herds.
    """
    settings = get_settings()
    return retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(settings.retry_max_attempts),
        wait=wait_exponential(
            multiplier=1,
            min=settings.retry_wait_min,
            max=settings.retry_wait_max,
        ) + wait_random(0, 1),  # jitter
        before_sleep=before_sleep_log(log, "warning"),  # type: ignore[arg-type]
        reraise=True,
    )


# ---------------------------------------------------------------------------
# Vector record model (internal to this module)
# ---------------------------------------------------------------------------
class VectorRecord:
    """A single vector record for upsert."""

    __slots__ = ("id", "vector", "attributes")

    def __init__(self, id: str, vector: list[float], attributes: dict[str, Any]) -> None:
        self.id = id
        self.vector = vector
        self.attributes = attributes


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class TurbopufferClient:
    """Async-compatible Turbopuffer client wrapper.

    Wraps the turbopuffer SDK with:
    - Retry logic
    - Structured logging
    - Filter translation from RetrievalFilter → Turbopuffer filter DSL
    - Graceful degradation when API key is missing

    Usage:
        client = TurbopufferClient()
        results = await client.query_vectors("my-namespace", query_vector, filters)
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: Any = None  # lazy init

    def _get_client(self) -> Any:
        """Lazily initialise the Turbopuffer SDK client."""
        if self._client is None:
            api_key = self.settings.turbopuffer_api_key_value
            if not api_key:
                log.warning("turbopuffer.no_api_key", hint="Set TURBOPUFFER_API_KEY in .env")
                # Return a mock client so the rest of the system keeps working
                return _MockTurbopufferClient()
            try:
                import turbopuffer as tpuf  # type: ignore[import]
                tpuf.api_key = api_key
                self._client = tpuf
            except ImportError:
                log.error("turbopuffer.import_failed", hint="pip install turbopuffer")
                return _MockTurbopufferClient()
        return self._client

    def _build_filter(self, filters: RetrievalFilter) -> dict | None:
        """Translate RetrievalFilter → Turbopuffer filter DSL.

        Turbopuffer uses a SQL-like filter expression:
          {"and": [["field", "Eq", "value"], ...]}
        """
        conditions: list[list] = []

        if filters.source:
            conditions.append(["source", "Eq", filters.source])
        if filters.document_type:
            conditions.append(["document_type", "Eq", filters.document_type])
        if filters.author:
            conditions.append(["author", "Eq", filters.author])
        if filters.tenant and filters.tenant != "default":
            conditions.append(["tenant", "Eq", filters.tenant])
        if filters.document_status and filters.document_status != "all":
            conditions.append(["status", "Eq", filters.document_status])
        if filters.date_from:
            conditions.append(["created_at", "Gte", filters.date_from.isoformat()])
        if filters.date_to:
            conditions.append(["created_at", "Lte", filters.date_to.isoformat()])
        if filters.tags:
            # Match any tag in the list (OR semantics)
            for tag in filters.tags:
                conditions.append(["tags", "ContainsAny", [tag]])

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]  # type: ignore[return-value]
        return {"and": conditions}

    @_tpuf_retry()
    def upsert_vectors(
        self,
        namespace: str,
        records: list[VectorRecord],
        distance_metric: str = "cosine_distance",
    ) -> dict:
        """Upsert vectors into a Turbopuffer namespace.

        Args:
            namespace: Turbopuffer namespace name (use tenant-specific names for isolation).
            records: List of VectorRecord objects.
            distance_metric: Distance metric (cosine_distance, euclidean_distance, dot_product).

        Returns:
            dict with upsert status.
        """
        tpuf = self._get_client()
        start = time.perf_counter()
        log.info("turbopuffer.upsert_start", namespace=namespace, count=len(records))

        try:
            ns = tpuf.Namespace(namespace)
            ns.upsert(
                ids=[r.id for r in records],
                vectors=[r.vector for r in records],
                attributes={
                    k: [r.attributes.get(k) for r in records]
                    for k in (records[0].attributes if records else {})
                },
                distance_metric=distance_metric,
            )
            elapsed = (time.perf_counter() - start) * 1000
            log.info("turbopuffer.upsert_ok", namespace=namespace, count=len(records), latency_ms=elapsed)
            return {"status": "ok", "upserted": len(records)}
        except Exception as exc:
            log.error(
                "turbopuffer.upsert_failed",
                namespace=namespace,
                **{LogField.ERROR_CLASS: type(exc).__name__, LogField.ERROR_MESSAGE: str(exc)},
            )
            raise

    @_tpuf_retry()
    def query_vectors(
        self,
        namespace: str,
        query_vector: list[float],
        filters: RetrievalFilter | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Search for nearest neighbours in a Turbopuffer namespace.

        Args:
            namespace: Namespace to query.
            query_vector: Dense embedding of the query.
            filters: Optional metadata filters.
            top_k: Number of results to return.

        Returns:
            List of result dicts with id, score, and attributes.
        """
        tpuf = self._get_client()
        start = time.perf_counter()
        effective_top_k = filters.top_k if filters else top_k
        filter_expr = self._build_filter(filters) if filters else None

        log.info(
            "turbopuffer.query_start",
            namespace=namespace,
            top_k=effective_top_k,
            has_filter=filter_expr is not None,
        )

        try:
            ns = tpuf.Namespace(namespace)
            kwargs: dict = {"top_k": effective_top_k}
            if filter_expr:
                kwargs["filters"] = filter_expr

            results = ns.query(
                vector=query_vector,
                distance_metric="cosine_distance",
                **kwargs,
            )

            elapsed = (time.perf_counter() - start) * 1000
            items = []
            for r in results:
                score = 1.0 - (r.dist or 0.0)  # convert distance → similarity
                if filters and score < filters.confidence_threshold:
                    continue
                items.append({
                    "id": str(r.id),
                    "score": round(score, 4),
                    "attributes": dict(r.attributes) if r.attributes else {},
                })

            log.info("turbopuffer.query_ok", namespace=namespace, returned=len(items), latency_ms=elapsed)
            return items

        except Exception as exc:
            log.error(
                "turbopuffer.query_failed",
                namespace=namespace,
                **{LogField.ERROR_CLASS: type(exc).__name__, LogField.ERROR_MESSAGE: str(exc)},
            )
            raise

    @_tpuf_retry()
    def delete_vectors(self, namespace: str, ids: list[str]) -> dict:
        """Delete vectors by ID from a namespace."""
        tpuf = self._get_client()
        try:
            ns = tpuf.Namespace(namespace)
            ns.delete(ids)
            log.info("turbopuffer.delete_ok", namespace=namespace, count=len(ids))
            return {"status": "ok", "deleted": len(ids)}
        except Exception as exc:
            log.error("turbopuffer.delete_failed", namespace=namespace, error=str(exc))
            raise

    def get_namespace_info(self, namespace: str) -> dict:
        """Return metadata about a namespace (vector count, schema, etc.)."""
        tpuf = self._get_client()
        try:
            ns = tpuf.Namespace(namespace)
            approx_count = ns.approx_count()
            return {
                "namespace": namespace,
                "approx_vector_count": approx_count,
                "status": "ok",
            }
        except Exception as exc:
            log.warning("turbopuffer.namespace_info_failed", namespace=namespace, error=str(exc))
            return {"namespace": namespace, "status": "error", "detail": str(exc)}

    def health_check(self) -> dict:
        """Quick connectivity check."""
        ns = self.settings.turbopuffer_namespace
        info = self.get_namespace_info(ns)
        return {
            "service": "turbopuffer",
            "status": info.get("status", "error"),
            "namespace": ns,
        }


# ---------------------------------------------------------------------------
# Mock client for development / missing credentials
# ---------------------------------------------------------------------------
class _MockTurbopufferClient:
    """Drop-in mock when Turbopuffer credentials are not configured.

    Returns empty results so the system degrades gracefully.
    """

    def Namespace(self, name: str) -> "_MockNamespace":  # noqa: N802
        return _MockNamespace(name)


class _MockNamespace:
    def __init__(self, name: str) -> None:
        self.name = name
        log.warning("turbopuffer.mock_mode", namespace=name)

    def upsert(self, **kwargs: Any) -> None:
        pass

    def query(self, **kwargs: Any) -> list:
        return []

    def delete(self, ids: list) -> None:
        pass

    def approx_count(self) -> int:
        return 0


# Module-level singleton
_turbopuffer_client: TurbopufferClient | None = None


def get_turbopuffer_client() -> TurbopufferClient:
    """Return the module-level Turbopuffer client singleton."""
    global _turbopuffer_client
    if _turbopuffer_client is None:
        _turbopuffer_client = TurbopufferClient()
    return _turbopuffer_client
