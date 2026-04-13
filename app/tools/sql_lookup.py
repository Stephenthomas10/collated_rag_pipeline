"""
app/tools/sql_lookup.py
------------------------
SQL Lookup Tool – structured relational queries against PostgreSQL.

When to use this tool:
  - The query asks for counts, aggregations, or sorted lists ("how many...", "list all...")
  - The query references structured metadata (authors, dates, document types, statuses)
  - The query needs exact matching, not similarity search
  - The query requires joining tables (e.g. documents with their chunk counts)

When NOT to use this tool:
  - The query asks for semantic meaning or concepts → use vector_search_tool
  - The query asks about entity relationships → use graph_search_tool
  - Exploratory queries with no clear structured predicate

Few-shot examples:
  See app/specs/prompt_templates/condition_check_fewshot.md

Input schema:  SqlLookupInput
Output schema: SqlLookupOutput
"""
from __future__ import annotations

import time
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field
from sqlalchemy import text
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

from app.core.config import get_settings
from app.core.logging import LogField
from app.sql.db import get_session_factory

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Tool Schemas (Pydantic v2)
# ---------------------------------------------------------------------------
class SqlLookupInput(BaseModel):
    """Input to the SQL lookup tool.

    Few-shot examples
    -----------------
    1. Count documents by type:
       {"query_intent": "count_documents", "filters": {"document_type": "pdf"}}

    2. List recent agent runs:
       {"query_intent": "list_agent_runs", "filters": {"tenant": "default"}, "limit": 10}

    3. Get document by source URL:
       {"query_intent": "find_document", "filters": {"source": "https://example.com/report.pdf"}}

    4. Count chunks for a document:
       {"query_intent": "count_chunks", "filters": {"document_id": "abc-123"}}

    5. Summarize guardrail events:
       {"query_intent": "guardrail_summary", "filters": {"tenant": "default"}}
    """

    query_intent: Literal[
        "count_documents",
        "list_documents",
        "find_document",
        "count_chunks",
        "list_agent_runs",
        "guardrail_summary",
        "list_entities",
        "count_entities",
        "custom",
    ] = Field(..., description="The structured intent of the SQL query")

    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Key-value filters (tenant, source, document_type, status, author, etc.)",
    )
    limit: int = Field(10, ge=1, le=100, description="Maximum rows to return")
    tenant: str = Field("default", description="Tenant namespace for data isolation")


class SqlLookupOutput(BaseModel):
    """Output from the SQL lookup tool."""

    success: bool
    rows: list[dict[str, Any]] = Field(default_factory=list)
    total_count: int = 0
    query_intent: str = ""
    error: str | None = None
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------
def _sql_retry():
    settings = get_settings()
    return retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(settings.retry_max_attempts),
        wait=wait_exponential(min=settings.retry_wait_min, max=settings.retry_wait_max) + wait_random(0, 0.5),
        reraise=True,
    )


# ---------------------------------------------------------------------------
# Canned query map (safe, parameterised SQL only)
# ---------------------------------------------------------------------------
# All SQL here uses named bind parameters (:param) to prevent injection.
# NEVER use string formatting to build SQL – use bind params only.
_QUERY_MAP: dict[str, str] = {
    "count_documents": """
        SELECT COUNT(*) AS total
        FROM documents
        WHERE tenant = :tenant
          AND (:status IS NULL OR status = :status)
          AND (:document_type IS NULL OR document_type = :document_type)
    """,
    "list_documents": """
        SELECT id, title, source, document_type, author, status, created_at
        FROM documents
        WHERE tenant = :tenant
          AND (:status IS NULL OR status = :status)
          AND (:document_type IS NULL OR document_type = :document_type)
        ORDER BY created_at DESC
        LIMIT :limit
    """,
    "find_document": """
        SELECT id, title, source, document_type, author, status, metadata
        FROM documents
        WHERE tenant = :tenant
          AND (:source IS NULL OR source = :source)
          AND (:document_id IS NULL OR id = :document_id)
        LIMIT 1
    """,
    "count_chunks": """
        SELECT COUNT(*) AS total
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.tenant = :tenant
          AND (:document_id IS NULL OR c.document_id = :document_id)
    """,
    "list_agent_runs": """
        SELECT ar.id, ar.route, ar.query_type, ar.confidence, ar.success,
               ar.latency_ms, ar.created_at
        FROM agent_runs ar
        WHERE ar.tenant = :tenant
        ORDER BY ar.created_at DESC
        LIMIT :limit
    """,
    "guardrail_summary": """
        SELECT stage,
               COUNT(*) AS total,
               SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed_count,
               SUM(CASE WHEN NOT passed THEN 1 ELSE 0 END) AS blocked_count
        FROM guardrail_events
        WHERE tenant = :tenant
        GROUP BY stage
    """,
    "list_entities": """
        SELECT id, name, entity_type, created_at
        FROM entities
        WHERE tenant = :tenant
          AND (:entity_type IS NULL OR entity_type = :entity_type)
        ORDER BY name
        LIMIT :limit
    """,
    "count_entities": """
        SELECT COUNT(*) AS total
        FROM entities
        WHERE tenant = :tenant
          AND (:entity_type IS NULL OR entity_type = :entity_type)
    """,
}


# ---------------------------------------------------------------------------
# Tool function
# ---------------------------------------------------------------------------
class SqlLookupTool:
    """SQL Lookup Tool implementation.

    Executes safe, parameterised queries against PostgreSQL based on
    a structured intent + filter specification.
    """

    @_sql_retry()
    async def run(self, inp: SqlLookupInput, run_id: str = "") -> SqlLookupOutput:
        """Execute the SQL lookup.

        Args:
            inp: Structured input specifying intent and filters.
            run_id: Trace ID for log correlation.

        Returns:
            SqlLookupOutput with rows and metadata.
        """
        start = time.perf_counter()
        log.info(
            "tool.sql_lookup.start",
            **{LogField.TOOL_NAME: "sql_lookup_tool", LogField.RUN_ID: run_id},
            intent=inp.query_intent,
            filters=inp.filters,
        )

        if inp.query_intent == "custom":
            # Custom queries are explicitly blocked for security
            return SqlLookupOutput(
                success=False,
                error="Custom SQL queries are not permitted. Use a named intent.",
                query_intent=inp.query_intent,
            )

        sql_template = _QUERY_MAP.get(inp.query_intent)
        if not sql_template:
            return SqlLookupOutput(
                success=False,
                error=f"Unknown query intent: {inp.query_intent!r}",
                query_intent=inp.query_intent,
            )

        # Build bind params (merge filters with defaults)
        params: dict[str, Any] = {
            "tenant": inp.tenant,
            "limit": inp.limit,
            "status": inp.filters.get("status"),
            "document_type": inp.filters.get("document_type"),
            "source": inp.filters.get("source"),
            "document_id": inp.filters.get("document_id"),
            "entity_type": inp.filters.get("entity_type"),
        }

        try:
            factory = get_session_factory()
            async with factory() as session:
                result = await session.execute(text(sql_template), params)
                rows = [dict(row._mapping) for row in result]

            elapsed = (time.perf_counter() - start) * 1000
            log.info(
                "tool.sql_lookup.ok",
                **{LogField.TOOL_NAME: "sql_lookup_tool", LogField.RUN_ID: run_id},
                rows_returned=len(rows),
                latency_ms=elapsed,
            )
            return SqlLookupOutput(
                success=True,
                rows=rows,
                total_count=len(rows),
                query_intent=inp.query_intent,
                latency_ms=elapsed,
            )

        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            log.error(
                "tool.sql_lookup.failed",
                **{
                    LogField.TOOL_NAME: "sql_lookup_tool",
                    LogField.RUN_ID: run_id,
                    LogField.ERROR_CLASS: type(exc).__name__,
                    LogField.ERROR_MESSAGE: str(exc),
                },
            )
            return SqlLookupOutput(
                success=False,
                error=str(exc),
                query_intent=inp.query_intent,
                latency_ms=elapsed,
            )


# Module-level singleton
_sql_lookup_tool: SqlLookupTool | None = None


def get_sql_lookup_tool() -> SqlLookupTool:
    global _sql_lookup_tool
    if _sql_lookup_tool is None:
        _sql_lookup_tool = SqlLookupTool()
    return _sql_lookup_tool
