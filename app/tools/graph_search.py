"""
app/tools/graph_search.py
--------------------------
Graph Search Tool – entity and relationship traversal via Neo4j.

When to use this tool:
  - The query asks about connections ("related to", "linked to", "path from X to Y")
  - The query asks about entity networks or organisational relationships
  - The route is 'graph' or 'hybrid' per the condition-check classifier
  - You need to find neighbours of a specific named entity

When NOT to use this tool:
  - You need document text retrieval → use vector_search_tool
  - You need structured counts/lists → use sql_lookup_tool
  - The query mentions a topic but not a named entity

Few-shot examples:
  1. Find all companies connected to "Acme Corp":
     {"entity_name": "Acme Corp", "entity_type": "Organization", "traversal_mode": "outgoing"}

  2. Search entities matching "climate":
     {"search_text": "climate", "entity_type": "Topic", "traversal_mode": "search"}

  3. Find 2-hop relationships from "Alice Johnson":
     {"entity_name": "Alice Johnson", "entity_type": "Person", "max_depth": 2}

  4. Find all relationships of type WORKS_FOR:
     {"entity_name": "Bob Smith", "relationship_types": ["WORKS_FOR", "REPORTS_TO"]}

  5. Traverse with tenant scoping:
     {"entity_name": "Project X", "entity_type": "Project", "tenant": "acme"}

Input schema:  GraphSearchInput
Output schema: GraphSearchOutput
"""
from __future__ import annotations

import time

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
from app.graph.neo4j_client import Neo4jQueryError, get_neo4j_client
from app.models.query import RetrievalFilter, SourceCitation

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Tool Schemas
# ---------------------------------------------------------------------------
class GraphSearchInput(BaseModel):
    """Input to the graph search tool.

    Set traversal_mode to:
      'search'   – full-text search for entities matching search_text
      'outgoing' – traverse outgoing relationships from entity_name
      'incoming' – traverse incoming relationships to entity_name
      'both'     – traverse all relationships from/to entity_name
    """

    traversal_mode: str = Field("search", description="'search' | 'outgoing' | 'incoming' | 'both'")
    search_text: str | None = Field(None, description="Text to search for in entity names (for 'search' mode)")
    entity_name: str | None = Field(None, description="Starting entity name (for traversal modes)")
    entity_type: str | None = Field(None, description="Neo4j node label filter (e.g. 'Person', 'Organization')")
    relationship_types: list[str] | None = Field(None, description="Allowlist of relationship types to follow")
    max_depth: int = Field(2, ge=1, le=3, description="Maximum traversal depth (keep ≤ 3 for performance)")
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)


class GraphSearchOutput(BaseModel):
    """Output from the graph search tool."""

    success: bool
    results: list[dict] = Field(default_factory=list)
    citations: list[SourceCitation] = Field(default_factory=list)
    total_returned: int = 0
    error: str | None = None
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------
def _graph_retry():
    settings = get_settings()
    return retry(
        retry=retry_if_exception_type((Neo4jQueryError, Exception)),
        stop=stop_after_attempt(settings.retry_max_attempts),
        wait=wait_exponential(min=settings.retry_wait_min, max=settings.retry_wait_max) + wait_random(0, 0.5),
        reraise=True,
    )


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------
class GraphSearchTool:
    """Graph search and traversal tool backed by Neo4j."""

    def __init__(self) -> None:
        self.client = get_neo4j_client()

    @_graph_retry()
    async def run(self, inp: GraphSearchInput, run_id: str = "") -> GraphSearchOutput:
        """Execute graph search or traversal.

        Args:
            inp: GraphSearchInput with mode and parameters.
            run_id: Trace ID for log correlation.

        Returns:
            GraphSearchOutput with entity/path results.
        """
        start = time.perf_counter()
        tenant = inp.filters.tenant if inp.filters else "default"

        log.info(
            "tool.graph_search.start",
            **{LogField.TOOL_NAME: "graph_search_tool", LogField.RUN_ID: run_id},
            mode=inp.traversal_mode,
            entity=inp.entity_name,
            search_text=inp.search_text,
        )

        try:
            raw_results: list[dict] = []

            if inp.traversal_mode == "search":
                if not inp.search_text:
                    return GraphSearchOutput(
                        success=False,
                        error="search_text is required for traversal_mode='search'",
                    )
                raw_results = self.client.search_entities(
                    query_text=inp.search_text,
                    filters=inp.filters,
                    top_k=inp.filters.top_k if inp.filters else 10,
                )

            elif inp.traversal_mode in ("outgoing", "incoming", "both"):
                if not inp.entity_name:
                    return GraphSearchOutput(
                        success=False,
                        error="entity_name is required for traversal modes",
                    )
                raw_results = self.client.traverse_from_entity(
                    entity_name=inp.entity_name,
                    entity_type=inp.entity_type,
                    max_depth=inp.max_depth,
                    relationship_types=inp.relationship_types,
                    tenant=tenant,
                )
            else:
                return GraphSearchOutput(
                    success=False,
                    error=f"Unknown traversal_mode: {inp.traversal_mode!r}",
                )

            # Convert to SourceCitations for uniform downstream handling
            citations = _results_to_citations(raw_results, inp.traversal_mode)

            elapsed = (time.perf_counter() - start) * 1000
            log.info(
                "tool.graph_search.ok",
                **{LogField.TOOL_NAME: "graph_search_tool", LogField.RUN_ID: run_id},
                returned=len(raw_results),
                latency_ms=elapsed,
            )
            return GraphSearchOutput(
                success=True,
                results=raw_results,
                citations=citations,
                total_returned=len(raw_results),
                latency_ms=elapsed,
            )

        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            log.error(
                "tool.graph_search.failed",
                **{
                    LogField.TOOL_NAME: "graph_search_tool",
                    LogField.RUN_ID: run_id,
                    LogField.ERROR_CLASS: type(exc).__name__,
                    LogField.ERROR_MESSAGE: str(exc),
                },
            )
            return GraphSearchOutput(
                success=False,
                error=str(exc),
                latency_ms=elapsed,
            )


def _results_to_citations(results: list[dict], mode: str) -> list[SourceCitation]:
    """Convert raw Neo4j results to SourceCitation objects."""
    citations = []
    for r in results:
        name = r.get("name") or r.get("start_name") or str(r)
        entity_type = r.get("entity_type") or r.get("start_type") or "Entity"
        excerpt = None
        if mode != "search":
            # Build a human-readable path description
            rel_chain = r.get("rel_chain", [])
            end_name = r.get("end_name", "")
            if rel_chain:
                excerpt = f"{name} –[{' → '.join(rel_chain)}]→ {end_name}"
        citations.append(
            SourceCitation(
                document_id=r.get("node_id", name),
                source=f"graph:{entity_type}",
                document_type="graph_entity",
                excerpt=excerpt or name,
                relevance_score=0.8,  # Graph results don't have relevance scores; use a fixed default
                retrieval_route="graph",
                metadata=r,
            )
        )
    return citations


# Module-level singleton
_graph_search_tool: GraphSearchTool | None = None


def get_graph_search_tool() -> GraphSearchTool:
    global _graph_search_tool
    if _graph_search_tool is None:
        _graph_search_tool = GraphSearchTool()
    return _graph_search_tool
