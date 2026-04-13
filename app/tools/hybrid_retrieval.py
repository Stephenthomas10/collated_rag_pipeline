"""
app/tools/hybrid_retrieval.py
------------------------------
Hybrid Retrieval Tool – orchestrates SQL + vector + graph in parallel.

When to use this tool:
  - The query needs information from multiple sources simultaneously
  - The route is 'hybrid' per the condition-check classifier
  - The query mentions structured entities AND asks for semantic content

Design:
  Runs SQL, vector, and graph searches concurrently using asyncio.gather().
  Merges and deduplicates results. Returns a unified list of SourceCitations
  ranked by retrieval score.

Few-shot examples:
  1. Find recent reports about climate change + organisations involved:
     {"query": "recent climate change reports and organisations", "sources": ["vector", "graph"]}

  2. Get document metadata AND semantic content:
     {"query": "Q4 earnings report details", "sources": ["sql", "vector"]}

  3. Full hybrid: people, papers, and relationships about AI safety:
     {"query": "AI safety researchers and their publications", "sources": ["sql", "vector", "graph"]}

  4. Company financial data with relationships:
     {"query": "Acme Corp financials and board connections", "sources": ["vector", "graph"]}

  5. All sources, narrow topic:
     {"query": "GDPR compliance requirements for healthcare", "sources": ["sql", "vector", "graph"]}
"""
from __future__ import annotations

import asyncio
import time
from typing import Literal

import structlog
from pydantic import BaseModel, Field

from app.core.logging import LogField
from app.models.query import RetrievalFilter, SourceCitation
from app.tools.graph_search import GraphSearchInput, get_graph_search_tool
from app.tools.sql_lookup import SqlLookupInput, get_sql_lookup_tool
from app.tools.vector_search import VectorSearchInput, get_vector_search_tool

log = structlog.get_logger(__name__)

RetrievalSource = Literal["sql", "vector", "graph"]


# ---------------------------------------------------------------------------
# Tool Schemas
# ---------------------------------------------------------------------------
class HybridRetrievalInput(BaseModel):
    """Input to the hybrid retrieval tool.

    Few-shot examples
    -----------------
    1. Vector + graph:
       {"query": "who leads the AI research division at DeepMind", "sources": ["vector", "graph"]}

    2. SQL + vector (recent documents):
       {"query": "latest security patches released this month", "sources": ["sql", "vector"]}

    3. All three sources:
       {"query": "supply chain disruptions and affected companies", "sources": ["sql", "vector", "graph"]}

    4. With filters:
       {"query": "GDPR regulatory updates", "sources": ["vector"], "filters": {"document_type": "regulation"}}

    5. Graph-heavy query:
       {"query": "partnership network of Acme Corp", "sources": ["graph", "vector"]}
    """

    query: str = Field(..., min_length=1, description="Natural language query")
    sources: list[RetrievalSource] = Field(
        default_factory=lambda: ["sql", "vector", "graph"],
        description="Which retrieval sources to use",
    )
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    max_results_per_source: int = Field(5, ge=1, le=20, description="Max results per source before merging")


class HybridRetrievalOutput(BaseModel):
    """Output from the hybrid retrieval tool."""

    success: bool
    citations: list[SourceCitation] = Field(default_factory=list)
    total_returned: int = 0
    sources_used: list[str] = Field(default_factory=list)
    sources_failed: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------
class HybridRetrievalTool:
    """Hybrid retrieval tool that fans out to multiple backends concurrently."""

    def __init__(self) -> None:
        self.vector_tool = get_vector_search_tool()
        self.graph_tool = get_graph_search_tool()
        self.sql_tool = get_sql_lookup_tool()

    async def run(self, inp: HybridRetrievalInput, run_id: str = "") -> HybridRetrievalOutput:
        """Execute hybrid retrieval.

        Runs enabled sources in parallel via asyncio.gather() with
        individual error isolation so one failing source doesn't block others.
        """
        start = time.perf_counter()
        log.info(
            "tool.hybrid.start",
            **{LogField.TOOL_NAME: "hybrid_retrieval_tool", LogField.RUN_ID: run_id},
            sources=inp.sources,
            query_preview=inp.query[:60],
        )

        # Build per-source tasks
        tasks = {}
        if "vector" in inp.sources:
            vector_inp = VectorSearchInput(
                query=inp.query,
                filters=RetrievalFilter(
                    **{
                        **inp.filters.model_dump(),
                        "top_k": inp.max_results_per_source,
                    }
                ),
            )
            tasks["vector"] = self.vector_tool.run(vector_inp, run_id=run_id)

        if "graph" in inp.sources:
            graph_inp = GraphSearchInput(
                traversal_mode="search",
                search_text=inp.query,
                filters=RetrievalFilter(
                    **{
                        **inp.filters.model_dump(),
                        "top_k": inp.max_results_per_source,
                    }
                ),
            )
            tasks["graph"] = self.graph_tool.run(graph_inp, run_id=run_id)

        if "sql" in inp.sources:
            # For hybrid, SQL tries to find relevant documents by keyword
            sql_inp = SqlLookupInput(
                query_intent="list_documents",
                filters=inp.filters.model_dump(include={"source", "document_type", "document_status"}),
                limit=inp.max_results_per_source,
                tenant=inp.filters.tenant,
            )
            tasks["sql"] = self.sql_tool.run(sql_inp, run_id=run_id)

        # Run all tasks concurrently
        source_names = list(tasks.keys())
        results_raw = await asyncio.gather(
            *tasks.values(),
            return_exceptions=True,
        )

        # Aggregate results
        all_citations: list[SourceCitation] = []
        sources_used: list[str] = []
        sources_failed: list[str] = []

        for source_name, result in zip(source_names, results_raw):
            if isinstance(result, Exception):
                log.error(
                    "tool.hybrid.source_failed",
                    source=source_name,
                    **{LogField.ERROR_CLASS: type(result).__name__, LogField.ERROR_MESSAGE: str(result)},
                )
                sources_failed.append(source_name)
                continue

            if source_name == "vector" and result.success:
                all_citations.extend(result.results)
                sources_used.append("vector")
            elif source_name == "graph" and result.success:
                all_citations.extend(result.citations)
                sources_used.append("graph")
            elif source_name == "sql" and result.success:
                # Convert SQL rows to citations
                for row in result.rows:
                    all_citations.append(
                        SourceCitation(
                            document_id=str(row.get("id", "")),
                            source=str(row.get("source", "sql")),
                            document_type=str(row.get("document_type", "")),
                            excerpt=str(row.get("title", "")),
                            relevance_score=0.7,  # SQL results have no score; use moderate default
                            retrieval_route="sql",
                            metadata=row,
                        )
                    )
                sources_used.append("sql")
            else:
                sources_failed.append(source_name)

        # Deduplicate by document_id + chunk_id
        seen: set[str] = set()
        unique_citations: list[SourceCitation] = []
        for c in all_citations:
            key = f"{c.document_id}:{c.chunk_id}"
            if key not in seen:
                seen.add(key)
                unique_citations.append(c)

        # Sort by relevance score (descending)
        unique_citations.sort(key=lambda c: c.relevance_score or 0.0, reverse=True)

        elapsed = (time.perf_counter() - start) * 1000
        log.info(
            "tool.hybrid.ok",
            **{LogField.TOOL_NAME: "hybrid_retrieval_tool", LogField.RUN_ID: run_id},
            total_citations=len(unique_citations),
            sources_used=sources_used,
            sources_failed=sources_failed,
            latency_ms=elapsed,
        )

        return HybridRetrievalOutput(
            success=True,
            citations=unique_citations,
            total_returned=len(unique_citations),
            sources_used=sources_used,
            sources_failed=sources_failed,
            latency_ms=elapsed,
        )


# Module-level singleton
_hybrid_tool: HybridRetrievalTool | None = None


def get_hybrid_retrieval_tool() -> HybridRetrievalTool:
    global _hybrid_tool
    if _hybrid_tool is None:
        _hybrid_tool = HybridRetrievalTool()
    return _hybrid_tool
