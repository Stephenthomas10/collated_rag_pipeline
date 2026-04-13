"""
app/tools/schema_introspection.py
-----------------------------------
Schema Introspection Tool – describes the structure of all data sources.

When to use this tool:
  - The user asks "what data do you have", "what tables exist", "what schemas"
  - You need to understand available fields before constructing a query
  - A demo scenario needs to show the system's data model
  - Debugging: verify that expected tables/indexes/labels exist

Output includes:
  - SQL table names and column definitions
  - Graph node labels and relationship types
  - Vector namespace metadata and attribute fields
  - Tool registry (available tools and their schemas)

Few-shot examples:
  1. Full schema dump:
     {"include_sql": true, "include_graph": true, "include_vector": true, "include_tools": true}

  2. Just graph schema:
     {"include_sql": false, "include_graph": true, "include_vector": false}

  3. SQL + tools:
     {"include_sql": true, "include_tools": true}

  4. Quick healthcheck-style:
     {"include_sql": true, "include_graph": true, "include_vector": true, "summarise_only": true}

  5. Tool registry only:
     {"include_tools": true, "include_sql": false, "include_graph": false, "include_vector": false}
"""
from __future__ import annotations

import time

import structlog
from pydantic import BaseModel, Field
from sqlalchemy import inspect, text

from app.core.logging import LogField
from app.graph.neo4j_client import get_neo4j_client
from app.models.query import SchemaSummary
from app.sql.db import get_async_engine
from app.vector.turbopuffer_client import get_turbopuffer_client

log = structlog.get_logger(__name__)

# Tool registry – describes available tools for the LLM
TOOL_REGISTRY: dict[str, dict] = {
    "sql_lookup_tool": {
        "description": "Structured SQL queries against PostgreSQL (counts, lists, metadata lookups)",
        "input_schema": "SqlLookupInput",
        "use_when": "relational_lookup, count queries",
    },
    "vector_search_tool": {
        "description": "Semantic similarity search via Turbopuffer",
        "input_schema": "VectorSearchInput",
        "use_when": "semantic_retrieval, informational_faq",
    },
    "graph_search_tool": {
        "description": "Graph entity and relationship traversal via Neo4j",
        "input_schema": "GraphSearchInput",
        "use_when": "graph_traversal, entity relationship queries",
    },
    "hybrid_retrieval_tool": {
        "description": "Parallel SQL + vector + graph retrieval with result merging",
        "input_schema": "HybridRetrievalInput",
        "use_when": "hybrid queries requiring multiple sources",
    },
    "schema_introspection_tool": {
        "description": "Returns schema summaries for all data sources",
        "input_schema": "SchemaIntrospectionInput",
        "use_when": "schema questions, system introspection",
    },
    "healthcheck_tool": {
        "description": "Checks connectivity to all data services",
        "input_schema": "HealthcheckInput",
        "use_when": "system health verification",
    },
}


# ---------------------------------------------------------------------------
# Tool Schemas
# ---------------------------------------------------------------------------
class SchemaIntrospectionInput(BaseModel):
    include_sql: bool = Field(True, description="Include SQL table/column schema")
    include_graph: bool = Field(True, description="Include Neo4j label/relationship schema")
    include_vector: bool = Field(True, description="Include Turbopuffer namespace metadata")
    include_tools: bool = Field(True, description="Include tool registry summary")
    summarise_only: bool = Field(False, description="Return compact summary without column details")


class SchemaIntrospectionOutput(BaseModel):
    success: bool
    schema_summary: SchemaSummary | None = None
    details: dict = Field(default_factory=dict)
    error: str | None = None
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------
class SchemaIntrospectionTool:
    """Schema introspection tool."""

    async def run(self, inp: SchemaIntrospectionInput, run_id: str = "") -> SchemaIntrospectionOutput:
        start = time.perf_counter()
        log.info(
            "tool.schema.start",
            **{LogField.TOOL_NAME: "schema_introspection_tool", LogField.RUN_ID: run_id},
        )

        details: dict = {}
        sql_tables: list[str] = []
        graph_node_types: list[str] = []
        graph_rel_types: list[str] = []
        vector_metadata: list[str] = []
        tool_schemas: dict = {}

        # ------------------------------------------------------------------
        # SQL schema
        # ------------------------------------------------------------------
        if inp.include_sql:
            try:
                engine = get_async_engine()
                async with engine.connect() as conn:
                    tables_result = await conn.execute(
                        text(
                            "SELECT table_name FROM information_schema.tables "
                            "WHERE table_schema='public' ORDER BY table_name"
                        )
                    )
                    sql_tables = [row[0] for row in tables_result]

                    if not inp.summarise_only:
                        col_details: dict[str, list] = {}
                        for table in sql_tables:
                            cols_result = await conn.execute(
                                text(
                                    "SELECT column_name, data_type, is_nullable "
                                    "FROM information_schema.columns "
                                    "WHERE table_name = :tname ORDER BY ordinal_position"
                                ),
                                {"tname": table},
                            )
                            col_details[table] = [
                                {"column": r[0], "type": r[1], "nullable": r[2]}
                                for r in cols_result
                            ]
                        details["sql_columns"] = col_details

                log.info("tool.schema.sql_ok", tables=len(sql_tables))
            except Exception as exc:
                log.warning("tool.schema.sql_failed", error=str(exc))
                details["sql_error"] = str(exc)

        # ------------------------------------------------------------------
        # Graph schema
        # ------------------------------------------------------------------
        if inp.include_graph:
            try:
                neo = get_neo4j_client()
                graph_schema = neo.get_schema_summary()
                graph_node_types = graph_schema.get("node_labels", [])
                graph_rel_types = graph_schema.get("relationship_types", [])
                if not inp.summarise_only:
                    details["graph_property_keys"] = graph_schema.get("property_keys", [])
                log.info("tool.schema.graph_ok", labels=len(graph_node_types))
            except Exception as exc:
                log.warning("tool.schema.graph_failed", error=str(exc))
                details["graph_error"] = str(exc)

        # ------------------------------------------------------------------
        # Vector metadata
        # ------------------------------------------------------------------
        if inp.include_vector:
            try:
                tpuf = get_turbopuffer_client()
                from app.core.config import get_settings
                ns = get_settings().turbopuffer_namespace
                info = tpuf.get_namespace_info(ns)
                vector_metadata = ["id", "source", "document_id", "document_type", "author",
                                   "tenant", "status", "tags", "created_at", "content"]
                details["vector_namespace_info"] = info
                log.info("tool.schema.vector_ok", namespace=ns)
            except Exception as exc:
                log.warning("tool.schema.vector_failed", error=str(exc))
                details["vector_error"] = str(exc)

        # ------------------------------------------------------------------
        # Tool registry
        # ------------------------------------------------------------------
        if inp.include_tools:
            tool_schemas = TOOL_REGISTRY

        elapsed = (time.perf_counter() - start) * 1000
        summary = SchemaSummary(
            sql_tables=sql_tables,
            tool_schemas=tool_schemas,
            graph_node_types=graph_node_types,
            graph_relationship_types=graph_rel_types,
            vector_metadata_fields=vector_metadata,
        )

        log.info("tool.schema.ok", latency_ms=elapsed)
        return SchemaIntrospectionOutput(
            success=True,
            schema_summary=summary,
            details=details,
            latency_ms=elapsed,
        )


# Module-level singleton
_schema_tool: SchemaIntrospectionTool | None = None


def get_schema_introspection_tool() -> SchemaIntrospectionTool:
    global _schema_tool
    if _schema_tool is None:
        _schema_tool = SchemaIntrospectionTool()
    return _schema_tool
