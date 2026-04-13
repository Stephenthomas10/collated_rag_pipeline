"""
app/models/query.py
-------------------
Core Pydantic v2 models for query requests and responses.

These are the canonical API shapes. All agents, tools, and routes
should use these models to maintain a single source of truth.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations / literals
# ---------------------------------------------------------------------------
QueryType = Literal[
    "informational_faq",
    "relational_lookup",
    "semantic_retrieval",
    "graph_traversal",
    "hybrid",
    "unsafe",
    "insufficient_context",
    "needs_clarification",
]

RetrievalRoute = Literal["sql", "vector", "graph", "hybrid", "none"]


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
class RetrievalFilter(BaseModel):
    """Reusable filter model applied across SQL, vector, and graph retrieval.

    All fields are optional; None means "no constraint".
    """

    source: str | None = Field(None, description="Source document or system name")
    document_type: str | None = Field(None, description="E.g. 'pdf', 'webpage', 'report'")
    date_from: datetime | None = Field(None, description="Earliest document date (inclusive)")
    date_to: datetime | None = Field(None, description="Latest document date (inclusive)")
    author: str | None = Field(None, description="Document author or creator")
    tags: list[str] | None = Field(None, description="Tag list; all must match")
    entity_type: str | None = Field(None, description="Graph entity type filter")
    confidence_threshold: float = Field(
        0.0, ge=0.0, le=1.0, description="Minimum retrieval confidence score"
    )
    top_k: int = Field(5, ge=1, le=50, description="Maximum results to retrieve per source")
    tenant: str = Field("default", description="Tenant / namespace isolation key")
    document_status: Literal["active", "archived", "draft", "all"] = "active"


# ---------------------------------------------------------------------------
# Condition-check decision
# ---------------------------------------------------------------------------
class ConditionCheckDecision(BaseModel):
    """Output of the pre-routing condition-check classifier.

    Tells the agent loop which route to take before any retrieval happens.
    """

    query_type: QueryType
    route: RetrievalRoute
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., description="Brief reasoning (for logs; NOT returned to user)")
    requires_clarification: bool = False
    is_unsafe: bool = False
    clarification_hint: str | None = None


# ---------------------------------------------------------------------------
# Tool call models
# ---------------------------------------------------------------------------
class ToolCallRequest(BaseModel):
    """Agent's request to invoke a named tool."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ToolCallResult(BaseModel):
    """Result returned by a tool after execution."""

    tool_name: str
    call_id: str
    success: bool
    output: Any | None = None
    error: str | None = None
    retry_count: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Guardrail models
# ---------------------------------------------------------------------------
class GuardrailResult(BaseModel):
    """Outcome of an input or output guardrail check."""

    passed: bool
    stage: Literal["input", "output"]
    flags: list[str] = Field(default_factory=list)
    blocked_reason: str | None = None
    sanitised_content: str | None = None  # if input was sanitised rather than blocked


# ---------------------------------------------------------------------------
# Source / citation
# ---------------------------------------------------------------------------
class SourceCitation(BaseModel):
    """A single piece of evidence used to construct the answer."""

    document_id: str
    chunk_id: str | None = None
    source: str
    document_type: str | None = None
    excerpt: str | None = None
    relevance_score: float | None = None
    retrieval_route: RetrievalRoute
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Request / Response
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    """Incoming user query request.

    This is what POST /query accepts.
    """

    query: str = Field(..., min_length=1, max_length=50000, description="User's natural language question (guardrail enforces the 8000-char business limit)")
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    session_id: str | None = Field(None, description="Optional session ID for conversation continuity")
    trace_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Propagated trace ID for observability",
    )
    include_tool_trace: bool = Field(False, description="Return detailed tool execution trace in response")
    tenant: str = Field("default", description="Tenant namespace")

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip()


class QueryResponse(BaseModel):
    """Structured agent response.

    This is the canonical output shape. All consumers should expect this.
    The answer field is the only user-facing field. Other fields are for
    debugging, evaluation, and observability.
    """

    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    tool_trace: list[ToolCallResult] = Field(default_factory=list)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    guardrail_flags: list[str] = Field(default_factory=list)
    route: RetrievalRoute = "none"
    query_type: QueryType = "informational_faq"
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    requires_clarification: bool = False
    clarification_hint: str | None = None
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Observability links
    langfuse_trace_url: str | None = None
    opik_trace_url: str | None = None


# ---------------------------------------------------------------------------
# Agent run record (stored in PostgreSQL)
# ---------------------------------------------------------------------------
class AgentRunRecord(BaseModel):
    """Persisted record of a single agent run (for audit / analytics)."""

    run_id: str
    session_id: str | None
    tenant: str
    query: str
    query_type: QueryType
    route: RetrievalRoute
    answer: str
    confidence: float
    tool_calls: int
    iterations: int
    guardrail_flags: list[str]
    latency_ms: float
    success: bool
    error: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Schema summary
# ---------------------------------------------------------------------------
class SchemaSummary(BaseModel):
    """Output of the schema generation system."""

    sql_tables: list[str] = Field(default_factory=list)
    tool_schemas: dict[str, Any] = Field(default_factory=dict)
    graph_node_types: list[str] = Field(default_factory=list)
    graph_relationship_types: list[str] = Field(default_factory=list)
    vector_metadata_fields: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
