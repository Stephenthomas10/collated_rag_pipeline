"""
schemas.py — all Pydantic models used across the project.

One file keeps it easy to find every data shape.
Import from here; never define ad-hoc dicts in tool or agent code.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Routing / guardrail ───────────────────────────────────────────────────────

class RoutingDecision(str, Enum):
    DIRECT = "direct"       # answer from LLM knowledge, no tool
    SQL = "sql"             # query SQLite
    VECTOR = "vector"       # semantic search in Turbopuffer
    GRAPH = "graph"         # Cypher query on Neo4j
    MULTI = "multi"         # more than one tool needed
    REJECT = "reject"       # out-of-scope or harmful; ask for clarification


class GuardrailResult(BaseModel):
    """Output of the guardrail / classifier step."""
    decision: RoutingDecision
    reason: str = Field(description="One-sentence explanation of the routing choice")
    tools_needed: list[str] = Field(
        default_factory=list,
        description="Ordered list of tool names when decision=MULTI",
    )


# ── Tool inputs ───────────────────────────────────────────────────────────────

class SQLToolInput(BaseModel):
    """Input to the SQL retrieval tool."""
    query: str = Field(description="Natural-language question to translate to SQL")
    # Optional filters applied as WHERE clauses
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Column-value filters, e.g. {'team': 'platform', 'status': 'open'}",
    )


class VectorToolInput(BaseModel):
    """Input to the vector search tool."""
    query: str = Field(description="Free-text semantic search query")
    top_k: int = Field(default=3, ge=1, le=20)
    # Metadata filters supported by Turbopuffer
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata filters, e.g. {'doc_type': 'policy', 'department': 'hr'}",
    )


class GraphToolInput(BaseModel):
    """Input to the graph query tool."""
    question: str = Field(description="Natural-language question to answer from the graph")
    # Optional hints to narrow the Cypher template used
    entity_type: str = Field(
        default="",
        description="Entity type hint: 'service', 'team', 'employee', 'incident', etc.",
    )


# ── Tool outputs ──────────────────────────────────────────────────────────────

class ToolResult(BaseModel):
    """Generic tool result envelope."""
    tool: str
    success: bool
    data: Any = None          # raw result; can be list/dict/str
    error: str = ""           # non-empty only on failure


# ── Agent state ───────────────────────────────────────────────────────────────

class AgentStep(BaseModel):
    """One ReAct step: Thought → Tool → Observation."""
    thought: str
    tool_name: str = ""
    tool_input: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""


class AgentState(BaseModel):
    """Full state carried through the ReAct loop."""
    query: str
    guardrail: GuardrailResult | None = None
    steps: list[AgentStep] = Field(default_factory=list)
    final_answer: str = ""
    error: str = ""


# ── API request / response ────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """POST /query request body."""
    query: str = Field(min_length=1, max_length=2000)
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional retrieval filters forwarded to relevant tools",
    )


class QueryResponse(BaseModel):
    """POST /query response body."""
    answer: str
    routing: str          # the RoutingDecision value chosen
    steps: list[AgentStep]
    error: str = ""
