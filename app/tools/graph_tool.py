"""
graph_tool.py — graph query tool backed by Neo4j (or in-memory mock).

Design:
- Accepts a natural-language question + optional entity type hint.
- Calls the LLM to translate the question to a safe MATCH Cypher query.
- Executes the Cypher on Neo4j with tenacity retry.
- Falls back to a small in-memory mock when MOCK_GRAPH=true or Neo4j unavailable.
- Catches Neo4j-specific errors and logs them clearly.
- Wraps the whole call in an Opik span for tracing.

Few-shot example:
  Input : {"question": "Who owns the payroll service?", "entity_type": "service"}
  Cypher: MATCH (t:Team)-[:OWNS]->(s:Service {name: "payroll"}) RETURN t.name AS team
  Output: ToolResult(tool="graph", success=True, data=[{"team": "platform"}])

Mock graph lives in MOCK_GRAPH_DATA below — nodes + edges as Python dicts.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langsmith import traceable
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.config import settings
from app.logger import get_logger
from app.observability import get_llm_client
from app.prompts import GRAPH_TRANSLATE_PROMPT
from app.schemas import GraphToolInput, ToolResult

log = get_logger(__name__)

# ── Mock graph data ───────────────────────────────────────────────────────────
# Small enough to fit in a docstring, big enough to answer demo queries.

MOCK_GRAPH_DATA = {
    "teams": [
        {"name": "platform"},
        {"name": "hr-systems"},
        {"name": "data"},
    ],
    "employees": [
        {"name": "Alice Chen", "email": "alice@demo.io", "role": "engineer", "team": "platform"},
        {"name": "Bob Okafor", "email": "bob@demo.io", "role": "manager", "team": "hr-systems"},
        {"name": "Carol Reyes", "email": "carol@demo.io", "role": "engineer", "team": "data"},
        {"name": "Dan Park", "email": "dan@demo.io", "role": "engineer", "team": "platform"},
    ],
    "services": [
        {"name": "payroll", "owner_team": "platform"},
        {"name": "hr-portal", "owner_team": "hr-systems"},
        {"name": "data-pipeline", "owner_team": "data"},
        {"name": "auth", "owner_team": "platform"},
    ],
    "incidents": [
        {"id": "INC-101", "title": "Payroll latency spike", "status": "closed", "service": "payroll"},
        {"id": "INC-102", "title": "HR portal login failure", "status": "open", "service": "hr-portal"},
        {"id": "INC-103", "title": "Data pipeline delay", "status": "open", "service": "data-pipeline"},
    ],
}


def _mock_graph_query(question: str, entity_type: str) -> list[dict[str, Any]]:
    """
    Pattern-match common questions against the mock graph.
    Returns a list of result dicts (same shape as Neo4j rows).
    """
    q = question.lower()

    # "who owns X service?" pattern
    own_match = re.search(r"who owns(?: the)? (\w[\w-]*) service", q)
    if own_match:
        svc_name = own_match.group(1)
        for svc in MOCK_GRAPH_DATA["services"]:
            if svc["name"] == svc_name:
                return [{"service": svc["name"], "owner_team": svc["owner_team"]}]
        return []

    # "which team owns <service>?" pattern
    team_own_match = re.search(r"which team owns(?: the)? (\w[\w-]*)", q)
    if team_own_match:
        target = team_own_match.group(1)
        for svc in MOCK_GRAPH_DATA["services"]:
            if target in svc["name"]:
                return [{"service": svc["name"], "owner_team": svc["owner_team"]}]

    # "members of <team>" pattern
    member_match = re.search(r"members? of(?: the)? (\w[\w-]*)(?: team)?", q)
    if member_match:
        team_name = member_match.group(1)
        members = [e for e in MOCK_GRAPH_DATA["employees"] if e["team"] == team_name]
        return members

    # "which team handles incident <INC-xxx>?" pattern
    inc_match = re.search(r"(inc-\d+)", q)
    if inc_match:
        inc_id = inc_match.group(1).upper()
        for inc in MOCK_GRAPH_DATA["incidents"]:
            if inc["id"] == inc_id:
                svc_name = inc["service"]
                for svc in MOCK_GRAPH_DATA["services"]:
                    if svc["name"] == svc_name:
                        return [{"incident": inc["id"], "service": svc_name, "team": svc["owner_team"]}]

    # "list all services" pattern
    if "all services" in q or "list services" in q:
        return MOCK_GRAPH_DATA["services"]

    # Fallback — return everything for the entity_type hint
    if entity_type in MOCK_GRAPH_DATA:
        return MOCK_GRAPH_DATA[entity_type]  # type: ignore[return-value]

    return [{"message": "No matching pattern found in mock graph. Try a more specific question."}]


def _translate_to_cypher(question: str, entity_type: str) -> str:
    """Ask the LLM to produce a Cypher MATCH query."""
    client = get_llm_client()
    prompt = GRAPH_TRANSLATE_PROMPT.format(
        question=question,
        entity_type=entity_type or "any",
    )
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


def _validate_cypher(cypher: str) -> None:
    """Block any write operations."""
    blocked = re.compile(
        r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|CALL|LOAD)\b", re.IGNORECASE
    )
    if blocked.search(cypher):
        raise ValueError(f"Cypher contains blocked keyword: {cypher[:80]}")
    if not re.match(r"^\s*MATCH\b", cypher, re.IGNORECASE):
        raise ValueError(f"Only MATCH queries allowed. Got: {cypher[:80]}")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(2),
    retry=retry_if_exception_type(Exception),
)
def _execute_cypher(cypher: str) -> list[dict[str, Any]]:
    """Execute a Cypher MATCH query on Neo4j with retry."""
    from neo4j import GraphDatabase  # lazy import

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        with driver.session() as session:
            result = session.run(cypher)
            records = [dict(record) for record in result]
        return records
    finally:
        driver.close()


@traceable(name="graph_tool", run_type="tool", tags=["graph", "retrieval"])
def run_graph_tool(tool_input: GraphToolInput) -> ToolResult:
    """
    Main entry point for the graph tool.

    Chooses mock or real Neo4j based on config.
    On graph errors: logs clearly and returns a failed ToolResult.

    @traceable makes this a named 'tool' span. In real Neo4j mode, the
    Cypher translation LLM call nests under this span automatically.
    """
    try:
        import opik
        span_ctx = opik.span(name="graph_tool", input=tool_input.model_dump())
    except Exception:
        span_ctx = None

    try:
        log.info("Graph tool called", extra={"question": tool_input.question})

        use_mock = settings.mock_graph or not settings.neo4j_password

        if use_mock:
            log.info("Graph tool: using in-memory mock (MOCK_GRAPH=true or no credentials)")
            rows = _mock_graph_query(tool_input.question, tool_input.entity_type)
        else:
            # Translate natural language → Cypher
            cypher = _translate_to_cypher(tool_input.question, tool_input.entity_type)
            log.info("Generated Cypher: %s", cypher)
            _validate_cypher(cypher)
            rows = _execute_cypher(cypher)

        log.info("Graph tool returned %d rows", len(rows))
        result = ToolResult(tool="graph", success=True, data=rows)
        if span_ctx:
            span_ctx.update(output=result.model_dump())
        return result

    except Exception as exc:
        # Log graph errors clearly for easy debugging
        log.error("Graph tool error [%s]: %s", type(exc).__name__, exc, exc_info=True)
        result = ToolResult(tool="graph", success=False, error=f"{type(exc).__name__}: {exc}")
        if span_ctx:
            span_ctx.update(output=result.model_dump())
        return result
    finally:
        if span_ctx:
            try:
                span_ctx.end()
            except Exception:
                pass
