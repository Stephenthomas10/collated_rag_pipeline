"""
sql_tool.py — SQL retrieval tool backed by SQLite.

Design:
- Accepts a natural-language question + optional column filters.
- Calls the LLM to translate the question to a safe SELECT query.
- Executes the query on a local SQLite file.
- Wraps execution in tenacity retry (handles transient lock errors).
- Wraps the whole call in an Opik span for tracing.

Few-shot example (see prompts.py for the full prompt):
  Input : {"query": "How many open incidents for platform team?", "filters": {"status": "open"}}
  Output: ToolResult(tool="sql", success=True, data=[{"count(*)": 3}])
"""

import json
import re
import sqlite3
from typing import Any

from langsmith import traceable
from tenacity import retry, stop_after_attempt, wait_fixed

from app.config import settings
from app.logger import get_logger
from app.observability import get_llm_client
from app.prompts import SQL_TRANSLATE_PROMPT
from app.schemas import SQLToolInput, ToolResult

log = get_logger(__name__)

# Only allow SELECT; block any DDL / DML keywords.
_ALLOWED_PATTERN = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
_BLOCKED_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|EXEC|CALL)\b",
    re.IGNORECASE,
)


def _is_mock_mode() -> bool:
    return settings.llm_mode == "mock"


def _mock_translate_to_sql(question: str) -> str:
    """Deterministic keyword → SQL mapping; no LLM required."""
    q = question.lower()
    if "how many" in q or "count" in q:
        team = None
        for word in q.split():
            if word not in ("how", "many", "open", "incidents", "for", "count", "the", "a", "team"):
                team = word
        if team and "incident" in q:
            return f"SELECT COUNT(*) AS open_incidents FROM incidents WHERE status = 'open' AND team = '{team}';"
        return "SELECT COUNT(*) AS open_incidents FROM incidents WHERE status = 'open';"
    if "inc-102" in q or ("system" in q and "inc" in q):
        return "SELECT system FROM incidents WHERE incident_id = 'INC-102';"
    if "incident" in q:
        return "SELECT incident_id, title, status, team, system FROM incidents LIMIT 10;"
    return ""  # signal: unsupported


def _translate_to_sql(question: str, filters: dict[str, Any]) -> str:
    """Ask the LLM to produce a SQLite SELECT for the given question."""
    client = get_llm_client()
    prompt = SQL_TRANSLATE_PROMPT.format(
        question=question,
        filters=json.dumps(filters) if filters else "none",
    )
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",  # fast + cheap for translation
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


def _validate_sql(sql: str) -> None:
    """Raise ValueError if the query looks unsafe."""
    if not _ALLOWED_PATTERN.match(sql):
        raise ValueError(f"Only SELECT queries are allowed. Got: {sql[:80]}")
    if _BLOCKED_PATTERN.search(sql):
        raise ValueError(f"Query contains blocked keyword: {sql[:80]}")


@retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
def _execute_sql(sql: str) -> list[dict[str, Any]]:
    """Execute a SELECT query on the SQLite DB; retries on OperationalError."""
    db_path = settings.sqlite_db_path
    if not db_path.exists():
        raise FileNotFoundError(
            f"SQLite DB not found at {db_path}. Run: python scripts/seed_sql.py"
        )
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
    return rows


@traceable(name="sql_tool", run_type="tool", tags=["sql", "retrieval"])
def run_sql_tool(tool_input: SQLToolInput) -> ToolResult:
    """
    Main entry point for the SQL tool.

    Steps:
      1. Translate natural-language question to SQL via LLM.
      2. Validate the generated SQL.
      3. Execute with tenacity retry.
      4. Return ToolResult.

    @traceable makes this a named 'tool' span in LangSmith, nested under
    the agent_run trace. The LLM call in _translate_to_sql appears as a
    child 'llm' span via the wrapped Anthropic client.
    """
    # Lazy Opik import — works even without OPIK_API_KEY
    try:
        import opik
        span_ctx = opik.span(name="sql_tool", input=tool_input.model_dump())
    except Exception:
        span_ctx = None  # Opik unavailable; continue without tracing

    try:
        log.info("SQL tool called", extra={"query": tool_input.query})

        if _is_mock_mode():
            sql = _mock_translate_to_sql(tool_input.query)
            if not sql:
                return ToolResult(tool="sql", success=False, error="mock sql route unsupported for this query")
        else:
            sql = _translate_to_sql(tool_input.query, tool_input.filters)
        log.info("Generated SQL: %s", sql)

        _validate_sql(sql)

        rows = _execute_sql(sql)
        log.info("SQL returned %d rows", len(rows))

        result = ToolResult(tool="sql", success=True, data=rows)
        if span_ctx:
            span_ctx.update(output=result.model_dump())
        return result

    except Exception as exc:
        log.error("SQL tool error: %s", exc, exc_info=True)
        result = ToolResult(tool="sql", success=False, error=str(exc))
        if span_ctx:
            span_ctx.update(output=result.model_dump())
        return result
    finally:
        if span_ctx:
            try:
                span_ctx.end()
            except Exception:
                pass
