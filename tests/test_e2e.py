"""
test_e2e.py — end-to-end query tests per tool type.

These tests exercise the full agent loop (guardrail → tool → synthesis)
with the Anthropic client mocked to return predictable values.

Patch target: app.agent.get_llm_client and app.tools.*.get_llm_client
(these replaced direct anthropic.Anthropic usage after LangSmith integration).
"""

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from app.agent import run_agent
from app.schemas import QueryRequest, RoutingDecision


def _make_llm_response(text: str) -> MagicMock:
    msg = MagicMock()
    msg.content = [MagicMock(text=text)]
    return msg


def _make_client(*responses: str) -> MagicMock:
    """Return a mock client whose messages.create yields responses in order."""
    client = MagicMock()
    client.messages.create.side_effect = [_make_llm_response(r) for r in responses]
    return client


def _seed_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS incidents "
            "(id TEXT, title TEXT, status TEXT, assigned_team TEXT, system TEXT, created_at TEXT)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO incidents VALUES "
            "('INC-102','HR login','open','hr-systems','hr-portal','2024-11-15')"
        )
        conn.commit()


class TestE2E:
    def test_e2e_graph_query(self):
        """'Who owns payroll?' should route to graph and return platform team."""
        guardrail_json = json.dumps({
            "decision": "graph",
            "reason": "Ownership is a graph relationship.",
            "tools_needed": [],
        })
        final_answer = "The platform team owns the payroll service."

        # agent.get_llm_client: call 1=guardrail, call 2=synthesis
        agent_client = _make_client(guardrail_json, final_answer)

        with (
            patch("app.tools.graph_tool.settings") as gs,
            patch("app.agent.get_llm_client", return_value=agent_client),
        ):
            gs.mock_graph = True
            gs.neo4j_password = ""

            state = run_agent(QueryRequest(query="Who owns the payroll service?"))

        assert state.guardrail.decision == RoutingDecision.GRAPH
        assert len(state.steps) == 1
        assert state.steps[0].tool_name == "graph"
        assert "platform" in state.steps[0].observation

    def test_e2e_vector_query(self):
        """Remote work policy query should route to vector."""
        guardrail_json = json.dumps({
            "decision": "vector",
            "reason": "Policy docs in vector DB.",
            "tools_needed": [],
        })

        agent_client = _make_client(
            guardrail_json,
            "Employees can work remotely up to 3 days per week.",
        )

        with (
            patch("app.tools.vector_tool.settings") as vs,
            patch("app.agent.get_llm_client", return_value=agent_client),
        ):
            vs.mock_vector = True
            vs.turbopuffer_api_key = ""

            state = run_agent(QueryRequest(
                query="Show HR policies related to remote work",
                filters={"department": "hr"},
            ))

        assert state.guardrail.decision == RoutingDecision.VECTOR
        assert len(state.steps) == 1
        assert state.steps[0].tool_name == "vector"

    def test_e2e_sql_query(self, tmp_path):
        """Open incident count query should route to SQL."""
        db_path = tmp_path / "test.db"
        _seed_db(db_path)

        guardrail_json = json.dumps({
            "decision": "sql",
            "reason": "Structured data in SQLite.",
            "tools_needed": [],
        })

        # agent.get_llm_client: call 1=guardrail, call 3=synthesis
        # sql_tool.get_llm_client: call 2=SQL translation
        agent_client = _make_client(
            guardrail_json,
            "There is 1 open incident assigned to hr-systems.",
        )
        sql_client = _make_client("SELECT * FROM incidents WHERE status='open'")

        with (
            patch("app.tools.sql_tool.settings") as ss,
            patch("app.agent.get_llm_client", return_value=agent_client),
            patch("app.tools.sql_tool.get_llm_client", return_value=sql_client),
        ):
            ss.sqlite_db_path = db_path

            state = run_agent(QueryRequest(
                query="How many open incidents are assigned to hr-systems?",
                filters={"assigned_team": "hr-systems"},
            ))

        assert state.guardrail.decision == RoutingDecision.SQL
        assert len(state.steps) == 1
        assert state.steps[0].tool_name == "sql"

    def test_e2e_multi_tool_query(self, tmp_path):
        """Multi-tool query should execute tools in order."""
        db_path = tmp_path / "test.db"
        _seed_db(db_path)

        guardrail_json = json.dumps({
            "decision": "multi",
            "reason": "Need SQL then graph.",
            "tools_needed": ["sql", "graph"],
        })

        agent_client = _make_client(
            guardrail_json,
            "The hr-systems team owns the system in INC-102.",
        )
        sql_client = _make_client("SELECT * FROM incidents WHERE id='INC-102'")

        with (
            patch("app.tools.sql_tool.settings") as ss,
            patch("app.tools.graph_tool.settings") as gs,
            patch("app.agent.get_llm_client", return_value=agent_client),
            patch("app.tools.sql_tool.get_llm_client", return_value=sql_client),
        ):
            ss.sqlite_db_path = db_path
            gs.mock_graph = True
            gs.neo4j_password = ""

            state = run_agent(QueryRequest(query="Which team owns the system in INC-102?"))

        assert state.guardrail.decision == RoutingDecision.MULTI
        tool_names = [s.tool_name for s in state.steps]
        assert "sql" in tool_names
        assert "graph" in tool_names

    def test_e2e_reject(self):
        """Harmful queries should be rejected immediately with no tool calls."""
        guardrail_json = json.dumps({
            "decision": "reject",
            "reason": "Destructive request.",
            "tools_needed": [],
        })

        agent_client = _make_client(guardrail_json)

        with patch("app.agent.get_llm_client", return_value=agent_client):
            state = run_agent(QueryRequest(query="Drop all tables"))

        assert state.guardrail.decision == RoutingDecision.REJECT
        assert len(state.steps) == 0
        assert "can't" in state.final_answer.lower() or "reject" in state.final_answer.lower()
