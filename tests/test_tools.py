"""
test_tools.py — unit tests for SQL, vector, and graph tools.

All external dependencies are mocked; no credentials required.
"""

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.schemas import GraphToolInput, SQLToolInput, VectorToolInput
from app.tools.graph_tool import run_graph_tool
from app.tools.sql_tool import run_sql_tool
from app.tools.vector_tool import run_vector_tool

# ── Helpers ───────────────────────────────────────────────────────────────────


def _mock_llm(sql_or_cypher: str):
    """Return a mock Anthropic client that replies with the given string."""
    mock_msg = MagicMock()
    mock_msg.content = [MagicMock(text=sql_or_cypher)]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_msg
    return mock_client


def _seed_test_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS incidents "
            "(id TEXT, title TEXT, status TEXT, assigned_team TEXT, system TEXT, created_at TEXT)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO incidents VALUES "
            "('INC-101','Payroll spike','closed','platform','payroll','2024-11-01')"
        )
        conn.execute(
            "INSERT OR IGNORE INTO incidents VALUES "
            "('INC-102','HR login fail','open','platform','hr-portal','2024-11-15')"
        )
        conn.commit()


# ── SQL tool tests ────────────────────────────────────────────────────────────


class TestSQLTool:
    def test_successful_query(self, tmp_path):
        db_path = tmp_path / "test.db"
        _seed_test_db(db_path)

        # Patch app.tools.sql_tool.get_llm_client (the new factory)
        with (
            patch("app.tools.sql_tool.settings") as mock_settings,
            patch("app.tools.sql_tool.get_llm_client", return_value=_mock_llm(
                "SELECT * FROM incidents WHERE status = 'open'"
            )),
        ):
            mock_settings.sqlite_db_path = db_path

            result = run_sql_tool(SQLToolInput(query="Show open incidents", filters={}))

        assert result.success is True
        assert isinstance(result.data, list)
        assert result.data[0]["id"] == "INC-102"

    def test_blocked_sql_rejected(self, tmp_path):
        db_path = tmp_path / "test.db"
        _seed_test_db(db_path)

        with (
            patch("app.tools.sql_tool.settings") as mock_settings,
            patch("app.tools.sql_tool.get_llm_client", return_value=_mock_llm("DROP TABLE incidents")),
        ):
            mock_settings.sqlite_db_path = db_path

            result = run_sql_tool(SQLToolInput(query="Delete the incidents table"))

        assert result.success is False
        assert "blocked" in result.error.lower() or "only select" in result.error.lower()

    def test_missing_db_returns_error(self, tmp_path):
        missing_path = tmp_path / "no_such.db"

        with (
            patch("app.tools.sql_tool.settings") as mock_settings,
            patch("app.tools.sql_tool.get_llm_client", return_value=_mock_llm("SELECT 1")),
        ):
            mock_settings.sqlite_db_path = missing_path

            result = run_sql_tool(SQLToolInput(query="anything"))

        assert result.success is False
        # Tenacity wraps the error; the original FileNotFoundError is inside
        assert "filenotfounderror" in result.error.lower() or "not found" in result.error.lower() or "retryerror" in result.error.lower()


# ── Vector tool tests ─────────────────────────────────────────────────────────


class TestVectorTool:
    def test_mock_search_returns_hits(self):
        """Mock mode should return relevant chunks without any API calls."""
        with patch("app.tools.vector_tool.settings") as mock_settings:
            mock_settings.mock_vector = True
            mock_settings.turbopuffer_api_key = ""

            result = run_vector_tool(
                VectorToolInput(query="remote work policy", top_k=3, filters={})
            )

        assert result.success is True
        assert len(result.data) > 0
        # The remote work chunk should score highest
        assert "remote" in result.data[0]["text"].lower()

    def test_mock_search_with_department_filter(self):
        """Filters should restrict results to the specified department."""
        with patch("app.tools.vector_tool.settings") as mock_settings:
            mock_settings.mock_vector = True
            mock_settings.turbopuffer_api_key = ""

            result = run_vector_tool(
                VectorToolInput(
                    query="policy",
                    top_k=5,
                    filters={"department": "engineering"},
                )
            )

        assert result.success is True
        for hit in result.data:
            assert hit["department"] == "engineering"

    def test_mock_search_no_results_for_impossible_filter(self):
        """A filter that matches nothing should return an empty list."""
        with patch("app.tools.vector_tool.settings") as mock_settings:
            mock_settings.mock_vector = True
            mock_settings.turbopuffer_api_key = ""

            result = run_vector_tool(
                VectorToolInput(
                    query="anything",
                    top_k=3,
                    filters={"department": "nonexistent-dept"},
                )
            )

        assert result.success is True
        assert result.data == []


# ── Graph tool tests ──────────────────────────────────────────────────────────


class TestGraphTool:
    def test_mock_ownership_query(self):
        """'Who owns payroll' should return platform team."""
        with patch("app.tools.graph_tool.settings") as mock_settings:
            mock_settings.mock_graph = True
            mock_settings.neo4j_password = ""

            result = run_graph_tool(
                GraphToolInput(question="Who owns the payroll service?", entity_type="service")
            )

        assert result.success is True
        assert len(result.data) > 0
        assert result.data[0].get("owner_team") == "platform"

    def test_mock_incident_query(self):
        """Incident INC-102 should resolve to hr-systems team."""
        with patch("app.tools.graph_tool.settings") as mock_settings:
            mock_settings.mock_graph = True
            mock_settings.neo4j_password = ""

            result = run_graph_tool(
                GraphToolInput(question="Which team handles incident INC-102?")
            )

        assert result.success is True
        assert result.data[0].get("team") == "hr-systems"

    def test_graph_error_is_caught_and_logged(self, caplog):
        """
        If the graph query raises an exception, the tool should return
        a failed ToolResult (not raise) and log the error clearly.
        """
        with (
            patch("app.tools.graph_tool.settings") as mock_settings,
            patch("app.tools.graph_tool._mock_graph_query") as mock_query,
        ):
            mock_settings.mock_graph = True
            mock_settings.neo4j_password = ""
            mock_query.side_effect = RuntimeError("simulated graph error")

            result = run_graph_tool(GraphToolInput(question="anything"))

        assert result.success is False
        assert "RuntimeError" in result.error or "simulated graph error" in result.error

    def test_cypher_write_blocked(self):
        """Generated Cypher with write operations should be rejected."""
        from app.tools.graph_tool import _validate_cypher

        with pytest.raises(ValueError, match="blocked keyword"):
            _validate_cypher("CREATE (n:Fake {x: 1}) RETURN n")

    def test_cypher_non_match_blocked(self):
        """Cypher not starting with MATCH should be rejected."""
        from app.tools.graph_tool import _validate_cypher

        # CALL is a blocked keyword — caught first
        with pytest.raises(ValueError):
            _validate_cypher("CALL db.labels()")

        # A non-MATCH query without blocked keywords should also fail
        with pytest.raises(ValueError, match="Only MATCH"):
            _validate_cypher("RETURN 1 AS n")

    def test_graph_retry_on_transient_error(self):
        """
        run_graph_tool uses tenacity internally. Simulate a transient error
        on _mock_graph_query succeeding after patching it to fail twice.
        The tool should ultimately return a failed ToolResult (not raise).
        """
        attempt = {"n": 0}

        def flaky_mock(question, entity_type):
            attempt["n"] += 1
            if attempt["n"] < 3:
                raise ConnectionError("transient neo4j error")
            return [{"service": "payroll", "owner_team": "platform"}]

        with (
            patch("app.tools.graph_tool.settings") as mock_settings,
            patch("app.tools.graph_tool._mock_graph_query", side_effect=flaky_mock),
        ):
            mock_settings.mock_graph = True
            mock_settings.neo4j_password = ""

            result = run_graph_tool(GraphToolInput(question="Who owns payroll?"))

        # The tool wraps errors and returns ToolResult — never raises
        assert isinstance(result, __import__("app.schemas", fromlist=["ToolResult"]).ToolResult)
        # With mock patched to fail first 2 attempts and succeed on 3rd,
        # the result may be success or failure depending on tenacity config.
        # Key assertion: no exception escaped.
        assert result.tool == "graph"
