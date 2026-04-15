"""
test_api.py — smoke tests for the FastAPI endpoints.

Uses TestClient (synchronous) so no async machinery needed.
Anthropic API calls are mocked.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import AgentState, GuardrailResult, RoutingDecision

client = TestClient(app)


def _mock_agent_state(decision: str = "sql", answer: str = "Test answer") -> AgentState:
    """Build a minimal AgentState for mocking run_agent."""
    state = AgentState(query="test query")
    state.guardrail = GuardrailResult(
        decision=RoutingDecision(decision), reason="test", tools_needed=[]
    )
    state.final_answer = answer
    return state


class TestHealthEndpoint:
    def test_health_returns_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestQueryEndpoint:
    def test_query_returns_answer(self):
        """POST /query should return an answer when the agent succeeds."""
        state = _mock_agent_state(decision="direct", answer="The platform team owns payroll.")
        with patch("app.main.run_agent", return_value=state):
            resp = client.post("/query", json={"query": "Who owns payroll?"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "The platform team owns payroll."
        assert data["routing"] == "direct"

    def test_query_with_filters(self):
        """Filters should be forwarded without error."""
        state = _mock_agent_state(decision="vector", answer="HR policy found.")
        with patch("app.main.run_agent", return_value=state):
            resp = client.post(
                "/query",
                json={"query": "remote work policy", "filters": {"department": "hr"}},
            )

        assert resp.status_code == 200

    def test_query_reject_guardrail(self):
        """A rejected query should return 200 with a rejection message."""
        state = _mock_agent_state(decision="reject", answer="I can't help with that.")
        with patch("app.main.run_agent", return_value=state):
            resp = client.post("/query", json={"query": "Delete all records"})

        assert resp.status_code == 200
        assert "can't" in resp.json()["answer"].lower() or resp.json()["routing"] == "reject"

    def test_query_empty_string_rejected(self):
        """Empty query string should fail validation (422)."""
        resp = client.post("/query", json={"query": ""})
        assert resp.status_code == 422

    def test_query_agent_error_returns_500(self):
        """If run_agent raises, the endpoint should return 500."""
        with patch("app.main.run_agent", side_effect=RuntimeError("boom")):
            resp = client.post("/query", json={"query": "anything"})
        assert resp.status_code == 500
