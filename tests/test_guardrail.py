"""
test_guardrail.py — tests for the guardrail / classifier.

Patches app.agent.get_llm_client (the new shared factory) instead of
app.agent.anthropic.Anthropic directly, since agent.py no longer
imports anthropic — it uses get_llm_client() from observability.
"""

import json
from unittest.mock import MagicMock, patch

from app.agent import run_guardrail
from app.schemas import RoutingDecision


def _llm_response(text: str) -> MagicMock:
    """Return a mock Anthropic message with the given text."""
    msg = MagicMock()
    msg.content = [MagicMock(text=text)]
    return msg


def _patch_llm(payload: dict):
    """
    Patch app.agent.get_llm_client so messages.create returns the given payload.
    This is the correct patch target now that agent.py uses get_llm_client().
    """
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _llm_response(json.dumps(payload))
    return patch("app.agent.get_llm_client", return_value=mock_client)


class TestGuardrail:
    def test_sql_routing(self):
        payload = {"decision": "sql", "reason": "Structured data.", "tools_needed": []}
        with _patch_llm(payload):
            result = run_guardrail("How many open incidents for platform team?")
        assert result.decision == RoutingDecision.SQL

    def test_vector_routing(self):
        payload = {"decision": "vector", "reason": "Policy docs.", "tools_needed": []}
        with _patch_llm(payload):
            result = run_guardrail("Show HR remote work policy")
        assert result.decision == RoutingDecision.VECTOR

    def test_graph_routing(self):
        payload = {"decision": "graph", "reason": "Graph relationship.", "tools_needed": []}
        with _patch_llm(payload):
            result = run_guardrail("Who owns the payroll service?")
        assert result.decision == RoutingDecision.GRAPH

    def test_reject_routing(self):
        payload = {"decision": "reject", "reason": "Destructive.", "tools_needed": []}
        with _patch_llm(payload):
            result = run_guardrail("Delete all employee records")
        assert result.decision == RoutingDecision.REJECT

    def test_multi_routing(self):
        payload = {"decision": "multi", "reason": "Needs SQL then graph.", "tools_needed": ["sql", "graph"]}
        with _patch_llm(payload):
            result = run_guardrail("Which team owns the system in INC-102?")
        assert result.decision == RoutingDecision.MULTI
        assert "sql" in result.tools_needed

    def test_parse_failure_defaults_to_reject(self):
        """If LLM returns garbage, guardrail should default to REJECT."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _llm_response("not valid json !!!")
        with patch("app.agent.get_llm_client", return_value=mock_client):
            result = run_guardrail("anything")
        assert result.decision == RoutingDecision.REJECT

    def test_direct_routing(self):
        payload = {"decision": "direct", "reason": "Simple factual.", "tools_needed": []}
        with _patch_llm(payload):
            result = run_guardrail("What is 2 + 2?")
        assert result.decision == RoutingDecision.DIRECT
