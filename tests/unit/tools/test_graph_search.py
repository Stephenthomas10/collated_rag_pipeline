"""Unit tests for the graph search tool."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.models.query import RetrievalFilter
from app.tools.graph_search import GraphSearchInput, GraphSearchTool


@pytest.fixture
def tool():
    return GraphSearchTool()


class TestGraphSearchTool:
    @patch("app.graph.neo4j_client.Neo4jClient.search_entities")
    async def test_entity_search(self, mock_search, tool):
        mock_search.return_value = [
            {"name": "Acme Corp", "entity_type": "Organization", "props": {"industry": "tech"}, "node_id": "id-1"}
        ]
        inp = GraphSearchInput(traversal_mode="search", search_text="Acme")
        result = await tool.run(inp, run_id="test-run")

        assert result.success is True
        assert len(result.results) == 1
        assert result.results[0]["name"] == "Acme Corp"

    @patch("app.graph.neo4j_client.Neo4jClient.traverse_from_entity")
    async def test_traversal(self, mock_traverse, tool):
        mock_traverse.return_value = [
            {"start_name": "Alice", "start_type": "Person", "rel_chain": ["WORKS_FOR"],
             "end_name": "Acme Corp", "end_type": "Organization", "depth": 1}
        ]
        inp = GraphSearchInput(traversal_mode="outgoing", entity_name="Alice", entity_type="Person")
        result = await tool.run(inp, run_id="test-run")

        assert result.success is True
        assert len(result.citations) == 1

    async def test_search_without_text_fails(self, tool):
        inp = GraphSearchInput(traversal_mode="search")  # no search_text
        result = await tool.run(inp, run_id="test-run")
        assert result.success is False

    async def test_traversal_without_entity_fails(self, tool):
        inp = GraphSearchInput(traversal_mode="outgoing")  # no entity_name
        result = await tool.run(inp, run_id="test-run")
        assert result.success is False

    @patch("app.graph.neo4j_client.Neo4jClient.search_entities")
    async def test_graph_error_handled(self, mock_search, tool):
        mock_search.side_effect = Exception("Neo4j connection refused")
        inp = GraphSearchInput(traversal_mode="search", search_text="test")
        result = await tool.run(inp, run_id="test-run")
        assert result.success is False
        assert "Neo4j" in (result.error or "")
