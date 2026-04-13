"""Unit tests for the vector search tool."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.query import RetrievalFilter
from app.tools.vector_search import VectorSearchInput, VectorSearchTool


@pytest.fixture
def tool():
    return VectorSearchTool()


@pytest.fixture
def sample_input():
    return VectorSearchInput(
        query="what is retrieval-augmented generation",
        filters=RetrievalFilter(top_k=3),
    )


class TestVectorSearchTool:
    @patch("app.tools.vector_search.embed_query", new_callable=AsyncMock)
    @patch("app.vector.turbopuffer_client.TurbopufferClient.query_vectors")
    async def test_successful_search(self, mock_query, mock_embed, tool, sample_input):
        mock_embed.return_value = [0.1] * 1024
        mock_query.return_value = [
            {
                "id": "chunk-1",
                "score": 0.92,
                "attributes": {
                    "document_id": "doc-1",
                    "source": "https://example.com/rag",
                    "document_type": "article",
                    "content": "RAG combines retrieval with generation...",
                },
            }
        ]

        result = await tool.run(sample_input, run_id="test-run")

        assert result.success is True
        assert len(result.results) == 1
        assert result.results[0].relevance_score == 0.92
        assert result.results[0].retrieval_route == "vector"

    @patch("app.tools.vector_search.embed_query", new_callable=AsyncMock)
    @patch("app.vector.turbopuffer_client.TurbopufferClient.query_vectors")
    async def test_empty_results(self, mock_query, mock_embed, tool, sample_input):
        mock_embed.return_value = [0.0] * 1024
        mock_query.return_value = []

        result = await tool.run(sample_input, run_id="test-run")

        assert result.success is True
        assert result.total_returned == 0

    @patch("app.tools.vector_search.embed_query", new_callable=AsyncMock)
    @patch("app.vector.turbopuffer_client.TurbopufferClient.query_vectors")
    async def test_error_returns_failed_result(self, mock_query, mock_embed, tool, sample_input):
        mock_embed.return_value = [0.1] * 1024
        mock_query.side_effect = Exception("Turbopuffer unavailable")

        result = await tool.run(sample_input, run_id="test-run")

        assert result.success is False
        assert "Turbopuffer unavailable" in (result.error or "")

    @patch("app.tools.vector_search.embed_query", new_callable=AsyncMock)
    @patch("app.vector.turbopuffer_client.TurbopufferClient.query_vectors")
    async def test_embedding_override(self, mock_query, mock_embed, tool):
        mock_query.return_value = []
        preset_vector = [0.5] * 1024
        inp = VectorSearchInput(
            query="test",
            embedding_override=preset_vector,
        )
        await tool.run(inp, run_id="test-run")
        # embed_query should NOT be called when override is provided
        mock_embed.assert_not_called()
