"""Unit tests for the SQL lookup tool."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.tools.sql_lookup import SqlLookupInput, SqlLookupTool


@pytest.fixture
def tool():
    return SqlLookupTool()


class TestSqlLookupTool:
    @patch("app.tools.sql_lookup.get_session_factory")
    async def test_count_documents(self, mock_factory, tool):
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.__iter__ = MagicMock(return_value=iter([MagicMock(_mapping={"total": 5})]))
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_factory.return_value.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_factory.return_value.return_value.__aexit__ = AsyncMock(return_value=False)

        inp = SqlLookupInput(query_intent="count_documents", tenant="test")
        result = await tool.run(inp, run_id="test")

        assert result.success is True
        assert result.query_intent == "count_documents"

    async def test_custom_intent_blocked(self, tool):
        inp = SqlLookupInput(query_intent="custom", tenant="test")
        result = await tool.run(inp, run_id="test")
        assert result.success is False
        assert "not permitted" in (result.error or "").lower()

    async def test_unknown_intent_blocked(self, tool):
        # Pydantic should reject unknown literals, but if we bypass it:
        inp = SqlLookupInput(query_intent="list_documents", tenant="test")
        inp.query_intent = "nonexistent_intent"  # type: ignore[assignment]

        with patch("app.tools.sql_lookup.get_session_factory"):
            result = await tool.run(inp, run_id="test")
        assert result.success is False
