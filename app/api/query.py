"""app/api/query.py – POST /query endpoint."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.query import QueryRequest, QueryResponse
from app.retrieval.orchestrator import handle_query

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Submit a natural language query to the Agentic RAG system.

    The system will:
    1. Validate and sanitise the input
    2. Classify the query type (SQL/vector/graph/hybrid)
    3. Run the ReAct agent loop with tool calling
    4. Return a grounded answer with citations and metadata

    Example request:
    ```json
    {
      "query": "What are the key principles of zero-trust security?",
      "filters": {"top_k": 5, "document_type": "report"},
      "include_tool_trace": false,
      "tenant": "default"
    }
    ```
    """
    try:
        return await handle_query(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
