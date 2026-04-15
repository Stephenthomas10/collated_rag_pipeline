"""
main.py — FastAPI application.

Endpoints:
  GET  /health  — liveness check
  POST /query   — run the agent on a user query

LangSmith integration:
  - Importing app.observability configures LANGSMITH_* env vars before any
    @traceable decorator fires.
  - run_agent() is called with langsmith_extra to attach request-level
    metadata (source, filters, tags) to the root trace.
"""

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import app.observability  # noqa: F401 — side-effect: configures LangSmith env vars
from app.agent import run_agent
from app.config import settings
from app.logger import get_logger
from app.schemas import QueryRequest, QueryResponse

log = get_logger(__name__)

app = FastAPI(
    title="Agentic RAG Demo",
    description="Minimal ReAct agent with SQL, vector, and graph retrieval.",
    version="0.1.0",
)

# Allow CORS from any origin for demo purposes (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Liveness probe — returns 200 OK with basic info."""
    return {"status": "ok", "version": "0.1.0"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """
    Run the ReAct agent on the user query.

    - Applies guardrail classification first.
    - Dispatches to SQL / vector / graph tools as needed.
    - Returns the final answer with reasoning steps.

    LangSmith metadata attached to the root trace:
      source="api", filters (JSON), tags=["api", "http"]
    """
    log.info("POST /query: %s", request.query[:80])
    try:
        # langsmith_extra is consumed by @traceable before run_agent sees it.
        # It attaches metadata/tags to the root agent_run span.
        state = run_agent(
            request,
            langsmith_extra={
                "metadata": {
                    "source": "api",
                    "filters": json.dumps(request.filters) if request.filters else "{}",
                    "query_length": len(request.query),
                },
                "tags": ["api", "http"],
            },
        )
    except Exception as exc:
        log.error("Unhandled error in /query: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return QueryResponse(
        answer=state.final_answer,
        routing=state.guardrail.decision.value if state.guardrail else "unknown",
        steps=state.steps,
        error=state.error,
    )
