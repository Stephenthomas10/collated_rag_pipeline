"""app/api/health.py – GET /health endpoint."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.tools.healthcheck import HealthcheckInput, get_healthcheck_tool

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    services: list[dict] = []
    version: str = "0.1.0"


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check health of all dependent services."""
    tool = get_healthcheck_tool()
    inp = HealthcheckInput(services=["postgres", "neo4j", "turbopuffer", "langfuse"])  # type: ignore[arg-type]
    result = await tool.run(inp)
    return HealthResponse(
        status=result.overall_status,
        services=[s.model_dump() for s in result.services],
    )
