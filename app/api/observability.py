"""app/api/observability.py – GET /observability/status endpoint."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.core.config import get_settings
from app.observability.langfuse_client import get_tracer
from app.observability.opik_adapter import get_opik_adapter

router = APIRouter(prefix="/observability")


class ObservabilityStatus(BaseModel):
    langfuse_enabled: bool
    langfuse_host: str
    langfuse_project: str
    opik_enabled: bool
    opik_project: str
    langfuse_client_ready: bool
    opik_client_ready: bool


@router.get("/status", response_model=ObservabilityStatus)
async def observability_status() -> ObservabilityStatus:
    """Return the status of observability integrations."""
    settings = get_settings()
    tracer = get_tracer()
    opik = get_opik_adapter()

    return ObservabilityStatus(
        langfuse_enabled=settings.langfuse_enabled,
        langfuse_host=settings.langfuse_host,
        langfuse_project=settings.langfuse_project,
        opik_enabled=settings.opik_enabled,
        opik_project=settings.opik_project,
        langfuse_client_ready=tracer.enabled,
        opik_client_ready=opik.enabled,
    )
