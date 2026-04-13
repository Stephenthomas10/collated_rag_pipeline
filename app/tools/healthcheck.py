"""
app/tools/healthcheck.py
--------------------------
Healthcheck Tool – verifies connectivity to all data services.

When to use this tool:
  - Before a demo run, verify all services are up
  - On system startup to report service availability
  - When retrieval returns empty results unexpectedly (diagnose connectivity)
  - Via GET /health endpoint

Checks: PostgreSQL, Neo4j, Turbopuffer, Langfuse, Opik (if enabled)

Few-shot examples:
  1. Check all services: {"services": ["postgres", "neo4j", "turbopuffer"]}
  2. Check only graph: {"services": ["neo4j"]}
  3. Full system check: {"services": ["postgres", "neo4j", "turbopuffer", "langfuse"]}
  4. Minimal check: {"services": ["postgres"]}
  5. Check observability: {"services": ["langfuse", "opik"]}
"""
from __future__ import annotations

import asyncio
import time
from typing import Literal

import structlog
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.logging import LogField

log = structlog.get_logger(__name__)

ServiceName = Literal["postgres", "neo4j", "turbopuffer", "langfuse", "opik"]


class HealthcheckInput(BaseModel):
    services: list[ServiceName] = Field(
        default_factory=lambda: ["postgres", "neo4j", "turbopuffer"],
        description="Which services to check",
    )


class ServiceStatus(BaseModel):
    service: str
    status: Literal["ok", "error", "disabled"]
    latency_ms: float = 0.0
    detail: str | None = None


class HealthcheckOutput(BaseModel):
    success: bool
    overall_status: Literal["healthy", "degraded", "unhealthy"]
    services: list[ServiceStatus] = Field(default_factory=list)
    latency_ms: float = 0.0


class HealthcheckTool:
    """Connectivity healthcheck tool."""

    async def run(self, inp: HealthcheckInput, run_id: str = "") -> HealthcheckOutput:
        start = time.perf_counter()
        log.info(
            "tool.healthcheck.start",
            **{LogField.TOOL_NAME: "healthcheck_tool", LogField.RUN_ID: run_id},
            services=inp.services,
        )

        tasks = {}
        for svc in inp.services:
            if svc == "postgres":
                tasks["postgres"] = self._check_postgres()
            elif svc == "neo4j":
                tasks["neo4j"] = self._check_neo4j()
            elif svc == "turbopuffer":
                tasks["turbopuffer"] = self._check_turbopuffer()
            elif svc == "langfuse":
                tasks["langfuse"] = self._check_langfuse()
            elif svc == "opik":
                tasks["opik"] = self._check_opik()

        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        statuses: list[ServiceStatus] = []

        for svc_name, result in zip(tasks.keys(), results):
            if isinstance(result, Exception):
                statuses.append(ServiceStatus(service=svc_name, status="error", detail=str(result)))
            else:
                statuses.append(result)  # type: ignore[arg-type]

        # Determine overall status
        error_count = sum(1 for s in statuses if s.status == "error")
        if error_count == 0:
            overall = "healthy"
        elif error_count < len(statuses):
            overall = "degraded"
        else:
            overall = "unhealthy"

        elapsed = (time.perf_counter() - start) * 1000
        log.info("tool.healthcheck.ok", overall=overall, latency_ms=elapsed)
        return HealthcheckOutput(
            success=True,
            overall_status=overall,
            services=statuses,
            latency_ms=elapsed,
        )

    async def _check_postgres(self) -> ServiceStatus:
        t = time.perf_counter()
        try:
            from app.sql.db import check_db_health
            result = await check_db_health()
            ms = (time.perf_counter() - t) * 1000
            status = "ok" if result.get("status") == "ok" else "error"
            return ServiceStatus(service="postgres", status=status, latency_ms=ms, detail=result.get("detail"))
        except Exception as exc:
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="postgres", status="error", latency_ms=ms, detail=str(exc))

    async def _check_neo4j(self) -> ServiceStatus:
        t = time.perf_counter()
        try:
            from app.graph.neo4j_client import get_neo4j_client
            result = get_neo4j_client().health_check()
            ms = (time.perf_counter() - t) * 1000
            status = "ok" if result.get("status") == "ok" else "error"
            return ServiceStatus(service="neo4j", status=status, latency_ms=ms, detail=result.get("detail"))
        except Exception as exc:
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="neo4j", status="error", latency_ms=ms, detail=str(exc))

    async def _check_turbopuffer(self) -> ServiceStatus:
        t = time.perf_counter()
        try:
            from app.vector.turbopuffer_client import get_turbopuffer_client
            result = get_turbopuffer_client().health_check()
            ms = (time.perf_counter() - t) * 1000
            status = "ok" if result.get("status") == "ok" else "error"
            return ServiceStatus(service="turbopuffer", status=status, latency_ms=ms, detail=result.get("detail"))
        except Exception as exc:
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="turbopuffer", status="error", latency_ms=ms, detail=str(exc))

    async def _check_langfuse(self) -> ServiceStatus:
        t = time.perf_counter()
        settings = get_settings()
        if not settings.langfuse_enabled:
            return ServiceStatus(service="langfuse", status="disabled", detail="LANGFUSE_ENABLED=false")
        try:
            from app.observability.langfuse_client import get_tracer
            tracer = get_tracer()
            status = "ok" if tracer.enabled else "error"
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="langfuse", status=status, latency_ms=ms)
        except Exception as exc:
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="langfuse", status="error", latency_ms=ms, detail=str(exc))

    async def _check_opik(self) -> ServiceStatus:
        t = time.perf_counter()
        settings = get_settings()
        if not settings.opik_enabled:
            return ServiceStatus(service="opik", status="disabled", detail="OPIK_ENABLED=false")
        try:
            from app.observability.opik_adapter import get_opik_adapter
            adapter = get_opik_adapter()
            status = "ok" if adapter.enabled else "error"
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="opik", status=status, latency_ms=ms)
        except Exception as exc:
            ms = (time.perf_counter() - t) * 1000
            return ServiceStatus(service="opik", status="error", latency_ms=ms, detail=str(exc))


_healthcheck_tool: HealthcheckTool | None = None


def get_healthcheck_tool() -> HealthcheckTool:
    global _healthcheck_tool
    if _healthcheck_tool is None:
        _healthcheck_tool = HealthcheckTool()
    return _healthcheck_tool
