"""
app/main.py
-----------
FastAPI application entry point.

Lifecycle:
1. Configure logging
2. Load specs
3. Connect to databases (lazy; fail gracefully if not available)
4. Mount API routes
5. Expose the ASGI app for uvicorn

This module is intentionally thin. Business logic lives in app/api/, app/agents/, etc.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.logging import configure_logging

# Configure logging first so all subsequent log calls are formatted correctly
configure_logging()
log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler.

    Runs startup logic before yielding, and teardown after.
    """
    settings = get_settings()
    log.info(
        "app.startup",
        env=settings.app_env,
        model=settings.anthropic_model,
        langfuse_enabled=settings.langfuse_enabled,
        opik_enabled=settings.opik_enabled,
    )

    # Lazy imports to keep startup fast and allow partial deploys
    # (i.e., app starts even if one service is unavailable)
    from app.specs.loader import load_all_specs

    try:
        load_all_specs()
        log.info("specs.loaded")
    except Exception as exc:
        log.warning("specs.load_failed", error=str(exc))

    yield

    log.info("app.shutdown")


def create_app() -> FastAPI:
    """Application factory.

    Using a factory makes it easy to create test instances with different
    settings without affecting the global state.
    """
    settings = get_settings()

    app = FastAPI(
        title="Agentic RAG API",
        description=(
            "Production-grade Agentic RAG / ReAct system with SQL, vector (Turbopuffer), "
            "and graph (Neo4j) retrieval. Powered by Claude."
        ),
        version="0.1.0",
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # CORS – restrictive in production; permissive in development
    # ------------------------------------------------------------------
    origins = ["*"] if settings.app_env == "development" else []
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Request timing middleware
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        return response

    # ------------------------------------------------------------------
    # Global exception handler – log but don't leak internal details
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        log.error(
            "unhandled_exception",
            path=str(request.url),
            error_class=type(exc).__name__,
            error_message=str(exc),
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check logs for details."},
        )

    # ------------------------------------------------------------------
    # Mount routers
    # ------------------------------------------------------------------
    from app.api.health import router as health_router
    from app.api.query import router as query_router
    from app.api.ingest import router as ingest_router
    from app.api.schemas import router as schemas_router
    from app.api.demo import router as demo_router
    from app.api.observability import router as obs_router

    app.include_router(health_router, tags=["health"])
    app.include_router(query_router, tags=["query"])
    app.include_router(ingest_router, tags=["ingest"])
    app.include_router(schemas_router, tags=["schemas"])
    app.include_router(demo_router, tags=["demo"])
    app.include_router(obs_router, tags=["observability"])

    return app


# Module-level app instance (used by uvicorn)
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_level=settings.app_log_level.lower(),
    )
