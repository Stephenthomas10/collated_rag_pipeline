"""
app/core/logging.py
-------------------
Structured JSON logging setup using structlog.

Design principles:
- All log entries are JSON objects (machine-parseable).
- Standard fields injected automatically: timestamp, level, logger, run_id, trace_id.
- Sensitive values must NEVER appear in logs; use SecretStr at the config layer.
- In development, pretty console output is used instead of raw JSON.

Usage:
    from app.core.logging import get_logger
    log = get_logger(__name__)
    log.info("query.received", query="...", run_id="abc", tenant="default")
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from app.core.config import get_settings


def configure_logging() -> None:
    """Configure structlog and stdlib logging.

    Call once at application startup (in app/main.py lifespan).
    """
    settings = get_settings()
    is_dev = settings.app_env == "development"
    log_level = getattr(logging, settings.app_log_level, logging.INFO)

    # Shared processors applied to every log entry
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if is_dev:
        # Human-readable output during development
        processors = [
            *shared_processors,
            structlog.dev.ConsoleRenderer(colors=True),
        ]
    else:
        # Machine-readable JSON in staging/production
        processors = [
            *shared_processors,
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Also configure stdlib logging so third-party libraries use the same output
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    # Suppress noisy loggers
    for noisy in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structlog bound logger for the given module name.

    Example:
        log = get_logger(__name__)
        log.info("tool.called", tool_name="vector_search", run_id="abc123")
    """
    return structlog.get_logger(name)


# ---------------------------------------------------------------------------
# Standard log field names (use these constants to ensure consistency)
# ---------------------------------------------------------------------------
class LogField:
    """Canonical field names for structured log entries.

    Using constants prevents typos and makes log queries predictable.
    """

    RUN_ID = "run_id"
    TRACE_ID = "trace_id"
    TOOL_NAME = "tool_name"
    RETRY_COUNT = "retry_count"
    ERROR_CLASS = "error_class"
    ERROR_MESSAGE = "error_message"
    QUERY_TYPE = "query_type"
    TENANT = "tenant"
    GUARDRAIL_EVENT = "guardrail_event"
    GUARDRAIL_RESULT = "guardrail_result"
    RETRIEVAL_STAGE = "retrieval_stage"
    LATENCY_MS = "latency_ms"
