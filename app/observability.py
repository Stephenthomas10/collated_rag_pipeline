"""
observability.py — LangSmith setup and shared LLM client factory.

This is the only place that knows about LangSmith configuration.
All other modules call get_llm_client() instead of building anthropic.Anthropic()
directly, so every LLM call automatically appears as a child span in the trace.

Usage:
    from app.observability import get_llm_client
    client = get_llm_client()
    client.messages.create(...)   # traced automatically when LANGSMITH_TRACING=true

To enable tracing, set in .env:
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=ls__...
    LANGSMITH_PROJECT=agentic-rag-demo
"""

import os

import anthropic as _anthropic

from app.config import settings
from app.logger import get_logger

log = get_logger(__name__)


def _configure_langsmith() -> None:
    """
    Push LangSmith settings into the environment variables that the SDK reads.
    LangSmith's SDK reads LANGSMITH_* env vars at import time, so we set them
    before any @traceable decorator fires.
    Called once at module import.
    """
    if not settings.langsmith_tracing:
        return

    os.environ.setdefault("LANGSMITH_TRACING", "true")
    if settings.langsmith_api_key:
        os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
    if settings.langsmith_project:
        os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
    if settings.langsmith_endpoint:
        os.environ.setdefault("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)

    log.info(
        "LangSmith tracing enabled — project: %s  endpoint: %s",
        settings.langsmith_project,
        settings.langsmith_endpoint,
    )


# Configure immediately when this module is first imported
_configure_langsmith()


def get_llm_client() -> _anthropic.Anthropic:
    """
    Return an Anthropic client, optionally wrapped for LangSmith tracing.

    When LANGSMITH_TRACING=true, wrap_anthropic() instruments every
    messages.create() call so it appears as a child 'llm' span nested
    under the enclosing @traceable function's run.

    When LangSmith is disabled or unavailable, returns a plain client.
    """
    client = _anthropic.Anthropic(api_key=settings.anthropic_api_key)

    if settings.langsmith_tracing:
        try:
            from langsmith.wrappers import wrap_anthropic
            return wrap_anthropic(client)
        except Exception as exc:
            log.warning("LangSmith wrap_anthropic failed (%s) — using plain client", exc)

    return client
