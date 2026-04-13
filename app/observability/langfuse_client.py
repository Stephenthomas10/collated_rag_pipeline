"""
app/observability/langfuse_client.py
-------------------------------------
Langfuse primary observability integration.

Langfuse is the primary tracing/observability provider for this system.
It captures:
  - Agent run traces (full request lifecycle)
  - Individual tool spans (latency, inputs, outputs)
  - Retrieval stage spans (SQL, vector, graph)
  - Guardrail check spans
  - LLM generation spans (token counts, model, prompt/completion)

Design decisions:
  - All tracing is opt-in via LANGFUSE_ENABLED env var.
  - If disabled or credentials are missing, all calls are no-ops.
  - LangfuseTracer is a context manager that yields spans.
  - Uses the official langfuse Python SDK.

Usage:
    tracer = get_tracer()
    with tracer.trace("agent.run", run_id="...", metadata={}) as trace:
        with trace.span("tool.vector_search") as span:
            span.update(input={"query": "..."}, output={"results": [...]})
"""
from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import Any, Generator

import structlog

from app.core.config import get_settings

log = structlog.get_logger(__name__)


class LangfuseTracer:
    """Wrapper around the Langfuse SDK.

    All public methods degrade gracefully to no-ops when Langfuse is
    disabled or credentials are missing.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: Any = None
        self._enabled = self.settings.langfuse_enabled

    def _get_client(self) -> Any:
        """Lazily initialise the Langfuse SDK client."""
        if not self._enabled:
            return None
        if self._client is None:
            pk = self.settings.langfuse_public_key
            sk = self.settings.langfuse_secret_key_value
            host = self.settings.langfuse_host
            if not pk or not sk:
                log.warning(
                    "langfuse.no_credentials",
                    hint="Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env",
                )
                self._enabled = False
                return None
            try:
                from langfuse import Langfuse  # type: ignore[import]
                self._client = Langfuse(
                    public_key=pk,
                    secret_key=sk,
                    host=host,
                )
                log.info("langfuse.client_created", host=host)
            except ImportError:
                log.error("langfuse.import_failed", hint="pip install langfuse")
                self._enabled = False
                return None
            except Exception as exc:
                log.error("langfuse.init_failed", error=str(exc))
                self._enabled = False
                return None
        return self._client

    # -------------------------------------------------------------------------
    # Trace lifecycle
    # -------------------------------------------------------------------------
    def start_trace(
        self,
        name: str,
        run_id: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict | None = None,
        input: Any = None,  # noqa: A002
    ) -> Any:
        """Start a new Langfuse trace. Returns the trace object (or None)."""
        client = self._get_client()
        if client is None:
            return _NoOpTrace()
        try:
            trace = client.trace(
                name=name,
                id=run_id,
                user_id=user_id,
                session_id=session_id,
                tags=tags or [],
                metadata=metadata or {},
                input=input,
            )
            return trace
        except Exception as exc:
            log.warning("langfuse.start_trace_failed", error=str(exc))
            return _NoOpTrace()

    def end_trace(self, trace: Any, output: Any = None, metadata: dict | None = None) -> None:
        """Finalise a trace with output and metadata."""
        try:
            if hasattr(trace, "update"):
                trace.update(output=output, metadata=metadata or {})
        except Exception as exc:
            log.warning("langfuse.end_trace_failed", error=str(exc))

    @contextmanager
    def span(
        self,
        trace: Any,
        name: str,
        input: Any = None,  # noqa: A002
        metadata: dict | None = None,
    ) -> Generator[Any, None, None]:
        """Context manager for a child span within a trace.

        Usage:
            with tracer.span(trace, "vector.search", input={"query": "..."}) as span:
                results = do_search()
                span.update(output={"count": len(results)})
        """
        span_obj = _NoOpSpan()
        try:
            if hasattr(trace, "span"):
                span_obj = trace.span(name=name, input=input, metadata=metadata or {})
        except Exception as exc:
            log.warning("langfuse.span_start_failed", name=name, error=str(exc))

        try:
            yield span_obj
        finally:
            try:
                if hasattr(span_obj, "end"):
                    span_obj.end()
            except Exception as exc:
                log.warning("langfuse.span_end_failed", name=name, error=str(exc))

    def log_generation(
        self,
        trace: Any,
        name: str,
        model: str,
        prompt: Any,
        completion: str,
        usage: dict | None = None,
        metadata: dict | None = None,
    ) -> None:
        """Record an LLM generation event within a trace."""
        try:
            if hasattr(trace, "generation"):
                trace.generation(
                    name=name,
                    model=model,
                    prompt=prompt,
                    completion=completion,
                    usage=usage or {},
                    metadata=metadata or {},
                )
        except Exception as exc:
            log.warning("langfuse.log_generation_failed", name=name, error=str(exc))

    def flush(self) -> None:
        """Flush any buffered events to Langfuse."""
        client = self._get_client()
        if client and hasattr(client, "flush"):
            try:
                client.flush()
            except Exception as exc:
                log.warning("langfuse.flush_failed", error=str(exc))

    @property
    def enabled(self) -> bool:
        return self._enabled

    def get_trace_url(self, trace_id: str) -> str | None:
        """Return a URL to the trace in the Langfuse UI (if available)."""
        if not self._enabled:
            return None
        host = self.settings.langfuse_host.rstrip("/")
        return f"{host}/trace/{trace_id}"


# ---------------------------------------------------------------------------
# No-op stubs (used when Langfuse is disabled or unavailable)
# ---------------------------------------------------------------------------
class _NoOpTrace:
    """Silent stub returned when Langfuse is not configured."""

    id: str = "noop"

    def update(self, **_: Any) -> None:
        pass

    def span(self, **_: Any) -> "_NoOpSpan":
        return _NoOpSpan()

    def generation(self, **_: Any) -> None:
        pass


class _NoOpSpan:
    def update(self, **_: Any) -> None:
        pass

    def end(self, **_: Any) -> None:
        pass


# ---------------------------------------------------------------------------
# Decorator helper
# ---------------------------------------------------------------------------
def langfuse_span(name: str):  # noqa: ANN201
    """Decorator: wrap a function in a Langfuse span.

    Usage:
        @langfuse_span("tool.sql_lookup")
        async def run_sql_tool(trace, ...):
            ...
    The decorated function must accept `trace` as first argument.
    """
    def decorator(fn):  # noqa: ANN001, ANN201
        @functools.wraps(fn)
        async def wrapper(trace: Any, *args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            with tracer.span(trace, name) as span:
                kwargs["_span"] = span
                return await fn(trace, *args, **kwargs)
        return wrapper
    return decorator


# Module-level singleton
_tracer: LangfuseTracer | None = None


def get_tracer() -> LangfuseTracer:
    """Return the module-level Langfuse tracer singleton."""
    global _tracer
    if _tracer is None:
        _tracer = LangfuseTracer()
    return _tracer
