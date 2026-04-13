"""
app/observability/opik_adapter.py
-----------------------------------
Opik optional tracing/evaluation adapter.

Opik is used as a SECONDARY observability provider, primarily for:
  - Automated evaluation pipelines
  - LLM-as-a-judge scoring
  - A/B comparisons between retrieval strategies
  - Dataset-level tracing for offline analysis

It is disabled by default. To enable:
  1. Set OPIK_ENABLED=true in .env
  2. Set OPIK_API_KEY=<your-key>
  3. Set OPIK_PROJECT=<project-name>

When disabled, all calls are silent no-ops so there is zero overhead.

Architecture note:
  Opik traces run in parallel to Langfuse; they are not nested.
  Both systems receive the same run_id so traces can be cross-referenced.
"""
from __future__ import annotations

from typing import Any

import structlog

from app.core.config import get_settings

log = structlog.get_logger(__name__)


class OpikAdapter:
    """Thin wrapper around the Opik SDK.

    Provides the same interface pattern as LangfuseTracer so the agent
    loop can call both without branching.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: Any = None
        self._enabled = self.settings.opik_enabled

    def _get_client(self) -> Any:
        if not self._enabled:
            return None
        if self._client is None:
            api_key = self.settings.opik_api_key.get_secret_value() if self.settings.opik_api_key else ""
            project = self.settings.opik_project
            workspace = self.settings.opik_workspace
            if not api_key:
                log.warning("opik.no_api_key", hint="Set OPIK_API_KEY in .env to enable Opik")
                self._enabled = False
                return None
            try:
                import opik  # type: ignore[import]
                opik.configure(
                    api_key=api_key,
                    workspace=workspace,
                    use_local=False,
                )
                self._client = opik.Opik(project_name=project)
                log.info("opik.client_created", project=project, workspace=workspace)
            except ImportError:
                log.error("opik.import_failed", hint="pip install opik")
                self._enabled = False
                return None
            except Exception as exc:
                log.error("opik.init_failed", error=str(exc))
                self._enabled = False
                return None
        return self._client

    def start_trace(
        self,
        name: str,
        run_id: str | None = None,
        metadata: dict | None = None,
        input: Any = None,  # noqa: A002
    ) -> Any:
        """Start an Opik trace. Returns trace object or no-op."""
        client = self._get_client()
        if client is None:
            return _NoOpOpikTrace()
        try:
            trace = client.trace(
                name=name,
                input={"data": input} if input else {},
                metadata=metadata or {},
                tags=["agentic-rag"],
            )
            if run_id and hasattr(trace, "update"):
                trace.update(external_id=run_id)
            return trace
        except Exception as exc:
            log.warning("opik.start_trace_failed", error=str(exc))
            return _NoOpOpikTrace()

    def log_span(
        self,
        trace: Any,
        name: str,
        input: Any = None,  # noqa: A002
        output: Any = None,
        metadata: dict | None = None,
    ) -> None:
        """Log a span to an Opik trace."""
        try:
            if hasattr(trace, "span"):
                span = trace.span(
                    name=name,
                    input={"data": input} if input else {},
                    output={"data": output} if output else {},
                    metadata=metadata or {},
                )
                if hasattr(span, "end"):
                    span.end()
        except Exception as exc:
            log.warning("opik.log_span_failed", name=name, error=str(exc))

    def end_trace(self, trace: Any, output: Any = None) -> None:
        """Finalise an Opik trace."""
        try:
            if hasattr(trace, "end"):
                trace.end(output={"data": output} if output else {})
        except Exception as exc:
            log.warning("opik.end_trace_failed", error=str(exc))

    def flush(self) -> None:
        """Flush Opik buffer."""
        client = self._get_client()
        if client and hasattr(client, "flush"):
            try:
                client.flush()
            except Exception as exc:
                log.warning("opik.flush_failed", error=str(exc))

    @property
    def enabled(self) -> bool:
        return self._enabled


class _NoOpOpikTrace:
    def span(self, **_: Any) -> "_NoOpOpikTrace":
        return self

    def end(self, **_: Any) -> None:
        pass

    def update(self, **_: Any) -> None:
        pass


# Module-level singleton
_opik_adapter: OpikAdapter | None = None


def get_opik_adapter() -> OpikAdapter:
    """Return the module-level Opik adapter singleton."""
    global _opik_adapter
    if _opik_adapter is None:
        _opik_adapter = OpikAdapter()
    return _opik_adapter
