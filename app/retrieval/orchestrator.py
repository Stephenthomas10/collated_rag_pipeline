"""
app/retrieval/orchestrator.py
------------------------------
High-level retrieval orchestrator.

This is the main entry point for query handling. It:
  1. Runs input guardrail
  2. Runs condition-check classifier
  3. Dispatches to the ReAct agent
  4. Persists the run record to PostgreSQL
  5. Returns QueryResponse

The orchestrator sits between the API layer and the agent,
keeping the route handler thin and the agent focused.
"""
from __future__ import annotations

import time
import uuid

import structlog

from app.agents.react_agent import get_agent
from app.agents.router import get_router
from app.core.logging import LogField
from app.guardrails.input_guardrail import get_input_guardrail
from app.models.query import QueryRequest, QueryResponse

log = structlog.get_logger(__name__)


async def handle_query(request: QueryRequest) -> QueryResponse:
    """End-to-end query handling pipeline.

    Stages:
      1. Input guardrail → block if unsafe/invalid
      2. Condition-check router → classify query
      3. Early exit if router says unsafe/needs_clarification
      4. ReAct agent → retrieve + synthesise
      5. Return QueryResponse

    Args:
        request: Validated QueryRequest from the API layer.

    Returns:
        QueryResponse with answer, sources, tool trace, and metadata.
    """
    start = time.perf_counter()
    run_id = str(uuid.uuid4())

    log.info(
        "orchestrator.query_received",
        **{
            LogField.RUN_ID: run_id,
            LogField.TRACE_ID: request.trace_id,
            LogField.TENANT: request.tenant,
        },
        query_preview=request.query[:80],
    )

    # ------------------------------------------------------------------
    # 1. Input guardrail
    # ------------------------------------------------------------------
    guardrail = get_input_guardrail()
    guardrail_result = guardrail.check(request)

    if not guardrail_result.passed:
        elapsed = (time.perf_counter() - start) * 1000
        log.warning(
            "orchestrator.input_blocked",
            **{LogField.RUN_ID: run_id},
            flags=guardrail_result.flags,
            reason=guardrail_result.blocked_reason,
        )
        return QueryResponse(
            run_id=run_id,
            answer=guardrail_result.blocked_reason or "Your query could not be processed.",
            guardrail_flags=guardrail_result.flags,
            route="none",
            query_type="unsafe",
            confidence=0.0,
            latency_ms=round(elapsed, 1),
        )

    # Use sanitised content if the guardrail normalised the input
    if guardrail_result.sanitised_content:
        request = QueryRequest(
            **{
                **request.model_dump(),
                "query": guardrail_result.sanitised_content,
            }
        )

    # ------------------------------------------------------------------
    # 2. Condition-check router
    # ------------------------------------------------------------------
    router = get_router()
    decision = router.classify(request)

    log.info(
        "orchestrator.routed",
        **{LogField.RUN_ID: run_id, LogField.QUERY_TYPE: decision.query_type},
        route=decision.route,
        confidence=decision.confidence,
    )

    # ------------------------------------------------------------------
    # 3. Early exits
    # ------------------------------------------------------------------
    if decision.is_unsafe:
        elapsed = (time.perf_counter() - start) * 1000
        return QueryResponse(
            run_id=run_id,
            answer="I'm unable to process this request.",
            guardrail_flags=["classifier_unsafe"],
            route="none",
            query_type=decision.query_type,
            confidence=0.0,
            latency_ms=round(elapsed, 1),
        )

    if decision.requires_clarification:
        elapsed = (time.perf_counter() - start) * 1000
        hint = decision.clarification_hint or "Could you please provide more details?"
        return QueryResponse(
            run_id=run_id,
            answer=hint,
            route="none",
            query_type=decision.query_type,
            confidence=decision.confidence,
            requires_clarification=True,
            clarification_hint=hint,
            latency_ms=round(elapsed, 1),
        )

    # ------------------------------------------------------------------
    # 4. ReAct agent
    # ------------------------------------------------------------------
    agent = get_agent()
    response = await agent.run(request=request, decision=decision, run_id=run_id)

    # ------------------------------------------------------------------
    # 5. Persist run record (best-effort – don't fail the request if DB is down)
    # ------------------------------------------------------------------
    try:
        await _persist_run(request, response, decision, run_id)
    except Exception as exc:
        log.warning("orchestrator.persist_failed", run_id=run_id, error=str(exc))

    elapsed = (time.perf_counter() - start) * 1000
    log.info(
        "orchestrator.query_complete",
        **{LogField.RUN_ID: run_id},
        route=response.route,
        confidence=response.confidence,
        latency_ms=elapsed,
    )
    return response


async def _persist_run(request: QueryRequest, response: QueryResponse, decision, run_id: str) -> None:
    """Persist query log and agent run record to PostgreSQL."""
    from app.sql.db import get_session_factory
    from app.sql.models import AgentRun, QueryLog

    factory = get_session_factory()
    async with factory() as session:
        query_log = QueryLog(
            id=run_id,
            tenant=request.tenant,
            session_id=request.session_id,
            trace_id=request.trace_id,
            query=request.query,
            query_type=decision.query_type,
            route=decision.route,
            filters_used=request.filters.model_dump(exclude_none=True),
        )
        session.add(query_log)

        agent_run = AgentRun(
            id=run_id,
            query_log_id=run_id,
            tenant=request.tenant,
            answer=response.answer,
            confidence=response.confidence,
            route=response.route,
            query_type=response.query_type,
            iterations=1,
            total_tool_calls=len(response.tool_trace),
            guardrail_flags=response.guardrail_flags,
            latency_ms=response.latency_ms,
            success=True,
            langfuse_trace_id=run_id if response.langfuse_trace_url else None,
        )
        session.add(agent_run)
        await session.commit()
