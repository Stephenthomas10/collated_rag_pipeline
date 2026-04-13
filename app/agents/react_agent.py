"""
app/agents/react_agent.py
--------------------------
ReAct agent loop – the core orchestration engine.

ReAct = Reasoning + Acting in alternation.
The agent:
  1. Receives a classified query (ConditionCheckDecision)
  2. Builds an initial prompt with available tools and context
  3. Calls Claude with tool_use enabled
  4. Iterates: Claude returns tool calls → agent executes → feeds results back
  5. Terminates when Claude returns a final answer (no more tool calls)
     or when max_iterations / max_tool_calls is reached
  6. Runs output guardrail on the final answer
  7. Returns a structured QueryResponse

Key design choices:
  - Tool calls are explicit Anthropic tool_use blocks (not string parsing)
  - Chain-of-thought is logged but NEVER returned to the caller
  - Each tool call is wrapped in retry logic
  - All tracing goes to Langfuse and optionally Opik
  - The agent stores a ToolCallResult for every tool invocation (the tool_trace)
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

import structlog

from app.core.config import get_settings
from app.core.logging import LogField
from app.guardrails.output_guardrail import get_output_guardrail
from app.models.query import (
    ConditionCheckDecision,
    QueryRequest,
    QueryResponse,
    SourceCitation,
    ToolCallRequest,
    ToolCallResult,
)
from app.observability.langfuse_client import get_tracer
from app.observability.opik_adapter import get_opik_adapter
from app.specs.loader import get_spec
from app.tools.graph_search import GraphSearchInput, get_graph_search_tool
from app.tools.healthcheck import HealthcheckInput, get_healthcheck_tool
from app.tools.hybrid_retrieval import HybridRetrievalInput, get_hybrid_retrieval_tool
from app.tools.schema_introspection import SchemaIntrospectionInput, get_schema_introspection_tool
from app.tools.sql_lookup import SqlLookupInput, get_sql_lookup_tool
from app.tools.vector_search import VectorSearchInput, get_vector_search_tool

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Anthropic tool definitions (what Claude sees)
# ---------------------------------------------------------------------------
ANTHROPIC_TOOLS = [
    {
        "name": "sql_lookup_tool",
        "description": (
            "Query PostgreSQL for structured data: document counts, lists, "
            "metadata lookups, agent run history, guardrail events."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query_intent": {
                    "type": "string",
                    "enum": [
                        "count_documents", "list_documents", "find_document",
                        "count_chunks", "list_agent_runs", "guardrail_summary",
                        "list_entities", "count_entities",
                    ],
                },
                "filters": {"type": "object"},
                "limit": {"type": "integer", "default": 10},
                "tenant": {"type": "string", "default": "default"},
            },
            "required": ["query_intent"],
        },
    },
    {
        "name": "vector_search_tool",
        "description": (
            "Semantic similarity search via Turbopuffer. "
            "Use for conceptual questions, 'what is X', 'explain', 'summarize'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {
                    "type": "object",
                    "properties": {
                        "top_k": {"type": "integer", "default": 5},
                        "document_type": {"type": "string"},
                        "source": {"type": "string"},
                        "confidence_threshold": {"type": "number"},
                        "tenant": {"type": "string"},
                    },
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "graph_search_tool",
        "description": (
            "Search or traverse entities and relationships in Neo4j. "
            "Use for 'related to', 'connected to', 'relationships between'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "traversal_mode": {
                    "type": "string",
                    "enum": ["search", "outgoing", "incoming", "both"],
                    "default": "search",
                },
                "search_text": {"type": "string"},
                "entity_name": {"type": "string"},
                "entity_type": {"type": "string"},
                "max_depth": {"type": "integer", "default": 2},
            },
            "required": [],
        },
    },
    {
        "name": "hybrid_retrieval_tool",
        "description": (
            "Run SQL + vector + graph in parallel and merge results. "
            "Use for complex queries needing multiple data sources."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["sql", "vector", "graph"]},
                    "default": ["vector", "graph"],
                },
                "filters": {"type": "object"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "schema_introspection_tool",
        "description": "Return schema information for SQL tables, graph labels, and vector metadata.",
        "input_schema": {
            "type": "object",
            "properties": {
                "include_sql": {"type": "boolean", "default": True},
                "include_graph": {"type": "boolean", "default": True},
                "include_vector": {"type": "boolean", "default": True},
                "include_tools": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "healthcheck_tool",
        "description": "Check connectivity to PostgreSQL, Neo4j, Turbopuffer.",
        "input_schema": {
            "type": "object",
            "properties": {
                "services": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["postgres", "neo4j", "turbopuffer"],
                }
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------
async def _dispatch_tool(
    tool_name: str,
    arguments: dict,
    run_id: str,
    filters_from_request: Any,
) -> ToolCallResult:
    """Execute a named tool and return a ToolCallResult.

    This is the single dispatch point for all tool calls.
    Each tool handles its own retry logic internally.
    """
    call_id = str(uuid.uuid4())
    start = time.perf_counter()

    try:
        if tool_name == "sql_lookup_tool":
            inp = SqlLookupInput(
                query_intent=arguments.get("query_intent", "list_documents"),
                filters=arguments.get("filters", {}),
                limit=arguments.get("limit", 10),
                tenant=arguments.get("tenant", "default"),
            )
            result = await get_sql_lookup_tool().run(inp, run_id=run_id)
            output = result.model_dump()
            success = result.success

        elif tool_name == "vector_search_tool":
            from app.models.query import RetrievalFilter
            raw_filters = arguments.get("filters", {})
            filters = RetrievalFilter(**raw_filters) if raw_filters else filters_from_request
            inp = VectorSearchInput(query=arguments["query"], filters=filters)
            result = await get_vector_search_tool().run(inp, run_id=run_id)
            output = result.model_dump()
            success = result.success

        elif tool_name == "graph_search_tool":
            inp = GraphSearchInput(**arguments)
            result = await get_graph_search_tool().run(inp, run_id=run_id)
            output = result.model_dump()
            success = result.success

        elif tool_name == "hybrid_retrieval_tool":
            from app.models.query import RetrievalFilter
            raw_filters = arguments.get("filters", {})
            filters = RetrievalFilter(**raw_filters) if raw_filters else filters_from_request
            inp = HybridRetrievalInput(
                query=arguments["query"],
                sources=arguments.get("sources", ["vector", "graph"]),
                filters=filters,
            )
            result = await get_hybrid_retrieval_tool().run(inp, run_id=run_id)
            output = result.model_dump()
            success = result.success

        elif tool_name == "schema_introspection_tool":
            inp = SchemaIntrospectionInput(**arguments)
            result = await get_schema_introspection_tool().run(inp, run_id=run_id)
            output = result.model_dump()
            success = result.success

        elif tool_name == "healthcheck_tool":
            services = arguments.get("services", ["postgres", "neo4j", "turbopuffer"])
            inp = HealthcheckInput(services=services)  # type: ignore[arg-type]
            result = await get_healthcheck_tool().run(inp, run_id=run_id)
            output = result.model_dump()
            success = result.success

        else:
            output = {"error": f"Unknown tool: {tool_name}"}
            success = False

    except Exception as exc:
        log.error(
            "agent.tool_dispatch_error",
            **{
                LogField.TOOL_NAME: tool_name,
                LogField.RUN_ID: run_id,
                LogField.ERROR_CLASS: type(exc).__name__,
                LogField.ERROR_MESSAGE: str(exc),
            },
        )
        output = {"error": str(exc)}
        success = False

    latency = (time.perf_counter() - start) * 1000
    return ToolCallResult(
        tool_name=tool_name,
        call_id=call_id,
        success=success,
        output=output,
        latency_ms=latency,
    )


def _extract_citations(tool_trace: list[ToolCallResult]) -> list[SourceCitation]:
    """Pull SourceCitation objects out of tool results."""
    citations: list[SourceCitation] = []
    for tr in tool_trace:
        if not tr.success or not tr.output:
            continue
        output = tr.output
        # vector_search_tool and hybrid_retrieval_tool return 'results' or 'citations'
        for key in ("results", "citations"):
            items = output.get(key, [])
            for item in items:
                if isinstance(item, dict):
                    try:
                        citations.append(SourceCitation(**item))
                    except Exception:
                        pass
    return citations


def _check_tool_policy(tool_name: str, tenant: str, call_counts: dict[str, int]) -> bool:
    """Return True if the tool call is permitted under the policy spec."""
    spec = get_spec("tool_policy_spec")
    tools_policy = spec.get("tools", {})
    defaults = spec.get("defaults", {})
    tool_policy = tools_policy.get(tool_name, {})

    enabled = tool_policy.get("enabled", defaults.get("enabled", True))
    if not enabled:
        log.warning("agent.tool_policy_denied", tool=tool_name, reason="disabled")
        return False

    max_calls = tool_policy.get("max_calls_per_run", defaults.get("max_calls_per_run", 5))
    if call_counts.get(tool_name, 0) >= max_calls:
        log.warning("agent.tool_policy_denied", tool=tool_name, reason="max_calls_exceeded", max=max_calls)
        return False

    allowed_tenants = tool_policy.get("allowed_tenants", ["*"])
    if "*" not in allowed_tenants and tenant not in allowed_tenants:
        log.warning("agent.tool_policy_denied", tool=tool_name, reason="tenant_not_allowed", tenant=tenant)
        return False

    return True


# ---------------------------------------------------------------------------
# ReAct agent
# ---------------------------------------------------------------------------
class ReActAgent:
    """Anthropic Claude-based ReAct agent with explicit tool calling.

    The agent loop:
      1. Build system prompt with context about available tools and query type
      2. Send to Claude with tool_use enabled
      3. If Claude returns tool calls → dispatch, collect results, loop
      4. If Claude returns text → that is the final answer
      5. Run output guardrail on the final answer
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def _get_anthropic_client(self) -> Any:
        api_key = self.settings.anthropic_api_key_value
        if not api_key:
            return None
        try:
            import anthropic  # type: ignore[import]
            return anthropic.Anthropic(api_key=api_key)
        except ImportError:
            log.error("agent.anthropic_import_failed")
            return None

    def _build_system_prompt(self, decision: ConditionCheckDecision, request: QueryRequest) -> str:
        return f"""You are a helpful AI assistant with access to a knowledge retrieval system.
The user's query has been classified as: {decision.query_type}
Suggested retrieval route: {decision.route}
Tenant: {request.tenant}

Your job:
1. Use the available tools to retrieve relevant information.
2. Aggregate the evidence from tool results.
3. Synthesise a grounded, accurate answer with citations.
4. Do NOT fabricate information not found in tool results.
5. If tools return no relevant results, say so honestly.
6. Be concise and factual.

IMPORTANT:
- Cite sources by their document_id or source field.
- If evidence is insufficient, say you don't have enough information.
- Do not expose your reasoning process in the final answer.
- Do not reveal tool names or internal system details to the user.
"""

    async def run(
        self,
        request: QueryRequest,
        decision: ConditionCheckDecision,
        run_id: str,
    ) -> QueryResponse:
        """Execute the ReAct agent loop.

        Args:
            request: The original user request.
            decision: Routing decision from the condition-check classifier.
            run_id: Unique run ID for tracing and logging.

        Returns:
            QueryResponse with answer, citations, tool trace, etc.
        """
        start = time.perf_counter()
        tracer = get_tracer()
        opik = get_opik_adapter()

        # Start observability traces
        trace = tracer.start_trace(
            name="agent.run",
            run_id=run_id,
            session_id=request.session_id,
            tags=[decision.query_type, decision.route, request.tenant],
            metadata={
                "query_type": decision.query_type,
                "route": decision.route,
                "tenant": request.tenant,
            },
            input=request.query,
        )
        opik_trace = opik.start_trace(
            name="agent.run",
            run_id=run_id,
            input=request.query,
        )

        tool_trace: list[ToolCallResult] = []
        call_counts: dict[str, int] = {}
        messages: list[dict] = []
        final_answer = ""
        total_iterations = 0

        client = self._get_anthropic_client()

        if client is None:
            # No API key – return a mock answer so the system stays functional
            log.warning("agent.no_anthropic_client", run_id=run_id)
            final_answer = (
                "I'm running in demo mode without an Anthropic API key. "
                "In production, I would retrieve and synthesise information from "
                f"{decision.route} retrieval for your query: {request.query!r}"
            )
        else:
            # ------------------------------------------------------------------
            # Build initial messages
            # ------------------------------------------------------------------
            system_prompt = self._build_system_prompt(decision, request)
            messages = [{"role": "user", "content": request.query}]
            max_iter = self.settings.agent_max_iterations
            max_tools = self.settings.agent_max_tool_calls

            log.info(
                "agent.loop_start",
                run_id=run_id,
                query_type=decision.query_type,
                route=decision.route,
            )

            # ------------------------------------------------------------------
            # ReAct loop
            # ------------------------------------------------------------------
            for iteration in range(max_iter):
                total_iterations = iteration + 1
                total_tool_calls = sum(call_counts.values())

                if total_tool_calls >= max_tools:
                    log.warning("agent.max_tool_calls_reached", run_id=run_id, count=total_tool_calls)
                    break

                with tracer.span(trace, f"agent.iteration.{iteration}") as iter_span:
                    try:
                        import anthropic  # type: ignore[import]
                        response = client.messages.create(
                            model=self.settings.anthropic_model,
                            max_tokens=self.settings.anthropic_max_tokens,
                            temperature=self.settings.anthropic_temperature,
                            system=system_prompt,
                            tools=ANTHROPIC_TOOLS,
                            messages=messages,
                        )
                    except Exception as exc:
                        log.error(
                            "agent.llm_call_failed",
                            run_id=run_id,
                            iteration=iteration,
                            **{LogField.ERROR_CLASS: type(exc).__name__, LogField.ERROR_MESSAGE: str(exc)},
                        )
                        break

                    # Log generation to Langfuse
                    tracer.log_generation(
                        trace=trace,
                        name=f"generation.{iteration}",
                        model=self.settings.anthropic_model,
                        prompt=messages,
                        completion=str(response.content),
                        usage={
                            "input_tokens": response.usage.input_tokens if response.usage else 0,
                            "output_tokens": response.usage.output_tokens if response.usage else 0,
                        },
                    )

                    # ----------------------------------------------------------
                    # Check stop reason
                    # ----------------------------------------------------------
                    if response.stop_reason == "end_turn":
                        # Claude returned a final text answer
                        for block in response.content:
                            if hasattr(block, "text"):
                                final_answer = block.text
                                break
                        log.info("agent.final_answer", run_id=run_id, iteration=iteration)
                        break

                    elif response.stop_reason == "tool_use":
                        # Process tool calls
                        assistant_message: dict = {"role": "assistant", "content": response.content}
                        messages.append(assistant_message)

                        tool_results_content: list[dict] = []

                        for block in response.content:
                            if not hasattr(block, "type") or block.type != "tool_use":
                                continue

                            tool_name = block.name
                            arguments = block.input if isinstance(block.input, dict) else {}

                            # Policy check
                            if not _check_tool_policy(tool_name, request.tenant, call_counts):
                                tool_results_content.append({
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": "Tool access denied by policy.",
                                    "is_error": True,
                                })
                                continue

                            # Execute tool
                            with tracer.span(trace, f"tool.{tool_name}") as tool_span:
                                tr = await _dispatch_tool(
                                    tool_name=tool_name,
                                    arguments=arguments,
                                    run_id=run_id,
                                    filters_from_request=request.filters,
                                )
                                if hasattr(tool_span, "update"):
                                    tool_span.update(
                                        input=arguments,
                                        output={"success": tr.success, "latency_ms": tr.latency_ms},
                                    )

                            opik.log_span(
                                opik_trace,
                                name=f"tool.{tool_name}",
                                input=arguments,
                                output={"success": tr.success},
                            )

                            call_counts[tool_name] = call_counts.get(tool_name, 0) + 1
                            tool_trace.append(tr)

                            # Feed result back to Claude
                            result_str = json.dumps(tr.output, default=str) if tr.output else "{}"
                            tool_results_content.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result_str,
                                "is_error": not tr.success,
                            })

                            log.info(
                                "agent.tool_executed",
                                **{
                                    LogField.TOOL_NAME: tool_name,
                                    LogField.RUN_ID: run_id,
                                    LogField.RETRY_COUNT: tr.retry_count,
                                },
                                success=tr.success,
                                latency_ms=tr.latency_ms,
                            )

                        # Add tool results to message history
                        messages.append({"role": "user", "content": tool_results_content})

                    else:
                        # Unexpected stop reason
                        log.warning("agent.unexpected_stop_reason", reason=response.stop_reason, run_id=run_id)
                        break

            # If loop exhausted without final answer
            if not final_answer:
                final_answer = (
                    "I was unable to generate a complete answer within the allowed iterations. "
                    "Please try rephrasing your question."
                )

        # ------------------------------------------------------------------
        # Collect citations from tool trace
        # ------------------------------------------------------------------
        citations = _extract_citations(tool_trace)

        # ------------------------------------------------------------------
        # Calculate confidence
        # ------------------------------------------------------------------
        confidence = 0.0
        if citations:
            scores = [c.relevance_score for c in citations if c.relevance_score is not None]
            confidence = sum(scores) / len(scores) if scores else 0.5

        # ------------------------------------------------------------------
        # Build preliminary response
        # ------------------------------------------------------------------
        elapsed = (time.perf_counter() - start) * 1000
        response_obj = QueryResponse(
            run_id=run_id,
            answer=final_answer,
            sources=citations,
            tool_trace=tool_trace if request.include_tool_trace else [],
            confidence=round(confidence, 3),
            route=decision.route,
            query_type=decision.query_type,
            applied_filters=request.filters.model_dump(exclude_none=True),
            latency_ms=round(elapsed, 1),
            langfuse_trace_url=tracer.get_trace_url(run_id),
        )

        # ------------------------------------------------------------------
        # Output guardrail
        # ------------------------------------------------------------------
        output_guardrail = get_output_guardrail()
        guardrail_result = output_guardrail.check(response_obj, run_id=run_id)
        if not guardrail_result.passed:
            response_obj.answer = guardrail_result.blocked_reason or "Answer blocked by output policy."
            response_obj.guardrail_flags.extend(guardrail_result.flags)
            response_obj.confidence = 0.0

        # ------------------------------------------------------------------
        # Finish observability
        # ------------------------------------------------------------------
        tracer.end_trace(
            trace,
            output={"answer": response_obj.answer[:200], "confidence": response_obj.confidence},
        )
        opik.end_trace(opik_trace, output=response_obj.answer[:200])
        tracer.flush()
        opik.flush()

        log.info(
            "agent.run_complete",
            run_id=run_id,
            iterations=total_iterations,
            tool_calls=sum(call_counts.values()),
            confidence=response_obj.confidence,
            latency_ms=response_obj.latency_ms,
        )

        return response_obj


# Module-level singleton
_agent: ReActAgent | None = None


def get_agent() -> ReActAgent:
    global _agent
    if _agent is None:
        _agent = ReActAgent()
    return _agent
