"""
agent.py — ReAct agent loop.

Flow:
  1. Guardrail step: classify query → RoutingDecision
  2. If REJECT → return rejection message immediately
  3. If DIRECT → answer with LLM, no tools
  4. Otherwise → run tools in order, collect observations
  5. Synthesise final answer with LLM using all observations

The loop is intentionally simple: one pass through the tools, then a
synthesis call. No complex multi-turn loops — keeps debugging easy.

Tracing:
  - @traceable on run_guardrail, _synthesise_answer, run_agent
  - get_llm_client() returns a LangSmith-wrapped Anthropic client so every
    messages.create() call appears as a child 'llm' span automatically
  - Opik traces remain unchanged alongside LangSmith
"""

from __future__ import annotations

import json

from langsmith import traceable

from app.config import settings
from app.logger import get_logger
from app.observability import get_llm_client  # wrapped client for LangSmith
from app.prompts import (
    GUARDRAIL_PROMPT,
    REACT_SYSTEM_PROMPT,
    REACT_USER_TEMPLATE,
    ROUTING_EXAMPLES,
)
from app.schemas import (
    AgentState,
    AgentStep,
    GraphToolInput,
    GuardrailResult,
    QueryRequest,
    RoutingDecision,
    SQLToolInput,
    VectorToolInput,
)
from app.tools.graph_tool import run_graph_tool
from app.tools.sql_tool import run_sql_tool
from app.tools.vector_tool import run_vector_tool

log = get_logger(__name__)


# ── Mock-mode helpers (no Anthropic calls) ────────────────────────────────────

def _is_mock_mode() -> bool:
    return settings.llm_mode == "mock"


def mock_guardrail(query: str) -> GuardrailResult:
    """Deterministic keyword-based routing — no LLM required."""
    q = query.lower()
    if any(k in q for k in ["delete", "drop", "private salary"]):
        return GuardrailResult(decision=RoutingDecision.REJECT, reason="Blocked keyword detected.")
    if "incident" in q and any(k in q for k in ["owns", "team owns"]):
        return GuardrailResult(decision=RoutingDecision.MULTI, reason="Incident + ownership query.", tools_needed=["sql", "graph"])
    if any(k in q for k in ["who owns", "owner", "team owns"]):
        return GuardrailResult(decision=RoutingDecision.GRAPH, reason="Ownership/relationship query.")
    if any(k in q for k in ["policy", "handbook", "docs", "remote work", "mention"]):
        return GuardrailResult(decision=RoutingDecision.VECTOR, reason="Semantic/document query.")
    if any(k in q for k in ["count", "how many", "open incidents", "incident"]):
        return GuardrailResult(decision=RoutingDecision.SQL, reason="Structured data query.")
    return GuardrailResult(decision=RoutingDecision.DIRECT, reason="Simple/direct query.")


def mock_synthesise_answer(state: AgentState) -> str:
    """Build a readable answer from tool observations without any LLM."""
    if not state.steps:
        return "No tool results to synthesise."
    return "\n\n".join(
        f"[{step.tool_name}] {step.observation}"
        for step in state.steps
        if step.tool_name
    )


# ── Step 1: Guardrail / classifier ────────────────────────────────────────────

@traceable(name="guardrail", run_type="chain", tags=["guardrail", "routing"])
def run_guardrail(query: str) -> GuardrailResult:
    """
    Call the LLM to classify the query and decide which tool(s) to use.

    Returns a GuardrailResult. On parse failure, defaults to REJECT so the
    agent never proceeds with an ambiguous routing decision.

    Decorated with @traceable so it appears as a named child span in LangSmith.
    The LLM call inside is a further nested 'llm' span via the wrapped client.
    LangSmith serialises the Pydantic model automatically.
    """
    if _is_mock_mode():
        return mock_guardrail(query)
    log.info("Guardrail: classifying query")
    prompt = GUARDRAIL_PROMPT.format(examples=ROUTING_EXAMPLES, query=query)
    client = get_llm_client()
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",  # fast, cheap classifier
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = msg.content[0].text.strip()
    log.info("Guardrail raw response: %s", raw)

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:-1])

    try:
        data = json.loads(raw)
        result = GuardrailResult(**data)
        log.info("Guardrail decision: %s (%s)", result.decision, result.reason)
        return result
    except Exception as exc:
        log.error("Guardrail parse error: %s — raw: %s", exc, raw)
        return GuardrailResult(
            decision=RoutingDecision.REJECT,
            reason="Could not parse routing decision; defaulting to reject.",
        )


# ── Step 2: Tool dispatcher ───────────────────────────────────────────────────

def _run_tool(tool_name: str, query: str, filters: dict) -> str:
    """Dispatch a single tool call and return a string observation."""
    if tool_name == "sql":
        result = run_sql_tool(SQLToolInput(query=query, filters=filters))
    elif tool_name == "vector":
        result = run_vector_tool(VectorToolInput(query=query, filters=filters))
    elif tool_name == "graph":
        result = run_graph_tool(GraphToolInput(question=query))
    else:
        return f"Unknown tool: {tool_name}"

    if result.success:
        return json.dumps(result.data, default=str)
    else:
        return f"Tool error: {result.error}"


# ── Step 3: Synthesis ─────────────────────────────────────────────────────────

@traceable(name="synthesise_answer", run_type="chain", tags=["synthesis"])
def _synthesise_answer(state: AgentState) -> str:
    """
    Ask the LLM to produce a final answer from all tool observations.

    Tagged with run_type="chain" so LangSmith groups it with the agent flow
    rather than treating it as a standalone LLM call.
    """
    if _is_mock_mode():
        return mock_synthesise_answer(state)
    tool_results_text = "\n\n".join(
        f"[{step.tool_name} observation]\n{step.observation}"
        for step in state.steps
        if step.tool_name
    )
    user_msg = REACT_USER_TEMPLATE.format(
        query=state.query,
        routing=state.guardrail.decision if state.guardrail else "unknown",
        tools_needed=", ".join(state.guardrail.tools_needed) if state.guardrail else "",
        tool_results=tool_results_text or "No tool results.",
    )
    client = get_llm_client()
    msg = client.messages.create(
        model="claude-sonnet-4-6",  # smarter model for final synthesis
        max_tokens=512,
        system=REACT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    return msg.content[0].text.strip()


# ── Main agent entry point ────────────────────────────────────────────────────

@traceable(
    name="agent_run",
    run_type="chain",
    tags=["agent", "react"],
)
def run_agent(request: QueryRequest) -> AgentState:
    """
    Execute the full ReAct agent for a user query.

    Returns an AgentState with steps and final_answer populated.

    LangSmith trace structure (when LANGSMITH_TRACING=true):
      agent_run                    ← this function
        guardrail                  ← routing decision + LLM call
          claude-haiku (llm)
        sql_tool / vector_tool / graph_tool   ← tool execution(s)
          claude-haiku (llm)       ← only for SQL/graph translation
        synthesise_answer          ← final answer generation
          claude-sonnet (llm)

    Metadata added to the root trace:
      - routing: decision chosen by guardrail
      - tools_used: list of tools invoked
      - filters: retrieval filters from request
      - source: "api" or "cli"
    """
    # Optional Opik trace (unchanged — coexists with LangSmith)
    try:
        import opik
        trace_ctx = opik.trace(name="agent_run", input={"query": request.query})
    except Exception:
        trace_ctx = None

    state = AgentState(query=request.query)

    try:
        # ── 1. Guardrail ──────────────────────────────────────────────────────
        guardrail = run_guardrail(request.query)
        state.guardrail = guardrail

        # Attach routing metadata to the LangSmith run tree
        _update_run_metadata(
            routing=guardrail.decision.value,
            filters=request.filters,
            tools_needed=guardrail.tools_needed,
        )

        if guardrail.decision == RoutingDecision.REJECT:
            state.final_answer = (
                "I can't help with that request. "
                f"Reason: {guardrail.reason}"
            )
            log.info("Query rejected by guardrail: %s", guardrail.reason)
            return state

        if guardrail.decision == RoutingDecision.DIRECT:
            # Answer directly without any tool
            if _is_mock_mode():
                state.final_answer = f"(mock direct) {request.query}"
            else:
                client = get_llm_client()
                msg = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=256,
                    messages=[{"role": "user", "content": request.query}],
                )
                state.final_answer = msg.content[0].text.strip()
            log.info("Direct answer produced (no tools).")
            return state

        # ── 2. Determine tool order ───────────────────────────────────────────
        if guardrail.decision == RoutingDecision.MULTI:
            tool_order = guardrail.tools_needed or ["sql", "vector"]
        else:
            tool_order = [guardrail.decision.value]

        # ── 3. Run each tool ──────────────────────────────────────────────────
        for tool_name in tool_order:
            thought = f"I will use the {tool_name} tool to answer: {request.query}"
            log.info("ReAct step — tool: %s", tool_name)

            observation = _run_tool(tool_name, request.query, request.filters)

            step = AgentStep(
                thought=thought,
                tool_name=tool_name,
                tool_input={"query": request.query, "filters": request.filters},
                observation=observation,
            )
            state.steps.append(step)

        # ── 4. Synthesise final answer ────────────────────────────────────────
        state.final_answer = _synthesise_answer(state)
        log.info("Agent completed. Answer: %s", state.final_answer[:120])

    except Exception as exc:
        log.error("Agent error: %s", exc, exc_info=True)
        state.error = str(exc)
        state.final_answer = "An internal error occurred. Please try again."

    finally:
        if trace_ctx:
            try:
                trace_ctx.update(output={"answer": state.final_answer})
                trace_ctx.end()
            except Exception:
                pass

    return state


def _update_run_metadata(**metadata: object) -> None:
    """
    Attach key/value metadata to the current LangSmith run tree.
    Safe no-op when LangSmith is not configured.
    """
    if not settings.langsmith_tracing:
        return
    try:
        from langsmith import get_current_run_tree
        run = get_current_run_tree()
        if run:
            run.add_metadata(metadata)
    except Exception:
        pass  # never block agent execution for tracing failures
