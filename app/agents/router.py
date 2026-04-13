"""
app/agents/router.py
---------------------
Condition-check query classifier / router.

This module runs BEFORE the agent loop. It classifies the user query
into a structured routing decision (ConditionCheckDecision) that tells
the agent which retrieval route to take.

Two-phase classification:
  1. Fast keyword heuristics (no LLM call, < 1ms)
     - Checks routing_spec.yaml keyword_hints
     - Can catch obvious patterns (count queries → sql, relationships → graph)
  2. LLM-based classification (Claude, few-shot prompted)
     - Only runs when heuristics are inconclusive
     - Uses condition_check_fewshot.md prompt template
     - Returns structured JSON that is parsed into ConditionCheckDecision

Design note:
  The LLM classifier uses a SEPARATE low-temperature call with a small
  max_tokens budget (512 tokens). It does not share context with the
  main agent loop. This isolation ensures the classifier is fast and
  its outputs are deterministic.
"""
from __future__ import annotations

import json
import re
import time

import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings
from app.core.logging import LogField
from app.models.query import ConditionCheckDecision, QueryRequest, QueryType, RetrievalRoute
from app.specs.loader import get_spec, load_prompt_template

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Fast keyword heuristics
# ---------------------------------------------------------------------------
def _keyword_hint_check(query: str, keyword_hints: dict[str, list[str]]) -> str | None:
    """Return the suggested route if a keyword hint matches. O(n) scan."""
    query_lower = query.lower()
    for route, keywords in keyword_hints.items():
        for kw in keywords:
            if kw.lower() in query_lower:
                return route
    return None


def _is_too_short(query: str, min_len: int = 3) -> bool:
    return len(query.replace(" ", "")) < min_len


# ---------------------------------------------------------------------------
# LLM-based classifier
# ---------------------------------------------------------------------------
def _build_classifier_prompt(query: str, few_shot_template: str) -> list[dict]:
    """Build the messages array for the Claude classifier call."""
    system_prompt = (
        "You are a query routing classifier. "
        "Return ONLY a valid JSON object following the schema in the examples. "
        "Do not include any prose, markdown fences, or explanation."
    )

    user_content = f"{few_shot_template}\n\n---\n\n**Query to classify:** {query!r}\n\nJSON:"

    return [
        {"role": "user", "content": user_content},
    ], system_prompt


def _parse_classifier_response(text: str) -> dict | None:
    """Extract and parse JSON from the LLM response."""
    # Strip markdown fences if present
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    # Find the first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


@retry(
    retry_if_exception_type(Exception),
    stop=stop_after_attempt(2),
    wait=wait_exponential(min=1, max=5),
    reraise=True,
)
def _call_llm_classifier(query: str, max_tokens: int = 512) -> dict | None:
    """Call Claude to classify the query. Returns raw parsed dict."""
    settings = get_settings()
    api_key = settings.anthropic_api_key_value
    if not api_key:
        log.warning("router.no_anthropic_key", hint="Set ANTHROPIC_API_KEY for LLM classification")
        return None

    try:
        import anthropic  # type: ignore[import]
        client = anthropic.Anthropic(api_key=api_key)
        few_shot = load_prompt_template("condition_check_fewshot.md")
        messages, system_prompt = _build_classifier_prompt(query, few_shot)

        response = client.messages.create(
            model=settings.anthropic_model,
            max_tokens=max_tokens,
            temperature=0.0,  # deterministic classification
            system=system_prompt,
            messages=messages,
        )
        raw_text = response.content[0].text if response.content else ""
        return _parse_classifier_response(raw_text)

    except Exception as exc:
        log.error("router.llm_classifier_failed", error=str(exc))
        raise


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class ConditionCheckRouter:
    """Two-phase query classifier that returns a routing decision.

    Phase 1: keyword heuristics (instant)
    Phase 2: LLM classification (only if heuristics are inconclusive)
    """

    def classify(self, request: QueryRequest) -> ConditionCheckDecision:
        """Classify a query and return a routing decision.

        Args:
            request: The incoming QueryRequest (query already sanitised by input guardrail).

        Returns:
            ConditionCheckDecision with query_type, route, confidence, etc.
        """
        start = time.perf_counter()
        query = request.query
        routing_spec = get_spec("routing_spec").get("routing", {})
        keyword_hints = routing_spec.get("keyword_hints", {})
        confidence_threshold = routing_spec.get("confidence_threshold", 0.70)
        max_tokens = routing_spec.get("classifier_max_tokens", 512)

        log.info(
            "router.classify_start",
            **{LogField.RUN_ID: request.trace_id, LogField.QUERY_TYPE: "unknown"},
            query_preview=query[:60],
        )

        # ------------------------------------------------------------------
        # Guard: too short
        # ------------------------------------------------------------------
        if _is_too_short(query):
            return self._decision(
                query_type="insufficient_context",
                route="none",
                confidence=0.99,
                reasoning="Query is too short to determine intent.",
                requires_clarification=False,
            )

        # ------------------------------------------------------------------
        # Phase 1: Fast keyword heuristics
        # ------------------------------------------------------------------
        hint_route = _keyword_hint_check(query, keyword_hints)

        # ------------------------------------------------------------------
        # Phase 2: LLM classification
        # ------------------------------------------------------------------
        llm_result: dict | None = None
        try:
            llm_result = _call_llm_classifier(query, max_tokens=max_tokens)
        except Exception as exc:
            log.warning("router.llm_failed_fallback", error=str(exc))

        # Parse LLM result
        if llm_result:
            try:
                decision = ConditionCheckDecision(**llm_result)
                # If LLM confidence is below threshold, use heuristic or fallback
                if decision.confidence < confidence_threshold:
                    if hint_route:
                        decision = self._override_route(decision, hint_route)
                    else:
                        decision = self._decision(
                            query_type="hybrid",
                            route=routing_spec.get("fallback_route", "vector"),
                            confidence=confidence_threshold,
                            reasoning="Low confidence; using fallback route.",
                        )
                elapsed = (time.perf_counter() - start) * 1000
                log.info(
                    "router.classify_ok",
                    **{
                        LogField.RUN_ID: request.trace_id,
                        LogField.QUERY_TYPE: decision.query_type,
                    },
                    route=decision.route,
                    confidence=decision.confidence,
                    latency_ms=elapsed,
                )
                return decision
            except Exception as exc:
                log.warning("router.decision_parse_failed", error=str(exc))

        # ------------------------------------------------------------------
        # Fallback: use keyword hint or default
        # ------------------------------------------------------------------
        fallback_route = hint_route or routing_spec.get("fallback_route", "vector")
        type_to_route = routing_spec.get("type_to_route", {})
        # Reverse lookup: route → query_type
        route_to_type = {v: k for k, v in type_to_route.items()}
        fallback_type = route_to_type.get(fallback_route, "semantic_retrieval")

        elapsed = (time.perf_counter() - start) * 1000
        log.warning(
            "router.classify_fallback",
            **{LogField.RUN_ID: request.trace_id},
            route=fallback_route,
            latency_ms=elapsed,
        )
        return self._decision(
            query_type=fallback_type,  # type: ignore[arg-type]
            route=fallback_route,  # type: ignore[arg-type]
            confidence=confidence_threshold,
            reasoning="LLM unavailable; using keyword heuristic or default fallback.",
        )

    def _decision(
        self,
        query_type: QueryType,
        route: RetrievalRoute,
        confidence: float,
        reasoning: str,
        requires_clarification: bool = False,
        is_unsafe: bool = False,
        clarification_hint: str | None = None,
    ) -> ConditionCheckDecision:
        return ConditionCheckDecision(
            query_type=query_type,
            route=route,
            confidence=confidence,
            reasoning=reasoning,
            requires_clarification=requires_clarification,
            is_unsafe=is_unsafe,
            clarification_hint=clarification_hint,
        )

    def _override_route(
        self, decision: ConditionCheckDecision, hint_route: str
    ) -> ConditionCheckDecision:
        """Apply a keyword hint route override to a low-confidence LLM decision."""
        routing_spec = get_spec("routing_spec").get("routing", {})
        type_to_route = routing_spec.get("type_to_route", {})
        route_to_type = {v: k for k, v in type_to_route.items()}
        new_type = route_to_type.get(hint_route, decision.query_type)
        return ConditionCheckDecision(
            query_type=new_type,  # type: ignore[arg-type]
            route=hint_route,  # type: ignore[arg-type]
            confidence=max(decision.confidence, 0.70),
            reasoning=f"Keyword hint overrode low-confidence LLM result. Original: {decision.reasoning}",
            requires_clarification=decision.requires_clarification,
            is_unsafe=decision.is_unsafe,
        )


# Module-level singleton
_router: ConditionCheckRouter | None = None


def get_router() -> ConditionCheckRouter:
    global _router
    if _router is None:
        _router = ConditionCheckRouter()
    return _router
