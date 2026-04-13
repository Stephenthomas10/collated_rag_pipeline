"""app/api/demo.py – GET /demo/scenarios and POST /demo/run endpoints."""
from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from app.models.query import QueryRequest, QueryResponse, RetrievalFilter
from app.retrieval.orchestrator import handle_query
from app.specs.loader import get_spec

router = APIRouter(prefix="/demo")


class DemoScenario(BaseModel):
    id: str
    name: str
    description: str
    query: str
    expected_route: str
    expected_query_type: str
    filters: dict[str, Any] = {}
    tags: list[str] = []


class DemoRunRequest(BaseModel):
    scenario_ids: list[str] | None = None  # None means run all
    include_tool_trace: bool = True
    tenant: str = "default"


class DemoRunResult(BaseModel):
    scenario_id: str
    scenario_name: str
    query: str
    expected_route: str
    actual_route: str
    expected_query_type: str
    actual_query_type: str
    answer_preview: str
    confidence: float
    route_matched: bool
    latency_ms: float
    guardrail_flags: list[str] = []


class DemoRunResponse(BaseModel):
    total: int
    passed: int
    failed: int
    results: list[DemoRunResult]
    total_latency_ms: float


@router.get("/scenarios", response_model=list[DemoScenario])
async def get_scenarios() -> list[DemoScenario]:
    """Return all demo scenarios from the spec file."""
    spec = get_spec("demo_scenarios")
    scenarios_raw = spec.get("scenarios", [])
    return [DemoScenario(**s) for s in scenarios_raw]


@router.post("/run", response_model=DemoRunResponse)
async def run_demo(request: DemoRunRequest) -> DemoRunResponse:
    """Execute demo scenarios and return results.

    Runs all scenarios (or a specified subset) sequentially and returns
    a comparison of expected vs. actual routes.
    """
    spec = get_spec("demo_scenarios")
    all_scenarios = spec.get("scenarios", [])

    # Filter to requested scenarios
    if request.scenario_ids:
        scenarios = [s for s in all_scenarios if s["id"] in request.scenario_ids]
    else:
        scenarios = all_scenarios

    results: list[DemoRunResult] = []
    start_all = time.perf_counter()

    for scenario in scenarios:
        raw_filters = scenario.get("filters", {})
        # Build RetrievalFilter from dict, ignoring unknown keys
        filter_fields = {k: v for k, v in raw_filters.items() if k in RetrievalFilter.model_fields}
        filters = RetrievalFilter(**filter_fields)

        query_req = QueryRequest(
            query=scenario["query"],
            filters=filters,
            tenant=request.tenant,
            include_tool_trace=request.include_tool_trace,
        )

        start = time.perf_counter()
        try:
            response: QueryResponse = await handle_query(query_req)
        except Exception as exc:
            response = QueryResponse(
                answer=f"Error: {exc}",
                route="none",
                query_type="insufficient_context",
                confidence=0.0,
            )

        latency = (time.perf_counter() - start) * 1000
        results.append(
            DemoRunResult(
                scenario_id=scenario["id"],
                scenario_name=scenario["name"],
                query=scenario["query"],
                expected_route=scenario["expected_route"],
                actual_route=response.route,
                expected_query_type=scenario["expected_query_type"],
                actual_query_type=response.query_type,
                answer_preview=response.answer[:200],
                confidence=response.confidence,
                route_matched=(response.route == scenario["expected_route"]),
                latency_ms=round(latency, 1),
                guardrail_flags=response.guardrail_flags,
            )
        )

    total_latency = (time.perf_counter() - start_all) * 1000
    passed = sum(1 for r in results if r.route_matched)

    return DemoRunResponse(
        total=len(results),
        passed=passed,
        failed=len(results) - passed,
        results=results,
        total_latency_ms=round(total_latency, 1),
    )
