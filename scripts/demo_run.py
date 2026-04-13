"""
scripts/demo_run.py
--------------------
CLI demo runner. Executes all demo scenarios and prints a report.

Usage:
    python -m scripts.demo_run
    python -m scripts.demo_run --scenario vector_only
    python -m scripts.demo_run --tenant demo
"""
from __future__ import annotations

import asyncio
import sys

from rich.console import Console
from rich.table import Table

console = Console()


async def run_demo(scenario_ids: list[str] | None = None, tenant: str = "default") -> int:
    from app.core.logging import configure_logging
    configure_logging()

    from app.api.demo import DemoRunRequest, run_demo as api_run_demo

    req = DemoRunRequest(
        scenario_ids=scenario_ids,
        include_tool_trace=False,
        tenant=tenant,
    )
    result = await api_run_demo(req)

    table = Table(title=f"Demo Run Results (tenant={tenant})", show_header=True)
    table.add_column("Scenario", style="bold")
    table.add_column("Query", max_width=40)
    table.add_column("Expected Route")
    table.add_column("Actual Route")
    table.add_column("Match")
    table.add_column("Confidence")
    table.add_column("Latency (ms)")

    for r in result.results:
        match_icon = "[green]✓[/green]" if r.route_matched else "[red]✗[/red]"
        table.add_row(
            r.scenario_name,
            r.query[:38] + "..." if len(r.query) > 38 else r.query,
            r.expected_route,
            r.actual_route,
            match_icon,
            f"{r.confidence:.2f}",
            f"{r.latency_ms:.0f}",
        )

    console.print(table)
    console.print(f"\nTotal: {result.total} | Passed: {result.passed} | Failed: {result.failed}")
    console.print(f"Total latency: {result.total_latency_ms:.0f} ms\n")

    return 0 if result.failed == 0 else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run demo scenarios")
    parser.add_argument("--scenario", nargs="*", help="Scenario IDs to run (default: all)")
    parser.add_argument("--tenant", default="default")
    args = parser.parse_args()

    exit_code = asyncio.run(run_demo(scenario_ids=args.scenario, tenant=args.tenant))
    sys.exit(exit_code)
