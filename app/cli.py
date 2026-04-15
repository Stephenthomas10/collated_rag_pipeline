"""
cli.py — interactive CLI demo for the Agentic RAG system.

Usage:
  python -m app.cli
  python -m app.cli --query "Who owns the payroll service?"

The CLI runs the same agent as the API endpoint, making it easy
to demo and debug without starting the web server.
"""

import argparse
import json
import sys

import app.observability  # noqa: F401 — side-effect: configures LangSmith env vars
from app.agent import run_agent
from app.config import settings
from app.logger import get_logger
from app.schemas import QueryRequest

log = get_logger(__name__)

SAMPLE_QUERIES = [
    "Who owns the payroll service?",
    "Show HR policies related to remote work",
    "How many open incidents are assigned to the platform team?",
    "What docs mention VPN issues for engineering?",
    "Which team handles incident INC-102?",
]


def print_banner() -> None:
    print("\n" + "=" * 60)
    print("  Agentic RAG Demo — ReAct Agent")
    print("  SQL + Vector + Graph retrieval")
    print("=" * 60)
    print(f"  Mock vector : {settings.mock_vector}")
    print(f"  Mock graph  : {settings.mock_graph}")
    print(f"  SQLite path : {settings.sqlite_path}")
    print("=" * 60 + "\n")


def run_query(query: str, filters: dict | None = None) -> None:
    """Run a single query and pretty-print the result."""
    filters = filters or {}
    print(f"\n>> Query: {query}")
    if filters:
        print(f"   Filters: {filters}")
    print("-" * 50)

    request = QueryRequest(query=query, filters=filters)
    # Pass source="cli" as LangSmith metadata so traces are distinguishable
    state = run_agent(
        request,
        langsmith_extra={
            "metadata": {"source": "cli", "filters": json.dumps(filters)},
            "tags": ["cli"],
        },
    )

    if state.guardrail:
        print(f"Routing   : {state.guardrail.decision.value}")
        print(f"Reason    : {state.guardrail.reason}")

    for i, step in enumerate(state.steps, 1):
        print(f"\nStep {i} [{step.tool_name}]")
        print(f"  Thought     : {step.thought}")
        # Truncate long observations for readability
        obs = step.observation
        if len(obs) > 300:
            obs = obs[:300] + "…"
        print(f"  Observation : {obs}")

    print(f"\nAnswer: {state.final_answer}")
    if state.error:
        print(f"Error : {state.error}")


def interactive_loop() -> None:
    """REPL-style interactive mode."""
    print_banner()
    print("Sample queries:")
    for i, q in enumerate(SAMPLE_QUERIES, 1):
        print(f"  {i}. {q}")
    print("\nType a question, a number (1-5) to pick a sample, or 'quit' to exit.\n")

    while True:
        try:
            raw = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue
        if raw.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        if raw.isdigit() and 1 <= int(raw) <= len(SAMPLE_QUERIES):
            raw = SAMPLE_QUERIES[int(raw) - 1]

        run_query(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Demo CLI")
    parser.add_argument("--query", "-q", help="Single query to run (non-interactive)")
    parser.add_argument(
        "--filters", "-f", help='JSON filters, e.g. \'{"department": "hr"}\'', default="{}"
    )
    args = parser.parse_args()

    if args.query:
        try:
            filters = json.loads(args.filters)
        except json.JSONDecodeError:
            print(f"Invalid JSON filters: {args.filters}", file=sys.stderr)
            sys.exit(1)
        run_query(args.query, filters)
    else:
        interactive_loop()


if __name__ == "__main__":
    main()
