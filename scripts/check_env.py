"""
scripts/check_env.py
---------------------
Validate environment configuration before running the application.

Usage:
    python -m scripts.check_env
"""
from __future__ import annotations

import sys

from rich.console import Console
from rich.table import Table

console = Console()


def check_env() -> int:
    """Check all required and optional environment variables."""
    checks = [
        # (env_var, required, description)
        ("ANTHROPIC_API_KEY", True, "Claude LLM – agent loop and classifier"),
        ("DATABASE_URL", True, "PostgreSQL – metadata and audit logs"),
        ("NEO4J_URI", True, "Neo4j – graph DB URI"),
        ("NEO4J_PASSWORD", True, "Neo4j – graph DB password"),
        ("TURBOPUFFER_API_KEY", True, "Turbopuffer – vector DB"),
        ("LANGFUSE_PUBLIC_KEY", True, "Langfuse – primary observability"),
        ("LANGFUSE_SECRET_KEY", True, "Langfuse – primary observability"),
        ("OPIK_API_KEY", False, "Opik – optional secondary observability"),
    ]

    import os
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    table = Table(title="Environment Check", show_header=True)
    table.add_column("Variable", style="bold")
    table.add_column("Required")
    table.add_column("Status")
    table.add_column("Description")

    errors = 0
    for var, required, desc in checks:
        value = os.environ.get(var, "")
        has_value = bool(value and value not in ("your-turbopuffer-api-key", "sk-ant-...", "pk-lf-...", "sk-lf-..."))
        if has_value:
            status = "[green]✓ set[/green]"
        elif required:
            status = "[red]✗ MISSING[/red]"
            errors += 1
        else:
            status = "[yellow]- not set (optional)[/yellow]"
        table.add_row(var, "yes" if required else "no", status, desc)

    console.print(table)

    if errors:
        console.print(f"\n[red]✗ {errors} required variable(s) missing. Copy .env.example to .env and fill in values.[/red]")
        return 1
    else:
        console.print("\n[green]✓ All required variables are set.[/green]")
        return 0


if __name__ == "__main__":
    sys.exit(check_env())
