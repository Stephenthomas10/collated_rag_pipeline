"""
scripts/generate_schema_docs.py
---------------------------------
Generate schema documentation artifacts.

Outputs:
  - docs/generated/sql_schema.md
  - docs/generated/tool_schemas.md
  - docs/generated/graph_schema.md
  - docs/generated/vector_schema.md
  - app/schemas/generated/openapi.json

Usage:
    python -m scripts.generate_schema_docs
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from rich.console import Console

console = Console()
DOCS_GENERATED = Path("docs/generated")
APP_SCHEMAS = Path("app/schemas/generated")


async def generate_sql_schema() -> None:
    from app.tools.schema_introspection import SchemaIntrospectionInput, get_schema_introspection_tool

    tool = get_schema_introspection_tool()
    result = await tool.run(SchemaIntrospectionInput(include_graph=False, include_vector=False, include_tools=False))

    lines = ["# SQL Schema\n\n_Auto-generated. Do not edit manually._\n\n"]
    if result.schema_summary:
        for table in result.schema_summary.sql_tables:
            lines.append(f"## `{table}`\n\n")
        if result.details.get("sql_columns"):
            for table, cols in result.details["sql_columns"].items():
                lines.append(f"## `{table}`\n\n| Column | Type | Nullable |\n|--------|------|----------|\n")
                for col in cols:
                    lines.append(f"| {col['column']} | {col['type']} | {col['nullable']} |\n")
                lines.append("\n")
    else:
        lines.append("_Schema unavailable (database not connected)._\n")

    out = DOCS_GENERATED / "sql_schema.md"
    out.write_text("".join(lines), encoding="utf-8")
    console.print(f"[green]✓[/green] SQL schema → {out}")


async def generate_tool_schemas() -> None:
    from app.tools.schema_introspection import TOOL_REGISTRY

    lines = ["# Tool Schemas\n\n_Auto-generated. Do not edit manually._\n\n"]
    for name, info in TOOL_REGISTRY.items():
        lines.append(f"## `{name}`\n\n")
        lines.append(f"**Description:** {info['description']}\n\n")
        lines.append(f"**Use when:** {info['use_when']}\n\n")
        lines.append(f"**Input schema:** `{info['input_schema']}`\n\n")
        lines.append("---\n\n")

    out = DOCS_GENERATED / "tool_schemas.md"
    out.write_text("".join(lines), encoding="utf-8")
    console.print(f"[green]✓[/green] Tool schemas → {out}")


async def generate_graph_schema() -> None:
    from app.graph.neo4j_client import get_neo4j_client

    neo = get_neo4j_client()
    schema = neo.get_schema_summary()

    lines = ["# Graph Schema (Neo4j)\n\n_Auto-generated. Do not edit manually._\n\n"]
    if "error" not in schema:
        lines.append("## Node Labels\n\n")
        for label in schema.get("node_labels", []):
            lines.append(f"- `{label}`\n")
        lines.append("\n## Relationship Types\n\n")
        for rel in schema.get("relationship_types", []):
            lines.append(f"- `{rel}`\n")
        lines.append("\n## Property Keys\n\n")
        for key in schema.get("property_keys", []):
            lines.append(f"- `{key}`\n")
    else:
        lines.append(f"_Schema unavailable: {schema['error']}_\n")

    out = DOCS_GENERATED / "graph_schema.md"
    out.write_text("".join(lines), encoding="utf-8")
    console.print(f"[green]✓[/green] Graph schema → {out}")


async def generate_vector_schema() -> None:
    lines = [
        "# Vector Metadata Schema (Turbopuffer)\n\n_Auto-generated._\n\n",
        "## Namespace\n\nConfigured via `TURBOPUFFER_NAMESPACE` env var.\n\n",
        "## Metadata Attributes\n\n",
        "| Field | Type | Description |\n|-------|------|-------------|\n",
        "| `id` | string | Chunk UUID |\n",
        "| `document_id` | string | Parent document UUID |\n",
        "| `source` | string | Source URL or system name |\n",
        "| `document_type` | string | pdf, article, report, etc. |\n",
        "| `author` | string | Document author |\n",
        "| `tenant` | string | Tenant namespace |\n",
        "| `status` | string | active, archived, draft |\n",
        "| `tags` | list[string] | User-defined tags |\n",
        "| `created_at` | ISO datetime | Ingestion timestamp |\n",
        "| `content` | string | Chunk text (truncated to 500 chars) |\n",
    ]

    out = DOCS_GENERATED / "vector_schema.md"
    out.write_text("".join(lines), encoding="utf-8")
    console.print(f"[green]✓[/green] Vector schema → {out}")


async def generate_openapi() -> None:
    from app.main import app

    openapi = app.openapi()
    out = APP_SCHEMAS / "openapi.json"
    out.write_text(json.dumps(openapi, indent=2), encoding="utf-8")

    # Also write to docs/generated/
    (DOCS_GENERATED / "openapi.json").write_text(json.dumps(openapi, indent=2), encoding="utf-8")
    console.print(f"[green]✓[/green] OpenAPI spec → {out}")


async def main() -> None:
    from app.core.logging import configure_logging
    configure_logging()

    DOCS_GENERATED.mkdir(parents=True, exist_ok=True)
    APP_SCHEMAS.mkdir(parents=True, exist_ok=True)

    console.print("\n[bold blue]Generating schema documentation...[/bold blue]\n")

    await generate_tool_schemas()
    await generate_vector_schema()
    await generate_openapi()

    # These may fail if DBs are not connected (acceptable in CI)
    try:
        await generate_sql_schema()
    except Exception as exc:
        console.print(f"[yellow]⚠[/yellow] SQL schema skipped: {exc}")

    try:
        await generate_graph_schema()
    except Exception as exc:
        console.print(f"[yellow]⚠[/yellow] Graph schema skipped: {exc}")

    console.print("\n[bold green]Done![/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
