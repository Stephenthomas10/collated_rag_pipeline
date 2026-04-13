"""app/api/schemas.py – GET /schemas endpoint."""
from __future__ import annotations

from fastapi import APIRouter

from app.models.query import SchemaSummary
from app.tools.schema_introspection import SchemaIntrospectionInput, get_schema_introspection_tool

router = APIRouter()


@router.get("/schemas", response_model=SchemaSummary)
async def get_schemas() -> SchemaSummary:
    """Return schema summaries for all data sources.

    Includes SQL tables, graph node labels/relationship types, and
    vector metadata fields.
    """
    tool = get_schema_introspection_tool()
    inp = SchemaIntrospectionInput(summarise_only=True)
    result = await tool.run(inp)
    if result.schema_summary:
        return result.schema_summary
    return SchemaSummary()
