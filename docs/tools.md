# Tools

All tools follow the same contract: `async run(input, run_id) → output`.

Each tool has:
- Pydantic input/output schemas
- Few-shot examples in docstring and prompt templates
- Internal retry via tenacity
- Structured logging
- Langfuse span instrumentation

## Available Tools

### `sql_lookup_tool`
**Use when:** The query needs structured data counts, lists, or metadata lookups.

Supports intents: `count_documents`, `list_documents`, `find_document`, `count_chunks`, `list_agent_runs`, `guardrail_summary`, `list_entities`, `count_entities`

```json
{"query_intent": "count_documents", "tenant": "default"}
```

### `vector_search_tool`
**Use when:** The query needs semantic similarity search.

```json
{"query": "best practices for API security", "filters": {"top_k": 5}}
```

### `graph_search_tool`
**Use when:** The query asks about entity relationships.

```json
{"traversal_mode": "search", "search_text": "Acme Corporation"}
```

### `hybrid_retrieval_tool`
**Use when:** The query needs multiple data sources simultaneously.

```json
{"query": "climate change organisations", "sources": ["vector", "graph"]}
```

### `schema_introspection_tool`
**Use when:** The query asks about available data schemas.

```json
{"include_sql": true, "include_graph": true, "include_vector": true}
```

### `healthcheck_tool`
**Use when:** Need to verify service connectivity.

```json
{"services": ["postgres", "neo4j", "turbopuffer"]}
```

## Tool Policy

Tools are controlled by `app/specs/tool_policy_spec.yaml`:
- `enabled` – disable a tool globally
- `max_calls_per_run` – rate limiting per agent run
- `allowed_tenants` – tenant allowlist

## Adding a New Tool

1. Create `app/tools/my_tool.py` with `MyToolInput`, `MyToolOutput`, `MyTool` classes
2. Add to `ANTHROPIC_TOOLS` in `app/agents/react_agent.py`
3. Add dispatch case in `_dispatch_tool()`
4. Add to `TOOL_REGISTRY` in `schema_introspection.py`
5. Add policy entry in `tool_policy_spec.yaml`
6. Write unit tests in `tests/unit/tools/`
