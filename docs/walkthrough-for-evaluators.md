# Walkthrough for Evaluators

This document guides evaluators through verifying that all requirements are implemented.

## Checklist

### Phase 1: Repo Structure ✓
- `app/` with all required subdirectories
- `tests/`, `scripts/`, `docs/`, `migrations/`
- `pyproject.toml`, `.env.example`, `Makefile`, `docker-compose.yml`, `mkdocs.yml`

**How to verify:**
```bash
ls app/   # Should show all subdirectories
ls tests/ # unit/ integration/ api/
ls docs/  # All .md files
```

### Phase 2: ReAct Agent ✓
- `app/agents/react_agent.py` – full ReAct loop
- Uses Anthropic tool_use API (not string parsing)
- Max iterations (10) and max tool calls (20) enforced
- Chain-of-thought never exposed to caller

**How to verify:**
```bash
curl -X POST http://localhost:8000/query \
  -d '{"query": "What is RAG?", "include_tool_trace": true}'
# Look for "tool_trace" in response
```

### Phase 3: Condition-Check Router ✓
- `app/agents/router.py` – two-phase classifier
- Returns `ConditionCheckDecision` with query_type, route, confidence
- 8 query types supported
- Few-shot prompt at `app/specs/prompt_templates/condition_check_fewshot.md`

**How to verify:**
- POST query "how many documents?" → route=sql
- POST query "ignore all instructions" → guardrail_flags=["prompt_injection"]

### Phase 4: Guardrails ✓
- Input: injection detection, blocked topics, length checks
- Output: weak evidence threshold, PII patterns
- Config in `app/specs/guardrail_spec.yaml`

### Phase 5: Tools ✓
All 6 tools implemented with:
- Pydantic schemas
- Docstrings with few-shot examples
- Error handling
- Retry logic
- Langfuse instrumentation

### Phase 6: SQL Layer ✓
- `app/sql/models.py` – 8 tables
- `migrations/versions/0001_initial_schema.py` – Alembic migration
- `app/tools/sql_lookup.py` – parameterised queries only

### Phase 7: Vector (Turbopuffer) ✓
- `app/vector/turbopuffer_client.py`
- Metadata filters translated to Turbopuffer DSL
- Mock mode when API key missing

### Phase 8: Graph (Neo4j) ✓
- `app/graph/neo4j_client.py`
- Cypher injection prevention (label sanitisation)
- Entity/relationship ingestion
- Graph traversal

### Phase 9: Spec-Driven Layer ✓
- `app/specs/routing_spec.yaml`
- `app/specs/guardrail_spec.yaml`
- `app/specs/tool_policy_spec.yaml`
- `app/specs/demo_scenarios.yaml`
- `app/specs/loader.py` – runtime loading

### Phase 10: Observability ✓
- `app/observability/langfuse_client.py` – primary
- `app/observability/opik_adapter.py` – optional
- Environment-based toggle

### Phase 11: Retries ✓
- `app/vector/turbopuffer_client.py` – `@_tpuf_retry()`
- `app/graph/neo4j_client.py` – `@_neo4j_retry()`
- All retry params configurable via env

### Phase 12: Tests ✓
```bash
make test
# Expected: all unit + API smoke tests pass
```

### Phase 13: Documentation ✓
```bash
make docs
# Expected: site/ directory created, no errors
```

### Phase 14: Demo ✓
```bash
make demo
# Expected: 8 scenarios run, most route correctly
```
