# TODO – Implementation Phases

## Phase 1: Repo Scaffold ✅ COMPLETE
- [x] Directory structure
- [x] pyproject.toml with all dependencies
- [x] .env.example
- [x] app/core/config.py (Pydantic Settings v2)
- [x] app/core/logging.py (structlog JSON)
- [x] app/models/query.py (all Pydantic models)
- [x] app/main.py (FastAPI app factory + lifespan)
- [x] All __init__.py files
- [x] README.md skeleton
- [x] mkdocs.yml
- [x] Makefile
- [x] docker-compose.yml + Dockerfile
- [x] .gitignore
- [x] .pre-commit-config.yaml

## Phase 2: SQL Layer ✅ COMPLETE
- [x] app/sql/db.py (async engine, session factory)
- [x] app/sql/models.py (8 tables: documents, chunks, entities, relationships, query_logs, tool_runs, guardrail_events, agent_runs)
- [x] migrations/env.py (Alembic environment)
- [x] migrations/versions/0001_initial_schema.py
- [x] alembic.ini

## Phase 3: Data Clients ✅ COMPLETE
- [x] app/vector/turbopuffer_client.py (upsert, query, delete, mock mode)
- [x] app/graph/neo4j_client.py (merge entities/rels, search, traverse, schema)
- [x] app/specs/loader.py + all 4 spec YAML files
- [x] app/specs/prompt_templates/condition_check_fewshot.md

## Phase 4: Agent + Tools ✅ COMPLETE
- [x] app/tools/sql_lookup.py
- [x] app/tools/vector_search.py
- [x] app/tools/graph_search.py
- [x] app/tools/hybrid_retrieval.py
- [x] app/tools/schema_introspection.py
- [x] app/tools/healthcheck.py
- [x] app/agents/router.py (two-phase condition-check classifier)
- [x] app/agents/react_agent.py (full ReAct loop with tool dispatch)
- [x] app/guardrails/input_guardrail.py
- [x] app/guardrails/output_guardrail.py
- [x] app/retrieval/orchestrator.py

## Phase 5: Observability + Retries ✅ COMPLETE
- [x] app/observability/langfuse_client.py (primary, spans, generations)
- [x] app/observability/opik_adapter.py (optional, toggle via env)
- [x] Tenacity retry in all external service calls
- [x] Structured logging with canonical fields in all modules

## Phase 6: API + Demo + Tests + Docs ✅ COMPLETE
- [x] app/api/health.py
- [x] app/api/query.py
- [x] app/api/ingest.py (documents + graph)
- [x] app/api/schemas.py
- [x] app/api/demo.py
- [x] app/api/observability.py
- [x] scripts/seed_data.py
- [x] scripts/demo_run.py
- [x] scripts/generate_schema_docs.py
- [x] scripts/check_env.py
- [x] tests/conftest.py
- [x] tests/unit/guardrails/test_input_guardrail.py
- [x] tests/unit/agents/test_router.py
- [x] tests/unit/tools/test_vector_search.py
- [x] tests/unit/tools/test_graph_search.py
- [x] tests/unit/tools/test_sql_lookup.py
- [x] tests/unit/tools/test_retry.py
- [x] tests/api/test_api_smoke.py
- [x] docs/ – all pages (architecture, setup, routing, guardrails, tools, etc.)
- [x] docs/walkthrough-for-evaluators.md
- [x] docs/what-to-say-during-demo.md
- [x] docs/known-limitations.md

## Remaining / Optional
- [ ] Integration tests (require live services – documented but not CI-run)
- [ ] Postman collection (curl examples in demo-guide.md instead)
- [ ] Per-tenant Turbopuffer namespaces enforced in code
- [ ] Alembic autogenerate documentation
- [ ] CI/CD pipeline (.github/workflows/)
