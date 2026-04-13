# Known Limitations

## Current Limitations (v0.1.0)

### 1. No Circuit Breaking
Retry logic is present but there is no circuit breaker.
If Neo4j or Turbopuffer is persistently unavailable, every request will exhaust all retry
attempts before failing. In production, add a circuit breaker (e.g., `pybreaker`).

### 2. No Conversation Memory
The agent loop handles one query at a time. Multi-turn conversations are tracked by
`session_id` in the database but the agent does not load prior messages into context.
Planned for v0.2.

### 3. Embedding Latency
Each vector search requires an embedding call to the Anthropic/Voyage API.
There is no local embedding cache. High-traffic deployments should add a Redis-backed
embedding cache.

### 4. Neo4j Full-Text Search
Entity search uses `toLower(n.name) CONTAINS toLower($text)`, which is not indexed.
For large graphs, create a Neo4j full-text index:
```cypher
CREATE FULLTEXT INDEX entity_name_idx FOR (n:Entity) ON EACH [n.name]
```

### 5. Turbopuffer Namespace per Tenant
The current implementation uses a single default namespace.
Per-tenant isolation should use separate namespaces: `agentic-rag-{tenant}`.
This is documented but not enforced in code.

### 6. Synchronous Turbopuffer Client
The Turbopuffer client wraps a synchronous SDK in async code.
For high concurrency, this should use `asyncio.run_in_executor()` to avoid
blocking the event loop. Current code is safe for moderate load.

### 7. Alembic Auto-Generate Not Wired
The `alembic.ini` contains the correct schema but `alembic revision --autogenerate`
is not documented. Use the provided migration file directly.

### 8. No Streaming
The API returns complete responses. Streaming (SSE) is not implemented.
Planned for v0.2.

### 9. Tests Require Running Services for Integration Tests
Integration tests in `tests/integration/` require PostgreSQL and Neo4j to be running.
All unit tests and API smoke tests can run without services.

### 10. Claude Classifier Cost
Every query that doesn't match keyword heuristics makes a small LLM call for classification.
For very high traffic, consider caching classifier results by query fingerprint.

## Security Notes

- Input guardrails use heuristic patterns and are not a complete security solution
- Do not deploy with default credentials in production
- Neo4j label injection is prevented by regex validation, but Cypher queries
  should be reviewed if adding dynamic query construction
