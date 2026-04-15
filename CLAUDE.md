# CLAUDE.md — Agentic RAG Demo

## Purpose
Minimal demo of an Agentic RAG / ReAct system combining SQL, vector, and graph retrieval.
Intended as a clear, debuggable starting point — not a production system.

## Architecture (one-liner per layer)
```
User query
  → Guardrail / classifier (prompts.py)
      → Agent ReAct loop (agent.py)
          → SQL tool  (tools/sql_tool.py)   — SQLite structured data
          → Vector tool (tools/vector_tool.py) — Turbopuffer embeddings
          → Graph tool  (tools/graph_tool.py)  — Neo4j relationships
      → Final answer
```

## Conventions
- **Minimal**: no abstractions beyond what the demo needs.
- **Pydantic everywhere**: all inputs/outputs use Pydantic models (schemas.py).
- **Prompts in one place**: all LLM prompt strings live in `app/prompts.py`.
- **Retry via tenacity**: wrap external calls; log on each retry.
- **Opik tracing**: wrap agent and tool calls; import opik lazily so the app runs without credentials.
- **Mock mode**: set `MOCK_VECTOR=true` / `MOCK_GRAPH=true` in `.env` to bypass external DBs.
- **Logging**: structured logging via `app/logger.py`; logs written to `logs/app.log`.

## Key files
| File | Role |
|---|---|
| `app/config.py` | Settings loaded from `.env` |
| `app/schemas.py` | All Pydantic request/response models |
| `app/prompts.py` | Guardrail + routing + ReAct prompts |
| `app/agent.py` | Main ReAct loop |
| `app/tools/sql_tool.py` | SQL retrieval over SQLite |
| `app/tools/vector_tool.py` | Vector search via Turbopuffer (+ mock) |
| `app/tools/graph_tool.py` | Cypher queries on Neo4j (+ mock) |
| `app/main.py` | FastAPI app (POST /query, GET /health) |
| `app/cli.py` | CLI demo entrypoint |
| `scripts/seed_sql.py` | Populate SQLite with sample data |
| `scripts/seed_neo4j.py` | Populate Neo4j with sample data |
| `scripts/seed_vector.py` | Populate Turbopuffer with sample chunks |

## Running in a new session
1. Copy `.env.example` → `.env` and fill in keys.
2. `pip install -e ".[dev]"` to install.
3. `python scripts/seed_sql.py` (always works; no credentials needed).
4. `python scripts/seed_neo4j.py` (requires Neo4j or set MOCK_GRAPH=true).
5. `python scripts/seed_vector.py` (requires Turbopuffer or set MOCK_VECTOR=true).
6. `uvicorn app.main:app --reload` to start API.
7. `python -m app.cli` for interactive CLI.

## Testing
```
pytest tests/ -v
```
All tests run with mock mode enabled; no external credentials required.

## Future Claude sessions
- Do NOT add new abstractions unless explicitly requested.
- Keep all prompts in `app/prompts.py`.
- Keep all schemas in `app/schemas.py`.
- If adding a new tool, follow the exact pattern in `sql_tool.py` (tenacity retry, Opik span, error logging).
