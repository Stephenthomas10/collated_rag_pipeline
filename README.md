# Agentic RAG Demo

Minimal demonstration of an **Agentic RAG / ReAct** system combining:
- **SQL** retrieval (SQLite)
- **Vector** search (Turbopuffer + in-memory mock)
- **Graph** queries (Neo4j + in-memory mock)

## Architecture

```
User query → Guardrail → ReAct agent → SQL / Vector / Graph tools → Final answer
```

See [docs/docs/architecture.md](docs/docs/architecture.md) for details.

## Quick start

```bash
# 1. Clone
git clone <repo-url>
cd agentic-rag-demo

# 2. Configure
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY at minimum
# Set MOCK_VECTOR=true and MOCK_GRAPH=true to skip external DBs

# 3. Install
pip install -e ".[dev]"

# 4. Seed data
python scripts/seed_sql.py

# 5. Run API
uvicorn app.main:app --reload
# → http://localhost:8000/docs

# 5. OR run CLI
python -m app.cli
```

**Windows (PowerShell):**
```powershell
.\scripts\setup.ps1
.\scripts\run.ps1
```

## Sample queries

| Question | Tool |
|----------|------|
| "Who owns the payroll service?" | graph |
| "Show HR policies related to remote work" | vector |
| "How many open incidents for platform team?" | sql |
| "Which team owns the system in INC-102?" | multi (sql + graph) |

## Demo without external credentials

```env
ANTHROPIC_API_KEY=sk-ant-...
MOCK_VECTOR=true
MOCK_GRAPH=true
```

Then seed SQLite and start the API — the agent uses in-memory mocks for vector/graph.

## Running tests

```bash
pytest tests/ -v
```

No external credentials needed; all tests use mock mode.

## Project structure

```
app/
  config.py        — settings from .env
  schemas.py       — all Pydantic models
  prompts.py       — all LLM prompts
  agent.py         — ReAct loop + guardrail
  main.py          — FastAPI endpoints
  cli.py           — CLI demo
  logger.py        — structured logging
  tools/
    sql_tool.py    — SQLite retrieval
    vector_tool.py — Turbopuffer / mock search
    graph_tool.py  — Neo4j / mock graph queries
scripts/
  seed_sql.py      — populate SQLite
  seed_neo4j.py    — populate Neo4j
  seed_vector.py   — populate Turbopuffer
  setup.sh / setup.ps1
  run.sh / run.ps1
tests/
  test_guardrail.py
  test_tools.py
  test_api.py
  test_e2e.py
docs/              — MkDocs documentation
```

## Tech stack

- Python 3.11+, FastAPI, Pydantic v2
- Anthropic Claude (routing + synthesis)
- SQLite, Neo4j, Turbopuffer
- Tenacity (retry), Opik (observability)
- pytest, MkDocs Material
