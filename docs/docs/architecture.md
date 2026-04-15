# Architecture

## Flow diagram

```
User Query (POST /query or CLI)
    │
    ▼
Guardrail (app/agent.py → app/prompts.py)
    ├─ REJECT  → return rejection message immediately
    ├─ DIRECT  → answer from LLM, no tool
    ├─ SQL     → sql_tool
    ├─ VECTOR  → vector_tool
    ├─ GRAPH   → graph_tool
    └─ MULTI   → tools run in listed order
         │
         ▼
    Tool execution (app/tools/)
         │ tenacity retry
         │ Opik span
         ▼
    Observations collected
         │
         ▼
    Synthesis (claude-sonnet-4-6)
         │
         ▼
    Final Answer returned
```

## Modules

| Module | Responsibility |
|--------|---------------|
| `app/config.py` | Reads `.env`, exposes `settings` singleton |
| `app/schemas.py` | All Pydantic models — request, response, tool IO, agent state |
| `app/prompts.py` | Every LLM prompt string |
| `app/agent.py` | Guardrail + ReAct loop + synthesis |
| `app/tools/sql_tool.py` | SQL retrieval (SQLite) |
| `app/tools/vector_tool.py` | Semantic search (Turbopuffer / mock) |
| `app/tools/graph_tool.py` | Graph queries (Neo4j / mock) |
| `app/main.py` | FastAPI app — `POST /query`, `GET /health` |
| `app/cli.py` | Interactive CLI demo |
| `app/logger.py` | Structured logging to stdout + `logs/app.log` |
| `scripts/seed_*.py` | One-shot seed scripts for each data store |

## Data model

### SQLite
- `employees(id, name, team, role, email)`
- `incidents(id, title, status, assigned_team, system, created_at)`
- `policies(id, title, category, content, department)`

### Neo4j graph
```
(:Employee) -[:MEMBER_OF]-> (:Team)
(:Team)     -[:OWNS]->      (:Service)
(:Incident) -[:AFFECTS]->   (:Service)
(:Service)  -[:DEPENDS_ON]->(:Service)
```

### Vector chunks (Turbopuffer)
Each chunk has:
- `text` — the document fragment
- `doc_type` — `policy | guide | sla`
- `department` — `hr | engineering | finance | legal`
- `source` — source document identifier
- `tag` — keyword tag for filtering

## Retry strategy
All external calls use `tenacity`:
- SQL: 3 attempts, 1 s wait (handles SQLite lock errors)
- Vector: 3 attempts, 1 s wait
- Graph: 3 attempts, 2 s wait

## Mock mode
Set `MOCK_VECTOR=true` and/or `MOCK_GRAPH=true` in `.env`.
The tools use in-memory data from `MOCK_CHUNKS` (vector) and `MOCK_GRAPH_DATA` (graph).
SQLite always runs locally — just run `scripts/seed_sql.py`.
