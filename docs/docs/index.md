# Agentic RAG Demo

A minimal, demo-friendly implementation of an **Agentic RAG / ReAct** system.

## What it does

Accepts a natural-language question and routes it to the right retrieval tool:

| Tool | Backend | Example question |
|------|---------|-----------------|
| SQL | SQLite | "How many open incidents for platform team?" |
| Vector | Turbopuffer | "Show HR policies related to remote work" |
| Graph | Neo4j | "Who owns the payroll service?" |
| Multi | Both | "Which team owns the system in INC-102?" |

## Key features

- **Guardrail classifier** — rejects harmful/out-of-scope queries before any tool runs
- **ReAct loop** — Thought → Tool → Observation → Final Answer
- **Mock mode** — run without external credentials (MOCK_VECTOR=true, MOCK_GRAPH=true)
- **Tenacity retry** — wraps all external calls
- **Opik tracing** — optional observability around every agent run and tool call
- **FastAPI + CLI** — two ways to interact

## Quick start

```bash
git clone <repo>
cd agentic-rag-demo
cp .env.example .env          # fill in your keys
pip install -e ".[dev]"
python scripts/seed_sql.py    # seed SQLite (no credentials needed)
uvicorn app.main:app --reload  # start API
# or
python -m app.cli              # interactive CLI
```

See [Setup](setup.md) for the full guide.
