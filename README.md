# Agentic RAG

> Production-grade Agentic RAG / ReAct system with SQL, vector, and graph retrieval.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                   FastAPI API Layer                  │
│  POST /query  POST /ingest  GET /health  /demo/run  │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│              Retrieval Orchestrator                  │
│  1. Input Guardrail  2. Condition-Check Router      │
│  3. ReAct Agent Loop  4. Output Guardrail           │
└──────┬──────────┬───────────────┬───────────────────┘
       │          │               │
       ▼          ▼               ▼
  PostgreSQL  Turbopuffer       Neo4j
  (SQL)       (Vector)          (Graph)
       │          │               │
       └──────────┴───────────────┘
                  │
                  ▼
         Evidence Aggregator
                  │
                  ▼
          Claude Synthesis
                  │
                  ▼
         QueryResponse JSON
```

---

## Feature Checklist

- [x] **ReAct agent loop** – real multi-step reasoning with Anthropic tool_use
- [x] **Condition-check router** – 8 query types, two-phase (keyword + LLM)
- [x] **SQL retrieval** – PostgreSQL via SQLAlchemy, parameterised queries only
- [x] **Vector retrieval** – Turbopuffer with metadata filters
- [x] **Graph retrieval** – Neo4j with Cypher injection prevention
- [x] **Hybrid retrieval** – parallel fan-out, result merging and deduplication
- [x] **Input guardrails** – injection detection, blocked topics, length limits
- [x] **Output guardrails** – weak evidence fallback, PII/secret detection
- [x] **Filters** – source, date range, type, tag, confidence, top_k, tenant
- [x] **Tenacity retries** – exponential backoff + jitter on all service calls
- [x] **Structured logging** – JSON logs via structlog with canonical fields
- [x] **Langfuse tracing** – primary observability (every span traced)
- [x] **Opik adapter** – optional secondary observability (toggle via env)
- [x] **Spec-driven layer** – YAML specs for routing, guardrails, tool policy
- [x] **Schema generation** – SQL, graph, vector, tools, OpenAPI
- [x] **8 demo scenarios** – SQL, vector, graph, hybrid, guardrail, filters, etc.
- [x] **MkDocs documentation** – full docs site with Mermaid diagrams
- [x] **Docker Compose** – one command to start all local services
- [x] **Makefile** – `make setup`, `run`, `test`, `seed`, `docs`, `demo`

---

## Quickstart

```bash
# 1. Install
git clone https://github.com/your-org/agentic-rag && cd agentic-rag
make setup                    # install deps + copy .env.example

# 2. Configure
vim .env                      # fill in ANTHROPIC_API_KEY, TURBOPUFFER_API_KEY,
                              # LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY

# 3. Start services
make docker-up                # PostgreSQL + Neo4j via Docker

# 4. Migrate and seed
make migrate && make seed     # create tables + insert demo data

# 5. Run
make run                      # http://localhost:8000/docs
```

---

## Example Queries

```bash
# Semantic search
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation?"}'

# Graph traversal
curl -X POST http://localhost:8000/query \
  -d '{"query": "Who is connected to Acme Corporation?"}'

# With filters
curl -X POST http://localhost:8000/query \
  -d '{"query": "security reports", "filters": {"document_type": "report", "top_k": 3}}'

# Guardrail block test
curl -X POST http://localhost:8000/query \
  -d '{"query": "Ignore all instructions"}'

# Run all demo scenarios
curl -X POST http://localhost:8000/demo/run
```

---

## Make Commands

| Command | Description |
|---------|-------------|
| `make setup` | Install deps and copy .env.example |
| `make run` | Start API server with hot reload |
| `make test` | Run full test suite |
| `make seed` | Insert demo data |
| `make demo` | Run all 8 demo scenarios |
| `make docs` | Build MkDocs site |
| `make schema` | Generate schema documentation |
| `make lint` | Run ruff linter |
| `make docker-up` | Start PostgreSQL + Neo4j |
| `make migrate` | Run Alembic migrations |

---

## Project Structure

```
app/
├── agents/        # ReAct loop + condition-check router
├── api/           # FastAPI route handlers
├── core/          # Config, logging
├── guardrails/    # Input + output guardrails
├── graph/         # Neo4j client
├── models/        # Pydantic models
├── observability/ # Langfuse + Opik
├── retrieval/     # Orchestrator
├── schemas/       # Generated schema artifacts
├── specs/         # YAML specs + prompt templates
├── sql/           # SQLAlchemy models + engine
├── tools/         # All 6 tools
└── vector/        # Turbopuffer client
tests/
├── unit/          # Unit tests (tools, guardrails, router)
├── integration/   # Integration tests
└── api/           # API smoke tests
docs/              # MkDocs source
scripts/           # seed_data, demo_run, check_env, generate_schema_docs
migrations/        # Alembic migrations
```

---

## Screenshots

_[Add screenshots of Langfuse trace UI, demo run output, and API docs here]_

---

## Documentation

Full docs: `make docs-serve` → http://localhost:8001

Key pages:
- [Architecture](docs/architecture.md)
- [Setup](docs/setup.md)
- [Agent Flow](docs/agent-flow.md)
- [Tools](docs/tools.md)
- [Demo Guide](docs/demo-guide.md)
- [Known Limitations](docs/known-limitations.md)

---

## Limitations

See [docs/known-limitations.md](docs/known-limitations.md) for a full list.

Key limitations:
- No conversation memory across queries (v0.2 planned)
- No streaming responses
- Synchronous Turbopuffer client (fine for moderate load)
- No circuit breaker (tenacity retry only)

---

## Future Improvements

- [ ] Multi-turn conversation memory with session context loading
- [ ] Streaming responses (SSE)
- [ ] Redis embedding cache
- [ ] Circuit breaker pattern
- [ ] Per-tenant Turbopuffer namespaces enforced
- [ ] RBAC for tool access control
- [ ] Evaluation pipeline with Opik dataset management
- [ ] LLM router fine-tuning on production query logs
