# Agentic RAG

**Production-grade Agentic RAG / ReAct system with SQL, vector, and graph retrieval.**

Built with Python 3.12, FastAPI, Anthropic Claude, Turbopuffer, Neo4j, Langfuse, and PostgreSQL.

---

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/your-org/agentic-rag
cd agentic-rag
make setup

# 2. Edit .env with your credentials
vim .env   # or copy from .env.example

# 3. Start local services
make docker-up

# 4. Run migrations
make migrate

# 5. Seed sample data
make seed

# 6. Start the API
make run

# 7. Visit the docs
open http://localhost:8000/docs
```

---

## What Does It Do?

This system accepts a natural language query and:

1. **Validates** it through input guardrails
2. **Classifies** it using a two-phase condition-check router (keyword heuristics + Claude)
3. **Routes** it to SQL, vector, graph, or hybrid retrieval
4. **Retrieves** evidence using the appropriate tool(s)
5. **Synthesises** a grounded answer with citations
6. **Validates** the output through output guardrails
7. **Traces** the entire pipeline in Langfuse

---

## Feature Checklist

- [x] ReAct agent loop with explicit tool calling
- [x] Condition-check query classifier (8 query types)
- [x] SQL retrieval (PostgreSQL + SQLAlchemy)
- [x] Vector retrieval (Turbopuffer)
- [x] Graph retrieval (Neo4j)
- [x] Hybrid retrieval (parallel fan-out)
- [x] Metadata filters (source, date, type, tag, tenant, confidence)
- [x] Input guardrails (injection, blocked topics, length)
- [x] Output guardrails (weak evidence, PII detection)
- [x] Tenacity retries with exponential backoff
- [x] Structured JSON logging (structlog)
- [x] Langfuse primary observability
- [x] Opik optional integration
- [x] Spec-driven configuration layer (TempSpec)
- [x] Schema generation CLI
- [x] MkDocs documentation
- [x] Docker Compose local setup
- [x] Unit tests + API smoke tests
- [x] Demo scenarios (8 scenarios)
- [x] Seed data script

---

## Architecture Diagram

```mermaid
graph TD
    U[User Query] --> API[FastAPI /query]
    API --> IG[Input Guardrail]
    IG -->|blocked| ER[Error Response]
    IG -->|passed| RC[Condition-Check Router]
    RC -->|sql| SQL[SQL Lookup Tool]
    RC -->|vector| VEC[Vector Search Tool]
    RC -->|graph| GRA[Graph Search Tool]
    RC -->|hybrid| HYB[Hybrid Retrieval Tool]
    SQL --> AGG[Evidence Aggregator]
    VEC --> AGG
    GRA --> AGG
    HYB --> AGG
    AGG --> LLM[Claude Synthesis]
    LLM --> OG[Output Guardrail]
    OG --> QR[QueryResponse]
    LLM -.-> LF[Langfuse Trace]
    SQL -.-> LF
    VEC -.-> LF
    GRA -.-> LF
```

---

## Example Response

```json
{
  "answer": "Retrieval-Augmented Generation (RAG) is a technique...",
  "sources": [{"document_id": "...", "source": "...", "relevance_score": 0.91}],
  "tool_trace": [],
  "confidence": 0.87,
  "guardrail_flags": [],
  "route": "vector",
  "query_type": "semantic_retrieval",
  "applied_filters": {"top_k": 5, "tenant": "default"}
}
```
