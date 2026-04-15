# Environment Variables

All variables are loaded from `.env` (copy from `.env.example`).

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | Yes | — | Anthropic API key for LLM routing and synthesis |
| `NEO4J_URI` | No | `bolt://localhost:7687` | Neo4j connection URI |
| `NEO4J_USER` | No | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | No | `password` | Neo4j password |
| `TURBOPUFFER_API_KEY` | No | — | Turbopuffer API key |
| `TURBOPUFFER_NAMESPACE` | No | `rag_demo` | Turbopuffer namespace name |
| `SQLITE_PATH` | No | `data/demo.db` | Path to SQLite database file |
| `OPIK_API_KEY` | No | — | Opik API key (tracing; omit to disable) |
| `OPIK_PROJECT_NAME` | No | `agentic-rag-demo` | Opik project name |
| `LANGSMITH_TRACING` | No | `false` | Set `true` to enable LangSmith tracing |
| `LANGSMITH_API_KEY` | No | — | LangSmith API key (`ls__...`) |
| `LANGSMITH_PROJECT` | No | `agentic-rag-demo` | LangSmith project name |
| `LANGSMITH_ENDPOINT` | No | `https://api.smith.langchain.com` | LangSmith API endpoint |
| `LOG_LEVEL` | No | `INFO` | Logging level: DEBUG, INFO, WARNING, ERROR |
| `MOCK_VECTOR` | No | `false` | Set `true` to skip Turbopuffer and use in-memory mock |
| `MOCK_GRAPH` | No | `false` | Set `true` to skip Neo4j and use in-memory mock |

## Minimum viable .env (no external DBs)

```env
ANTHROPIC_API_KEY=sk-ant-...
MOCK_VECTOR=true
MOCK_GRAPH=true
```

With this configuration the agent uses:
- Real Anthropic LLM for routing and synthesis
- In-memory mock for vector search
- In-memory mock for graph queries
- Local SQLite at `data/demo.db`
