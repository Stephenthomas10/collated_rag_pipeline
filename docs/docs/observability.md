# Observability

Two optional observability integrations are supported.
Both coexist — enable one, both, or neither. The app always runs without either.

---

## LangSmith

[LangSmith](https://smith.langchain.com) is the recommended tracing platform for this project
because it natively understands `@traceable` spans and `wrap_anthropic` LLM calls.

### What you'll see in LangSmith

When you send `POST /query`, one **root trace** appears named `agent_run` with this nested structure:

```
agent_run                          ← full request, routing metadata, tags
  guardrail                        ← routing decision (chain)
    claude-haiku (llm)             ← the classifier LLM call
  sql_tool / vector_tool / graph_tool   ← tool run(s) (tool / retriever)
    claude-haiku (llm)             ← SQL/Cypher translation (only in real-DB mode)
  synthesise_answer                ← final answer generation (chain)
    claude-sonnet (llm)            ← the synthesis LLM call
```

**Metadata on the root trace:**

| Key | Value |
|-----|-------|
| `source` | `"api"` or `"cli"` |
| `routing` | `"sql"`, `"vector"`, `"graph"`, `"multi"`, `"direct"`, `"reject"` |
| `filters` | JSON string of retrieval filters passed with the request |
| `query_length` | character length of the query |
| Tags | `["api", "http"]` or `["cli"]` + `["agent", "react"]` |

### Enabling LangSmith

1. Create a free account at [smith.langchain.com](https://smith.langchain.com)
2. Copy your API key from **Settings → API Keys**
3. Add to `.env`:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=ls__...
LANGSMITH_PROJECT=agentic-rag-demo
# LANGSMITH_ENDPOINT=https://api.smith.langchain.com  # default, no need to set
```

4. Start the app normally — tracing begins immediately:

```bash
uvicorn app.main:app --reload
```

### Disabling LangSmith

Set `LANGSMITH_TRACING=false` (or remove the variable). The app runs identically without it.

### Project names

Every trace is filed under `LANGSMITH_PROJECT`. Use different project names to separate
environments, e.g. `agentic-rag-demo-dev` vs `agentic-rag-demo-prod`.

### Finding your traces

1. Go to [smith.langchain.com](https://smith.langchain.com)
2. Open your project (`agentic-rag-demo` by default)
3. Click any trace to expand the full span tree
4. Use the **Filter** bar → **Tags** to filter by `api` or `cli`
5. Use **Metadata** to filter by `routing=graph` etc.

---

## Opik

[Opik](https://github.com/comet-ml/opik) is an open-source LLM observability platform.

### What is traced

| Component | Opik primitive |
|-----------|---------------|
| Full agent run | `opik.trace` |
| SQL tool | `opik.span` |
| Vector tool | `opik.span` |
| Graph tool | `opik.span` |

### Enabling Opik

```env
OPIK_API_KEY=your-key
OPIK_PROJECT_NAME=agentic-rag-demo
```

Opik runs without credentials in local mode — see [Opik docs](https://github.com/comet-ml/opik).

---

## Running without either

No env vars needed. Both integrations fail silently and the agent runs normally.
