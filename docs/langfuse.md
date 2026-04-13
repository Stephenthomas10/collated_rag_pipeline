# Langfuse Integration (Primary Observability)

Langfuse is the **primary observability platform** for this system.

## Setup

```bash
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
LANGFUSE_PROJECT=agentic-rag
```

## What is Traced

| Event | Langfuse Object | Fields Captured |
|-------|----------------|-----------------|
| Agent run | Trace | run_id, query_type, route, tenant |
| LLM call | Generation | model, prompt, completion, token counts |
| Tool call | Span | tool_name, input, output, latency |
| Retrieval stage | Span | source, result count, latency |
| Guardrail check | Span | stage, passed, flags |

## Trace URL

Every `QueryResponse` includes a `langfuse_trace_url` field:

```json
{
  "langfuse_trace_url": "https://cloud.langfuse.com/trace/run-id-here"
}
```

## Disabling Langfuse

Set `LANGFUSE_ENABLED=false` to disable all tracing (e.g., in CI).
All Langfuse calls become no-ops — zero performance overhead.

## Observability Status

```bash
curl http://localhost:8000/observability/status
```

```json
{
  "langfuse_enabled": true,
  "langfuse_client_ready": true,
  "langfuse_host": "https://cloud.langfuse.com"
}
```
