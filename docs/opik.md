# Opik Integration (Optional)

Opik is the **optional secondary observability provider**, primarily for:
- Automated evaluation pipelines
- LLM-as-a-judge scoring
- Dataset-level tracing

## Enabling Opik

```bash
OPIK_ENABLED=true
OPIK_API_KEY=your-opik-key
OPIK_PROJECT=agentic-rag-eval
OPIK_WORKSPACE=default
```

## How it Works

When enabled, Opik runs **in parallel** to Langfuse.
Both receive the same `run_id` for cross-referencing.

Opik captures:
- Agent run traces
- Tool call spans (name, input, output)
- Final response

## Disabling Opik

Set `OPIK_ENABLED=false` (default). All Opik calls become no-ops.

## Use Case: Evaluation

Use Opik to build evaluation datasets from production traces:

1. Enable Opik
2. Run queries via `/query` or `/demo/run`
3. Use Opik dashboard to score responses
4. Use scores to improve prompts and retrieval
