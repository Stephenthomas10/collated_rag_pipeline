# Agent Loop (ReAct)

## Overview

The ReAct agent implements Reasoning + Acting in alternating steps.

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant A as ReActAgent
    participant C as Claude
    participant T as Tools
    participant G as OutputGuardrail
    participant L as Langfuse

    O->>A: run(request, decision, run_id)
    A->>L: start_trace
    loop up to max_iterations (10)
        A->>C: messages + tool_definitions
        C-->>A: tool_use blocks or end_turn
        alt Claude calls tools
            A->>T: dispatch_tool(name, args)
            T-->>A: ToolCallResult
            A->>A: append tool_result to messages
            A->>L: log span
        else Claude returns final answer
            A->>A: extract final_answer
        end
    end
    A->>G: check(response)
    G-->>A: GuardrailResult
    A->>L: end_trace
    A-->>O: QueryResponse
```

## Tool Call Lifecycle

Each tool call goes through:

1. **Policy check** (`tool_policy_spec.yaml`) – is this tool enabled for this tenant?
2. **Dispatch** – route to the correct tool module
3. **Execution** – tool runs with its own retry logic
4. **Result capture** – `ToolCallResult` with success, output, latency, retry count
5. **Feed back to Claude** – tool result added to message history

## Agent Configuration

| Setting | Default | Env Var |
|---------|---------|---------|
| Max iterations | 10 | `AGENT_MAX_ITERATIONS` |
| Max tool calls | 20 | `AGENT_MAX_TOOL_CALLS` |
| Confidence threshold | 0.6 | `AGENT_CONFIDENCE_THRESHOLD` |
| LLM model | claude-sonnet-4-6 | `ANTHROPIC_MODEL` |
| Temperature | 0.0 | `ANTHROPIC_TEMPERATURE` |

## Chain-of-Thought Policy

The agent's reasoning (Claude's thinking process) is:
- **Logged** to structured logs and Langfuse at DEBUG level
- **Never returned** in the QueryResponse to the caller
- **Never exposed** through the API
