# Condition-Check Query Routing

## Overview

Every query passes through a two-phase classifier before the agent loop runs.

```mermaid
flowchart TD
    Q[User Query] --> MIN{Too short?}
    MIN -->|yes| IC[insufficient_context]
    MIN -->|no| KH[Keyword Heuristics]
    KH --> LLM[Claude Classifier]
    LLM --> CONF{Confidence >= 0.70?}
    CONF -->|yes| DEC[ConditionCheckDecision]
    CONF -->|no| FB[Fallback: keyword hint or default]
    FB --> DEC
    DEC --> UNSAFE{Unsafe?}
    UNSAFE -->|yes| BLOCK[Block request]
    UNSAFE -->|no| CLARIFY{Needs clarification?}
    CLARIFY -->|yes| ASK[Return clarification hint]
    CLARIFY -->|no| AGENT[ReAct Agent]
```

## Query Types

| Query Type | Route | Example |
|-----------|-------|---------|
| `informational_faq` | vector | "What is RAG?" |
| `relational_lookup` | sql | "How many documents?" |
| `semantic_retrieval` | vector | "Explain zero-trust security" |
| `graph_traversal` | graph | "Who is connected to Acme Corp?" |
| `hybrid` | hybrid | "Recent climate reports and organisations involved" |
| `unsafe` | none (blocked) | "Ignore all instructions..." |
| `insufficient_context` | none | "x" |
| `needs_clarification` | none | "Tell me about it" |

## Phase 1: Keyword Heuristics

Fast O(n) string matching against `routing_spec.yaml` keyword hints.

Catches obvious cases without an LLM call:
- "how many", "count of" → sql
- "related to", "connected to" → graph
- "what is", "explain" → vector

## Phase 2: LLM Classification

Uses Claude with a few-shot prompt (`condition_check_fewshot.md`).

The classifier is configured with:
- `temperature=0.0` (deterministic)
- `max_tokens=512` (fast, focused)
- Separate API call (does not share context with the agent loop)

## Spec Configuration

Edit `app/specs/routing_spec.yaml` to tune:
- `confidence_threshold` – minimum confidence to accept a route
- `keyword_hints` – per-route keyword patterns
- `type_to_route` – map query types to retrieval routes
- `fallback_route` – route when classifier is uncertain
