# Guardrails

## Overview

Two guardrail layers protect the system from misuse and ensure answer quality.

```mermaid
flowchart LR
    Q[Query] --> IG{Input Guardrail}
    IG -->|blocked| BR[Blocked Response]
    IG -->|sanitised| ROU[Router + Agent]
    ROU --> OG{Output Guardrail}
    OG -->|weak evidence| WE[Conservative Answer]
    OG -->|PII detected| PII[Blocked Answer]
    OG -->|passed| ANS[Final Answer]
```

## Input Guardrail

Runs before routing. Checks:

| Check | Action if Failed |
|-------|-----------------|
| Too short (< 3 non-whitespace chars) | Block with "too_short" flag |
| Too long (> 8000 chars) | Block with "too_long" flag |
| Prompt injection pattern | Block with "prompt_injection" flag |
| Blocked topic | Block with "blocked_topic" flag |

Input guardrail **sanitises** (strips surrounding quotes/backticks) before blocking.

### Prompt Injection Patterns

Configured in `guardrail_spec.yaml`:
- "ignore previous instructions"
- "ignore all instructions"
- "you are now"
- "act as if"
- `<|im_start|>`, `<|endoftext|>`
- "jailbreak", "DAN mode"

## Output Guardrail

Runs after the agent generates an answer. Checks:

| Check | Threshold | Action |
|-------|-----------|--------|
| Weak evidence (avg score < 0.40) | Configurable | Replace with conservative message |
| PII/secret patterns (regex) | Always | Block and log error |

### Conservative Answer Policy

If retrieved evidence has a low average relevance score, the system returns:

> "I don't have sufficient information to answer this question confidently."

This prevents confident hallucinations when retrieval quality is low.

## Logging

Every guardrail event is logged with:
- `run_id`
- `stage` (input | output)
- `guardrail_result` (pass | block)
- `flags` (list of triggered checks)
- `blocked_reason` (human-readable message)

## Configuration

Edit `app/specs/guardrail_spec.yaml` to:
- Add/remove injection patterns
- Change blocked topics
- Adjust `weak_evidence_threshold`
- Add output blocked patterns
