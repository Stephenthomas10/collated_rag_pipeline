# Retries & Resilience

## Retry Strategy

All external service calls use **tenacity** with exponential backoff and jitter.

```mermaid
flowchart TD
    CALL[Service Call] --> FAIL{Failed?}
    FAIL -->|no| OK[Return Result]
    FAIL -->|yes| COUNT{Attempt < max?}
    COUNT -->|no| RAISE[Raise Exception]
    COUNT -->|yes| WAIT[Wait: exp_backoff + jitter]
    WAIT --> CALL
```

## Configuration

```bash
RETRY_MAX_ATTEMPTS=3
RETRY_WAIT_MIN=1.0   # seconds
RETRY_WAIT_MAX=30.0  # seconds
RETRY_JITTER=true
```

## Per-Service Retry Policies

| Service | Retry On | Max Attempts |
|---------|---------|--------------|
| Turbopuffer | All exceptions | 3 |
| Neo4j | All exceptions + Neo4jConnectionError | 3 |
| LLM (classifier) | All exceptions | 2 |
| SQL | Configurable | 3 |

## Logging Retry Events

Every retry attempt is logged at WARNING level with:
- `retry_count`
- `error_class`
- `error_message`
- `wait_seconds`

Terminal failure (all retries exhausted) is logged at ERROR level.

## Jitter

Jitter (`wait_random(0, 1)`) is added to every wait period to prevent
thundering herds when multiple agents retry simultaneously after a
shared service blip.

## Circuit Breaking

This system does not implement circuit breaking (planned for v0.2).
Current behaviour: after max retries, the tool returns a failed `ToolCallResult`
and the agent proceeds with whatever evidence it has collected.
