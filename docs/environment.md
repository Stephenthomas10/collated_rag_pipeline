# Environment Variables

Copy `.env.example` to `.env` and configure the following variables.

## Required

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Claude API key for agent loop and classifier |
| `DATABASE_URL` | PostgreSQL async connection URL |
| `NEO4J_URI` | Neo4j Bolt URI |
| `NEO4J_PASSWORD` | Neo4j password |
| `TURBOPUFFER_API_KEY` | Turbopuffer API key |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key |

## Optional

| Variable | Default | Description |
|----------|---------|-------------|
| `OPIK_ENABLED` | false | Enable Opik secondary tracing |
| `OPIK_API_KEY` | — | Opik API key (required if enabled) |
| `APP_ENV` | development | development / staging / production |
| `AGENT_MAX_ITERATIONS` | 10 | Max ReAct loop iterations |
| `RETRY_MAX_ATTEMPTS` | 3 | Max retry attempts per service call |
| `GUARDRAIL_STRICT_MODE` | true | Enable strict guardrail checks |

## Security

- Never commit `.env` to version control
- Use `SecretStr` types in `Settings` – secrets are never logged
- In production, use a secrets manager (AWS Secrets Manager, Vault) instead of `.env`
