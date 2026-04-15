# Troubleshooting

## SQLite: "DB not found"

```
FileNotFoundError: SQLite DB not found at data/demo.db
```

**Fix:** Run `python scripts/seed_sql.py` first.

## Neo4j: connection refused

```
neo4j.exceptions.ServiceUnavailable: Failed to establish connection to ...
```

**Fix options:**
1. Start Neo4j Desktop or Docker
2. Set `MOCK_GRAPH=true` in `.env` to use the in-memory mock

## Turbopuffer: invalid API key

```
turbopuffer.exceptions.APIError: 401 Unauthorized
```

**Fix options:**
1. Add your `TURBOPUFFER_API_KEY` to `.env`
2. Set `MOCK_VECTOR=true` in `.env` to use the in-memory mock

## Anthropic: invalid API key

```
anthropic.AuthenticationError: invalid x-api-key
```

**Fix:** Set a valid `ANTHROPIC_API_KEY` in `.env`.

## Tests failing: import errors

```
ModuleNotFoundError: No module named 'app'
```

**Fix:** Install the package in editable mode: `pip install -e ".[dev]"`

## Guardrail always returns REJECT

This usually means the LLM response is malformed JSON. Check `logs/app.log` for:
```
Guardrail raw response: ...
Guardrail parse error: ...
```

Common cause: `ANTHROPIC_API_KEY` is invalid or missing.

## Logs

All logs are written to:
- **Console** (stdout)
- **File**: `logs/app.log`

Increase verbosity with `LOG_LEVEL=DEBUG` in `.env`.
