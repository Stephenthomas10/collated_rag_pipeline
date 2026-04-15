# Limitations & Next Steps

## Current limitations

### LLM-generated SQL/Cypher
The agent asks the LLM to write SQL or Cypher queries. This is non-deterministic:
- May produce incorrect queries for complex questions
- Relies on the whitelist validation (`_validate_sql`, `_validate_cypher`) for safety

**Next step:** Use a curated query template library for known question patterns.

### Pseudo-embeddings
`seed_vector.py` and the vector tool use a hash-based pseudo-vector, not real embeddings.
This means Turbopuffer ranking is not semantically meaningful.

**Next step:** Replace with a real embedding model (e.g., `text-embedding-3-small` from OpenAI,
or a local sentence-transformer).

### Single-turn agent
The ReAct loop runs one pass: guardrail → tools → synthesis. It does not support
follow-up questions or multi-turn dialogue.

**Next step:** Add conversation history and multi-turn ReAct with explicit stopping criteria.

### No authentication
The API has no authentication or rate limiting.

**Next step:** Add API key middleware or OAuth for production use.

### Tiny dataset
The demo uses 5 employees, 5 incidents, and 5 document chunks.

**Next step:** Replace with real data from your domain.

### Opik integration is shallow
Only basic trace/span wrapping; no prompt versioning or dataset evaluation.

**Next step:** Add Opik prompt experiments and online evaluation.

## Possible extensions

- Add a web UI (React or Streamlit)
- Add more tool types (calendar, ticket system, web search)
- Add vector re-ranking
- Support streaming responses from the FastAPI endpoint
- Add a memory / conversation history component
- Deploy to a cloud provider with Docker
