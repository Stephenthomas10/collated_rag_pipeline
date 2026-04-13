# Turbopuffer Integration

## What is Turbopuffer?

Turbopuffer is a serverless vector database optimised for:
- Fast approximate nearest-neighbour (ANN) search
- Server-side metadata filtering (applied before returning results)
- Namespaced data isolation

## Configuration

```bash
TURBOPUFFER_API_KEY=your-key
TURBOPUFFER_NAMESPACE=agentic-rag-default
```

## Namespace Strategy

Use separate namespaces for tenant isolation:
- `agentic-rag-default` – default tenant
- `agentic-rag-{tenant}` – per-tenant isolation (recommended for production)

## Metadata Attributes

Every vector record includes these filterable attributes:

| Attribute | Type | Filter |
|-----------|------|--------|
| `document_id` | string | exact |
| `source` | string | exact |
| `document_type` | string | exact |
| `author` | string | exact |
| `tenant` | string | exact |
| `status` | string | exact |
| `tags` | list | ContainsAny |
| `created_at` | ISO datetime | Gte/Lte |
| `content` | string | not filterable |

## Filter Examples

```python
# Filter by document type
filters = RetrievalFilter(document_type="report", top_k=5)

# Filter by date range
filters = RetrievalFilter(
    date_from=datetime(2024, 1, 1),
    date_to=datetime(2024, 12, 31),
)

# Filter by tags
filters = RetrievalFilter(tags=["machine-learning", "research"])
```

## Retry Configuration

Turbopuffer calls retry on all exceptions with exponential backoff:
- Default: 3 attempts, 1–30s wait, with jitter

## Mock Mode

If `TURBOPUFFER_API_KEY` is empty, the client uses a mock that returns empty results.
The system continues to function without the API key.
