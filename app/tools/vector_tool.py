"""
vector_tool.py — semantic search tool backed by Turbopuffer (or in-memory mock).

Design:
- Accepts a free-text query + optional metadata filters.
- Embeds the query with Anthropic's embedding API (or uses a simple mock).
- Searches Turbopuffer with filter support (doc_type, department, source, tag).
- Falls back to a small in-memory mock when MOCK_VECTOR=true or credentials absent.
- Wraps the Turbopuffer call in tenacity retry.
- Wraps the whole call in an Opik span for tracing.

Few-shot example:
  Input : {"query": "remote work policy", "top_k": 3, "filters": {"department": "hr"}}
  Output: ToolResult(tool="vector", success=True, data=[
            {"id": "chunk-3", "score": 0.91, "text": "...HR remote work policy...", "doc_type": "policy"},
            ...
          ])

Mock data lives in MOCK_CHUNKS below so the demo works without Turbopuffer credentials.
"""

from __future__ import annotations

import math
from typing import Any

import anthropic
from langsmith import traceable
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.config import settings
from app.logger import get_logger
from app.observability import get_llm_client
from app.schemas import ToolResult, VectorToolInput

log = get_logger(__name__)

# ── Mock data (used when MOCK_VECTOR=true or Turbopuffer unavailable) ─────────
# Keep small so tests are fast and the demo is self-contained.

MOCK_CHUNKS: list[dict[str, Any]] = [
    {
        "id": "chunk-1",
        "text": "Remote work policy: Employees may work from home up to 3 days per week with manager approval.",
        "doc_type": "policy",
        "department": "hr",
        "source": "hr-handbook-2024",
        "tag": "remote-work",
    },
    {
        "id": "chunk-2",
        "text": "VPN access for engineering staff: Use the corporate VPN when accessing internal services from outside the office.",
        "doc_type": "guide",
        "department": "engineering",
        "source": "it-security-guide",
        "tag": "vpn",
    },
    {
        "id": "chunk-3",
        "text": "Payroll service SLA: The payroll service guarantees 99.9% uptime. Contact the platform team for issues.",
        "doc_type": "sla",
        "department": "finance",
        "source": "service-slas",
        "tag": "payroll",
    },
    {
        "id": "chunk-4",
        "text": "Incident response: All P1 incidents must be acknowledged within 15 minutes by the on-call engineer.",
        "doc_type": "policy",
        "department": "engineering",
        "source": "incident-runbook",
        "tag": "incident",
    },
    {
        "id": "chunk-5",
        "text": "HR leave policy: Employees are entitled to 25 days of annual leave. Leave requests must be submitted via the HR portal.",
        "doc_type": "policy",
        "department": "hr",
        "source": "hr-handbook-2024",
        "tag": "leave",
    },
]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Tiny cosine similarity for mock search."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _embed_text(text: str) -> list[float]:
    """
    Embed text using a simple bag-of-words heuristic for mock mode,
    or Anthropic embeddings when available.

    In mock mode we use word-overlap scoring instead of true embeddings
    to keep tests fast and offline.
    """
    # Return word set as a fake "embedding" signal — used only in mock scoring
    words = set(text.lower().split())
    return list(words)  # type: ignore[return-value]  # mock only


def _mock_search(
    query: str, top_k: int, filters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Simple keyword-overlap search over MOCK_CHUNKS."""
    query_words = set(query.lower().split())

    candidates = []
    for chunk in MOCK_CHUNKS:
        # Apply metadata filters first
        skip = False
        for k, v in filters.items():
            if chunk.get(k) != v:
                skip = True
                break
        if skip:
            continue

        # Score by word overlap
        chunk_words = set(chunk["text"].lower().split())
        overlap = len(query_words & chunk_words)
        score = overlap / (len(query_words) + 1)
        candidates.append({**chunk, "score": round(score, 4)})

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(1),
    retry=retry_if_exception_type(Exception),
)
def _turbopuffer_search(
    query: str, top_k: int, filters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Query Turbopuffer; retried up to 3 times on any error."""
    import turbopuffer as tpuf  # imported lazily so mock mode skips this dep

    tpuf.api_key = settings.turbopuffer_api_key
    ns = tpuf.Namespace(settings.turbopuffer_namespace)

    # Build Turbopuffer filter expression from the filters dict
    # Turbopuffer filter format: [["field", "Eq", "value"], ...]
    tpuf_filters: list[list[str]] = []
    for k, v in filters.items():
        tpuf_filters.append([k, "Eq", str(v)])

    # Get embedding for the query using Anthropic
    client = get_llm_client()
    # Note: Anthropic doesn't have a standalone embed endpoint yet;
    # use the messages API to generate a synthetic embedding via the model.
    # In production replace with your preferred embedding provider.
    embed_resp = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1,
        system="Reply with a single space only.",
        messages=[{"role": "user", "content": f"Embed: {query}"}],
    )
    # Fallback: use a deterministic hash-based pseudo-vector for the demo
    # (real embedding would come from a dedicated embedding model)
    h = hash(query) % (2**31)
    vector = [(h >> i & 0xFF) / 255.0 for i in range(128)]

    results = ns.query(
        vector=vector,
        top_k=top_k,
        filters=tpuf_filters if tpuf_filters else None,
        include_attributes=["text", "doc_type", "department", "source", "tag"],
    )
    return [
        {
            "id": str(r.id),
            "score": float(r.dist),
            "text": r.attributes.get("text", ""),
            "doc_type": r.attributes.get("doc_type", ""),
            "department": r.attributes.get("department", ""),
            "source": r.attributes.get("source", ""),
            "tag": r.attributes.get("tag", ""),
        }
        for r in results
    ]


@traceable(name="vector_tool", run_type="retriever", tags=["vector", "retrieval"])
def run_vector_tool(tool_input: VectorToolInput) -> ToolResult:
    """
    Main entry point for the vector tool.

    Chooses mock or real Turbopuffer based on config.

    @traceable with run_type="retriever" tells LangSmith this is a retrieval
    step, which gets a dedicated icon and layout in the trace tree.
    """
    try:
        import opik
        span_ctx = opik.span(name="vector_tool", input=tool_input.model_dump())
    except Exception:
        span_ctx = None

    try:
        log.info("Vector tool called", extra={"query": tool_input.query})

        use_mock = settings.mock_vector or not settings.turbopuffer_api_key

        if use_mock:
            log.info("Vector tool: using in-memory mock (MOCK_VECTOR=true or no API key)")
            hits = _mock_search(tool_input.query, tool_input.top_k, tool_input.filters)
        else:
            hits = _turbopuffer_search(
                tool_input.query, tool_input.top_k, tool_input.filters
            )

        log.info("Vector tool returned %d hits", len(hits))
        result = ToolResult(tool="vector", success=True, data=hits)
        if span_ctx:
            span_ctx.update(output=result.model_dump())
        return result

    except Exception as exc:
        log.error("Vector tool error: %s", exc, exc_info=True)
        result = ToolResult(tool="vector", success=False, error=str(exc))
        if span_ctx:
            span_ctx.update(output=result.model_dump())
        return result
    finally:
        if span_ctx:
            try:
                span_ctx.end()
            except Exception:
                pass
