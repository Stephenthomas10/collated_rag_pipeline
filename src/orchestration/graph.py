"""
LangGraph-based orchestration for the RAG query pipeline.

Graph topology
--------------

             START
               │
       classify_query
      /               \\
answer_generic      retrieve_chunks
      \\               │
       \\          rerank_chunks
        \\              │
         \\        generate_answer
          \\            │
           \\    [validation enabled?]
            \\   yes /        \\ no
             \\ /              \\
        validate_answer    (skip)
              \\              /
               compute_tokens
                    │
                   END

Nodes
-----
classify_query   — heuristic generic/document decision
answer_generic   — lightweight canned reply for conversational queries
retrieve_chunks  — vector-DB embedding retrieval
rerank_chunks    — cross-encoder reranking
generate_answer  — LLM generation (HuggingFace or Groq, via provider)
validate_answer  — optional Groq-powered grounding check + polish
compute_tokens   — tiktoken / Groq API token accounting

The graph state carries all inter-node data.  Heavy Python objects (session,
generator, settings) are threaded through the initial state so each node can
use them without re-instantiation.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


# ── Graph state ────────────────────────────────────────────────────────────────


class GraphState(TypedDict):
    """Typed state shared across all graph nodes."""

    query: str
    query_type: str  # "generic" | "document"
    settings: Any  # Settings instance
    session: Any  # FileSession | None
    generator: Any  # generator implementing GeneratorProtocol
    generate_mode: bool
    retrieved_chunks: list
    reranked_chunks: list
    answer: str | None
    token_usage: dict  # token counts, possibly augmented with Groq API usage
    metadata: dict  # diagnostics: chunk counts, provider, validation flag


# ── Node functions ─────────────────────────────────────────────────────────────


def _classify_query(state: GraphState) -> dict:
    """Classify the query as generic or document-specific."""
    from src.classification.query_classifier import QueryClassifier

    query_type = QueryClassifier().classify(state["query"])
    logger.info("Query classified as '%s': '%s'", query_type.value, state["query"][:80])
    return {"query_type": query_type.value}


def _answer_generic(state: GraphState) -> dict:
    """Return a friendly canned response for conversational queries."""
    q = state["query"].lower().strip().rstrip("?!.,")

    greetings = {"hi", "hello", "hey", "howdy", "greetings", "yo", "sup"}
    thanks_words = {
        "thanks",
        "thank you",
        "ty",
        "thx",
        "thank you very much",
        "thanks a lot",
    }
    farewells = {"bye", "goodbye", "see you", "see ya", "ciao"}

    if any(g in q for g in greetings):
        response = (
            "Hello! I'm your document assistant. "
            "Upload a file and ask me anything about it."
        )
    elif any(t in q for t in thanks_words):
        response = (
            "You're welcome! Feel free to ask more questions about your document."
        )
    elif any(f in q for f in farewells):
        response = "Goodbye! Come back any time you need help with a document."
    else:
        response = (
            "I'm your document assistant. "
            "Ask me questions about an uploaded file and I'll do my best to help."
        )

    logger.info("Generic response returned for query: '%s'", state["query"][:80])
    return {
        "answer": response,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "metadata": {**state.get("metadata", {}), "retrieval_skipped": True},
    }


def _retrieve_chunks(state: GraphState) -> dict:
    """Embed the query and fetch the top-k candidate chunks."""
    session = state["session"]
    if session is None:
        logger.warning("No active session — cannot retrieve chunks.")
        return {"retrieved_chunks": []}

    raw = session._retriever.retrieve(state["query"])
    logger.info("Retrieved %d raw chunk(s).", len(raw))
    return {
        "retrieved_chunks": raw,
        "metadata": {
            **state.get("metadata", {}),
            "chunks_before_rerank": len(raw),
        },
    }


def _rerank_chunks(state: GraphState) -> dict:
    """Re-score retrieved chunks with the cross-encoder reranker."""
    session = state["session"]
    settings = state["settings"]
    raw = state["retrieved_chunks"]

    if session is None or not raw:
        return {"reranked_chunks": raw}

    top_k = settings.reranker_top_k if settings.reranker_enabled else None
    reranked = session._reranker.rerank(state["query"], raw, top_k=top_k)

    logger.info(
        "Reranking: %d → %d chunk(s) (enabled=%s).",
        len(raw),
        len(reranked),
        settings.reranker_enabled,
    )
    return {
        "reranked_chunks": reranked,
        "metadata": {
            **state.get("metadata", {}),
            "chunks_after_rerank": len(reranked),
            "reranker_used": settings.reranker_enabled,
        },
    }


def _generate_answer(state: GraphState) -> dict:
    """Generate a grounded answer via the configured provider."""
    chunks = state["reranked_chunks"]

    if not chunks:
        return {"answer": "No relevant content found in the document."}

    if not state.get("generate_mode", True) or state["generator"] is None:
        logger.info("Generation skipped (retrieval-only mode or no generator).")
        return {"answer": None}

    generator = state["generator"]
    provider = getattr(generator, "provider", "huggingface")

    try:
        answer = generator.generate(state["query"], chunks)
        logger.info(
            "Answer generated (%d chars) via provider='%s'.", len(answer), provider
        )
        # Propagate Groq API usage metadata if available
        groq_usage = getattr(generator, "last_usage", None) or {}
        meta_update: dict = {
            **state.get("metadata", {}),
            "provider": provider,
        }
        if groq_usage:
            meta_update["groq_api_usage"] = groq_usage
        return {"answer": answer, "metadata": meta_update}
    except Exception as exc:
        logger.error("Generation failed: %s", exc)
        return {
            "answer": f"Generation failed: {exc}",
            "metadata": {
                **state.get("metadata", {}),
                "provider": provider,
                "generation_error": str(exc),
            },
        }


def _validate_answer(state: GraphState) -> dict:
    """
    Optionally validate and polish the draft answer using a Groq LLM.

    Skipped automatically if:
    - ``answer_validation_enabled`` is False (routing prevents us reaching here)
    - answer is None or empty
    - context chunks are empty
    - Groq API key is missing or validation raises

    Always returns the original answer on any error — never silences a response.
    """
    settings = state["settings"]
    answer = state.get("answer")
    chunks = state.get("reranked_chunks", [])

    if not answer or not chunks:
        return {}

    try:
        from src.generation.validator import AnswerValidator

        validator = AnswerValidator(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
        )
        validated = validator.validate(state["query"], chunks, answer)
        changed = validated != answer
        logger.info("Validation complete (changed=%s).", changed)
        return {
            "answer": validated,
            "metadata": {
                **state.get("metadata", {}),
                "validation_used": True,
                "validation_changed": changed,
            },
        }
    except Exception as exc:
        logger.warning("Answer validation skipped: %s", exc)
        return {
            "metadata": {
                **state.get("metadata", {}),
                "validation_used": False,
                "validation_error": str(exc),
            }
        }


def _compute_tokens(state: GraphState) -> dict:
    """
    Count tokens for query, context chunks, and answer.

    Prefers Groq API completion_tokens for the answer when available
    (stored in metadata by ``_generate_answer``), then falls back to
    local tiktoken counting.
    """
    from src.utils.token_counter import TokenCounter

    counter = TokenCounter()
    chunks = state.get("reranked_chunks") or state.get("retrieved_chunks") or []
    usage = counter.count_usage(
        query=state["query"],
        chunks=chunks,
        answer=state.get("answer"),
    )

    # Use Groq API answer token count when available (more accurate)
    groq_usage = state.get("metadata", {}).get("groq_api_usage", {})
    if groq_usage.get("completion_tokens"):
        answer_tokens = groq_usage["completion_tokens"]
        total_tokens = usage.query_tokens + usage.context_tokens + answer_tokens
    else:
        answer_tokens = usage.answer_tokens
        total_tokens = usage.total_tokens

    token_usage: dict = {
        "query_tokens": usage.query_tokens,
        "chunk_token_counts": usage.chunk_token_counts,
        "context_tokens": usage.context_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total_tokens,
    }
    if groq_usage:
        token_usage["groq_api_usage"] = groq_usage

    return {"token_usage": token_usage}


# ── Routing ────────────────────────────────────────────────────────────────────


def _route_query(state: GraphState) -> str:
    """Conditional edge: route generic queries around the retrieval path."""
    return "answer_generic" if state["query_type"] == "generic" else "retrieve_chunks"


def _route_after_generate(state: GraphState) -> str:
    """Conditional edge: route to validation or directly to token counting."""
    settings = state["settings"]
    answer = state.get("answer")
    # Only validate document queries with a non-empty answer and chunks
    if (
        getattr(settings, "answer_validation_enabled", False)
        and answer
        and state.get("query_type") == "document"
        and state.get("reranked_chunks")
    ):
        return "validate_answer"
    return "compute_tokens"


# ── Graph builder ──────────────────────────────────────────────────────────────


def build_rag_graph():
    """
    Compile and return the RAG LangGraph.

    Raises
    ------
    RuntimeError
        If ``langgraph`` is not installed.
    """
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:
        raise RuntimeError("langgraph is not installed. Run: uv add langgraph") from exc

    workflow = StateGraph(GraphState)

    workflow.add_node("classify_query", _classify_query)
    workflow.add_node("answer_generic", _answer_generic)
    workflow.add_node("retrieve_chunks", _retrieve_chunks)
    workflow.add_node("rerank_chunks", _rerank_chunks)
    workflow.add_node("generate_answer", _generate_answer)
    workflow.add_node("validate_answer", _validate_answer)
    workflow.add_node("compute_tokens", _compute_tokens)

    workflow.set_entry_point("classify_query")

    workflow.add_conditional_edges(
        "classify_query",
        _route_query,
        {
            "answer_generic": "answer_generic",
            "retrieve_chunks": "retrieve_chunks",
        },
    )
    workflow.add_edge("answer_generic", "compute_tokens")
    workflow.add_edge("retrieve_chunks", "rerank_chunks")
    workflow.add_edge("rerank_chunks", "generate_answer")
    workflow.add_conditional_edges(
        "generate_answer",
        _route_after_generate,
        {
            "validate_answer": "validate_answer",
            "compute_tokens": "compute_tokens",
        },
    )
    workflow.add_edge("validate_answer", "compute_tokens")
    workflow.add_edge("compute_tokens", END)

    return workflow.compile()


# ── Module-level graph cache ───────────────────────────────────────────────────

_GRAPH = None  # compiled once per process; reused across calls


# ── Public API ─────────────────────────────────────────────────────────────────


def run_rag_graph(
    query: str,
    session: Any,
    settings: Any,
    generator: Any = None,
    generate_mode: bool = True,
) -> GraphState:
    """
    Run the RAG graph for *query* and return the final state.

    Parameters
    ----------
    query:
        User query string.
    session:
        Active ``FileSession`` instance.
    settings:
        Application ``Settings`` instance.
    generator:
        Generator implementing ``GeneratorProtocol`` (``HuggingFaceGenerator``
        or ``GroqGenerator``).  Only required when ``generate_mode=True``.
    generate_mode:
        When ``False``, the generation node is a no-op and raw chunks are
        returned instead.

    Returns
    -------
    GraphState:
        Final graph state with all fields populated.
    """
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_rag_graph()

    initial_state: GraphState = {
        "query": query,
        "query_type": "",
        "settings": settings,
        "session": session,
        "generator": generator,
        "generate_mode": generate_mode,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "answer": None,
        "token_usage": {},
        "metadata": {},
    }

    return _GRAPH.invoke(initial_state)
