"""
Streamlit UI for single-file RAG question answering.

Usage
-----
::

    uv run streamlit run app.py

Workflow
--------
1. Upload a document (PDF, CSV, HTML, TXT, MD, DOCX).
2. Click **Index file** — the file is parsed, chunked, embedded, and stored in
   a temporary ChromaDB collection isolated to this session.
3. Type a question and click **Ask** (or press Enter).
4. Toggle *Generate answer* / *Retrieval only* to switch modes.
5. Click **Clear session** to drop the temporary collection and upload a new
   file.

New in this version
-------------------
- Query classification (generic / document) — generic queries bypass retrieval.
- LangGraph orchestration (configurable via ``GRAPH_ENABLED``).
- Token usage reporting: per-query, per-chunk, context, answer, and total.
- Reranking status shown in the chunk expander header.

All heavy state (``FileSession``, ``HuggingFaceGenerator``) lives in
``st.session_state`` so it persists across Streamlit re-runs within the same
browser session without being recreated on every widget interaction.
"""

import tempfile
import time
from pathlib import Path

import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG — Single-file Q&A",
    page_icon="📄",
    layout="centered",
)

# ── Session state initialisation ───────────────────────────────────────────────

_STATE_DEFAULTS: dict = {
    "session": None,  # active FileSession | None
    "generator": None,  # HuggingFaceGenerator | None
    "chat_history": [],  # list[dict]
    "indexed_name": None,  # str — display name of the indexed file
    "indexed_chunks": 0,  # int — chunk count from last index run
    "generate_mode": True,  # bool — True = generate answer, False = chunks only
    "status_msg": "",  # one-line status shown under the header
    "status_kind": "info",  # one of: success, info, error
    "_tmp_dir": None,  # tempfile.TemporaryDirectory — kept alive here
}

for key, default in _STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ────────────────────────────────────────────────────────────────────


def _load_settings():
    """Return the application settings and configure logging."""
    from src.config.settings import get_settings
    from src.utils.logging_setup import setup_logging

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_file)
    return settings


@st.cache_resource
def _cached_settings():
    """Load settings once per Streamlit process."""
    return _load_settings()


def _set_status(message: str, kind: str = "info") -> None:
    """Store a UI status message."""
    st.session_state.status_msg = message
    st.session_state.status_kind = kind


def _close_active_session() -> None:
    """Drop the current FileSession and clear all derived state."""
    if st.session_state.session is not None:
        try:
            st.session_state.session.close()
        except Exception:
            pass
        st.session_state.session = None

    st.session_state.generator = None
    st.session_state.chat_history = []
    st.session_state.indexed_name = None
    st.session_state.indexed_chunks = 0

    if st.session_state._tmp_dir is not None:
        try:
            st.session_state._tmp_dir.cleanup()
        except Exception:
            pass
        st.session_state._tmp_dir = None


def _index_file(uploaded_file) -> None:
    """
    Save *uploaded_file* to a temp dir, create a FileSession, and update
    session state. Closes any previously active session first.
    """
    from src.session import FileSession

    _close_active_session()

    tmp_dir = tempfile.TemporaryDirectory()
    st.session_state._tmp_dir = tmp_dir

    tmp_path = Path(tmp_dir.name) / uploaded_file.name
    tmp_path.write_bytes(uploaded_file.getvalue())

    settings = _cached_settings()

    t0 = time.perf_counter()
    try:
        session = FileSession(tmp_path, settings)
    except (ValueError, FileNotFoundError) as exc:
        _set_status(f"Could not index file: {exc}", "error")
        _close_active_session()
        return
    except Exception as exc:
        _set_status(f"Unexpected indexing error: {exc}", "error")
        _close_active_session()
        return

    elapsed = time.perf_counter() - t0

    st.session_state.session = session
    st.session_state.indexed_name = uploaded_file.name
    st.session_state.indexed_chunks = session.chunk_count

    _set_status(
        f"Session ready — {session.chunk_count} chunk(s) indexed in {elapsed:.1f}s.",
        "success",
    )


def _get_generator():
    """
    Return a cached generator for the configured LLM provider.

    Uses the factory so the correct provider (HuggingFace or Groq) is
    selected based on ``LLM_PROVIDER`` in settings.  For HuggingFace, the
    model is downloaded on first use (shown with a spinner); for Groq the
    client is instantiated immediately.
    """
    if st.session_state.generator is None:
        from src.generation.factory import make_generator

        settings = _cached_settings()
        provider = settings.llm_provider

        if not settings.generate_mode if hasattr(settings, "generate_mode") else False:
            return None

        if provider == "groq" and not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. " "Add it to .env: GROQ_API_KEY=gsk_..."
            )

        spinner_msg = (
            "Loading generation model (first use only)…"
            if provider == "huggingface"
            else f"Connecting to Groq ({settings.groq_model})…"
        )
        with st.spinner(spinner_msg):
            st.session_state.generator = make_generator(settings)
    return st.session_state.generator


def _run_inline_pipeline(
    question: str,
    session,
    settings,
    generator,
    generate_mode: bool,
) -> dict:
    """
    Run the full query pipeline inline (no LangGraph).

    Used when ``GRAPH_ENABLED=false``.  Produces the same result dict shape as
    ``run_rag_graph`` so the rendering code is identical in both paths.
    """
    from src.classification.query_classifier import QueryClassifier, QueryType
    from src.utils.token_counter import TokenCounter

    query_type = QueryClassifier().classify(question)
    metadata: dict = {}

    if query_type == QueryType.GENERIC:
        answer = (
            "Hello! I'm your document assistant. "
            "Ask me anything about your uploaded document."
        )
        chunks: list = []
        metadata["retrieval_skipped"] = True
    else:
        try:
            raw = session._retriever.retrieve(question)
            top_k = settings.reranker_top_k if settings.reranker_enabled else None
            chunks = session._reranker.rerank(question, raw, top_k=top_k)
            metadata = {
                "chunks_before_rerank": len(raw),
                "chunks_after_rerank": len(chunks),
                "reranker_used": settings.reranker_enabled,
            }
        except Exception as exc:
            return {
                "query_type": query_type.value,
                "retrieved_chunks": [],
                "reranked_chunks": [],
                "answer": f"Retrieval error: {exc}",
                "token_usage": {},
                "metadata": {},
            }

        if generate_mode and generator is not None and chunks:
            try:
                answer = generator.generate(question, chunks)
                # Optional validation pass
                if settings.answer_validation_enabled and answer:
                    try:
                        from src.generation.validator import AnswerValidator

                        validator = AnswerValidator(
                            api_key=settings.groq_api_key,
                            model=settings.groq_model,
                        )
                        answer = validator.validate(question, chunks, answer)
                        metadata["validation_used"] = True
                    except Exception as val_exc:
                        metadata["validation_used"] = False
                        metadata["validation_error"] = str(val_exc)
            except Exception as exc:
                answer = f"Generation failed: {exc}"
        else:
            answer = None

        provider = (
            getattr(generator, "provider", settings.llm_provider)
            if generator
            else settings.llm_provider
        )
        metadata["provider"] = provider

    usage = TokenCounter().count_usage(question, chunks, answer)

    return {
        "query_type": query_type.value,
        "retrieved_chunks": chunks,
        "reranked_chunks": chunks,
        "answer": answer,
        "token_usage": {
            "query_tokens": usage.query_tokens,
            "chunk_token_counts": usage.chunk_token_counts,
            "context_tokens": usage.context_tokens,
            "answer_tokens": usage.answer_tokens,
            "total_tokens": usage.total_tokens,
        },
        "metadata": metadata,
    }


def _ask(question: str) -> None:
    """Classify, retrieve, and optionally generate an answer for *question*."""
    session = st.session_state.session
    if session is None:
        _set_status("No file indexed. Upload and index a file first.", "error")
        return

    settings = _cached_settings()

    # Pre-load generator if needed (avoids spinner inside graph call)
    generator = None
    if st.session_state.generate_mode:
        try:
            generator = _get_generator()
        except Exception as exc:
            _set_status(f"Generation model unavailable ({exc}).", "error")

    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": question})

    try:
        if settings.graph_enabled:
            from src.orchestration.graph import run_rag_graph

            result = run_rag_graph(
                query=question,
                session=session,
                settings=settings,
                generator=generator,
                generate_mode=st.session_state.generate_mode,
            )
        else:
            result = _run_inline_pipeline(
                question,
                session,
                settings,
                generator,
                st.session_state.generate_mode,
            )
    except Exception as exc:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": f"Pipeline error: {exc}",
                "chunks": [],
                "query_type": "unknown",
                "token_usage": {},
                "metadata": {},
            }
        )
        _set_status(f"Pipeline error: {exc}", "error")
        return

    chunks = result.get("reranked_chunks") or result.get("retrieved_chunks") or []
    answer = result.get("answer")
    query_type = result.get("query_type", "unknown")
    token_usage = result.get("token_usage", {})
    metadata = result.get("metadata", {})

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer,
            "chunks": chunks,
            "query_type": query_type,
            "token_usage": token_usage,
            "metadata": metadata,
        }
    )

    if query_type == "generic":
        _set_status("Generic query answered (retrieval skipped).", "info")
    elif answer is not None:
        _set_status("Answer generated.", "success")
    else:
        _set_status("Retrieved relevant chunks.", "success")


# ── Layout ─────────────────────────────────────────────────────────────────────

st.title("📄 Single-file Q&A")
st.caption(
    "Upload a document, index it, then ask questions. "
    "The temporary index is deleted when you clear the session."
)

# ── Sidebar — file upload + controls ──────────────────────────────────────────

with st.sidebar:
    st.header("Document")

    uploaded = st.file_uploader(
        "Choose a file",
        type=["pdf", "csv", "html", "htm", "txt", "md", "docx"],
        help="Supported: PDF, CSV, HTML, TXT, Markdown, DOCX",
    )

    col_idx, col_clr = st.columns(2)
    with col_idx:
        index_clicked = st.button(
            "Index file",
            disabled=(uploaded is None),
            use_container_width=True,
            type="primary",
        )
    with col_clr:
        clear_clicked = st.button(
            "Clear session",
            disabled=(st.session_state.session is None),
            use_container_width=True,
        )

    st.divider()
    st.header("Mode")
    st.session_state.generate_mode = st.toggle(
        "Generate answer",
        value=st.session_state.generate_mode,
        help=(
            "ON — run the generation model to produce a natural-language answer.\n"
            "OFF — show raw retrieved chunks only (faster)."
        ),
    )

    mode_label = (
        "Generate answer" if st.session_state.generate_mode else "Retrieval only"
    )
    st.caption(f"Current mode: **{mode_label}**")

    st.divider()
    st.header("Session info")
    settings_info = _cached_settings()

    # ── Provider info (always visible) ────────────────────────────────────────
    provider = settings_info.llm_provider
    if provider == "groq":
        model_display = settings_info.groq_model
        provider_label = f"groq · {model_display}"
    else:
        model_display = settings_info.generation_model.split("/")[-1]
        provider_label = f"huggingface · {model_display}"

    st.caption(f"Provider: **{provider_label}**")

    if provider == "groq" and not settings_info.groq_api_key:
        st.warning("⚠️ GROQ_API_KEY is not set — generation will fail.")

    if settings_info.answer_validation_enabled:
        st.caption(
            f"Validation: **enabled** ({settings_info.answer_validation_provider})"
        )

    if st.session_state.indexed_name:
        st.divider()
        st.markdown(f"**File:** {st.session_state.indexed_name}")
        suffix = Path(st.session_state.indexed_name).suffix.lower().lstrip(".")
        st.markdown(f"**Type:** {suffix.upper()}")
        st.markdown(f"**Chunks:** {st.session_state.indexed_chunks}")
        st.markdown(
            f"**Reranker:** {'enabled' if settings_info.reranker_enabled else 'disabled'}"
        )
        st.markdown(
            f"**Pipeline:** {'LangGraph' if settings_info.graph_enabled else 'inline'}"
        )
    else:
        st.caption("No file indexed.")

# ── Handle button actions ──────────────────────────────────────────────────────

if index_clicked and uploaded is not None:
    with st.spinner(f"Indexing {uploaded.name}…"):
        _index_file(uploaded)
    st.rerun()

if clear_clicked:
    _close_active_session()
    _set_status("Session cleared.", "info")
    st.rerun()

# ── Status banner ──────────────────────────────────────────────────────────────

if st.session_state.status_msg:
    if st.session_state.status_kind == "success":
        st.success(st.session_state.status_msg)
    elif st.session_state.status_kind == "error":
        st.error(st.session_state.status_msg)
    else:
        st.info(st.session_state.status_msg)

# ── Chat area ──────────────────────────────────────────────────────────────────

if st.session_state.session is None:
    st.info("Upload a file using the sidebar and click **Index file** to get started.")
else:
    with st.form(key="question_form", clear_on_submit=True):
        question_input = st.text_input(
            "Your question",
            placeholder="Ask anything about the document…",
            label_visibility="collapsed",
        )
        ask_submitted = st.form_submit_button(
            "Ask",
            use_container_width=True,
            type="primary",
        )

    if ask_submitted and question_input.strip():
        with st.spinner("Thinking…"):
            _ask(question_input.strip())

    for entry in reversed(st.session_state.chat_history):
        if entry["role"] == "user":
            with st.chat_message("user"):
                st.write(entry["content"])
        else:
            with st.chat_message("assistant"):
                chunks = entry.get("chunks", [])
                answer = entry.get("content")
                query_type = entry.get("query_type", "")
                token_usage = entry.get("token_usage", {})
                metadata = entry.get("metadata", {})

                # ── Query type + provider badges ─────────────────────────────
                badge_parts: list[str] = []
                if query_type:
                    badge = (
                        ":blue[generic]"
                        if query_type == "generic"
                        else ":green[document]"
                    )
                    badge_parts.append(f"**Query type:** {badge}")
                provider_meta = metadata.get("provider", "")
                if provider_meta:
                    badge_parts.append(f"**Provider:** `{provider_meta}`")
                if metadata.get("validation_used"):
                    badge_parts.append("**Validation:** :orange[applied]")
                if badge_parts:
                    st.markdown(" · ".join(badge_parts))

                # ── Answer text ─────────────────────────────────────────────
                if answer is not None:
                    st.write(answer)

                # ── Token usage summary ─────────────────────────────────────
                if token_usage:
                    q_tok = token_usage.get("query_tokens", 0)
                    c_tok = token_usage.get("context_tokens", 0)
                    a_tok = token_usage.get("answer_tokens", 0)
                    t_tok = token_usage.get("total_tokens", 0)
                    st.caption(
                        f"📊 Query: **{q_tok}** tokens · "
                        f"Context: **{c_tok}** tokens · "
                        f"Answer: **{a_tok}** tokens · "
                        f"Total: **{t_tok}** tokens"
                    )

                # ── Retrieved chunks expander ────────────────────────────────
                if chunks:
                    chunk_token_counts = token_usage.get("chunk_token_counts", [])
                    reranker_used = metadata.get("reranker_used", False)
                    chunks_before = metadata.get("chunks_before_rerank", len(chunks))

                    expander_label = f"Retrieved chunks ({len(chunks)}"
                    if reranker_used and chunks_before > len(chunks):
                        expander_label += f", reranked from {chunks_before}"
                    expander_label += ")"

                    with st.expander(
                        expander_label,
                        expanded=(answer is None),
                    ):
                        for i, chunk in enumerate(chunks, 1):
                            score = chunk.get("reranker_score", chunk.get("score", 0.0))
                            source = chunk.get("metadata", {}).get(
                                "source_path", "unknown"
                            )
                            chunk_tokens = (
                                chunk_token_counts[i - 1]
                                if i - 1 < len(chunk_token_counts)
                                else 0
                            )
                            st.markdown(
                                f"**[{i}]** score=`{score:.4f}` · "
                                f"source=`{Path(source).name}` · "
                                f"tokens=`{chunk_tokens}`"
                            )
                            preview = chunk["text"]
                            st.text(
                                preview[:600] + (" …" if len(preview) > 600 else "")
                            )
                            if i < len(chunks):
                                st.divider()
