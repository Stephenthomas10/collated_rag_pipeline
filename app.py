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
    Return a cached HuggingFaceGenerator. Loaded lazily on first use so the
    embedding model can finish before the generation model starts.
    """
    if st.session_state.generator is None:
        from src.generation.generator import HuggingFaceGenerator

        settings = _cached_settings()
        with st.spinner("Loading generation model (first use only)…"):
            st.session_state.generator = HuggingFaceGenerator(
                settings.generation_model,
                max_new_tokens=settings.generation_max_new_tokens,
            )
    return st.session_state.generator


def _ask(question: str) -> None:
    """Retrieve, and optionally generate, an answer for *question*."""
    session = st.session_state.session
    if session is None:
        _set_status("No file indexed. Upload and index a file first.", "error")
        return

    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": question,
        }
    )

    try:
        results = session.retrieve(question)
    except Exception as exc:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": f"Retrieval error: {exc}",
                "chunks": [],
            }
        )
        _set_status("Retrieval failed.", "error")
        return

    if not results:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": "No relevant content found in the document.",
                "chunks": [],
            }
        )
        _set_status("No relevant chunks found.", "info")
        return

    if st.session_state.generate_mode:
        try:
            generator = _get_generator()
            answer = generator.generate(question, results)
        except Exception as exc:
            answer = f"Generation failed: {exc}"
            _set_status("Generation failed.", "error")
        else:
            _set_status("Answer generated.", "success")
    else:
        answer = None
        _set_status("Retrieved relevant chunks.", "success")

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer,
            "chunks": results,
        }
    )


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
    if st.session_state.indexed_name:
        st.markdown(f"**File:** {st.session_state.indexed_name}")
        suffix = Path(st.session_state.indexed_name).suffix.lower().lstrip(".")
        st.markdown(f"**Type:** {suffix.upper()}")
        st.markdown(f"**Chunks:** {st.session_state.indexed_chunks}")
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
        with st.spinner("Retrieving…"):
            _ask(question_input.strip())

    for entry in reversed(st.session_state.chat_history):
        if entry["role"] == "user":
            with st.chat_message("user"):
                st.write(entry["content"])
        else:
            with st.chat_message("assistant"):
                chunks = entry.get("chunks", [])
                answer = entry.get("content")

                if answer is not None:
                    st.write(answer)

                if chunks:
                    with st.expander(
                        f"Retrieved chunks ({len(chunks)})",
                        expanded=(answer is None),
                    ):
                        for i, chunk in enumerate(chunks, 1):
                            score = chunk.get(
                                "reranker_score",
                                chunk.get("score", 0.0),
                            )
                            source = chunk.get("metadata", {}).get(
                                "source_path",
                                "unknown",
                            )
                            st.markdown(
                                f"**[{i}]** score=`{score:.4f}` · "
                                f"source=`{Path(source).name}`"
                            )
                            preview = chunk["text"]
                            st.text(
                                preview[:600] + (" …" if len(preview) > 600 else "")
                            )
                            if i < len(chunks):
                                st.divider()
