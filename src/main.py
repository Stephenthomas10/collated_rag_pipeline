"""
CLI entrypoint for the RAG pipeline.

Multi-file persistent workflow
-------------------------------
rag ingest <folder>   — Parse, chunk, embed, and store all supported documents.
rag query  <question> — Retrieve and rerank chunks from the persistent index.
rag answer <question> — Retrieve, rerank, and generate a grounded answer.
rag reset-index       — Wipe and recreate the vector collection.

Single-file session workflow
-----------------------------
rag chat-file <file>              — Interactive QA loop for one file.
rag ask-file  <file> <question>   — One-shot answer from one file, then exit.

Run ``rag --help`` or ``rag <command> --help`` for full usage.
"""

import logging
from pathlib import Path
from typing import Annotated

import click
import typer

app = typer.Typer(
    name="rag",
    help=(
        "Local RAG pipeline.\n\n"
        "Multi-file: ingest → query / answer\n"
        "Single-file: chat-file / ask-file"
    ),
    add_completion=False,
    no_args_is_help=True,
)


# ── Shared helpers ─────────────────────────────────────────────────────────────


def _init_logging() -> "Settings":  # noqa: F821 (forward ref)
    """Load settings and configure logging before any heavy imports."""
    from src.config.settings import get_settings
    from src.utils.logging_setup import setup_logging

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_file)
    return settings


def _build_retrieval_stack(settings):
    """Instantiate the embedder, store, retriever, and reranker."""
    from src.embeddings.embedder import SentenceTransformerEmbedder
    from src.reranker.reranker import CrossEncoderReranker, NoOpReranker
    from src.retrieval.retriever import Retriever
    from src.vectordb.store import ChromaVectorStore

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store = ChromaVectorStore(settings.chroma_db_path, settings.chroma_collection_name)
    retriever = Retriever(embedder, store, top_k=settings.top_k)
    reranker = (
        CrossEncoderReranker(settings.reranker_model)
        if settings.reranker_enabled
        else NoOpReranker()
    )
    return embedder, store, retriever, reranker


def _print_results(results: list) -> None:
    """Print retrieval results to the terminal."""
    for i, r in enumerate(results, 1):
        score = r.get("reranker_score", r.get("score", 0.0))
        source = r.get("metadata", {}).get("source_path", "unknown")
        typer.echo(f"[{i}] score={score:.4f}  source={source}")
        typer.echo("─" * 60)
        preview = r["text"]
        typer.echo(preview[:500] + (" …" if len(preview) > 500 else ""))
        typer.echo()


# ── Multi-file commands ────────────────────────────────────────────────────────


@app.command()
def ingest(
    folder: Annotated[
        Path,
        typer.Argument(help="Directory containing documents to ingest."),
    ],
    reset: Annotated[
        bool,
        typer.Option("--reset", help="Wipe the existing index before ingesting."),
    ] = False,
) -> None:
    """Parse, chunk, embed, and store all supported files from FOLDER."""
    settings = _init_logging()
    logger = logging.getLogger(__name__)

    from src.chunking.chunker import chunk_document
    from src.embeddings.embedder import SentenceTransformerEmbedder
    from src.parsers.router import ParserRouter
    from src.vectordb.store import ChromaVectorStore

    if not folder.is_dir():
        typer.echo(f"Error: '{folder}' is not a directory.", err=True)
        raise typer.Exit(code=1)

    supported = ParserRouter.supported_extensions()
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in supported)

    if not files:
        typer.echo(
            f"No supported files found in '{folder}'. Supported extensions: {supported}"
        )
        raise typer.Exit(code=0)

    logger.info("Discovered %d file(s) in '%s'.", len(files), folder)

    router = ParserRouter(pdf_strategy=settings.pdf_parser)
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store = ChromaVectorStore(settings.chroma_db_path, settings.chroma_collection_name)

    if reset:
        store.reset()

    all_chunks = []
    failed = 0

    for file_path in files:
        try:
            doc = router.parse(file_path)
            chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
            all_chunks.extend(chunks)
            logger.info("'%s' → %d chunk(s).", file_path.name, len(chunks))
        except Exception as exc:
            logger.warning("Skipping '%s': %s", file_path.name, exc)
            failed += 1

    if not all_chunks:
        typer.echo("No chunks produced — nothing to store.")
        raise typer.Exit(code=0)

    logger.info("Embedding %d chunk(s) …", len(all_chunks))
    texts = [c.text for c in all_chunks]
    embeddings = embedder.embed(texts).tolist()
    store.upsert_chunks(all_chunks, embeddings)

    typer.echo(
        f"Ingested {len(all_chunks)} chunk(s) from "
        f"{len(files) - failed}/{len(files)} file(s). "
        f"Total in index: {store.count()}."
    )


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Query string.")],
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Override the top-k retrieval count."),
    ] = 0,
    no_rerank: Annotated[
        bool,
        typer.Option("--no-rerank", help="Skip the reranking step."),
    ] = False,
) -> None:
    """Retrieve and display the top matching chunks for QUESTION."""
    settings = _init_logging()

    from src.reranker.reranker import NoOpReranker

    _, _, retriever, reranker = _build_retrieval_stack(settings)

    if top_k:
        retriever.top_k = top_k

    if no_rerank:
        reranker = NoOpReranker()

    results = retriever.retrieve(question)
    results = reranker.rerank(
        question,
        results,
        top_k=settings.reranker_top_k if settings.reranker_enabled else None,
    )

    if not results:
        typer.echo("No results found.  Have you run 'rag ingest' yet?")
        return

    typer.echo(f'\nTop {len(results)} result(s) for: "{question}"\n')
    _print_results(results)


@app.command()
def answer(
    question: Annotated[str, typer.Argument(help="Question to answer.")],
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Override the top-k retrieval count."),
    ] = 0,
) -> None:
    """Retrieve context chunks and generate a grounded answer."""
    settings = _init_logging()

    from src.generation.generator import HuggingFaceGenerator

    _, _, retriever, reranker = _build_retrieval_stack(settings)
    generator = HuggingFaceGenerator(
        settings.generation_model,
        max_new_tokens=settings.generation_max_new_tokens,
    )

    if top_k:
        retriever.top_k = top_k

    results = retriever.retrieve(question)
    results = reranker.rerank(
        question,
        results,
        top_k=settings.reranker_top_k if settings.reranker_enabled else None,
    )

    if not results:
        typer.echo("No context retrieved.  Have you run 'rag ingest' yet?")
        return

    generated = generator.generate(question, results)
    typer.echo(f"\nAnswer:\n{generated}\n")


@app.command(name="reset-index")
def reset_index() -> None:
    """Delete and recreate the vector collection (irreversible)."""
    settings = _init_logging()

    from src.vectordb.store import ChromaVectorStore

    confirmed = typer.confirm(
        f"This will permanently delete the '{settings.chroma_collection_name}' "
        "collection. Continue?"
    )
    if not confirmed:
        typer.echo("Aborted.")
        raise typer.Exit(code=0)

    store = ChromaVectorStore(settings.chroma_db_path, settings.chroma_collection_name)
    store.reset()
    typer.echo("Index reset successfully.")


# ── Single-file session commands ───────────────────────────────────────────────


@app.command(name="chat-file")
def chat_file(
    file: Annotated[
        Path,
        typer.Argument(help="Document to load (PDF, CSV, HTML, TXT, MD, DOCX)."),
    ],
    no_generate: Annotated[
        bool,
        typer.Option(
            "--no-generate",
            help="Show retrieved chunks instead of generating an answer.",
        ),
    ] = False,
    top_k: Annotated[
        int,
        typer.Option(
            "--top-k", "-k", help="Number of chunks to retrieve per question."
        ),
    ] = 0,
) -> None:
    """
    Interactive QA loop grounded in a single FILE.

    The file is parsed, embedded, and stored in a temporary index.
    Ask as many questions as you like; type 'exit' or 'quit' to stop.
    The temporary index is deleted automatically when you exit.

    \b
    Special commands during the session:
      exit / quit   — end the session
      clear         — clear the terminal screen
    """
    settings = _init_logging()

    from src.session import FileSession

    resolved = file.resolve()

    if not resolved.is_file():
        typer.echo(f"Error: '{file}' is not a file.", err=True)
        raise typer.Exit(code=1)

    # Build the session (parse + embed + store).
    try:
        session = FileSession(resolved, settings)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if top_k:
        session._retriever.top_k = top_k

    # Optionally load the generation model upfront.
    generator = None
    if not no_generate:
        from src.generation.generator import HuggingFaceGenerator

        try:
            generator = HuggingFaceGenerator(
                settings.generation_model,
                max_new_tokens=settings.generation_max_new_tokens,
            )
        except Exception as exc:
            typer.echo(
                f"Warning: generation model unavailable ({exc}).\n"
                "Falling back to retrieval-only mode.\n",
                err=True,
            )

    # ── Header ────────────────────────────────────────────────────────────────
    typer.echo(f"\nLoaded: {resolved.name}  ({session.chunk_count} chunks)")
    if generator:
        typer.echo("Ask questions about this file. Type 'exit' or 'quit' to stop.\n")
    else:
        typer.echo(
            "Retrieval-only mode — showing top chunks. Type 'exit' or 'quit' to stop.\n"
        )

    # ── REPL ──────────────────────────────────────────────────────────────────
    with session:
        while True:
            try:
                raw = typer.prompt("You")
            except (click.exceptions.Abort, EOFError, KeyboardInterrupt):
                typer.echo("\nGoodbye!")
                break

            question = raw.strip()
            if not question:
                continue

            if question.lower() in {"exit", "quit", "q"}:
                typer.echo("Session closed. Goodbye!")
                break

            if question.lower() == "clear":
                click.clear()
                typer.echo(f"[Active file: {resolved.name}]  Type 'exit' to quit.\n")
                continue

            results = session.retrieve(question)

            if not results:
                typer.echo("No relevant content found for that question.\n")
                continue

            if generator:
                answer_text = generator.generate(question, results)
                typer.echo(f"\nAnswer: {answer_text}\n")
            else:
                typer.echo(f"\nTop {len(results)} chunk(s):\n")
                _print_results(results)


@app.command(name="ask-file")
def ask_file(
    file: Annotated[
        Path,
        typer.Argument(help="Document to load (PDF, CSV, HTML, TXT, MD, DOCX)."),
    ],
    question: Annotated[
        str,
        typer.Argument(help="Question to answer."),
    ],
    no_generate: Annotated[
        bool,
        typer.Option(
            "--no-generate",
            help="Show retrieved chunks instead of generating an answer.",
        ),
    ] = False,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Number of chunks to retrieve."),
    ] = 0,
) -> None:
    """
    Answer a single QUESTION grounded in FILE, then exit.

    The file is parsed and embedded into a temporary index that is
    automatically deleted after the answer is returned.
    """
    settings = _init_logging()

    from src.session import FileSession

    resolved = file.resolve()

    if not resolved.is_file():
        typer.echo(f"Error: '{file}' is not a file.", err=True)
        raise typer.Exit(code=1)

    try:
        session = FileSession(resolved, settings)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if top_k:
        session._retriever.top_k = top_k

    typer.echo(f"File: {resolved.name}  ({session.chunk_count} chunks)\n")

    with session:
        results = session.retrieve(question)

        if not results:
            typer.echo("No relevant content found.")
            return

        if no_generate:
            _print_results(results)
            return

        from src.generation.generator import HuggingFaceGenerator

        try:
            generator = HuggingFaceGenerator(
                settings.generation_model,
                max_new_tokens=settings.generation_max_new_tokens,
            )
            answer_text = generator.generate(question, results)
            typer.echo(f"Answer: {answer_text}\n")
        except Exception as exc:
            typer.echo(
                f"Generation failed ({exc}); showing retrieved chunks instead.\n",
                err=True,
            )
            _print_results(results)


if __name__ == "__main__":
    app()
