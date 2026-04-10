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

New in this version
-------------------
- Query classification (generic / document) displayed for every query.
- LangGraph orchestration for single-file commands (toggleable via config).
- Token usage summary printed after every retrieval/answer step.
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


def _print_token_summary(token_usage: dict) -> None:
    """Print a compact token usage summary."""
    groq_note = ""
    if token_usage.get("groq_api_usage"):
        groq_note = "  (answer tokens from Groq API)"
    typer.echo(
        f"  Query tokens:   {token_usage.get('query_tokens', 0)}\n"
        f"  Context tokens: {token_usage.get('context_tokens', 0)}\n"
        f"  Answer tokens:  {token_usage.get('answer_tokens', 0)}{groq_note}\n"
        f"  Total tokens:   {token_usage.get('total_tokens', 0)}"
    )


def _print_provider_info(settings) -> None:
    """Print active LLM provider and validation status."""
    provider = settings.llm_provider
    if provider == "groq":
        typer.echo("  Provider:       groq")
        typer.echo(f"  Model:          {settings.groq_model}")
    else:
        typer.echo("  Provider:       huggingface")
        typer.echo(f"  Model:          {settings.generation_model}")
    if settings.answer_validation_enabled:
        typer.echo(f"  Validation:     enabled ({settings.answer_validation_provider})")


def _print_graph_result(result: dict, retrieval_only: bool = False) -> None:
    """Render a graph result dict to the terminal."""
    query_type = result.get("query_type", "unknown")
    token_usage = result.get("token_usage", {})
    metadata = result.get("metadata", {})
    answer = result.get("answer")
    reranked = result.get("reranked_chunks", [])

    typer.echo(f"\n  Query type:     {query_type}")

    if query_type == "generic":
        typer.echo("  Retrieval:      skipped")
    else:
        before = metadata.get("chunks_before_rerank", 0)
        after = metadata.get("chunks_after_rerank", before)
        reranker_used = metadata.get("reranker_used", False)
        typer.echo(f"  Retrieved:      {before} chunk(s)")
        if reranker_used:
            typer.echo(f"  Reranked to:    {after} chunk(s)")

    typer.echo("")

    if answer is not None:
        typer.echo(f"Answer:\n{answer}\n")
    elif query_type == "document" and reranked:
        typer.echo(f"Top {len(reranked)} chunk(s):\n")
        _print_results(reranked)

    _print_token_summary(token_usage)
    typer.echo("")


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

    from src.classification.query_classifier import QueryClassifier
    from src.reranker.reranker import NoOpReranker
    from src.utils.token_counter import TokenCounter

    _, _, retriever, reranker = _build_retrieval_stack(settings)

    if top_k:
        retriever.top_k = top_k

    if no_rerank:
        reranker = NoOpReranker()

    # ── Classify ──────────────────────────────────────────────────────────────
    query_type = QueryClassifier().classify(question)
    typer.echo(f"\n  Query type: {query_type.value}")

    if query_type.value == "generic":
        typer.echo("  Retrieval:  skipped (conversational query)\n")
        usage = TokenCounter().count_usage(question, [])
        _print_token_summary(
            {
                "query_tokens": usage.query_tokens,
                "context_tokens": 0,
                "answer_tokens": 0,
                "total_tokens": usage.total_tokens,
            }
        )
        typer.echo("")
        return

    results = retriever.retrieve(question)
    before = len(results)
    results = reranker.rerank(
        question,
        results,
        top_k=settings.reranker_top_k if settings.reranker_enabled else None,
    )
    after = len(results)

    if not results:
        typer.echo("No results found.  Have you run 'rag ingest' yet?")
        return

    typer.echo(f"  Retrieved:  {before} chunk(s)")
    if settings.reranker_enabled and not no_rerank:
        typer.echo(f"  Reranked to:{after} chunk(s)")

    typer.echo(f'\nTop {after} result(s) for: "{question}"\n')
    _print_results(results)

    usage = TokenCounter().count_usage(question, results)
    _print_token_summary(
        {
            "query_tokens": usage.query_tokens,
            "context_tokens": usage.context_tokens,
            "answer_tokens": 0,
            "total_tokens": usage.total_tokens,
        }
    )
    typer.echo("")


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

    from src.classification.query_classifier import QueryClassifier
    from src.generation.factory import make_generator
    from src.utils.token_counter import TokenCounter

    _, _, retriever, reranker = _build_retrieval_stack(settings)
    generator = make_generator(settings)

    if top_k:
        retriever.top_k = top_k

    # ── Classify ──────────────────────────────────────────────────────────────
    query_type = QueryClassifier().classify(question)
    typer.echo(f"\n  Query type: {query_type.value}")
    _print_provider_info(settings)

    if query_type.value == "generic":
        response = "Hello! I'm your document assistant. Ask me a question about your indexed documents."
        typer.echo("  Retrieval:  skipped (conversational query)\n")
        typer.echo(f"Answer:\n{response}\n")
        usage = TokenCounter().count_usage(question, [], response)
        _print_token_summary(
            {
                "query_tokens": usage.query_tokens,
                "context_tokens": 0,
                "answer_tokens": usage.answer_tokens,
                "total_tokens": usage.total_tokens,
            }
        )
        typer.echo("")
        return

    results = retriever.retrieve(question)
    before = len(results)
    results = reranker.rerank(
        question,
        results,
        top_k=settings.reranker_top_k if settings.reranker_enabled else None,
    )
    after = len(results)

    typer.echo(f"  Retrieved:  {before} chunk(s)")
    if settings.reranker_enabled:
        typer.echo(f"  Reranked to:{after} chunk(s)")

    if not results:
        typer.echo("No context retrieved.  Have you run 'rag ingest' yet?")
        return

    generated = generator.generate(question, results)

    # Optional validation
    if settings.answer_validation_enabled and generated:
        from src.generation.factory import make_validator

        validator = make_validator(settings)
        if validator is not None:
            generated = validator.validate(question, results, generated)
            typer.echo("  Validation: applied")

    typer.echo(f"\nAnswer:\n{generated}\n")

    groq_usage = getattr(generator, "last_usage", {})
    usage = TokenCounter().count_usage(question, results, generated)
    answer_tokens = groq_usage.get("completion_tokens", usage.answer_tokens)
    _print_token_summary(
        {
            "query_tokens": usage.query_tokens,
            "context_tokens": usage.context_tokens,
            "answer_tokens": answer_tokens,
            "total_tokens": usage.query_tokens + usage.context_tokens + answer_tokens,
            "groq_api_usage": groq_usage or None,
        }
    )
    typer.echo("")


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

    try:
        session = FileSession(resolved, settings)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if top_k:
        session._retriever.top_k = top_k

    generator = None
    if not no_generate:
        from src.generation.factory import make_generator

        try:
            generator = make_generator(settings)
        except Exception as exc:
            typer.echo(
                f"Warning: generation model unavailable ({exc}).\n"
                "Falling back to retrieval-only mode.\n",
                err=True,
            )

    pipeline_label = "LangGraph" if settings.graph_enabled else "inline"
    typer.echo(f"\nLoaded: {resolved.name}  ({session.chunk_count} chunks)")
    typer.echo(f"Pipeline: {pipeline_label}")
    if generator:
        typer.echo("Ask questions about this file. Type 'exit' or 'quit' to stop.\n")
    else:
        typer.echo(
            "Retrieval-only mode — showing top chunks. Type 'exit' or 'quit' to stop.\n"
        )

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

            if settings.graph_enabled:
                from src.orchestration.graph import run_rag_graph

                try:
                    result = run_rag_graph(
                        query=question,
                        session=session,
                        settings=settings,
                        generator=generator,
                        generate_mode=not no_generate,
                    )
                    _print_graph_result(result, retrieval_only=no_generate)
                except Exception as exc:
                    typer.echo(f"Pipeline error: {exc}\n", err=True)
            else:
                # ── Inline path ───────────────────────────────────────────────
                from src.classification.query_classifier import (
                    QueryClassifier,
                    QueryType,
                )
                from src.utils.token_counter import TokenCounter

                query_type = QueryClassifier().classify(question)
                typer.echo(f"\n  Query type: {query_type.value}")

                if query_type == QueryType.GENERIC:
                    typer.echo("  Retrieval:  skipped\n")
                    typer.echo(
                        "I'm your document assistant. Ask anything about the file.\n"
                    )
                    usage = TokenCounter().count_usage(question, [])
                    _print_token_summary(
                        {
                            "query_tokens": usage.query_tokens,
                            "context_tokens": 0,
                            "answer_tokens": 0,
                            "total_tokens": usage.total_tokens,
                        }
                    )
                    typer.echo("")
                    continue

                results = session.retrieve(question)
                if not results:
                    typer.echo("No relevant content found for that question.\n")
                    continue

                if generator and not no_generate:
                    answer_text = generator.generate(question, results)
                    typer.echo(f"\nAnswer: {answer_text}\n")
                else:
                    typer.echo(f"\nTop {len(results)} chunk(s):\n")
                    _print_results(results)

                usage = TokenCounter().count_usage(
                    question,
                    results,
                    answer_text if (generator and not no_generate) else None,
                )
                _print_token_summary(
                    {
                        "query_tokens": usage.query_tokens,
                        "context_tokens": usage.context_tokens,
                        "answer_tokens": usage.answer_tokens,
                        "total_tokens": usage.total_tokens,
                    }
                )
                typer.echo("")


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
        if settings.graph_enabled:
            from src.orchestration.graph import run_rag_graph

            generator = None
            if not no_generate:
                from src.generation.factory import make_generator

                try:
                    generator = make_generator(settings)
                except Exception as exc:
                    typer.echo(
                        f"Warning: generation model unavailable ({exc}).\n"
                        "Falling back to retrieval-only mode.\n",
                        err=True,
                    )

            try:
                result = run_rag_graph(
                    query=question,
                    session=session,
                    settings=settings,
                    generator=generator,
                    generate_mode=not no_generate,
                )
                _print_graph_result(result, retrieval_only=no_generate)
            except Exception as exc:
                typer.echo(f"Pipeline error: {exc}", err=True)
                raise typer.Exit(code=1) from None

        else:
            # ── Inline path ───────────────────────────────────────────────────
            from src.classification.query_classifier import QueryClassifier, QueryType
            from src.utils.token_counter import TokenCounter

            query_type = QueryClassifier().classify(question)
            typer.echo(f"  Query type: {query_type.value}\n")

            if query_type == QueryType.GENERIC:
                typer.echo("  Retrieval: skipped\n")
                response = (
                    "I'm your document assistant. Ask me anything about the file."
                )
                typer.echo(f"Answer: {response}\n")
                usage = TokenCounter().count_usage(question, [], response)
                _print_token_summary(
                    {
                        "query_tokens": usage.query_tokens,
                        "context_tokens": 0,
                        "answer_tokens": usage.answer_tokens,
                        "total_tokens": usage.total_tokens,
                    }
                )
                return

            results = session.retrieve(question)
            if not results:
                typer.echo("No relevant content found.")
                return

            if no_generate:
                _print_results(results)
                usage = TokenCounter().count_usage(question, results)
                _print_token_summary(
                    {
                        "query_tokens": usage.query_tokens,
                        "context_tokens": usage.context_tokens,
                        "answer_tokens": 0,
                        "total_tokens": usage.total_tokens,
                    }
                )
                return

            from src.generation.factory import make_generator

            try:
                generator = make_generator(settings)
                answer_text = generator.generate(question, results)
                # Optional validation
                if settings.answer_validation_enabled and answer_text:
                    from src.generation.factory import make_validator

                    validator = make_validator(settings)
                    if validator is not None:
                        answer_text = validator.validate(question, results, answer_text)
                typer.echo(f"Answer: {answer_text}\n")
                groq_usage = getattr(generator, "last_usage", {})
                usage = TokenCounter().count_usage(question, results, answer_text)
                answer_tokens = groq_usage.get("completion_tokens", usage.answer_tokens)
                _print_token_summary(
                    {
                        "query_tokens": usage.query_tokens,
                        "context_tokens": usage.context_tokens,
                        "answer_tokens": answer_tokens,
                        "total_tokens": usage.query_tokens
                        + usage.context_tokens
                        + answer_tokens,
                        "groq_api_usage": groq_usage or None,
                    }
                )
            except Exception as exc:
                typer.echo(
                    f"Generation failed ({exc}); showing retrieved chunks instead.\n",
                    err=True,
                )
                _print_results(results)


if __name__ == "__main__":
    app()
