# RAG Pipeline

A production-grade, local Retrieval-Augmented Generation (RAG) pipeline.
Parse documents → chunk → embed → store in a vector DB → retrieve → rerank → answer.

---

## Architecture

```
src/
├── main.py               CLI entrypoint (typer) — multi-file + single-file commands
├── session.py            FileSession — single-file QA session (parse→embed→query→close)
├── config/
│   └── settings.py       Typed config via pydantic-settings + .env
├── parsers/
│   ├── base.py           ParsedDocument dataclass + BaseParser ABC
│   ├── pdf_parser.py     PDF strategies: pymupdf4llm (primary) / pypdf (fallback)
│   ├── csv_parser.py     CSV → text records
│   ├── text_parser.py    TXT, Markdown, DOCX
│   ├── html_parser.py    HTML → clean Markdown-like text (BeautifulSoup)
│   └── router.py         Extension-based parser router
├── chunking/
│   └── chunker.py        Paragraph-aware chunking with overlap + metadata
├── embeddings/
│   └── embedder.py       HuggingFace sentence-transformers embedder
├── vectordb/
│   └── store.py          ChromaDB wrapper (upsert / query / reset)
├── retrieval/
│   └── retriever.py      Embed query → top-k vector search
├── reranker/
│   └── reranker.py       CrossEncoder reranker + NoOpReranker pass-through
├── classification/
│   └── query_classifier.py  Heuristic classifier — generic vs document queries
├── orchestration/
│   └── graph.py          LangGraph StateGraph: classify→retrieve→rerank→generate→validate→tokens
├── generation/
│   ├── generator.py      HuggingFace text-generation pipeline
│   ├── groq_generator.py Groq cloud LLM generator (chat completions API)
│   ├── factory.py        Provider factory — make_generator() / make_validator()
│   └── validator.py      Optional answer validation via a second Groq call
└── utils/
    ├── logging_setup.py  Console + optional file logging
    └── token_counter.py  tiktoken-based token usage (query / chunks / answer / total)

tests/
├── test_config.py           Config loading + validation
├── test_parsers.py          Parser routing + parse output
├── test_chunking.py         Chunking behaviour + metadata
├── test_vectordb.py         Vector store smoke tests
├── test_query_classifier.py Classifier coverage (75 cases)
├── test_token_counter.py    Token counting (15 cases)
├── test_orchestration.py    LangGraph graph nodes + routing (50+ cases)
├── test_groq_generator.py   GroqGenerator + AnswerValidator (offline, mocked)
└── test_generator_factory.py Factory + Settings validation

notebooks/
└── demo.ipynb            End-to-end walkthrough
```

### Dependency choices

| Concern | Library | Why |
|---|---|---|
| Config | `pydantic-settings` | Typed, validated, `.env`-aware |
| PDF (primary) | `pymupdf4llm` | Markdown output, table-aware |
| PDF (fallback) | `pypdf` | Pure-Python, no native deps |
| HTML | `beautifulsoup4` + `lxml` | Noise-stripped, semantic extraction |
| Embeddings | `sentence-transformers` | HuggingFace ecosystem, easy batching |
| Vector DB | `chromadb` | Best local DX, metadata support |
| Reranker | `sentence-transformers` CrossEncoder | Same dep, no extra install |
| Generation (local) | `transformers` pipeline | Auto-detects causal LM vs seq2seq |
| Generation (cloud) | `groq` SDK | Fast inference, pay-per-token, no GPU needed |
| Orchestration | `langgraph` | Explicit node graph, easy to extend |
| Token counting | `tiktoken` | Accurate sub-word counts (cl100k_base) |
| CLI | `typer` | Clean, Pythonic, auto-help |

---

## Setup from zero

### 1. Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed

### 2. Clone / copy files

```bash
# All project files are already present in this directory.
# If starting from scratch, copy the provided files into an empty folder.
```

### 3. Copy the environment template

```bash
cp .env.example .env
# Edit .env to set your provider and any API keys.
```

> **Groq users**: add your key now — see [Choosing an LLM provider](#choosing-an-llm-provider) below.

### 4. Install dependencies

```bash
uv sync
```

This creates a `.venv` and installs all runtime + dev dependencies defined
in `pyproject.toml`.

### 5. Install pre-commit hooks

```bash
uv run pre-commit install
```

Pre-commit will now run `ruff`, `black`, and file hygiene checks on every
`git commit`.

---

## Choosing an LLM provider

The pipeline supports two interchangeable generation backends, selected by `LLM_PROVIDER` in `.env`.

### HuggingFace (default — no API key needed)

Runs entirely offline on your machine.  Requires enough RAM/VRAM to load the model.

```dotenv
LLM_PROVIDER=huggingface
GENERATION_MODEL=google/flan-t5-small   # ~300 MB, downloads on first use
GENERATION_MAX_NEW_TOKENS=256
```

The model type (seq2seq vs causal LM) is detected automatically.  Swap to any
HuggingFace model by changing `GENERATION_MODEL`.

### Groq (cloud — fast, no GPU needed)

Uses the [Groq cloud API](https://console.groq.com) for inference.
Responses are typically faster than local generation, and no GPU is required.

1. Create a free account at [console.groq.com](https://console.groq.com) and copy your API key.
2. Set the following in `.env`:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...          # required
GROQ_MODEL=llama-3.1-8b-instant
```

Available Groq models (as of mid-2025, check Groq's docs for current list):

| Model | Notes |
|---|---|
| `llama-3.1-8b-instant` | Default — fast, good quality |
| `llama-3.3-70b-versatile` | Larger, higher quality |
| `mixtral-8x7b-32768` | Long context |

### Switching providers at runtime

Change `LLM_PROVIDER` (and add `GROQ_API_KEY` if switching to Groq) — no code
changes needed.

```bash
# Use Groq for this run only (without editing .env)
LLM_PROVIDER=groq GROQ_API_KEY=gsk_... uv run rag answer "What is ACARec?"
```

---

## Answer validation (optional)

When enabled, a **second LLM call** reviews the draft answer against the
retrieved context chunks.  It removes unsupported claims and lightly improves
readability.  The original answer is always returned if validation fails or
returns empty — validation never silences a response.

```dotenv
ANSWER_VALIDATION_ENABLED=true
ANSWER_VALIDATION_PROVIDER=groq    # only groq is supported today
GROQ_API_KEY=gsk_...               # same key used for generation
GROQ_MODEL=llama-3.1-8b-instant   # can be the same model
```

Validation adds one extra API call per query.  It is off by default
(`ANSWER_VALIDATION_ENABLED=false`).

---

## LangGraph orchestration

Every query flows through a compiled `StateGraph` (enabled by default via
`GRAPH_ENABLED=true`).  The graph topology:

```
START → classify_query
           │
           ├─[generic]──→ answer_generic ─────────────────────────────→ compute_tokens → END
           │
           └─[document]─→ retrieve_chunks → rerank_chunks → generate_answer
                                                                    │
                                                          ┌─[validation on]─┐
                                                          ▼                 │
                                                    validate_answer ────────┘
                                                          │
                                                    compute_tokens → END
```

**Query classification** — greetings, status checks, farewells, and other
conversational phrases are classified as *generic* and handled with a canned
response without touching the vector index.  All other queries go through
the full retrieval path.

**Token usage** — every response includes a breakdown:

```
Tokens — query: 8 | chunks: 312 (3 chunks) | answer: 47 | total: 367
```

When Groq is the provider, `answer` tokens come from the API's reported
`completion_tokens` (exact), not from tiktoken estimation.

Disable the graph to use a simpler inline pipeline:

```dotenv
GRAPH_ENABLED=false
```

---

## Streamlit UI (single-file Q&A)

A browser-based interface for the single-file session workflow.

### Launch

```bash
uv run streamlit run app.py
```

Streamlit opens automatically at `http://localhost:8501`.

### Workflow

1. **Upload** — drag a file into the sidebar uploader (PDF, CSV, HTML, TXT, MD, DOCX).
2. **Index file** — parses, chunks, and embeds the document into a temporary collection.
3. **Ask** — type a question and press **Ask** (or Enter).
4. **Mode toggle** — switch between *Generate answer* (LLM) and *Retrieval only* (faster).
5. **Clear session** — drops the temporary index; upload a new file to start over.

Session state (indexed file, chunk count, chat history) persists across questions
within the same browser tab and is discarded when the session is cleared.

---

## Running the pipeline

### Ingest documents

```bash
uv run rag ingest ./my_documents/
```

Options:
- `--reset` — wipe the existing index before ingesting

```bash
uv run rag ingest ./my_documents/ --reset
```

### Query the index

```bash
uv run rag query "What is retrieval-augmented generation?"
```

Options:
- `--top-k 10` — override the number of retrieved chunks
- `--no-rerank` — skip the reranking stage

### Generate a grounded answer

```bash
# HuggingFace (default — local, downloads model on first run)
uv run rag answer "Explain how ChromaDB stores vectors."

# Groq (cloud — set LLM_PROVIDER and GROQ_API_KEY in .env first)
uv run rag answer "Explain how ChromaDB stores vectors."
```

The CLI prints the provider and model used before the answer:

```
Provider : groq
Model    : llama-3.1-8b-instant
Validation: disabled
```

> **HuggingFace note**: the default `google/flan-t5-small` is ~300 MB and
> downloads on first use.  Set `GENERATION_MODEL` in `.env` to any other
> HuggingFace model; the pipeline type (causal LM vs seq2seq) is detected
> automatically.

### Reset the vector index

```bash
uv run rag reset-index
```

---

## Single-file session workflow

These commands work on **one file at a time** without touching the persistent
index.  A temporary, isolated vector collection is created automatically and
deleted when the session ends.

### Interactive chat — `chat-file`

```bash
uv run rag chat-file ./my_documents/sample.html
```

```
Loaded: sample.html  (42 chunks)
Ask questions about this file. Type 'exit' or 'quit' to stop.

You: Which vector databases support metadata filtering?
Answer: According to the document, ChromaDB and Pinecone support metadata filtering.

You: What is FAISS?
Answer: FAISS is a similarity search library by Facebook AI Research designed for efficient nearest-neighbour search.

You: exit
Session closed. Goodbye!
```

Options:
- `--no-generate` — show raw retrieved chunks instead of generating an answer
- `--top-k 3` — override the number of chunks retrieved per question

```bash
# Retrieval-only mode (faster, no generation model loaded)
uv run rag chat-file ./report.pdf --no-generate
```

### One-shot answer — `ask-file`

```bash
uv run rag ask-file ./report.pdf "What are the key findings?"
```

Options:
- `--no-generate` — print retrieved chunks without generating an answer
- `--top-k 3` — override retrieval count

```bash
# Show retrieved chunks only
uv run rag ask-file ./data.csv "Which row has the highest score?" --no-generate
```

### Supported file types (both workflows)

`.pdf` · `.csv` · `.html` · `.htm` · `.txt` · `.md` · `.markdown` · `.docx`

---

## Running tests

```bash
uv run pytest
```

With coverage:

```bash
uv run pytest --cov=src --cov-report=term-missing
```

---

## Running the demo notebook

```bash
uv run jupyter notebook notebooks/demo.ipynb
```

---

## Running pre-commit manually

```bash
uv run pre-commit run --all-files
```

---

## Configuration reference

All settings can be set in `.env` or as environment variables.

### LLM provider

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `huggingface` | Generator backend: `huggingface` or `groq` |
| `GROQ_API_KEY` | _(empty)_ | Groq API key (`gsk_...`).  Required when `LLM_PROVIDER=groq` |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model identifier |
| `GENERATION_MODEL` | `google/flan-t5-small` | HuggingFace model (causal LM or seq2seq — auto-detected) |
| `GENERATION_MAX_NEW_TOKENS` | `256` | Max new tokens for HuggingFace generation |

### Answer validation

| Variable | Default | Description |
|---|---|---|
| `ANSWER_VALIDATION_ENABLED` | `false` | Run a second LLM call to ground-check the draft answer |
| `ANSWER_VALIDATION_PROVIDER` | `groq` | Validation provider (only `groq` is supported) |

### Orchestration

| Variable | Default | Description |
|---|---|---|
| `GRAPH_ENABLED` | `true` | Use LangGraph StateGraph; set `false` for inline pipeline |
| `QUERY_CLASSIFIER_MODE` | `heuristic` | Classifier strategy (only `heuristic` is supported) |

### Retrieval & storage

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace cross-encoder model |
| `RERANKER_ENABLED` | `true` | Enable/disable reranking stage |
| `RERANKER_TOP_K` | `3` | Chunks to keep after reranking |
| `CHROMA_DB_PATH` | `./data/chroma_db` | ChromaDB persistence directory |
| `CHROMA_COLLECTION_NAME` | `rag_documents` | ChromaDB collection name |
| `PDF_PARSER` | `pymupdf4llm` | PDF strategy: `pymupdf4llm` or `pypdf` |
| `CHUNK_SIZE` | `512` | Max characters per chunk |
| `CHUNK_OVERLAP` | `64` | Character overlap between chunks |
| `TOP_K` | `5` | Candidate chunks to retrieve |

### Logging

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Log verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LOG_FILE` | _(empty)_ | Optional file path for log output |

---

## How to extend

### Add a new file type

1. Create a parser class in `src/parsers/` that subclasses `BaseParser`.
2. Add its extension → type-key mapping in `_EXTENSION_MAP` in `src/parsers/router.py`.
3. Register a singleton instance in `ParserRouter.__init__`.

HTML (``.html``, ``.htm``) is already supported via `src/parsers/html_parser.py`.

### Swap the embedding model

Change `EMBEDDING_MODEL` in `.env`.  Any `sentence-transformers`-compatible
model ID works.  Larger models (`all-mpnet-base-v2`, `bge-large-en-v1.5`)
give better recall at the cost of speed.

### Add an OpenAI / cloud embedding backend

Implement `EmbedderProtocol` from `src/embeddings/embedder.py` in a new file
and pass it to `Retriever` in `src/main.py`.  No other layer needs to change.

### Swap the LLM provider

Change `LLM_PROVIDER` in `.env` to `groq` or `huggingface`.  When using Groq,
set `GROQ_API_KEY` and optionally `GROQ_MODEL`.

### Swap the HuggingFace generation model

Change `GENERATION_MODEL` in `.env`.  For instruction-tuned models, update
`_build_prompt` in `src/generation/generator.py` to match the model's
expected chat template.

### Add a new cloud generation backend (OpenAI, Anthropic, etc.)

1. Create a class in `src/generation/` that implements the `generate(query, context_chunks) → str` interface.
2. Register it in `src/generation/factory.py` under a new provider name string.
3. Add the provider name to the `llm_provider` validator in `src/config/settings.py`.
4. Add a test file following the pattern of `tests/test_groq_generator.py`.

### Plug in a different vector DB (FAISS, Qdrant, Weaviate, …)

Implement the same CRUD interface as `ChromaVectorStore` (`upsert_chunks`,
`query`, `reset`, `count`) and wire it in `src/main.py`.

### Enable GPU inference

Set `device=0` (or the correct GPU index) when constructing
`SentenceTransformerEmbedder`, `CrossEncoderReranker`, and
`HuggingFaceGenerator`.  For sentence-transformers this happens automatically
when CUDA is available.

---

## Quick command reference

```bash
# Install
uv sync

# ── Provider selection ───────────────────────────────────────────────────────

# Use Groq for a single command (without editing .env)
LLM_PROVIDER=groq GROQ_API_KEY=gsk_... uv run rag answer "Summarise section 2."

# Enable answer validation
ANSWER_VALIDATION_ENABLED=true uv run rag ask-file ./report.pdf "Key findings?"

# ── Multi-file persistent workflow ──────────────────────────────────────────

# Ingest a folder
uv run rag ingest ./docs/

# Query the persistent index
uv run rag query "your question here"

# Answer with generation (persistent index)
uv run rag answer "your question here"

# Reset the persistent index
uv run rag reset-index

# ── Single-file session workflow ─────────────────────────────────────────────

# Interactive chat session for one file (with generation)
uv run rag chat-file ./report.pdf

# Interactive chat session — retrieval only, no generation model loaded
uv run rag chat-file ./report.pdf --no-generate

# One-shot answer from a single file
uv run rag ask-file ./report.pdf "What are the main conclusions?"

# One-shot — show retrieved chunks only
uv run rag ask-file ./data.csv "Which entry has the highest value?" --no-generate

# ── Tests & tooling ──────────────────────────────────────────────────────────

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src --cov-report=term-missing

# Lint + format check
uv run pre-commit run --all-files

# Start notebook
uv run jupyter notebook notebooks/demo.ipynb
```
