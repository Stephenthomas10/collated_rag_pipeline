"""
Application settings — all values sourced from environment variables or .env.

Import and call ``get_settings()`` anywhere in the codebase; pydantic-settings
handles parsing, validation, and type coercion automatically.
"""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated configuration for the RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Embedding ────────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model ID.",
    )

    # ── Reranker ─────────────────────────────────────────────────────────────
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="HuggingFace cross-encoder model ID.",
    )
    reranker_enabled: bool = Field(
        default=True,
        description="Set to false to skip the reranking stage.",
    )
    reranker_top_k: int = Field(
        default=3,
        ge=1,
        description="Number of results to keep after reranking.",
    )

    # ── LLM provider ─────────────────────────────────────────────────────────
    llm_provider: str = Field(
        default="huggingface",
        description=(
            'LLM provider for generation: "huggingface" (local, no key required) '
            'or "groq" (cloud API, requires GROQ_API_KEY).'
        ),
    )

    # ── HuggingFace generation ────────────────────────────────────────────────
    generation_model: str = Field(
        default="google/flan-t5-small",
        description="HuggingFace model ID (causal LM or seq2seq — auto-detected).",
    )
    generation_max_new_tokens: int = Field(
        default=256,
        ge=1,
        description="Maximum number of *new* tokens the generation model may produce.",
    )

    # ── Groq ─────────────────────────────────────────────────────────────────
    groq_api_key: str = Field(
        default="",
        description=(
            "Groq API key (gsk_...). "
            'Required when llm_provider="groq" or answer_validation_provider="groq".'
        ),
    )
    groq_model: str = Field(
        default="llama-3.1-8b-instant",
        description="Groq model name for generation and/or validation.",
    )

    # ── Answer validation ─────────────────────────────────────────────────────
    answer_validation_enabled: bool = Field(
        default=False,
        description=(
            "When True, run an optional LLM pass after generation to verify "
            "grounding and lightly improve readability."
        ),
    )
    answer_validation_provider: str = Field(
        default="groq",
        description='Provider for answer validation. Currently only "groq" is supported.',
    )

    # ── Vector DB ────────────────────────────────────────────────────────────
    chroma_db_path: Path = Field(
        default=Path("./data/chroma_db"),
        description="Directory for ChromaDB persistence.",
    )
    chroma_collection_name: str = Field(
        default="rag_documents",
        description="ChromaDB collection name.",
    )

    # ── PDF Parsing ───────────────────────────────────────────────────────────
    pdf_parser: str = Field(
        default="pymupdf4llm",
        description='PDF parser strategy: "pymupdf4llm" or "pypdf".',
    )

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=512,
        ge=64,
        description="Maximum character count per chunk.",
    )
    chunk_overlap: int = Field(
        default=64,
        ge=0,
        description="Character overlap between consecutive chunks.",
    )

    # ── Retrieval ────────────────────────────────────────────────────────────
    top_k: int = Field(
        default=5,
        ge=1,
        description="Number of candidate chunks to retrieve.",
    )

    # ── Query classification ──────────────────────────────────────────────────
    query_classifier_mode: str = Field(
        default="heuristic",
        description='Query classification strategy. Currently only "heuristic" is supported.',
    )

    # ── Orchestration ─────────────────────────────────────────────────────────
    graph_enabled: bool = Field(
        default=True,
        description=(
            "When True, use the LangGraph orchestration pipeline for single-file "
            "session queries (ask-file, chat-file, Streamlit UI). "
            "When False, fall back to the inline sequential pipeline."
        ),
    )

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = Field(
        default="INFO",
        description="Root log level: DEBUG, INFO, WARNING, ERROR.",
    )
    log_file: str = Field(
        default="",
        description="Optional file path for log output; empty = console only.",
    )

    # ── Validators ───────────────────────────────────────────────────────────

    @field_validator("pdf_parser")
    @classmethod
    def _validate_pdf_parser(cls, v: str) -> str:
        allowed = {"pymupdf4llm", "pypdf"}
        if v not in allowed:
            raise ValueError(f"pdf_parser must be one of {allowed}, got '{v}'")
        return v

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got '{v}'")
        return upper

    @field_validator("llm_provider")
    @classmethod
    def _validate_llm_provider(cls, v: str) -> str:
        allowed = {"huggingface", "groq"}
        lower = v.lower()
        if lower not in allowed:
            raise ValueError(f"llm_provider must be one of {allowed}, got '{v}'")
        return lower

    @field_validator("answer_validation_provider")
    @classmethod
    def _validate_answer_validation_provider(cls, v: str) -> str:
        allowed = {"groq"}
        lower = v.lower()
        if lower not in allowed:
            raise ValueError(
                f"answer_validation_provider must be one of {allowed}, got '{v}'"
            )
        return lower


def get_settings() -> Settings:
    """Return a validated Settings instance (reads .env on every call)."""
    return Settings()
