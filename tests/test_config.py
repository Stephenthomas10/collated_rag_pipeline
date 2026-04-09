"""Tests for config loading and validation."""

import pytest
from pydantic import ValidationError

from src.config.settings import Settings


def test_defaults_are_sane():
    s = Settings()
    assert s.chunk_size == 512
    assert s.chunk_overlap == 64
    assert s.top_k == 5
    assert s.reranker_enabled is True
    assert s.pdf_parser == "pymupdf4llm"
    assert s.log_level == "INFO"


def test_env_override_chunk_size(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "256")
    s = Settings()
    assert s.chunk_size == 256


def test_env_override_top_k(monkeypatch):
    monkeypatch.setenv("TOP_K", "10")
    s = Settings()
    assert s.top_k == 10


def test_env_override_reranker_disabled(monkeypatch):
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    s = Settings()
    assert s.reranker_enabled is False


def test_invalid_pdf_parser_raises(monkeypatch):
    monkeypatch.setenv("PDF_PARSER", "unknown_parser")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_log_level_raises(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")
    with pytest.raises(ValidationError):
        Settings()


def test_chroma_path_is_path_type():
    s = Settings()
    from pathlib import Path

    assert isinstance(s.chroma_db_path, Path)
