"""
tests/conftest.py
-----------------
Shared pytest fixtures and configuration.
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

# Set test environment BEFORE importing any app code
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://raguser:ragpass@localhost:5432/agenticrag_test")
os.environ.setdefault("DATABASE_SYNC_URL", "postgresql+psycopg2://raguser:ragpass@localhost:5432/agenticrag_test")
os.environ.setdefault("LANGFUSE_ENABLED", "false")
os.environ.setdefault("OPIK_ENABLED", "false")
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("TURBOPUFFER_API_KEY", "")


@pytest.fixture(scope="session")
def app():
    """Create the FastAPI app for testing."""
    from app.main import create_app
    return create_app()


@pytest.fixture(scope="session")
def client(app):
    """Return a synchronous TestClient for API tests."""
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def sample_query_request():
    """A basic query request fixture."""
    return {
        "query": "What is retrieval-augmented generation?",
        "filters": {"top_k": 3},
        "tenant": "test",
        "include_tool_trace": True,
    }
