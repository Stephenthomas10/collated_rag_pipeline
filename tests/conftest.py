"""
conftest.py — pytest fixtures and environment setup.

All tests run with mock mode enabled so no external credentials are needed.
The Anthropic API is mocked via monkeypatching in individual test files.
"""

import os

import pytest

# Force mock mode for all tests — no external credentials needed
os.environ["MOCK_VECTOR"] = "true"
os.environ["MOCK_GRAPH"] = "true"
os.environ["ANTHROPIC_API_KEY"] = "test-key"
os.environ["SQLITE_PATH"] = "data/test.db"


@pytest.fixture(autouse=True)
def reset_settings():
    """Ensure settings singleton picks up test env vars."""
    # Re-import settings after env is set
    import importlib
    import app.config as cfg
    importlib.reload(cfg)
    yield
