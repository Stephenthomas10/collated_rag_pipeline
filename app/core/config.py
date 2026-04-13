"""
app/core/config.py
------------------
Central configuration using Pydantic Settings v2.
All settings are read from environment variables (or .env file).
Sensitive values are never logged.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings.

    Loaded once at startup via get_settings(). Use dependency injection
    in FastAPI routes or import get_settings() in module-level code.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    app_env: Literal["development", "staging", "production"] = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_log_level: str = "INFO"
    app_secret_key: SecretStr = Field(default="change-me-in-production")

    # -------------------------------------------------------------------------
    # PostgreSQL
    # -------------------------------------------------------------------------
    database_url: str = "postgresql+asyncpg://raguser:ragpass@localhost:5432/agenticrag"
    database_sync_url: str = "postgresql+psycopg2://raguser:ragpass@localhost:5432/agenticrag"
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # -------------------------------------------------------------------------
    # Neo4j
    # -------------------------------------------------------------------------
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = Field(default="neo4jpass")
    neo4j_database: str = "neo4j"

    # -------------------------------------------------------------------------
    # Turbopuffer
    # -------------------------------------------------------------------------
    turbopuffer_api_key: SecretStr = Field(default="")
    turbopuffer_namespace: str = "agentic-rag-default"
    turbopuffer_base_url: str = "https://api.turbopuffer.com"

    # -------------------------------------------------------------------------
    # Anthropic / Claude
    # -------------------------------------------------------------------------
    anthropic_api_key: SecretStr = Field(default="")
    anthropic_model: str = "claude-sonnet-4-6"
    anthropic_max_tokens: int = 4096
    anthropic_temperature: float = 0.0

    # -------------------------------------------------------------------------
    # Langfuse (primary observability)
    # -------------------------------------------------------------------------
    langfuse_enabled: bool = True
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = Field(default="")
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_project: str = "agentic-rag"

    # -------------------------------------------------------------------------
    # Opik (optional)
    # -------------------------------------------------------------------------
    opik_enabled: bool = False
    opik_api_key: SecretStr = Field(default="")
    opik_project: str = "agentic-rag-eval"
    opik_workspace: str = "default"

    # -------------------------------------------------------------------------
    # Embedding
    # -------------------------------------------------------------------------
    embedding_provider: Literal["anthropic", "openai", "local"] = "anthropic"
    embedding_model: str = "voyage-3-large"
    embedding_dimension: int = 1024

    # -------------------------------------------------------------------------
    # Guardrails
    # -------------------------------------------------------------------------
    guardrail_strict_mode: bool = True
    guardrail_max_input_length: int = 8000
    guardrail_log_all_events: bool = True

    # -------------------------------------------------------------------------
    # Agent loop
    # -------------------------------------------------------------------------
    agent_max_iterations: int = 10
    agent_max_tool_calls: int = 20
    agent_confidence_threshold: float = 0.6

    # -------------------------------------------------------------------------
    # Retry
    # -------------------------------------------------------------------------
    retry_max_attempts: int = 3
    retry_wait_min: float = 1.0
    retry_wait_max: float = 30.0
    retry_jitter: bool = True

    # -------------------------------------------------------------------------
    # Tenant
    # -------------------------------------------------------------------------
    default_tenant: str = "default"

    # -------------------------------------------------------------------------
    # Derived helpers
    # -------------------------------------------------------------------------
    @field_validator("app_log_level")
    @classmethod
    def normalise_log_level(cls, v: str) -> str:
        return v.upper()

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def anthropic_api_key_value(self) -> str:
        """Return the raw API key string (for SDK initialisation only)."""
        return self.anthropic_api_key.get_secret_value()

    @property
    def neo4j_password_value(self) -> str:
        return self.neo4j_password.get_secret_value()

    @property
    def turbopuffer_api_key_value(self) -> str:
        return self.turbopuffer_api_key.get_secret_value()

    @property
    def langfuse_secret_key_value(self) -> str:
        return self.langfuse_secret_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton.

    Using lru_cache ensures that .env is only parsed once per process,
    which keeps startup fast and avoids repeated disk reads.
    """
    return Settings()
