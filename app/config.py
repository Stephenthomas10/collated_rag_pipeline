"""
config.py — centralised settings loaded from .env (or environment).

All other modules should import `settings` from here rather than
reading os.environ directly.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Anthropic
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="password", alias="NEO4J_PASSWORD")

    # Turbopuffer
    turbopuffer_api_key: str = Field(default="", alias="TURBOPUFFER_API_KEY")
    turbopuffer_namespace: str = Field(default="rag_demo", alias="TURBOPUFFER_NAMESPACE")

    # SQLite
    sqlite_path: str = Field(default="data/demo.db", alias="SQLITE_PATH")

    # Opik
    opik_api_key: str = Field(default="", alias="OPIK_API_KEY")
    opik_project_name: str = Field(default="agentic-rag-demo", alias="OPIK_PROJECT_NAME")

    # LangSmith — set LANGSMITH_TRACING=true to enable
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="agentic-rag-demo", alias="LANGSMITH_PROJECT")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com", alias="LANGSMITH_ENDPOINT")

    # App
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    mock_vector: bool = Field(default=False, alias="MOCK_VECTOR")
    mock_graph: bool = Field(default=False, alias="MOCK_GRAPH")
    # LLM_MODE=mock  → no Anthropic calls; deterministic keyword routing + template synthesis
    # LLM_MODE=live  → real Anthropic API (requires ANTHROPIC_API_KEY)
    llm_mode: str = Field(default="mock", alias="LLM_MODE")

    @property
    def sqlite_db_path(self) -> Path:
        return Path(self.sqlite_path)


# Singleton — import this everywhere
settings = Settings()
