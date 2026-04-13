"""
app/sql/models.py
-----------------
SQLAlchemy ORM models for all PostgreSQL tables.

Tables:
  documents          – ingested source documents
  chunks             – document chunks with embeddings metadata
  entities           – named entities extracted from documents
  relationships      – entity relationships (also mirrored in Neo4j)
  query_logs         – every query received by the API
  tool_runs          – individual tool call records
  guardrail_events   – guardrail check outcomes
  agent_runs         – full agent run records (links to query_logs)
"""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.sql.db import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class Document(Base):
    """Source document ingested into the system."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="default")
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    source: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    document_type: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    author: Mapped[str | None] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active", index=True)
    tags: Mapped[list | None] = mapped_column(JSONB)
    raw_content: Mapped[str | None] = mapped_column(Text)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list[Chunk]] = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    entities: Mapped[list[Entity]] = relationship("Entity", back_populates="document")

    def __repr__(self) -> str:
        return f"<Document id={self.id} title={self.title!r}>"


class Chunk(Base):
    """A text chunk derived from a Document, with embedding reference."""

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="default")
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # turbopuffer vector ID (stored externally; this is the reference key)
    vector_id: Mapped[str | None] = mapped_column(String(256), index=True)
    token_count: Mapped[int | None] = mapped_column(Integer)
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    document: Mapped[Document] = relationship("Document", back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunk_doc_index"),
    )


class Entity(Base):
    """Named entity extracted from a document (also stored in Neo4j)."""

    __tablename__ = "entities"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    document_id: Mapped[str | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), index=True)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="default")
    name: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    # neo4j_id is the internal Neo4j element ID for cross-reference
    neo4j_id: Mapped[str | None] = mapped_column(String(256), index=True)
    properties: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    document: Mapped[Document | None] = relationship("Document", back_populates="entities")


class Relationship(Base):
    """Directed relationship between two entities (mirrored in Neo4j)."""

    __tablename__ = "relationships"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="default")
    source_entity_id: Mapped[str] = mapped_column(ForeignKey("entities.id"), nullable=False, index=True)
    target_entity_id: Mapped[str] = mapped_column(ForeignKey("entities.id"), nullable=False, index=True)
    relationship_type: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    properties: Mapped[dict | None] = mapped_column(JSONB)
    neo4j_id: Mapped[str | None] = mapped_column(String(256))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class QueryLog(Base):
    """Log entry for every query received by the API."""

    __tablename__ = "query_logs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="default")
    session_id: Mapped[str | None] = mapped_column(String(256), index=True)
    trace_id: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_type: Mapped[str | None] = mapped_column(String(64), index=True)
    route: Mapped[str | None] = mapped_column(String(32))
    filters_used: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    agent_run: Mapped[AgentRun | None] = relationship("AgentRun", back_populates="query_log", uselist=False)


class ToolRun(Base):
    """Record of a single tool call within an agent run."""

    __tablename__ = "tool_runs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    agent_run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), nullable=False, index=True)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    call_id: Mapped[str] = mapped_column(String(256), nullable=False)
    input_args: Mapped[dict | None] = mapped_column(JSONB)
    output: Mapped[dict | None] = mapped_column(JSONB)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    error: Mapped[str | None] = mapped_column(Text)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    agent_run: Mapped[AgentRun] = relationship("AgentRun", back_populates="tool_runs")


class GuardrailEvent(Base):
    """Log of a guardrail check (input or output stage)."""

    __tablename__ = "guardrail_events"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    agent_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.id"), index=True)
    stage: Mapped[str] = mapped_column(String(16), nullable=False)  # 'input' | 'output'
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    flags: Mapped[list | None] = mapped_column(JSONB)
    blocked_reason: Mapped[str | None] = mapped_column(Text)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AgentRun(Base):
    """Full agent run record, linking query, tools, and response."""

    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    query_log_id: Mapped[str] = mapped_column(ForeignKey("query_logs.id"), nullable=False, index=True)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="default")
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    route: Mapped[str | None] = mapped_column(String(32))
    query_type: Mapped[str | None] = mapped_column(String(64))
    iterations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tool_calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    guardrail_flags: Mapped[list | None] = mapped_column(JSONB)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    error: Mapped[str | None] = mapped_column(Text)
    langfuse_trace_id: Mapped[str | None] = mapped_column(String(256))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    query_log: Mapped[QueryLog] = relationship("QueryLog", back_populates="agent_run")
    tool_runs: Mapped[list[ToolRun]] = relationship("ToolRun", back_populates="agent_run", cascade="all, delete-orphan")
    guardrail_events: Mapped[list[GuardrailEvent]] = relationship("GuardrailEvent", foreign_keys=[GuardrailEvent.agent_run_id])
