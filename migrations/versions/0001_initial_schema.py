"""Initial schema: all tables.

Revision ID: 0001
Revises:
Create Date: 2026-04-13
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # documents
    op.create_table(
        "documents",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("tenant", sa.String(128), nullable=False, index=True),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("source", sa.String(512), nullable=False),
        sa.Column("document_type", sa.String(64), nullable=False, server_default="unknown"),
        sa.Column("author", sa.String(256)),
        sa.Column("status", sa.String(32), nullable=False, server_default="active"),
        sa.Column("tags", JSONB),
        sa.Column("raw_content", sa.Text),
        sa.Column("metadata", JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_documents_source", "documents", ["source"])
    op.create_index("ix_documents_status", "documents", ["status"])

    # chunks
    op.create_table(
        "chunks",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("document_id", UUID(as_uuid=False), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("tenant", sa.String(128), nullable=False),
        sa.Column("chunk_index", sa.Integer, nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("vector_id", sa.String(256)),
        sa.Column("token_count", sa.Integer),
        sa.Column("metadata", JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_chunk_doc_index"),
    )
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])

    # entities
    op.create_table(
        "entities",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("document_id", UUID(as_uuid=False), sa.ForeignKey("documents.id", ondelete="SET NULL"), nullable=True),
        sa.Column("tenant", sa.String(128), nullable=False),
        sa.Column("name", sa.String(512), nullable=False),
        sa.Column("entity_type", sa.String(128), nullable=False),
        sa.Column("neo4j_id", sa.String(256)),
        sa.Column("properties", JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_entities_name", "entities", ["name"])
    op.create_index("ix_entities_entity_type", "entities", ["entity_type"])

    # relationships
    op.create_table(
        "relationships",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("tenant", sa.String(128), nullable=False),
        sa.Column("source_entity_id", UUID(as_uuid=False), sa.ForeignKey("entities.id")),
        sa.Column("target_entity_id", UUID(as_uuid=False), sa.ForeignKey("entities.id")),
        sa.Column("relationship_type", sa.String(128), nullable=False),
        sa.Column("properties", JSONB),
        sa.Column("neo4j_id", sa.String(256)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # query_logs
    op.create_table(
        "query_logs",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("tenant", sa.String(128), nullable=False),
        sa.Column("session_id", sa.String(256)),
        sa.Column("trace_id", sa.String(256), nullable=False),
        sa.Column("query", sa.Text, nullable=False),
        sa.Column("query_type", sa.String(64)),
        sa.Column("route", sa.String(32)),
        sa.Column("filters_used", JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_query_logs_trace_id", "query_logs", ["trace_id"])
    op.create_index("ix_query_logs_tenant", "query_logs", ["tenant"])

    # agent_runs
    op.create_table(
        "agent_runs",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("query_log_id", UUID(as_uuid=False), sa.ForeignKey("query_logs.id"), nullable=False),
        sa.Column("tenant", sa.String(128), nullable=False),
        sa.Column("answer", sa.Text, nullable=False),
        sa.Column("confidence", sa.Float, nullable=False, server_default="0"),
        sa.Column("route", sa.String(32)),
        sa.Column("query_type", sa.String(64)),
        sa.Column("iterations", sa.Integer, nullable=False, server_default="0"),
        sa.Column("total_tool_calls", sa.Integer, nullable=False, server_default="0"),
        sa.Column("guardrail_flags", JSONB),
        sa.Column("latency_ms", sa.Float),
        sa.Column("success", sa.Boolean, nullable=False, server_default="true"),
        sa.Column("error", sa.Text),
        sa.Column("langfuse_trace_id", sa.String(256)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # tool_runs
    op.create_table(
        "tool_runs",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("agent_run_id", UUID(as_uuid=False), sa.ForeignKey("agent_runs.id"), nullable=False),
        sa.Column("tool_name", sa.String(128), nullable=False),
        sa.Column("call_id", sa.String(256), nullable=False),
        sa.Column("input_args", JSONB),
        sa.Column("output", JSONB),
        sa.Column("success", sa.Boolean, nullable=False, server_default="true"),
        sa.Column("error", sa.Text),
        sa.Column("retry_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Float),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # guardrail_events
    op.create_table(
        "guardrail_events",
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("agent_run_id", UUID(as_uuid=False), sa.ForeignKey("agent_runs.id"), nullable=True),
        sa.Column("stage", sa.String(16), nullable=False),
        sa.Column("passed", sa.Boolean, nullable=False),
        sa.Column("flags", JSONB),
        sa.Column("blocked_reason", sa.Text),
        sa.Column("tenant", sa.String(128), nullable=False, server_default="default"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("guardrail_events")
    op.drop_table("tool_runs")
    op.drop_table("agent_runs")
    op.drop_table("query_logs")
    op.drop_table("relationships")
    op.drop_table("entities")
    op.drop_table("chunks")
    op.drop_table("documents")
