"""app/api/ingest.py – POST /ingest/documents and /ingest/graph endpoints."""
from __future__ import annotations

import uuid
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.sql.db import get_session_factory
from app.sql.models import Chunk, Document, Entity, Relationship

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/ingest")


# ---------------------------------------------------------------------------
# Document ingest
# ---------------------------------------------------------------------------
class DocumentIngestRequest(BaseModel):
    title: str
    source: str
    document_type: str = "unknown"
    author: str | None = None
    content: str
    tags: list[str] | None = None
    tenant: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentIngestResponse(BaseModel):
    document_id: str
    chunks_created: int
    vectors_indexed: bool
    status: str


def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Simple sliding-window text chunker."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


@router.post("/documents", response_model=DocumentIngestResponse)
async def ingest_document(request: DocumentIngestRequest) -> DocumentIngestResponse:
    """Ingest a document: store in PostgreSQL, chunk, and index in Turbopuffer."""
    doc_id = str(uuid.uuid4())
    chunks_text = _chunk_text(request.content)
    vectors_indexed = False

    factory = get_session_factory()
    async with factory() as session:
        doc = Document(
            id=doc_id,
            tenant=request.tenant,
            title=request.title,
            source=request.source,
            document_type=request.document_type,
            author=request.author,
            status="active",
            tags=request.tags,
            raw_content=request.content,
            metadata_=request.metadata,
        )
        session.add(doc)

        chunk_objs = []
        for idx, chunk_text in enumerate(chunks_text):
            chunk_id = str(uuid.uuid4())
            chunk = Chunk(
                id=chunk_id,
                document_id=doc_id,
                tenant=request.tenant,
                chunk_index=idx,
                content=chunk_text,
                token_count=len(chunk_text.split()),
            )
            session.add(chunk)
            chunk_objs.append((chunk_id, chunk_text))

        await session.commit()

    # Index in Turbopuffer (best-effort)
    try:
        from app.tools.vector_search import embed_query
        from app.vector.turbopuffer_client import VectorRecord, get_turbopuffer_client

        settings = get_settings()
        client = get_turbopuffer_client()
        records = []
        for chunk_id, chunk_text in chunk_objs:
            vec = await embed_query(chunk_text)
            records.append(
                VectorRecord(
                    id=chunk_id,
                    vector=vec,
                    attributes={
                        "document_id": doc_id,
                        "source": request.source,
                        "document_type": request.document_type,
                        "author": request.author or "",
                        "tenant": request.tenant,
                        "status": "active",
                        "tags": request.tags or [],
                        "content": chunk_text[:500],
                    },
                )
            )
        if records:
            client.upsert_vectors(settings.turbopuffer_namespace, records)
            vectors_indexed = True
    except Exception as exc:
        log.warning("ingest.vector_index_failed", doc_id=doc_id, error=str(exc))

    log.info("ingest.document_ok", doc_id=doc_id, chunks=len(chunks_text))
    return DocumentIngestResponse(
        document_id=doc_id,
        chunks_created=len(chunks_text),
        vectors_indexed=vectors_indexed,
        status="ok",
    )


# ---------------------------------------------------------------------------
# Graph ingest
# ---------------------------------------------------------------------------
class GraphEntityRequest(BaseModel):
    name: str
    entity_type: str
    properties: dict[str, Any] = Field(default_factory=dict)
    document_id: str | None = None
    tenant: str = "default"


class GraphRelationshipRequest(BaseModel):
    from_name: str
    from_type: str
    to_name: str
    to_type: str
    relationship_type: str
    properties: dict[str, Any] = Field(default_factory=dict)
    tenant: str = "default"


class GraphIngestRequest(BaseModel):
    entities: list[GraphEntityRequest] = Field(default_factory=list)
    relationships: list[GraphRelationshipRequest] = Field(default_factory=list)
    tenant: str = "default"


class GraphIngestResponse(BaseModel):
    entities_created: int
    relationships_created: int
    status: str
    errors: list[str] = Field(default_factory=list)


@router.post("/graph", response_model=GraphIngestResponse)
async def ingest_graph(request: GraphIngestRequest) -> GraphIngestResponse:
    """Ingest entities and relationships into Neo4j and PostgreSQL."""
    from app.graph.neo4j_client import get_neo4j_client

    neo = get_neo4j_client()
    entities_created = 0
    relationships_created = 0
    errors: list[str] = []

    for entity in request.entities:
        try:
            neo4j_id = neo.merge_entity(
                name=entity.name,
                entity_type=entity.entity_type,
                properties=entity.properties,
                tenant=entity.tenant or request.tenant,
            )
            # Mirror in PostgreSQL
            factory = get_session_factory()
            async with factory() as session:
                e = Entity(
                    tenant=entity.tenant or request.tenant,
                    name=entity.name,
                    entity_type=entity.entity_type,
                    document_id=entity.document_id,
                    neo4j_id=neo4j_id,
                    properties=entity.properties,
                )
                session.add(e)
                await session.commit()
            entities_created += 1
        except Exception as exc:
            errors.append(f"Entity {entity.name!r}: {exc}")
            log.warning("ingest.entity_failed", name=entity.name, error=str(exc))

    for rel in request.relationships:
        try:
            neo.merge_relationship(
                from_name=rel.from_name,
                from_type=rel.from_type,
                to_name=rel.to_name,
                to_type=rel.to_type,
                rel_type=rel.relationship_type,
                properties=rel.properties,
                tenant=rel.tenant or request.tenant,
            )
            relationships_created += 1
        except Exception as exc:
            errors.append(f"Rel {rel.from_name}->{rel.to_name}: {exc}")
            log.warning("ingest.relationship_failed", rel=f"{rel.from_name}->{rel.to_name}", error=str(exc))

    return GraphIngestResponse(
        entities_created=entities_created,
        relationships_created=relationships_created,
        status="ok" if not errors else "partial",
        errors=errors,
    )
