"""
scripts/seed_data.py
---------------------
Seed the system with sample data for demos and testing.

Inserts:
  - 5 sample documents (PostgreSQL + Turbopuffer vectors)
  - 8 sample entities (PostgreSQL + Neo4j)
  - 6 sample relationships (Neo4j)

Usage:
    python -m scripts.seed_data
    python -m scripts.seed_data --tenant acme
"""
from __future__ import annotations

import asyncio
import sys
from typing import Any

import structlog
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()
log = structlog.get_logger(__name__)

SAMPLE_DOCUMENTS = [
    {
        "title": "Introduction to Retrieval-Augmented Generation",
        "source": "https://example.com/docs/rag-intro",
        "document_type": "article",
        "author": "Alice Johnson",
        "content": (
            "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval "
            "with language model generation. It allows models to access external knowledge bases "
            "during inference, improving accuracy and reducing hallucination. "
            "Key components include a retrieval module, a vector database, and a generation model. "
            "RAG systems typically index documents as embeddings and retrieve relevant chunks "
            "based on cosine similarity to the query embedding."
        ),
        "tags": ["rag", "ai", "retrieval", "nlp"],
    },
    {
        "title": "Zero-Trust Security Architecture",
        "source": "https://example.com/docs/zero-trust",
        "document_type": "report",
        "author": "Bob Smith",
        "content": (
            "Zero-trust security is a model that assumes no implicit trust for any user, device, "
            "or network connection, even those inside the corporate perimeter. "
            "The core principles are: verify explicitly, use least-privilege access, and assume breach. "
            "Implementation involves micro-segmentation, continuous verification, and strong identity management. "
            "Tools include identity providers, PAM systems, and service mesh technologies."
        ),
        "tags": ["security", "zero-trust", "architecture"],
    },
    {
        "title": "Graph Database Design Patterns",
        "source": "https://example.com/docs/graph-patterns",
        "document_type": "technical-guide",
        "author": "Carol White",
        "content": (
            "Graph databases like Neo4j model data as nodes and relationships, "
            "making them ideal for connected data scenarios. "
            "Common patterns include: friend-of-a-friend queries, recommendation engines, "
            "fraud detection, knowledge graphs, and supply chain analysis. "
            "Cypher is Neo4j's declarative query language for traversing these graphs efficiently."
        ),
        "tags": ["graph", "neo4j", "database", "patterns"],
    },
    {
        "title": "Vector Databases and Approximate Nearest Neighbours",
        "source": "https://example.com/docs/vector-db",
        "document_type": "article",
        "author": "David Lee",
        "content": (
            "Vector databases store and search high-dimensional embedding vectors efficiently. "
            "Approximate Nearest Neighbour (ANN) algorithms like HNSW and IVF enable sub-linear "
            "search times. Turbopuffer provides serverless vector search with rich metadata filtering. "
            "Key metrics: recall, latency, and throughput. Typical use cases: semantic search, "
            "recommendation systems, and multimodal retrieval."
        ),
        "tags": ["vector", "embeddings", "search", "turbopuffer"],
    },
    {
        "title": "LangFuse Observability for LLM Applications",
        "source": "https://example.com/docs/langfuse-guide",
        "document_type": "guide",
        "author": "Eve Martinez",
        "content": (
            "Langfuse is an open-source observability platform for LLM applications. "
            "It captures traces, spans, and generation events from your AI pipelines. "
            "Features include: trace dashboards, cost tracking, prompt versioning, and evaluation datasets. "
            "Integration is via SDK (Python/JS) or OpenTelemetry. "
            "Langfuse is particularly useful for debugging RAG pipelines and monitoring agent behaviour."
        ),
        "tags": ["langfuse", "observability", "llm", "monitoring"],
    },
]

SAMPLE_ENTITIES = [
    {"name": "Acme Corporation", "entity_type": "Organization", "properties": {"industry": "technology", "size": "large"}},
    {"name": "GlobalNet Inc", "entity_type": "Organization", "properties": {"industry": "telecommunications", "size": "medium"}},
    {"name": "Alice Johnson", "entity_type": "Person", "properties": {"role": "AI Researcher", "expertise": "RAG"}},
    {"name": "Bob Smith", "entity_type": "Person", "properties": {"role": "Security Architect", "expertise": "zero-trust"}},
    {"name": "Retrieval-Augmented Generation", "entity_type": "Concept", "properties": {"domain": "AI", "year_introduced": 2020}},
    {"name": "Neo4j", "entity_type": "Technology", "properties": {"type": "graph-database", "vendor": "Neo4j Inc"}},
    {"name": "Turbopuffer", "entity_type": "Technology", "properties": {"type": "vector-database", "model": "serverless"}},
    {"name": "Zero-Trust Security", "entity_type": "Concept", "properties": {"domain": "cybersecurity"}},
]

SAMPLE_RELATIONSHIPS = [
    {"from_name": "Alice Johnson", "from_type": "Person", "to_name": "Acme Corporation", "to_type": "Organization", "rel_type": "WORKS_FOR"},
    {"from_name": "Bob Smith", "from_type": "Person", "to_name": "GlobalNet Inc", "to_type": "Organization", "rel_type": "WORKS_FOR"},
    {"from_name": "Acme Corporation", "from_type": "Organization", "to_name": "GlobalNet Inc", "to_type": "Organization", "rel_type": "PARTNERS_WITH"},
    {"from_name": "Alice Johnson", "from_type": "Person", "to_name": "Retrieval-Augmented Generation", "to_type": "Concept", "rel_type": "RESEARCHES"},
    {"from_name": "Bob Smith", "from_type": "Person", "to_name": "Zero-Trust Security", "to_type": "Concept", "rel_type": "SPECIALIZES_IN"},
    {"from_name": "Retrieval-Augmented Generation", "from_type": "Concept", "to_name": "Turbopuffer", "to_type": "Technology", "rel_type": "USES"},
]


async def seed_documents(tenant: str) -> int:
    """Ingest sample documents via the ingest API handler."""
    from app.api.ingest import DocumentIngestRequest, ingest_document

    count = 0
    for doc in SAMPLE_DOCUMENTS:
        try:
            req = DocumentIngestRequest(**doc, tenant=tenant)
            result = await ingest_document(req)
            console.print(f"  [green]✓[/green] Document: {doc['title'][:50]} (id={result.document_id[:8]}...)")
            count += 1
        except Exception as exc:
            console.print(f"  [red]✗[/red] Document: {doc['title'][:50]} – {exc}")
    return count


def seed_graph(tenant: str) -> tuple[int, int]:
    """Insert entities and relationships into Neo4j."""
    from app.graph.neo4j_client import get_neo4j_client

    neo = get_neo4j_client()
    entities_ok = 0
    rels_ok = 0

    for e in SAMPLE_ENTITIES:
        try:
            neo.merge_entity(
                name=e["name"],
                entity_type=e["entity_type"],
                properties=e["properties"],
                tenant=tenant,
            )
            console.print(f"  [green]✓[/green] Entity: {e['name']} ({e['entity_type']})")
            entities_ok += 1
        except Exception as exc:
            console.print(f"  [red]✗[/red] Entity: {e['name']} – {exc}")

    for r in SAMPLE_RELATIONSHIPS:
        try:
            neo.merge_relationship(
                from_name=r["from_name"],
                from_type=r["from_type"],
                to_name=r["to_name"],
                to_type=r["to_type"],
                rel_type=r["rel_type"],
                tenant=tenant,
            )
            console.print(f"  [green]✓[/green] Relationship: {r['from_name']} –[{r['rel_type']}]→ {r['to_name']}")
            rels_ok += 1
        except Exception as exc:
            console.print(f"  [red]✗[/red] Relationship: {r['from_name']}→{r['to_name']} – {exc}")

    return entities_ok, rels_ok


async def main(tenant: str = "default") -> None:
    from app.core.logging import configure_logging
    configure_logging()

    console.print(f"\n[bold blue]Seeding data for tenant: {tenant}[/bold blue]\n")

    console.print("[bold]1. Seeding documents (PostgreSQL + Turbopuffer)...[/bold]")
    docs_ok = await seed_documents(tenant)

    console.print("\n[bold]2. Seeding graph data (Neo4j)...[/bold]")
    entities_ok, rels_ok = seed_graph(tenant)

    console.print(f"""
[bold green]Seed complete![/bold green]
  Documents:     {docs_ok}/{len(SAMPLE_DOCUMENTS)}
  Entities:      {entities_ok}/{len(SAMPLE_ENTITIES)}
  Relationships: {rels_ok}/{len(SAMPLE_RELATIONSHIPS)}

[dim]You can now run queries against the seeded data.[/dim]
""")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Seed demo data")
    parser.add_argument("--tenant", default="default", help="Tenant namespace")
    args = parser.parse_args()

    asyncio.run(main(tenant=args.tenant))
