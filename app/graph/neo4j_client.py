"""
app/graph/neo4j_client.py
--------------------------
Neo4j graph database client.

Provides:
- Entity ingestion (create/merge nodes)
- Relationship ingestion (create/merge edges)
- Graph traversal search
- Schema inspection (node labels, relationship types)
- Health check

All operations use tenacity for retry on transient connection failures.
Error handling is explicit – graph errors are logged and surfaced, never swallowed.
"""
from __future__ import annotations

import time
from typing import Any

import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
    before_sleep_log,
)

from app.core.config import get_settings
from app.core.logging import LogField
from app.models.query import RetrievalFilter

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Neo4j-specific exceptions
# ---------------------------------------------------------------------------
class Neo4jConnectionError(Exception):
    """Raised when the Neo4j driver cannot connect."""


class Neo4jQueryError(Exception):
    """Raised when a Cypher query fails."""


# ---------------------------------------------------------------------------
# Retry policy for Neo4j calls
# ---------------------------------------------------------------------------
def _neo4j_retry():
    settings = get_settings()
    return retry(
        retry=retry_if_exception_type((Neo4jConnectionError, Exception)),
        stop=stop_after_attempt(settings.retry_max_attempts),
        wait=wait_exponential(
            multiplier=1,
            min=settings.retry_wait_min,
            max=settings.retry_wait_max,
        ) + wait_random(0, 0.5),
        before_sleep=before_sleep_log(log, "warning"),  # type: ignore[arg-type]
        reraise=True,
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class Neo4jClient:
    """Neo4j graph database client.

    Wraps the official neo4j Python driver with:
    - Lazy connection (driver created on first use)
    - Retry logic for transient failures
    - Structured logging on all errors
    - Graceful degradation when credentials are missing

    Session management:
        Each method creates a fresh session and closes it after use.
        This is the recommended pattern for request-scoped Neo4j access.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._driver: Any = None

    def _get_driver(self) -> Any:
        """Lazily create the Neo4j driver."""
        if self._driver is None:
            uri = self.settings.neo4j_uri
            user = self.settings.neo4j_user
            password = self.settings.neo4j_password_value

            if not password or password == "neo4jpass":
                log.warning("neo4j.default_credentials", hint="Set NEO4J_PASSWORD in .env for production")

            try:
                from neo4j import GraphDatabase  # type: ignore[import]
                self._driver = GraphDatabase.driver(uri, auth=(user, password))
                log.info("neo4j.driver_created", uri=uri)
            except ImportError:
                log.error("neo4j.import_failed", hint="pip install neo4j")
                return _MockNeo4jDriver()
            except Exception as exc:
                log.error("neo4j.driver_creation_failed", error=str(exc))
                raise Neo4jConnectionError(f"Cannot connect to Neo4j at {uri}: {exc}") from exc

        return self._driver

    def close(self) -> None:
        """Close the driver and release connection pool resources."""
        if self._driver is not None:
            try:
                self._driver.close()
                log.info("neo4j.driver_closed")
            except Exception as exc:
                log.warning("neo4j.close_failed", error=str(exc))
            finally:
                self._driver = None

    def _run_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        """Execute a Cypher query and return results as a list of dicts.

        This is the low-level method used by all higher-level methods.
        """
        driver = self._get_driver()
        db = self.settings.neo4j_database
        params = parameters or {}

        try:
            with driver.session(database=db) as session:
                result = session.run(query, **params)
                records = [dict(r) for r in result]
                return records
        except Exception as exc:
            log.error(
                "neo4j.query_failed",
                query=query[:200],  # truncate for safety
                **{LogField.ERROR_CLASS: type(exc).__name__, LogField.ERROR_MESSAGE: str(exc)},
            )
            raise Neo4jQueryError(f"Cypher query failed: {exc}") from exc

    # -------------------------------------------------------------------------
    # Entity ingestion
    # -------------------------------------------------------------------------
    @_neo4j_retry()
    def merge_entity(
        self,
        name: str,
        entity_type: str,
        properties: dict | None = None,
        tenant: str = "default",
    ) -> str | None:
        """Create or update a graph node representing an entity.

        Uses MERGE to avoid duplicates (idempotent).

        Args:
            name: Entity name (used as merge key).
            entity_type: Neo4j node label (e.g. 'Person', 'Organization').
            properties: Additional properties to set on the node.
            tenant: Tenant namespace for data isolation.

        Returns:
            Neo4j element ID of the node, or None on failure.
        """
        props = properties or {}
        props.update({"name": name, "tenant": tenant})

        # Dynamically build a label-safe Cypher query.
        # Node labels cannot be parameterised in Cypher, so we validate first.
        safe_label = _sanitise_label(entity_type)
        query = f"""
        MERGE (e:{safe_label} {{name: $name, tenant: $tenant}})
        SET e += $props
        RETURN elementId(e) AS node_id
        """
        start = time.perf_counter()
        try:
            results = self._run_query(query, {"name": name, "tenant": tenant, "props": props})
            elapsed = (time.perf_counter() - start) * 1000
            node_id = results[0]["node_id"] if results else None
            log.info("neo4j.merge_entity_ok", name=name, label=safe_label, node_id=node_id, latency_ms=elapsed)
            return node_id
        except Neo4jQueryError:
            log.error("neo4j.merge_entity_failed", name=name, label=safe_label)
            raise

    @_neo4j_retry()
    def merge_relationship(
        self,
        from_name: str,
        from_type: str,
        to_name: str,
        to_type: str,
        rel_type: str,
        properties: dict | None = None,
        tenant: str = "default",
    ) -> bool:
        """Create or update a directed relationship between two entities.

        Returns True if successful, False if one of the nodes doesn't exist.
        """
        safe_from = _sanitise_label(from_type)
        safe_to = _sanitise_label(to_type)
        safe_rel = _sanitise_rel_type(rel_type)
        props = properties or {}

        query = f"""
        MATCH (a:{safe_from} {{name: $from_name, tenant: $tenant}})
        MATCH (b:{safe_to} {{name: $to_name, tenant: $tenant}})
        MERGE (a)-[r:{safe_rel}]->(b)
        SET r += $props
        RETURN elementId(r) AS rel_id
        """
        try:
            results = self._run_query(
                query,
                {"from_name": from_name, "to_name": to_name, "tenant": tenant, "props": props},
            )
            log.info(
                "neo4j.merge_relationship_ok",
                from_name=from_name,
                to_name=to_name,
                rel_type=safe_rel,
            )
            return bool(results)
        except Neo4jQueryError:
            log.error("neo4j.merge_relationship_failed", from_name=from_name, to_name=to_name)
            raise

    # -------------------------------------------------------------------------
    # Graph search / traversal
    # -------------------------------------------------------------------------
    @_neo4j_retry()
    def search_entities(
        self,
        query_text: str,
        filters: RetrievalFilter | None = None,
        top_k: int = 10,
    ) -> list[dict]:
        """Full-text entity search using Neo4j's CONTAINS operator.

        For production use, consider creating a Neo4j full-text index:
          CREATE FULLTEXT INDEX entity_name_idx FOR (n:Entity) ON EACH [n.name, n.description]

        Args:
            query_text: Text to search for (case-insensitive CONTAINS).
            filters: Optional metadata filters.
            top_k: Maximum number of results.

        Returns:
            List of entity dicts with name, type, properties, and score.
        """
        tenant = filters.tenant if filters else "default"
        entity_type = filters.entity_type if filters else None
        effective_top_k = (filters.top_k if filters else top_k)

        if entity_type:
            safe_label = _sanitise_label(entity_type)
            where_label = f"n:{safe_label} AND "
        else:
            where_label = ""

        query = f"""
        MATCH (n)
        WHERE {where_label}n.tenant = $tenant
          AND toLower(n.name) CONTAINS toLower($search_text)
        RETURN n.name AS name,
               labels(n)[0] AS entity_type,
               properties(n) AS props,
               elementId(n) AS node_id
        LIMIT $top_k
        """
        start = time.perf_counter()
        try:
            results = self._run_query(
                query,
                {"tenant": tenant, "search_text": query_text, "top_k": effective_top_k},
            )
            elapsed = (time.perf_counter() - start) * 1000
            log.info("neo4j.search_ok", query=query_text[:50], count=len(results), latency_ms=elapsed)
            return results
        except Neo4jQueryError:
            log.error("neo4j.search_failed", query=query_text[:50])
            raise

    @_neo4j_retry()
    def traverse_from_entity(
        self,
        entity_name: str,
        entity_type: str | None = None,
        max_depth: int = 2,
        relationship_types: list[str] | None = None,
        tenant: str = "default",
    ) -> list[dict]:
        """Traverse the graph outward from a named entity.

        Returns paths up to max_depth hops away from the starting node.

        Args:
            entity_name: Name of the starting entity node.
            entity_type: Optional label to narrow the starting node.
            max_depth: Maximum traversal depth (keep ≤ 3 for performance).
            relationship_types: Optional allowlist of relationship types to follow.
            tenant: Tenant namespace.

        Returns:
            List of path dicts describing neighbours and relationships.
        """
        label_filter = f":{_sanitise_label(entity_type)}" if entity_type else ""
        rel_filter = (
            "|".join(_sanitise_rel_type(rt) for rt in relationship_types)
            if relationship_types
            else ""
        )
        rel_part = f"[r:{rel_filter}]" if rel_filter else "[r]"

        query = f"""
        MATCH path = (start{label_filter} {{name: $name, tenant: $tenant}})
                     -[{rel_part}*1..{max_depth}]->
                     (end)
        RETURN start.name AS start_name,
               labels(start)[0] AS start_type,
               [rel in relationships(path) | type(rel)] AS rel_chain,
               end.name AS end_name,
               labels(end)[0] AS end_type,
               length(path) AS depth
        LIMIT 50
        """
        start = time.perf_counter()
        try:
            results = self._run_query(query, {"name": entity_name, "tenant": tenant})
            elapsed = (time.perf_counter() - start) * 1000
            log.info("neo4j.traverse_ok", entity=entity_name, paths=len(results), latency_ms=elapsed)
            return results
        except Neo4jQueryError:
            log.error("neo4j.traverse_failed", entity=entity_name)
            raise

    # -------------------------------------------------------------------------
    # Schema inspection
    # -------------------------------------------------------------------------
    def get_schema_summary(self) -> dict:
        """Return the schema of the current Neo4j database.

        Fetches node labels, relationship types, and property keys.
        Safe to call even if the graph is empty.
        """
        try:
            labels_result = self._run_query("CALL db.labels() YIELD label RETURN label")
            rel_types_result = self._run_query(
                "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
            )
            prop_keys_result = self._run_query(
                "CALL db.propertyKeys() YIELD propertyKey RETURN propertyKey"
            )
            return {
                "node_labels": [r["label"] for r in labels_result],
                "relationship_types": [r["relationshipType"] for r in rel_types_result],
                "property_keys": [r["propertyKey"] for r in prop_keys_result],
            }
        except Exception as exc:
            log.warning("neo4j.schema_failed", error=str(exc))
            return {"error": str(exc)}

    def health_check(self) -> dict:
        """Verify Neo4j connectivity."""
        try:
            self._run_query("RETURN 1 AS ok")
            return {"service": "neo4j", "status": "ok", "uri": self.settings.neo4j_uri}
        except Exception as exc:
            log.error("neo4j.health_failed", error=str(exc))
            return {"service": "neo4j", "status": "error", "detail": str(exc)}


# ---------------------------------------------------------------------------
# Helpers: label/relationship type sanitisation
# (Neo4j labels cannot be parameterised – we must sanitise manually)
# ---------------------------------------------------------------------------
import re  # noqa: E402

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sanitise_label(label: str) -> str:
    """Ensure a node label contains only safe characters.

    Raises ValueError if the label is not safe, preventing Cypher injection.
    """
    clean = label.strip()
    if not _SAFE_IDENTIFIER.match(clean):
        raise ValueError(f"Unsafe Neo4j label: {clean!r}")
    return clean


def _sanitise_rel_type(rel_type: str) -> str:
    """Ensure a relationship type contains only safe characters."""
    clean = rel_type.strip().upper().replace(" ", "_")
    if not _SAFE_IDENTIFIER.match(clean):
        raise ValueError(f"Unsafe relationship type: {clean!r}")
    return clean


# ---------------------------------------------------------------------------
# Mock driver for development / missing credentials
# ---------------------------------------------------------------------------
class _MockNeo4jDriver:
    """No-op driver returned when neo4j package is not installed."""

    def session(self, **kwargs: Any):  # noqa: ANN201
        return _MockSession()

    def close(self) -> None:
        pass


class _MockSession:
    def __enter__(self) -> "_MockSession":
        log.warning("neo4j.mock_session_used")
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def run(self, *_: Any, **__: Any) -> list:
        return []


# Module-level singleton
_neo4j_client: Neo4jClient | None = None


def get_neo4j_client() -> Neo4jClient:
    """Return the module-level Neo4j client singleton."""
    global _neo4j_client
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    return _neo4j_client
