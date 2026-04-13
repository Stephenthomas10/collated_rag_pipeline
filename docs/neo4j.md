# Neo4j Integration

## Configuration

```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=neo4jpass
NEO4J_DATABASE=neo4j
```

## Node Types (after seeding)

- `Person` – individuals (researchers, employees)
- `Organization` – companies, institutions
- `Concept` – abstract concepts (RAG, zero-trust)
- `Technology` – tools and products (Neo4j, Turbopuffer)

## Relationship Types

- `WORKS_FOR` – Person → Organization
- `PARTNERS_WITH` – Organization → Organization
- `RESEARCHES` – Person → Concept
- `SPECIALIZES_IN` – Person → Concept
- `USES` – Concept → Technology

## Cypher Examples

```cypher
// Find all organisations Acme Corp is connected to
MATCH (a:Organization {name: "Acme Corporation"})-[r]-(b:Organization)
RETURN a.name, type(r), b.name

// Find researchers working on a concept
MATCH (p:Person)-[:RESEARCHES]->(c:Concept {name: "Retrieval-Augmented Generation"})
RETURN p.name, p.role

// 2-hop traversal from a person
MATCH path = (p:Person {name: "Alice Johnson"})-[*1..2]->(end)
RETURN path LIMIT 20
```

## Error Handling

Neo4j errors are caught at two levels:

1. **Connection errors** – `Neo4jConnectionError` raised at driver creation
2. **Query errors** – `Neo4jQueryError` raised if Cypher fails

Both are retried by tenacity (3 attempts, exponential backoff).

## Security Note

Node labels and relationship types **cannot** be parameterised in Cypher.
The client uses `_sanitise_label()` and `_sanitise_rel_type()` to validate
these against a safe identifier pattern (`[A-Za-z_][A-Za-z0-9_]*`) before
interpolating them into queries. This prevents Cypher injection.

## Mock Mode

If the Neo4j driver cannot be imported, a mock driver is used that returns
empty results. The system continues to function.
