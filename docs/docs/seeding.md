# Seeding Data

## SQLite (always required)

```bash
python scripts/seed_sql.py
```

Creates `data/demo.db` with:
- 5 employees (Alice, Bob, Carol, Dan, Eve) across 3 teams
- 5 incidents (INC-101 through INC-105)
- 5 policy documents

Safe to re-run — drops and recreates tables.

## Neo4j (optional)

```bash
python scripts/seed_neo4j.py
```

Creates graph nodes and edges matching the SQLite data.
Skip with `MOCK_GRAPH=true` in `.env`.

**Tip:** Use Neo4j Desktop (free) or Docker:

```bash
docker run -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5
```

## Turbopuffer (optional)

```bash
python scripts/seed_vector.py
```

Uploads 5 text chunks to the configured namespace.
Skip with `MOCK_VECTOR=true` in `.env`.

## Verifying the seed

**SQLite:**
```bash
sqlite3 data/demo.db "SELECT * FROM employees;"
```

**Neo4j** (Cypher shell or Neo4j Browser):
```cypher
MATCH (n) RETURN n LIMIT 20
```

**Turbopuffer:** check your namespace in the Turbopuffer console.
