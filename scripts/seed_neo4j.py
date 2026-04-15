"""
seed_neo4j.py — populate Neo4j with demo graph data.

Run: python scripts/seed_neo4j.py

Creates nodes: Employee, Team, Service, Incident
Creates edges: MEMBER_OF, OWNS, AFFECTS, DEPENDS_ON

Requires NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD in .env
Set MOCK_GRAPH=true to skip (seed_sql.py is always safe to run).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.logger import get_logger

log = get_logger(__name__)

TEAMS = ["platform", "hr-systems", "data"]

EMPLOYEES = [
    {"name": "Alice Chen",  "email": "alice@demo.io", "role": "engineer", "team": "platform"},
    {"name": "Bob Okafor",  "email": "bob@demo.io",   "role": "manager",  "team": "hr-systems"},
    {"name": "Carol Reyes", "email": "carol@demo.io", "role": "engineer", "team": "data"},
    {"name": "Dan Park",    "email": "dan@demo.io",   "role": "engineer", "team": "platform"},
    {"name": "Eve Torres",  "email": "eve@demo.io",   "role": "engineer", "team": "hr-systems"},
]

SERVICES = [
    {"name": "payroll",       "owner": "platform"},
    {"name": "hr-portal",     "owner": "hr-systems"},
    {"name": "data-pipeline", "owner": "data"},
    {"name": "auth",          "owner": "platform"},
]

INCIDENTS = [
    {"id": "INC-101", "title": "Payroll latency spike",   "status": "closed", "service": "payroll"},
    {"id": "INC-102", "title": "HR portal login failure", "status": "open",   "service": "hr-portal"},
    {"id": "INC-103", "title": "Data pipeline delay",     "status": "open",   "service": "data-pipeline"},
]

# service → depends_on
DEPENDENCIES = [
    ("payroll",       "auth"),
    ("hr-portal",     "auth"),
    ("data-pipeline", "auth"),
]


def seed() -> None:
    if settings.mock_graph:
        print("MOCK_GRAPH=true — skipping Neo4j seed (mock data is embedded in graph_tool.py)")
        return

    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("neo4j package not installed. Run: pip install neo4j")
        sys.exit(1)

    log.info("Connecting to Neo4j at %s", settings.neo4j_uri)
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )

    try:
        with driver.session() as s:
            # Wipe existing demo data
            s.run("MATCH (n) DETACH DELETE n")
            log.info("Cleared existing nodes")

            # Teams
            for team in TEAMS:
                s.run("CREATE (:Team {name: $name})", name=team)

            # Employees + MEMBER_OF
            for emp in EMPLOYEES:
                s.run(
                    """
                    CREATE (e:Employee {name: $name, email: $email, role: $role})
                    WITH e
                    MATCH (t:Team {name: $team})
                    CREATE (e)-[:MEMBER_OF]->(t)
                    """,
                    **emp,
                )

            # Services + OWNS
            for svc in SERVICES:
                s.run(
                    """
                    CREATE (s:Service {name: $name})
                    WITH s
                    MATCH (t:Team {name: $owner})
                    CREATE (t)-[:OWNS]->(s)
                    """,
                    **svc,
                )

            # Incidents + AFFECTS
            for inc in INCIDENTS:
                s.run(
                    """
                    CREATE (i:Incident {id: $id, title: $title, status: $status})
                    WITH i
                    MATCH (s:Service {name: $service})
                    CREATE (i)-[:AFFECTS]->(s)
                    """,
                    **inc,
                )

            # Dependencies
            for src, dst in DEPENDENCIES:
                s.run(
                    """
                    MATCH (a:Service {name: $src}), (b:Service {name: $dst})
                    CREATE (a)-[:DEPENDS_ON]->(b)
                    """,
                    src=src, dst=dst,
                )

        log.info("Neo4j seeded successfully")
        print("Neo4j graph seeded.")

    except Exception as exc:
        log.error("Neo4j seed failed: %s", exc)
        print(f"ERROR: {exc}")
        print("Tip: Set MOCK_GRAPH=true in .env to skip Neo4j and use in-memory mock.")
    finally:
        driver.close()


if __name__ == "__main__":
    seed()
