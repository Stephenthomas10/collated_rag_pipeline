"""
seed_sql.py — populate SQLite with demo data.

Run: python scripts/seed_sql.py

Creates three tables:
  employees  — people, teams, roles
  incidents  — tracked outages / tickets
  policies   — HR / IT policy metadata (content stored as text)

Safe to re-run; drops and recreates tables each time.
"""

import sqlite3
import sys
from pathlib import Path

# Allow running from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.logger import get_logger

log = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    id        INTEGER PRIMARY KEY,
    name      TEXT NOT NULL,
    team      TEXT NOT NULL,
    role      TEXT NOT NULL,
    email     TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id            TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    status        TEXT NOT NULL CHECK(status IN ('open','closed','investigating')),
    assigned_team TEXT NOT NULL,
    system        TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    id         INTEGER PRIMARY KEY,
    title      TEXT NOT NULL,
    category   TEXT NOT NULL,
    content    TEXT NOT NULL,
    department TEXT NOT NULL
);
"""

EMPLOYEES = [
    (1, "Alice Chen",  "platform",   "engineer", "alice@demo.io"),
    (2, "Bob Okafor",  "hr-systems", "manager",  "bob@demo.io"),
    (3, "Carol Reyes", "data",       "engineer", "carol@demo.io"),
    (4, "Dan Park",    "platform",   "engineer", "dan@demo.io"),
    (5, "Eve Torres",  "hr-systems", "engineer", "eve@demo.io"),
]

INCIDENTS = [
    ("INC-101", "Payroll latency spike",     "closed",        "platform",   "payroll",       "2024-11-01"),
    ("INC-102", "HR portal login failure",   "open",          "hr-systems", "hr-portal",     "2024-11-15"),
    ("INC-103", "Data pipeline delay",       "open",          "data",       "data-pipeline", "2024-11-20"),
    ("INC-104", "Auth service timeout",      "investigating", "platform",   "auth",          "2024-11-22"),
    ("INC-105", "Report generation failure", "closed",        "data",       "data-pipeline", "2024-10-30"),
]

POLICIES = [
    (1, "Remote Work Policy",       "hr",       "Employees may work from home up to 3 days per week with manager approval. All remote work must be logged in the HR portal.", "hr"),
    (2, "Annual Leave Policy",      "hr",       "Employees are entitled to 25 days of annual leave per year. Leave requests must be submitted at least 2 weeks in advance.", "hr"),
    (3, "VPN Access Guide",         "it",       "Use the corporate VPN when accessing internal services from outside the office. Contact IT support for VPN credentials.", "engineering"),
    (4, "Incident Response Policy", "it",       "All P1 incidents must be acknowledged within 15 minutes. P2 within 1 hour. Use the #incidents Slack channel to coordinate.", "engineering"),
    (5, "Data Retention Policy",    "legal",    "Customer data must be retained for 7 years per regulatory requirements. PII must be anonymised after 90 days of inactivity.", "legal"),
]


def seed() -> None:
    db_path = settings.sqlite_db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("Seeding SQLite at %s", db_path)
    with sqlite3.connect(str(db_path)) as conn:
        # Drop existing tables for a clean seed
        conn.execute("DROP TABLE IF EXISTS employees")
        conn.execute("DROP TABLE IF EXISTS incidents")
        conn.execute("DROP TABLE IF EXISTS policies")
        conn.executescript(SCHEMA)

        conn.executemany(
            "INSERT INTO employees VALUES (?,?,?,?,?)", EMPLOYEES
        )
        conn.executemany(
            "INSERT INTO incidents VALUES (?,?,?,?,?,?)", INCIDENTS
        )
        conn.executemany(
            "INSERT INTO policies VALUES (?,?,?,?,?)", POLICIES
        )
        conn.commit()

    log.info(
        "Seeded: %d employees, %d incidents, %d policies",
        len(EMPLOYEES), len(INCIDENTS), len(POLICIES),
    )
    print(f"SQLite seeded at: {db_path.resolve()}")


if __name__ == "__main__":
    seed()
