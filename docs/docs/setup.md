# Setup

## Prerequisites

- Python 3.11+
- (Optional) Neo4j — or set `MOCK_GRAPH=true`
- (Optional) Turbopuffer account — or set `MOCK_VECTOR=true`
- Anthropic API key (required for LLM routing + synthesis)

## Step-by-step

### 1. Clone and configure

```bash
git clone <repo-url>
cd agentic-rag-demo
cp .env.example .env
```

Edit `.env` and fill in:
- `ANTHROPIC_API_KEY` (required)
- `TURBOPUFFER_API_KEY` (or set `MOCK_VECTOR=true`)
- `NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD` (or set `MOCK_GRAPH=true`)

### 2. Install dependencies

```bash
pip install -e ".[dev]"
```

Or with docs:
```bash
pip install -e ".[dev,docs]"
```

### 3. Seed the data

```bash
# SQLite (always works, no credentials)
python scripts/seed_sql.py

# Neo4j (requires running Neo4j instance, or skip with MOCK_GRAPH=true)
python scripts/seed_neo4j.py

# Turbopuffer (requires API key, or skip with MOCK_VECTOR=true)
python scripts/seed_vector.py
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

API is available at `http://localhost:8000`.
Interactive docs at `http://localhost:8000/docs`.

### 5. Run the CLI

```bash
python -m app.cli
```

### 6. Run tests

```bash
pytest tests/ -v
```

All tests use mock mode — no external credentials needed.

## Windows PowerShell

Use the provided script:

```powershell
.\scripts\setup.ps1
.\scripts\run.ps1
```

## Bash / Linux / macOS

```bash
bash scripts/setup.sh
bash scripts/run.sh
```
