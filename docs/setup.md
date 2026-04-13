# Setup Guide

## Prerequisites

- Python 3.12+
- Docker and Docker Compose
- Git
- API keys: Anthropic, Turbopuffer, Langfuse

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-org/agentic-rag
cd agentic-rag
```

### 2. Install Dependencies

```bash
make install
# or manually:
pip install -e ".[dev]"
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and fill in:
#   ANTHROPIC_API_KEY=sk-ant-...
#   TURBOPUFFER_API_KEY=...
#   LANGFUSE_PUBLIC_KEY=pk-lf-...
#   LANGFUSE_SECRET_KEY=sk-lf-...
```

### 4. Start Local Services

```bash
make docker-up
# Starts PostgreSQL on :5432 and Neo4j on :7474/:7687
```

### 5. Run Database Migrations

```bash
make migrate
# Creates all PostgreSQL tables
```

### 6. Seed Demo Data

```bash
make seed
# Inserts 5 sample documents + 8 entities + 6 relationships
```

### 7. Start the Application

```bash
make run
# API at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 8. Verify Setup

```bash
make check-env      # Verify all env vars
curl localhost:8000/health  # Check service connectivity
```

## Verify Installation

```bash
# All tests should pass (unit + API smoke)
make test

# Generate schema docs
make schema

# Run demo scenarios
make demo
```
