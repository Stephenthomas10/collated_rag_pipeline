# =============================================================================
# Agentic RAG – Makefile
# =============================================================================
# Usage: make <target>
# All targets assume you are in the repo root with .env configured.

.PHONY: help setup install lint test run seed docs schema demo clean docker-up docker-down migrate

# Default target: show help
help:
	@echo ""
	@echo "Agentic RAG – Available Make targets:"
	@echo ""
	@echo "  setup      – Install dependencies and copy .env.example → .env"
	@echo "  install    – Install Python dependencies (pip install -e .[dev])"
	@echo "  lint       – Run ruff linter and type checks"
	@echo "  test       – Run pytest test suite"
	@echo "  run        – Start FastAPI development server"
	@echo "  seed       – Seed sample data into all data stores"
	@echo "  docs       – Build MkDocs documentation (output: site/)"
	@echo "  schema     – Generate schema documentation artifacts"
	@echo "  demo       – Run all demo scenarios via CLI"
	@echo "  migrate    – Run Alembic migrations"
	@echo "  docker-up  – Start Docker Compose services (postgres + neo4j)"
	@echo "  docker-down – Stop Docker Compose services"
	@echo "  clean      – Remove build artifacts"
	@echo ""

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
setup: install
	@# Copy .env.example → .env if .env doesn't exist
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "Created .env from .env.example – fill in your credentials."; \
	else \
		echo ".env already exists."; \
	fi
	@# Install pre-commit hooks
	pre-commit install || true
	@echo "Setup complete. Run 'make docker-up' then 'make migrate' then 'make seed'."

install:
	pip install -e ".[dev]"

# ---------------------------------------------------------------------------
# Development
# ---------------------------------------------------------------------------
lint:
	@# Run ruff (fast Python linter + formatter)
	ruff check app/ tests/ scripts/ --fix
	ruff format app/ tests/ scripts/
	@# Optional: mypy type checking
	mypy app/ --ignore-missing-imports || true

test:
	@# Run pytest with coverage
	pytest tests/ -v --tb=short

test-unit:
	pytest tests/unit/ -v --tb=short

test-api:
	pytest tests/api/ -v --tb=short

run:
	@# Start FastAPI with hot reload
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
migrate:
	@# Run Alembic migrations
	alembic upgrade head

seed:
	@# Seed sample documents, entities, and graph relationships
	python -m scripts.seed_data

check-env:
	@# Validate environment configuration
	python -m scripts.check_env

# ---------------------------------------------------------------------------
# Schema generation
# ---------------------------------------------------------------------------
schema:
	@# Generate schema docs to docs/generated/ and app/schemas/generated/
	python -m scripts.generate_schema_docs

# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------
docs:
	@# Build MkDocs Material site
	mkdocs build --strict

docs-serve:
	@# Serve docs locally with live reload
	mkdocs serve

# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
demo:
	@# Run all demo scenarios
	python -m scripts.demo_run

demo-scenario:
	@# Run a specific scenario: make demo-scenario SCENARIO=vector_only
	python -m scripts.demo_run --scenario $(SCENARIO)

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------
docker-up:
	@# Start postgres and neo4j in background
	docker compose up -d postgres neo4j
	@echo "Waiting for services to be ready..."
	@sleep 5
	@echo "PostgreSQL: localhost:5432"
	@echo "Neo4j browser: http://localhost:7474"

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage site/
