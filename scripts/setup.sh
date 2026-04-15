#!/usr/bin/env bash
# setup.sh — Quick setup for Linux / macOS / Git Bash on Windows
set -euo pipefail

echo "=== Agentic RAG Demo — Setup ==="

# 1. Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python: $python_version"

# 2. Create virtual environment if not already active
if [ -z "${VIRTUAL_ENV:-}" ]; then
  if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
  fi
  echo "Activating .venv..."
  source .venv/bin/activate
fi

# 3. Install dependencies
echo "Installing dependencies..."
pip install -e ".[dev]" --quiet

# 4. Copy .env if not present
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Copied .env.example → .env — please fill in your API keys."
else
  echo ".env already exists."
fi

# 5. Seed SQLite
echo "Seeding SQLite..."
python scripts/seed_sql.py

echo ""
echo "=== Setup complete ==="
echo "Next steps:"
echo "  1. Edit .env with your API keys (ANTHROPIC_API_KEY required)"
echo "  2. (Optional) python scripts/seed_neo4j.py"
echo "  3. (Optional) python scripts/seed_vector.py"
echo "  4. uvicorn app.main:app --reload"
echo "  5. OR: python -m app.cli"
