#!/usr/bin/env bash
# run.sh — Start the FastAPI server (bash)
set -euo pipefail

if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  source .venv/bin/activate
fi

echo "Starting Agentic RAG Demo API on http://localhost:8000"
uvicorn app.main:app --reload --port 8000
