# setup.ps1 — Quick setup for Windows PowerShell
Write-Host "=== Agentic RAG Demo — Setup ===" -ForegroundColor Cyan

# 1. Check Python
$pyVersion = python --version 2>&1
Write-Host "Python: $pyVersion"

# 2. Create virtual environment if not active
if (-not $env:VIRTUAL_ENV) {
    if (-not (Test-Path ".venv")) {
        Write-Host "Creating virtual environment..."
        python -m venv .venv
    }
    Write-Host "Activating .venv..."
    .\.venv\Scripts\Activate.ps1
}

# 3. Install dependencies
Write-Host "Installing dependencies..."
pip install -e ".[dev]" --quiet

# 4. Copy .env
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Copied .env.example -> .env -- fill in your API keys." -ForegroundColor Yellow
} else {
    Write-Host ".env already exists."
}

# 5. Seed SQLite
Write-Host "Seeding SQLite..."
python scripts/seed_sql.py

Write-Host ""
Write-Host "=== Setup complete ===" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Edit .env with your API keys (ANTHROPIC_API_KEY required)"
Write-Host "  2. (Optional) python scripts/seed_neo4j.py"
Write-Host "  3. (Optional) python scripts/seed_vector.py"
Write-Host "  4. uvicorn app.main:app --reload"
Write-Host "  5. OR: python -m app.cli"
