# run.ps1 — Start the FastAPI server (PowerShell)
if (Test-Path ".venv") {
    .\.venv\Scripts\Activate.ps1
}
Write-Host "Starting Agentic RAG Demo API on http://localhost:8000" -ForegroundColor Cyan
uvicorn app.main:app --reload --port 8000
