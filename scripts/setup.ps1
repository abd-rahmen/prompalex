# Create virtual environment, install dependencies, and copy .env template if absent.
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    uv venv .venv
}

uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt

if (-not (Test-Path ".env")) {
    Copy-Item .env.example .env
    Write-Host "Copied .env.example to .env; fill in GROQ_API_KEY and GEMINI_API_KEY."
}
