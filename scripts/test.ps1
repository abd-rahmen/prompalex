# Run ruff lint, formatting check, and offline pytest suite.
$ErrorActionPreference = "Stop"

.venv\Scripts\ruff.exe check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.venv\Scripts\ruff.exe format --check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.venv\Scripts\pytest.exe -v
exit $LASTEXITCODE
