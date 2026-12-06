# Smoke-test models, run Text/Media and Code benchmarks, and sync README summary tables.
$ErrorActionPreference = "Stop"

.venv\Scripts\python.exe -m eval.smoke_test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.venv\Scripts\python.exe -m eval.benchmark --mode all
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.venv\Scripts\python.exe -m eval.benchmark_code --dataset both
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.venv\Scripts\python.exe -m eval.sync_readme
exit $LASTEXITCODE
