.PHONY: setup lint test run benchmark sync-readme

setup:
	powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

lint:
	.venv/Scripts/ruff.exe check . && .venv/Scripts/ruff.exe format --check .

test:
	powershell -ExecutionPolicy Bypass -File scripts/test.ps1

run:
	powershell -ExecutionPolicy Bypass -File scripts/run.ps1

benchmark:
	powershell -ExecutionPolicy Bypass -File scripts/benchmark.ps1

sync-readme:
	.venv/Scripts/python.exe -m eval.sync_readme
