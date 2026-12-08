# Contributing to Prompalex

## Setup & Local Checks

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
powershell -ExecutionPolicy Bypass -File scripts/test.ps1
```

On Linux or macOS, use:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -v
```

## Guidelines

1. **Tests stay offline**: Unit and UI tests use `MockLLMClient` (`tests/conftest.py`) and must run without network access or real API keys.
2. **Style & Types**: Add type annotations and short docstrings to public functions and classes. All changes must pass `ruff check .` and `ruff format --check .`.
3. **Never commit secrets**: Keep API keys in `.env` (gitignored) and use `test-*` or `your_*_here` placeholders in tests and `.env.example`.
4. **Never fabricate benchmark numbers**: Every score in `results/*.md` and `README.md` must come from running `eval.benchmark` / `eval.benchmark_code` followed by `python -m eval.sync_readme`.
