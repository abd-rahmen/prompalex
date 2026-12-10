.PHONY: setup lint test run benchmark sync-readme

# Windows uses .venv\Scripts; Linux and macOS use .venv/bin.
ifeq ($(OS),Windows_NT)
VENV_BIN := .venv/Scripts
EXE := .exe
else
VENV_BIN := .venv/bin
EXE :=
endif

setup:
ifeq ($(OS),Windows_NT)
	powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
else
	python3 -m venv .venv
	$(VENV_BIN)/python$(EXE) -m pip install -r requirements-dev.txt
	@test -f .env || (cp .env.example .env && echo "Copied .env.example to .env; fill in GROQ_API_KEY and GEMINI_API_KEY.")
endif

lint:
	$(VENV_BIN)/ruff$(EXE) check .
	$(VENV_BIN)/ruff$(EXE) format --check .

test: lint
	$(VENV_BIN)/pytest$(EXE) -v

run:
	$(VENV_BIN)/streamlit$(EXE) run app.py

benchmark:
	$(VENV_BIN)/python$(EXE) -m eval.smoke_test
	$(VENV_BIN)/python$(EXE) -m eval.benchmark --mode all
	$(VENV_BIN)/python$(EXE) -m eval.sync_readme

sync-readme:
	$(VENV_BIN)/python$(EXE) -m eval.sync_readme
