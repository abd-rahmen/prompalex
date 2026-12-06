# Security Policy

## Reporting a Vulnerability

Do **not** open a public GitHub issue for suspected security vulnerabilities or exposed credentials. Instead, contact the repository maintainers privately or submit a private GitHub Security Advisory with reproduction steps and affected file paths.

## Code Mode Sandbox Notice

Code Mode executes LLM-generated Python inside an isolated temporary directory (`python -I`, `stdin=DEVNULL`, `5.0s` timeout, `32 KiB` output cap, scrubbed environment `{"PYTHONIOENCODING": "utf-8"}`) after running an `ast` gate blocking imports/calls such as `os`, `sys`, `subprocess`, `socket`, `requests`, `urllib`, `shutil`, `pathlib`, `open()` write/dynamic modes, `eval`, `exec`, and `__import__`.

- **Subprocess sandbox is best-effort only**: Without Docker, candidate Python still executes in a subprocess on the host OS and is **not** a hard security boundary.
- **Untrusted inputs**: Enable Docker isolation (`--docker` in CLI or the Docker toggle in the UI), which runs code inside `python:3.12-slim` with `--network none --read-only --memory 256m --cpus 1.0`.

## API Key Handling

- Store `GROQ_API_KEY` and `GEMINI_API_KEY` exclusively in `.env` (covered by `.gitignore`).
- Never log, print, export into bundles, or pass parent environment variables into Code Mode child processes.
