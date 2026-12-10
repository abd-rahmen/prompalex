"""Repository-wide secret pattern scan guard to run cleanly inside CI/pytest."""

from __future__ import annotations

from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parent.parent

KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Google API key prefix", re.compile(r"AIza[0-9A-Za-z_-]{8,}")),
    ("Groq API key prefix", re.compile(r"gsk_[0-9A-Za-z_-]{8,}")),
    ("OpenAI-style key prefix", re.compile(r"\bsk-[0-9A-Za-z_-]{12,}")),
    (
        "Hardcoded api_key literal",
        re.compile(r"""api_key\s*=\s*['"](?!test-|your_|dummy|placeholder)[^'"]{8,}['"]""", re.I),
    ),
)

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "cache", "history", "venv"}
SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pyc",
    ".pdf",
    ".db",
    ".sqlite",
    ".sqlite3",
}


def test_no_secret_key_patterns_in_workspace():
    """Fail if any tracked workspace source, doc, test, or workflow contains an API key pattern."""
    findings: list[str] = []
    for path in sorted(ROOT_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example":
            continue
        if any(part in SKIP_DIRS or part.startswith(".venv") for part in path.parts):
            continue
        if path.suffix.lower() in SKIP_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in KEY_PATTERNS:
                if pat.search(line):
                    rel = path.relative_to(ROOT_DIR).as_posix()
                    findings.append(f"{rel}:{lineno} matched {label}")
    assert not findings, "Potential secret key pattern(s) detected:\n" + "\n".join(findings)
