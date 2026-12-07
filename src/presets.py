"""Shared preset loader reading UI demo prompts from eval/prompts.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from src.config import ROOT_DIR
from src.schemas import RunMode


class PromptEntry(TypedDict):
    """Schema for an evaluation or UI preset prompt entry."""

    id: str
    title: str
    category: str
    language: str
    is_preset: bool
    raw_prompt: str
    mode: NotRequired[RunMode]


def load_eval_prompts(
    path: Path | None = None, *, mode: RunMode | None = None
) -> list[PromptEntry]:
    """Load Text/Media evaluation prompts optionally filtered by mode."""
    target = path or (ROOT_DIR / "eval" / "prompts.json")
    data = json.loads(target.read_text(encoding="utf-8"))
    entries: list[PromptEntry] = []
    for item in data:
        normalized = dict(item)
        normalized.setdefault("mode", "text")
        entry = PromptEntry(**normalized)
        if mode is None or entry.get("mode", "text") == mode:
            entries.append(entry)
    return entries


def load_ui_presets(path: Path | None = None, *, mode: RunMode = "text") -> list[PromptEntry]:
    """Return up to 3 demo preset entries for the requested UI mode."""
    if mode == "code":
        presets: list[PromptEntry] = []
        for fname in ("code_tasks_hard.json", "code_tasks.json"):
            code_path = ROOT_DIR / "eval" / fname
            if not code_path.exists():
                continue
            tasks = json.loads(code_path.read_text(encoding="utf-8"))
            for task in tasks:
                if task.get("is_preset"):
                    presets.append(
                        PromptEntry(
                            id=task["id"],
                            title=task["title"],
                            category=task.get("difficulty", "coding"),
                            language="en",
                            is_preset=True,
                            raw_prompt=task["raw_request"],
                            mode="code",
                        )
                    )
        return presets[:3]

    return [item for item in load_eval_prompts(path, mode=mode) if item.get("is_preset")][:3]


def load_code_tasks(
    path: Path | None = None,
    *,
    dataset: Literal["standard", "hard"] = "standard",
) -> list[dict]:
    """Load Code Mode tasks from the standard or hard JSON task dataset."""
    if path is not None:
        target = path
    elif dataset == "hard":
        target = ROOT_DIR / "eval" / "code_tasks_hard.json"
    else:
        target = ROOT_DIR / "eval" / "code_tasks.json"
    return json.loads(target.read_text(encoding="utf-8"))
