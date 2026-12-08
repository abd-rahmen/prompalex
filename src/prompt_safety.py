"""Helpers for safely encoding untrusted values embedded in model prompts."""

from __future__ import annotations

import json


def encode_prompt_data(**fields: object) -> str:
    """Encode untrusted prompt values as a single JSON object."""
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
