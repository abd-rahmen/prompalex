"""Smoke-test configured Groq and Gemini models before running full evaluations."""

from __future__ import annotations

import asyncio

from src.config import AppConfig, load_config
from src.llm import LLMClientError, MultiProviderLLMClient


async def _run_smoke_test(config: AppConfig) -> int:
    client = MultiProviderLLMClient(config)
    results = await client.smoke_test_models()
    for role, info in results.items():
        fb_note = " (FALLBACK)" if info["fallback_used"] else ""
        status_note = f" status={info['status']}" if info.get("status", "ok") != "ok" else ""
        print(
            f"[{role}] configured={info['configured_model']} used={info['model_used']}{fb_note} "
            f"latency={info['latency_ms']}ms tokens={info['tokens']}{status_note}"
        )
    return 0


def main() -> int:
    """CLI entry point to smoke-test configured Groq and Gemini models."""
    config = load_config()
    missing = config.missing_keys()
    if missing:
        print(f"Missing required API key(s): {', '.join(missing)}. Add them to .env.")
        return 1
    try:
        return asyncio.run(_run_smoke_test(config))
    except (LLMClientError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
