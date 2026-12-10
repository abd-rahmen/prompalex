"""Pre-run UI preset prompts (Text, Image, and Video) against live models and populate cache/."""

from __future__ import annotations

import asyncio

from src.agents import AnalyzerValidationError
from src.code_pipeline import CodePrompalexPipeline
from src.code_sandbox import SandboxUnavailableError, docker_available
from src.config import AppConfig, load_config
from src.llm import LLMClientError, MultiProviderLLMClient
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.presets import load_ui_presets


async def _run_warm_cache(config: AppConfig) -> int:
    llm = MultiProviderLLMClient(config)
    text_pipeline = PrompalexPipeline(llm, config)
    media_pipeline = MediaPrompalexPipeline(llm, config)
    code_pipeline = CodePrompalexPipeline(llm, config)

    text_presets = load_ui_presets(mode="text")
    for idx, preset in enumerate(text_presets, start=1):
        print(f"[Text {idx}/{len(text_presets)}] Warming '{preset['id']}'...")
        result = await text_pipeline.run(
            preset["raw_prompt"],
            use_analyzer_cache=True,
            save_run_cache=True,
        )
        print(
            f"  -> train {result.baseline_train_score:.1f} -> {result.best_train_score:.1f}, "
            f"holdout {result.holdout_report.baseline_holdout_score:.1f} -> "
            f"{result.holdout_report.best_holdout_score:.1f} "
            f"(tokens={result.total_tokens}, time={result.wall_time_s:.2f}s)"
        )
        await asyncio.sleep(10.0)

    for mode in ("image", "video"):
        presets = load_ui_presets(mode=mode)  # type: ignore[arg-type]
        for idx, preset in enumerate(presets, start=1):
            print(f"[{mode.title()} {idx}/{len(presets)}] Warming Tier 1 '{preset['id']}'...")
            res = await media_pipeline.run(
                preset["raw_prompt"],
                mode=mode,  # type: ignore[arg-type]
                verify_with_generation=False,
                use_analyzer_cache=True,
                save_run_cache=True,
            )
            print(
                f"  -> Tier 1 score {res.baseline_score:.1f} -> {res.best_score:.1f} "
                f"(tokens={res.total_tokens}, time={res.wall_time_s:.2f}s)"
            )
            await asyncio.sleep(5.0)

    code_presets = load_ui_presets(mode="code")
    if code_presets and not docker_available():
        print("[Code] Docker is unavailable; skipping Code preset warming.")
    for idx, preset in enumerate(code_presets, start=1):
        print(f"[Code {idx}/{len(code_presets)}] Warming '{preset['id']}'...")
        c_res = await code_pipeline.run(
            preset["raw_prompt"],
            use_docker=True,
            use_analyzer_cache=True,
            save_run_cache=True,
            circuit_breaker_seconds=config.code_benchmark_circuit_breaker_seconds,
        )
        h_info = (
            f"{c_res.holdout_report.baseline_holdout_score:.1f} -> "
            f"{c_res.holdout_report.best_holdout_score:.1f}"
            if c_res.holdout_report
            else c_res.stop_reason
        )
        print(
            f"  -> train {c_res.baseline_train_score:.1f} -> {c_res.best_train_score:.1f}, "
            f"holdout {h_info} (tokens={c_res.total_tokens}, time={c_res.wall_time_s:.2f}s)"
        )
        await asyncio.sleep(10.0)

    return 0


def main() -> int:
    """CLI entry point to pre-warm Text, Media, and Code UI demo caches."""
    config = load_config()
    missing = config.missing_keys()
    if missing:
        print(f"Missing required API key(s): {', '.join(missing)}. Add them to .env.")
        return 1
    try:
        return asyncio.run(_run_warm_cache(config))
    except (LLMClientError, AnalyzerValidationError, SandboxUnavailableError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
