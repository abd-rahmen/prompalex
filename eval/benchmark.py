"""Run Prompalex across Text and Media (Image/Video) evaluation prompts, write results/benchmark.md, and update README.md."""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path
import re

from src.agents import AnalyzerValidationError
from src.config import ROOT_DIR, AppConfig, load_config
from src.llm import LLMClientError, MultiProviderLLMClient
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.presets import load_eval_prompts

BENCH_START = "<!-- BENCHMARK_RESULTS_START -->"
BENCH_END = "<!-- BENCHMARK_RESULTS_END -->"


def _build_text_section(text_rows: list[dict[str, object]]) -> list[str]:
    if not text_rows:
        return []
    n = len(text_rows)
    mean_base_train = round(sum(float(r["base_train"]) for r in text_rows) / n, 2)
    mean_best_train = round(sum(float(r["best_train"]) for r in text_rows) / n, 2)
    mean_base_hold = round(sum(float(r["base_hold"]) for r in text_rows) / n, 2)
    mean_best_hold = round(sum(float(r["best_hold"]) for r in text_rows) / n, 2)
    total_tokens = sum(int(r["tokens"]) for r in text_rows)
    total_time = round(sum(float(r["wall_s"]) for r in text_rows), 2)
    overfit_count = sum(1 for r in text_rows if bool(r["overfit"]))

    lines = [
        "### Text Mode Aggregate Summary (10 Prompts, including 3 Arabic)",
        "",
        "| Metric | Baseline | Prompalex Optimized | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean Train Score | {mean_base_train:.2f} | {mean_best_train:.2f} | {mean_best_train - mean_base_train:+.2f} |",
        f"| Mean Holdout Score | {mean_base_hold:.2f} | {mean_best_hold:.2f} | {mean_best_hold - mean_base_hold:+.2f} |",
        f"| Total Tokens | — | {total_tokens:,} | — |",
        f"| Total Wall Time (s) | — | {total_time:.2f}s | — |",
        f"| Overfitting Warnings | — | {overfit_count}/{n} | — |",
        "",
        "### Text Mode Per-Prompt Results",
        "",
        "| ID | Lang | Category | Base Train | Best Train | Base Holdout | Best Holdout | Holdout Gain | Overfit | Tokens | Time (s) | Stop Reason |",
        "| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |",
    ]
    for r in text_rows:
        lines.append(
            f"| `{r['id']}` | {r['language']} | {r['category']} | "
            f"{r['base_train']:.1f} | {r['best_train']:.1f} | "
            f"{r['base_hold']:.1f} | {r['best_hold']:.1f} | "
            f"{r['hold_gain']:+.1f} | {'Yes' if r['overfit'] else 'No'} | "
            f"{r['tokens']:,} | {r['wall_s']:.2f} | `{r['stop_reason']}` |"
        )
    lines.append("")
    return lines


def _build_media_section(media_rows: list[dict[str, object]], tier2_enabled: bool) -> list[str]:
    if not media_rows:
        return []
    n = len(media_rows)
    img_rows = [r for r in media_rows if r["mode"] == "image"]
    vid_rows = [r for r in media_rows if r["mode"] == "video"]

    mean_before = round(sum(float(r["tier1_before"]) for r in media_rows) / n, 2)
    mean_after = round(sum(float(r["tier1_after"]) for r in media_rows) / n, 2)
    total_tokens = sum(int(r["tokens"]) for r in media_rows)
    total_time = round(sum(float(r["wall_s"]) for r in media_rows), 2)

    lines = [
        f"### Media Mode Tier 1 Summary ({len(img_rows)} Image + {len(vid_rows)} Video Prompts)",
        "",
        "_Tier 1 measures prompt quality only (`Prompt quality verified. Output quality NOT verified.`)._",
        "",
        "| Metric | Raw Idea (Before) | Optimized Prompt (After) | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean Tier 1 Prompt Score (All Media) | {mean_before:.2f} | {mean_after:.2f} | {mean_after - mean_before:+.2f} |",
    ]
    if img_rows:
        ib = round(sum(float(r["tier1_before"]) for r in img_rows) / len(img_rows), 2)
        ia = round(sum(float(r["tier1_after"]) for r in img_rows) / len(img_rows), 2)
        lines.append(
            f"| Image Tier 1 Mean ({len(img_rows)} prompts) | {ib:.2f} | {ia:.2f} | {ia - ib:+.2f} |"
        )
    if vid_rows:
        vb = round(sum(float(r["tier1_before"]) for r in vid_rows) / len(vid_rows), 2)
        va = round(sum(float(r["tier1_after"]) for r in vid_rows) / len(vid_rows), 2)
        lines.append(
            f"| Video Tier 1 Mean ({len(vid_rows)} prompts) | {vb:.2f} | {va:.2f} | {va - vb:+.2f} |"
        )
    lines.extend(
        [
            f"| Media Total Tokens | — | {total_tokens:,} | — |",
            f"| Media Total Wall Time (s) | — | {total_time:.2f}s | — |",
            "",
            "### Media Mode Per-Prompt Results",
            "",
        ]
    )

    if tier2_enabled:
        lines.extend(
            [
                "| ID | Mode | Category | Tier 1 Before | Tier 1 After | Tier 1 Gain | Tier 2 Status | Tier 2 Raw Mean | Tier 2 Opt Mean | Tokens | Time (s) | Stop Reason |",
                "| --- | :---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for r in media_rows:
            t2_raw = "—" if r["t2_raw"] is None else f"{r['t2_raw']:.1f}"
            t2_opt = "—" if r["t2_opt"] is None else f"{r['t2_opt']:.1f}"
            lines.append(
                f"| `{r['id']}` | {r['mode']} | {r['category']} | "
                f"{r['tier1_before']:.1f} | {r['tier1_after']:.1f} | {r['tier1_gain']:+.1f} | "
                f"`{r['t2_status']}` | {t2_raw} | {t2_opt} | "
                f"{r['tokens']:,} | {r['wall_s']:.2f} | `{r['stop_reason']}` |"
            )
    else:
        lines.extend(
            [
                "| ID | Mode | Category | Tier 1 Before | Tier 1 After | Tier 1 Gain | Shots (Video) | Tokens | Time (s) | Stop Reason |",
                "| --- | :---: | --- | ---: | ---: | ---: | :---: | ---: | ---: | --- |",
            ]
        )
        for r in media_rows:
            shots = str(r["shots"]) if r["mode"] == "video" else "—"
            lines.append(
                f"| `{r['id']}` | {r['mode']} | {r['category']} | "
                f"{r['tier1_before']:.1f} | {r['tier1_after']:.1f} | {r['tier1_gain']:+.1f} | "
                f"{shots} | {r['tokens']:,} | {r['wall_s']:.2f} | `{r['stop_reason']}` |"
            )
    lines.append("")
    return lines


def _build_markdown_report(
    text_rows: list[dict[str, object]],
    media_rows: list[dict[str, object]],
    config: AppConfig,
    tier2_enabled: bool,
) -> str:
    lines = [
        f"_Generated on {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} from real runs._",
        "",
    ]
    lines.extend(_build_text_section(text_rows))
    lines.extend(_build_media_section(media_rows, tier2_enabled))
    lines.append(
        f"Configured models: executor=`{config.executor_model}`, "
        f"architect=`{config.architect_model}`, analyzer=`{config.analyzer_model}`, "
        f"judge=`{config.judge_model}`, image=`{config.image_model}`."
    )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- **Run parameters**: temperatures `executor={config.executor_temperature}`, "
            f"`judge={config.judge_temperature}`, `analyzer={config.analyzer_temperature}`, "
            f"`architect={config.architect_temperature}`; `max_tokens={config.executor_max_tokens}` (Text executor).",
            "- **Seeds**: Groq and Gemini endpoints do not support fixed deterministic seeds on these endpoints; live outputs may vary slightly between runs.",
            "",
            "### How to Reproduce",
            "",
            "```powershell",
            "python -m eval.smoke_test",
            "python -m eval.benchmark --mode all",
            "```",
        ]
    )
    return "\n".join(lines)


def _update_readme_section(readme_path: Path, section_markdown: str) -> None:
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    if BENCH_START not in text or BENCH_END not in text:
        return
    pattern = re.compile(
        rf"{re.escape(BENCH_START)}.*?{re.escape(BENCH_END)}",
        flags=re.DOTALL,
    )
    replacement = f"{BENCH_START}\n{section_markdown}\n{BENCH_END}"
    updated = pattern.sub(replacement, text, count=1)
    readme_path.write_text(updated, encoding="utf-8")


async def _run_benchmark(config: AppConfig, *, mode: str = "all", tier2: bool = False) -> int:
    llm = MultiProviderLLMClient(config)
    text_pipeline = PrompalexPipeline(llm, config)
    media_pipeline = MediaPrompalexPipeline(llm, config)

    text_rows: list[dict[str, object]] = []
    media_rows: list[dict[str, object]] = []

    if mode in ("all", "text"):
        text_prompts = load_eval_prompts(mode="text")
        for idx, entry in enumerate(text_prompts, start=1):
            print(
                f"[Text {idx}/{len(text_prompts)}] Benchmarking '{entry['id']}' "
                f"({entry['category']}, {entry['language']})..."
            )
            result = await text_pipeline.run(
                entry["raw_prompt"],
                use_analyzer_cache=True,
                save_run_cache=True,
            )
            text_rows.append(
                {
                    "id": entry["id"],
                    "language": entry["language"],
                    "category": entry["category"],
                    "base_train": result.baseline_train_score,
                    "best_train": result.best_train_score,
                    "base_hold": result.holdout_report.baseline_holdout_score,
                    "best_hold": result.holdout_report.best_holdout_score,
                    "hold_gain": result.holdout_report.holdout_gain,
                    "overfit": result.holdout_report.overfitting_warning,
                    "tokens": result.total_tokens,
                    "wall_s": result.wall_time_s,
                    "stop_reason": result.stop_reason,
                }
            )
            print(
                f"  -> train {result.baseline_train_score:.1f} -> {result.best_train_score:.1f} | "
                f"holdout {result.holdout_report.baseline_holdout_score:.1f} -> "
                f"{result.holdout_report.best_holdout_score:.1f}"
            )
            if idx < len(text_prompts) or mode == "all":
                await asyncio.sleep(12.0)

    media_entries: list[dict[str, object]] = []
    if mode in ("all", "image"):
        media_entries.extend(load_eval_prompts(mode="image"))  # type: ignore[arg-type]
    if mode in ("all", "video"):
        media_entries.extend(load_eval_prompts(mode="video"))  # type: ignore[arg-type]

    for idx, entry in enumerate(media_entries, start=1):
        m_mode = str(entry.get("mode", "image"))
        print(
            f"[Media {idx}/{len(media_entries)}] Benchmarking '{entry['id']}' "
            f"({m_mode}, {entry['category']})..."
        )
        m_res = await media_pipeline.run(
            str(entry["raw_prompt"]),
            mode=m_mode,  # type: ignore[arg-type]
            verify_with_generation=(tier2 and m_mode == "image"),
            use_analyzer_cache=True,
            save_run_cache=True,
        )
        media_rows.append(
            {
                "id": entry["id"],
                "mode": m_mode,
                "category": entry["category"],
                "tier1_before": m_res.baseline_score,
                "tier1_after": m_res.best_score,
                "tier1_gain": m_res.score_gain,
                "shots": len(m_res.analysis.shot_list),
                "t2_status": m_res.tier2_report.status,
                "t2_raw": m_res.tier2_report.raw_mean_score,
                "t2_opt": m_res.tier2_report.optimized_mean_score,
                "tokens": m_res.total_tokens,
                "wall_s": m_res.wall_time_s,
                "stop_reason": m_res.stop_reason,
            }
        )
        print(
            f"  -> Tier 1 {m_res.baseline_score:.1f} -> {m_res.best_score:.1f} "
            f"(stop={m_res.stop_reason}, time={m_res.wall_time_s:.2f}s)"
        )
        if idx < len(media_entries):
            await asyncio.sleep(5.0)

    section_md = _build_markdown_report(text_rows, media_rows, config, tier2)
    results_path = config.results_dir / "benchmark.md"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(f"# Prompalex Benchmark Results\n\n{section_md}\n", encoding="utf-8")
    _update_readme_section(ROOT_DIR / "README.md", section_md)
    code_res_path = config.results_dir / "benchmark_code.md"
    readme_file = ROOT_DIR / "README.md"
    if (
        code_res_path.exists()
        and readme_file.exists()
        and "<!-- BENCHMARK_SUMMARY_START -->" in readme_file.read_text(encoding="utf-8")
    ):
        from eval.sync_readme import sync_readme

        sync_readme(readme_file, config.results_dir)
    print(f"Wrote {results_path} and updated README.md.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the Text and Media evaluation benchmark."""
    parser = argparse.ArgumentParser(description="Run Prompalex Text & Media benchmark.")
    parser.add_argument(
        "--mode",
        choices=["all", "text", "image", "video"],
        default="all",
        help="Subset of prompts to benchmark.",
    )
    parser.add_argument(
        "--tier2",
        action="store_true",
        help="Enable Tier 2 real image generation verification during image benchmarks.",
    )
    args = parser.parse_args(argv)

    config = load_config()
    missing = config.missing_keys()
    if missing:
        print(f"Missing required API key(s): {', '.join(missing)}. Add them to .env.")
        return 1
    try:
        return asyncio.run(_run_benchmark(config, mode=args.mode, tier2=args.tier2))
    except (LLMClientError, AnalyzerValidationError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
