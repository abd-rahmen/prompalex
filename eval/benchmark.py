"""Run Prompalex benchmarks across Text (20 prompts), Media, and Code sets."""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re

from eval.benchmark_code import _run_code_benchmark
from src.agents import AnalyzerValidationError
from src.code_sandbox import SandboxUnavailableError
from src.config import ROOT_DIR, AppConfig, load_config
from src.llm import LLMClientError, MultiProviderLLMClient
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.presets import load_eval_prompts

BENCH_START = "<!-- BENCHMARK_RESULTS_START -->"
BENCH_END = "<!-- BENCHMARK_RESULTS_END -->"
COST_PROXY_PER_1M_TOKENS_USD = 0.20
MIN_GROQ_REQUESTS_BUFFER = 60


def _fmt_num_spread(vals: list[float]) -> str:
    return f"{min(vals):.1f}–{max(vals):.1f}"


def _fmt_signed_spread(vals: list[float]) -> str:
    return f"{min(vals):+.1f}..{max(vals):+.1f}"


def _cost_proxy(tokens: int) -> float:
    return round(tokens * COST_PROXY_PER_1M_TOKENS_USD / 1_000_000.0, 5)


def _text_fingerprint(entry: dict[str, object], config: AppConfig, runs: int) -> str:
    payload = {
        "schema_version": 2,
        "models": config.model_signature(),
        "temps": {
            "exec": config.executor_temperature,
            "judge": config.judge_temperature,
            "ana": config.analyzer_temperature,
            "arch": config.architect_temperature,
        },
        "max_tokens": config.executor_max_tokens,
        "runs": runs,
        "entry": entry,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _text_progress_path(config: AppConfig) -> Path:
    return config.cache_dir / "benchmark_text_progress.json"


def _load_text_progress(config: AppConfig) -> dict[str, dict[str, object]]:
    path = _text_progress_path(config)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_text_progress(config: AppConfig, progress: dict[str, dict[str, object]]) -> None:
    path = _text_progress_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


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
        f"### Text Mode Aggregate Summary ({n} Prompts)",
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


def _build_text_benchmark_report(
    rows: list[dict[str, object]],
    config: AppConfig,
    runs_per_prompt: int,
) -> str:
    ar_rows = [r for r in rows if r["language"] == "ar"]
    run_date = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    def _agg_table(title: str, subset: list[dict[str, object]]) -> list[str]:
        m = len(subset)
        bt = round(sum(float(r["base_train"]) for r in subset) / m, 2)
        ot = round(sum(float(r["best_train"]) for r in subset) / m, 2)
        bh = round(sum(float(r["base_hold"]) for r in subset) / m, 2)
        oh = round(sum(float(r["best_hold"]) for r in subset) / m, 2)
        deltas = [float(r["hold_gain"]) for r in subset]
        paired_mean = round(sum(deltas) / m, 2)
        toks = sum(int(r["tokens"]) for r in subset)
        wall = round(sum(float(r["wall_s"]) for r in subset), 2)
        overfit_n = sum(1 for r in subset if int(r["overfit_runs"]) > 0)
        cb_n = sum(1 for r in subset if bool(r["stopped_early"]))
        return [
            f"### {title} ({m} Prompts, {runs_per_prompt} Runs Each)",
            "",
            "| Metric | Baseline | Prompalex Optimized | Delta |",
            "| --- | ---: | ---: | ---: |",
            f"| Mean Train Score | {bt:.2f} | {ot:.2f} | {ot - bt:+.2f} |",
            f"| Mean Holdout Score | {bh:.2f} | {oh:.2f} | {oh - bh:+.2f} |",
            f"| Paired Holdout Diff (Mean / Spread) | — | {paired_mean:+.2f} ({_fmt_signed_spread(deltas)}) | Descriptive only |",
            f"| Stopped Early (Circuit Breaker) | — | {cb_n}/{m} | — |",
            f"| Overfitting Warnings (Any Run) | — | {overfit_n}/{m} | — |",
            f"| Total Tokens | — | {toks:,} | — |",
            f"| Total Wall Time (s) | — | {wall:.2f}s | — |",
            f"| Cost Proxy (USD @ $0.20/1M tok) | — | ${_cost_proxy(toks):.5f} | — |",
            "",
        ]

    lines = [
        "# Prompalex Text Mode Benchmark Results (20 Prompts)",
        "",
        f"_Generated on {run_date} from real runs ({runs_per_prompt} repeated runs/prompt; "
        f"executor_temp={config.executor_temperature}, judge_temp={config.judge_temperature}, "
        f"analyzer_temp={config.analyzer_temperature}, architect_temp={config.architect_temperature}; "
        f"circuit_breaker={config.code_benchmark_circuit_breaker_seconds:.0f}s)._",
        "",
    ]
    lines.extend(_agg_table("Full Text Set Aggregate Summary", rows))
    if ar_rows:
        lines.extend(_agg_table("Arabic & Tunisian Arabic Subset Summary", ar_rows))

    lines.extend(
        [
            f"### Per-Prompt Results ({runs_per_prompt} Runs Each)",
            "",
            "| ID | Lang | Category | Base Train (Spread) | Best Train (Spread) | Base Holdout (Spread) | Best Holdout (Spread) | Paired Holdout Diff (Run Spread) | Overfit Runs | Stopped Early | Stop Reasons | Tokens | Cost Proxy | Time (s) |",
            "| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        early = "Yes" if r["stopped_early"] else "No"
        lines.append(
            f"| `{r['id']}` | {r['language']} | {r['category']} | "
            f"{float(r['base_train']):.1f} ({r['base_train_spread']}) | "
            f"{float(r['best_train']):.1f} ({r['best_train_spread']}) | "
            f"{float(r['base_hold']):.1f} ({r['base_hold_spread']}) | "
            f"{float(r['best_hold']):.1f} ({r['best_hold_spread']}) | "
            f"{float(r['hold_gain']):+.1f} ({r['paired_run_spread']}) | "
            f"{r['overfit_runs']}/{runs_per_prompt} | {early} | `{r['stop_reason']}` | "
            f"{int(r['tokens']):,} | ${float(r['cost_proxy_usd']):.5f} | {float(r['wall_s']):.2f} |"
        )
    lines.append("")
    did_not_gain = [str(r["id"]) for r in rows if float(r["hold_gain"]) <= 0.0]
    if did_not_gain:
        lines.append(
            "Prompts where Prompalex did not gain on holdout (<= 0.0): "
            + ", ".join(f"`{p}`" for p in did_not_gain)
            + "."
        )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- **Run date**: `{run_date}`",
            f"- **Model IDs**: executor=`{config.executor_model}`, architect=`{config.architect_model}`, analyzer=`{config.analyzer_model}`, judge=`{config.judge_model}`.",
            f"- **Temperatures & budgets**: `executor={config.executor_temperature}`, `judge={config.judge_temperature}`, `analyzer={config.analyzer_temperature}`, `architect={config.architect_temperature}`, `executor_max_tokens={config.executor_max_tokens}`, `circuit_breaker_seconds={config.code_benchmark_circuit_breaker_seconds}`.",
            "- **Seeds**: Groq and Gemini do not expose fixed deterministic seeds on these endpoints; repeated runs measure spread.",
            f"- **Cost proxy**: `total_tokens * ${COST_PROXY_PER_1M_TOKENS_USD:.2f} / 1,000,000` USD (rough comparative estimate only).",
            "",
            "### How to Reproduce",
            "",
            "```powershell",
            "python -m eval.smoke_test",
            f"python -m eval.benchmark --mode text --runs {runs_per_prompt}",
            "```",
        ]
    )
    return "\n".join(lines)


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


async def _run_benchmark(
    config: AppConfig,
    *,
    mode: str = "all",
    tier2: bool = False,
    runs: int = 3,
    resume: bool = False,
) -> int:
    if mode in ("code", "code_hard"):
        ds = "hard" if mode == "code_hard" else "standard"
        return await _run_code_benchmark(config, dataset=ds, resume=resume)

    llm = MultiProviderLLMClient(config)
    text_pipeline = PrompalexPipeline(llm, config)
    media_pipeline = MediaPrompalexPipeline(llm, config)

    text_rows: list[dict[str, object]] = []
    media_rows: list[dict[str, object]] = []
    progress = _load_text_progress(config) if resume else {}

    if mode in ("all", "text"):
        text_prompts = load_eval_prompts(mode="text")
        for idx, entry in enumerate(text_prompts, start=1):
            fp = _text_fingerprint(dict(entry), config, runs)
            cache_id = f"text:{entry['id']}"
            cached = progress.get(cache_id)
            cached_row = cached.get("row") if isinstance(cached, dict) else None
            cached_circuit_breaker = isinstance(cached_row, dict) and (
                bool(cached_row.get("stopped_early"))
                or "circuit_breaker" in str(cached_row.get("stop_reason", ""))
            )
            if (
                resume
                and cached
                and cached.get("fingerprint") == fp
                and isinstance(cached_row, dict)
                and not cached_circuit_breaker
            ):
                row = dict(cached_row)
                text_rows.append(row)
                print(
                    f"[Text {idx}/{len(text_prompts)}] Resumed '{entry['id']}': "
                    f"holdout {float(row['base_hold']):.1f} -> {float(row['best_hold']):.1f} ({row['paired_run_spread']})"
                )
                continue
            if cached_circuit_breaker:
                print(
                    f"[Text {idx}/{len(text_prompts)}] Invalidating cached '{entry['id']}' "
                    "(previous run stopped by circuit_breaker); rerunning..."
                )

            rem, rem_model, rem_reset = llm.min_groq_remaining_requests()
            if rem is not None and rem < MIN_GROQ_REQUESTS_BUFFER:
                print(
                    f"[Quota Guard] Stopping cleanly: {rem} Groq requests remaining on '{rem_model}' "
                    f"(reset in {rem_reset or 'unknown'}; threshold={MIN_GROQ_REQUESTS_BUFFER}). "
                    f"Saved {len(text_rows)}/{len(text_prompts)} completed Text prompts to {_text_progress_path(config)}."
                )
                return 0

            print(
                f"[Text {idx}/{len(text_prompts)}] Benchmarking '{entry['id']}' "
                f"({entry['category']}, {entry['language']}, {runs} runs)..."
            )
            base_train_runs: list[float] = []
            best_train_runs: list[float] = []
            base_hold_runs: list[float] = []
            best_hold_runs: list[float] = []
            run_diffs: list[float] = []
            stops: list[str] = []
            overfit_runs = 0
            tok_sum = 0
            wall_sum = 0.0
            aborted_low_quota = False

            for r_i in range(1, runs + 1):
                rem, rem_model, rem_reset = llm.min_groq_remaining_requests()
                if rem is not None and rem < MIN_GROQ_REQUESTS_BUFFER:
                    print(
                        f"[Quota Guard] Stopping cleanly mid-prompt before '{entry['id']}' run {r_i}/{runs}: "
                        f"{rem} Groq requests remaining on '{rem_model}' (reset in {rem_reset or 'unknown'}). "
                        f"Saved {len(text_rows)}/{len(text_prompts)} completed Text prompts to {_text_progress_path(config)}."
                    )
                    aborted_low_quota = True
                    break
                try:
                    result = await text_pipeline.run(
                        entry["raw_prompt"],
                        use_analyzer_cache=True,
                        save_run_cache=(r_i == 1),
                        auto_resume=False,
                        circuit_breaker_seconds=config.code_benchmark_circuit_breaker_seconds,
                    )
                except LLMClientError:
                    rem, rem_model, rem_reset = llm.min_groq_remaining_requests()
                    _save_text_progress(config, progress)
                    if rem is not None and rem < MIN_GROQ_REQUESTS_BUFFER:
                        print(
                            f"[Quota Guard] Stopped after LLM error near quota floor ({rem} left on '{rem_model}', "
                            f"reset in {rem_reset or 'unknown'}). "
                            f"Saved {len(text_rows)}/{len(text_prompts)} completed Text prompts to {_text_progress_path(config)}."
                        )
                        return 0
                    raise
                base_train_runs.append(result.baseline_train_score)
                best_train_runs.append(result.best_train_score)
                bh = result.holdout_report.baseline_holdout_score
                oh = result.holdout_report.best_holdout_score
                base_hold_runs.append(bh)
                best_hold_runs.append(oh)
                run_diffs.append(round(oh - bh, 2))
                stops.append(result.stop_reason)
                if result.holdout_report.overfitting_warning:
                    overfit_runs += 1
                tok_sum += result.total_tokens
                wall_sum += result.wall_time_s
                rem_after, _, _ = llm.min_groq_remaining_requests()
                rem_note = f", groq_rem={rem_after}" if rem_after is not None else ""
                print(
                    f"    [Text {idx}/{len(text_prompts)} run {r_i}/{runs}] "
                    f"train {result.baseline_train_score:.1f}->{result.best_train_score:.1f} | "
                    f"holdout {bh:.1f}->{oh:.1f} (stop={result.stop_reason}{rem_note})"
                )
                if r_i < runs:
                    await asyncio.sleep(5.0)

            if aborted_low_quota:
                _save_text_progress(config, progress)
                return 0

            row = {
                "id": entry["id"],
                "language": entry["language"],
                "category": entry["category"],
                "base_train": round(sum(base_train_runs) / len(base_train_runs), 2),
                "best_train": round(sum(best_train_runs) / len(best_train_runs), 2),
                "base_train_spread": _fmt_num_spread(base_train_runs),
                "best_train_spread": _fmt_num_spread(best_train_runs),
                "base_hold": round(sum(base_hold_runs) / len(base_hold_runs), 2),
                "best_hold": round(sum(best_hold_runs) / len(best_hold_runs), 2),
                "base_hold_spread": _fmt_num_spread(base_hold_runs),
                "best_hold_spread": _fmt_num_spread(best_hold_runs),
                "hold_gain": round(sum(run_diffs) / len(run_diffs), 2),
                "paired_run_spread": _fmt_signed_spread(run_diffs),
                "overfit": overfit_runs > 0,
                "overfit_runs": overfit_runs,
                "stopped_early": "circuit_breaker" in stops,
                "tokens": tok_sum,
                "cost_proxy_usd": _cost_proxy(tok_sum),
                "wall_s": round(wall_sum, 2),
                "stop_reason": ", ".join(dict.fromkeys(stops)),
            }
            text_rows.append(row)
            progress[cache_id] = {"fingerprint": fp, "row": row}
            _save_text_progress(config, progress)
            if idx < len(text_prompts) or mode == "all":
                await asyncio.sleep(8.0)

        config.results_dir.mkdir(parents=True, exist_ok=True)
        text_report_md = _build_text_benchmark_report(text_rows, config, runs)
        text_path = config.results_dir / "benchmark_text.md"
        text_path.write_text(f"{text_report_md}\n", encoding="utf-8")
        print(f"Wrote {text_path}.")

    if mode in ("all", "image", "video", "media"):
        media_entries: list[dict[str, object]] = []
        if mode in ("all", "image", "media"):
            media_entries.extend(load_eval_prompts(mode="image"))  # type: ignore[arg-type]
        if mode in ("all", "video", "media"):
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
        results_path.write_text(
            f"# Prompalex Benchmark Results\n\n{section_md}\n", encoding="utf-8"
        )
        _update_readme_section(ROOT_DIR / "README.md", section_md)
        print(f"Wrote {results_path}.")

    if mode == "all":
        await _run_code_benchmark(config, dataset="both", resume=resume)

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Prompalex Text, Media, and Code evaluation benchmarks."""
    parser = argparse.ArgumentParser(description="Run Prompalex benchmarks.")
    parser.add_argument(
        "--mode",
        choices=["all", "text", "media", "image", "video", "code", "code_hard"],
        default="all",
        help="Subset of prompts or tasks to benchmark.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of repeated runs per prompt in Text mode (default: 3).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching completed items from cache/benchmark_*_progress.json.",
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
        return asyncio.run(
            _run_benchmark(
                config,
                mode=args.mode,
                tier2=args.tier2,
                runs=max(1, args.runs),
                resume=args.resume,
            )
        )
    except (LLMClientError, AnalyzerValidationError, SandboxUnavailableError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
