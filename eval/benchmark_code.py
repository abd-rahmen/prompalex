"""Benchmark Code Mode on eval/code_tasks.json (standard) and eval/code_tasks_hard.json (hard)."""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Literal

from src.code_pipeline import CodePrompalexPipeline
from src.code_sandbox import SandboxUnavailableError
from src.config import ROOT_DIR, AppConfig, load_config
from src.llm import LLMClientError, MultiProviderLLMClient
from src.presets import load_code_tasks
from src.schemas import CodeAnalysisResult, CodeSpec, CodeTestCase, TraceEvent

CODE_BENCH_START = "<!-- BENCHMARK_CODE_START -->"
CODE_BENCH_END = "<!-- BENCHMARK_CODE_END -->"


def _fmt_spread(lo: float, hi: float) -> str:
    return f"{lo * 100:.0f}–{hi * 100:.0f}%"


def _task_fingerprint(task: dict, config: AppConfig, use_docker: bool) -> str:
    payload = {
        "models": config.model_signature(),
        "max_tokens": config.code_executor_max_tokens,
        "temp": config.code_executor_temperature,
        "runs": config.code_runs_per_prompt,
        "breaker": config.code_benchmark_circuit_breaker_seconds,
        "docker": use_docker,
        "task": task,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _progress_path(config: AppConfig) -> Path:
    return config.cache_dir / "benchmark_code_progress.json"


def _load_progress(config: AppConfig) -> dict[str, dict[str, object]]:
    path = _progress_path(config)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_progress(config: AppConfig, progress: dict[str, dict[str, object]]) -> None:
    path = _progress_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _build_set_section(
    *,
    title: str,
    rows: list[dict[str, object]],
) -> tuple[list[str], float, float]:
    n = len(rows)
    mean_base_train_pass = round(sum(float(r["base_train_pass"]) for r in rows) / n * 100.0, 2)
    mean_best_train_pass = round(sum(float(r["best_train_pass"]) for r in rows) / n * 100.0, 2)
    mean_base_hold_pass = round(sum(float(r["base_hold_pass"]) for r in rows) / n * 100.0, 2)
    mean_best_hold_pass = round(sum(float(r["best_hold_pass"]) for r in rows) / n * 100.0, 2)

    mean_base_train_score = round(sum(float(r["base_train_score"]) for r in rows) / n, 2)
    mean_best_train_score = round(sum(float(r["best_train_score"]) for r in rows) / n, 2)
    mean_base_hold_score = round(sum(float(r["base_hold_score"]) for r in rows) / n, 2)
    mean_best_hold_score = round(sum(float(r["best_hold_score"]) for r in rows) / n, 2)

    hold_pass_delta_mean = round(mean_best_hold_pass - mean_base_hold_pass, 2)
    total_tokens = sum(int(r["tokens"]) for r in rows)
    total_time = round(sum(float(r["wall_s"]) for r in rows), 2)
    overfit_count = sum(1 for r in rows if bool(r["overfit"]))
    early_stop_count = sum(1 for r in rows if bool(r["stopped_early"]))

    already_solved = [
        str(r["id"])
        for r in rows
        if float(r["base_train_pass"]) >= 0.95 and float(r["hold_pass_delta"]) <= 0.0
    ]
    did_not_help = [str(r["id"]) for r in rows if float(r["hold_pass_delta"]) <= 0.0]

    lines = [
        f"### {title} Aggregate Summary ({n} Tasks)",
        "",
        "| Metric | Baseline | Prompalex Optimized | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean Train Pass Rate | {mean_base_train_pass:.1f}% | {mean_best_train_pass:.1f}% | {mean_best_train_pass - mean_base_train_pass:+.1f}% |",
        f"| Mean Holdout Pass Rate | {mean_base_hold_pass:.1f}% | {mean_best_hold_pass:.1f}% | {hold_pass_delta_mean:+.1f}% |",
        f"| Mean Train Composite Score | {mean_base_train_score:.2f} | {mean_best_train_score:.2f} | {mean_best_train_score - mean_base_train_score:+.2f} |",
        f"| Mean Holdout Composite Score | {mean_base_hold_score:.2f} | {mean_best_hold_score:.2f} | {mean_best_hold_score - mean_base_hold_score:+.2f} |",
        f"| Stopped Early (Breaker / Unreliable) | — | {early_stop_count}/{n} | — |",
        f"| Overfitting Warnings | — | {overfit_count}/{n} | — |",
        f"| Total Tokens | — | {total_tokens:,} | — |",
        f"| Total Wall Time (s) | — | {total_time:.2f}s | — |",
        "",
        f"### {title} Per-Task Results (3 Runs Each)",
        "",
        "| Task | Difficulty | Base Train Pass (Spread) | Best Train Pass (Spread) | Base Holdout Pass (Spread) | Best Holdout Pass (Spread) | Holdout Pass Delta | Overfit | Stopped Early | Stop Reason | Tokens | Time (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: |",
    ]
    for r in rows:
        early_label = f"Yes ({r['stop_reason']})" if r["stopped_early"] else "No"
        lines.append(
            f"| `{r['id']}` | {r['difficulty']} | "
            f"{float(r['base_train_pass']) * 100:.1f}% ({r['base_train_spread']}) | "
            f"{float(r['best_train_pass']) * 100:.1f}% ({r['best_train_spread']}) | "
            f"{float(r['base_hold_pass']) * 100:.1f}% ({r['base_hold_spread']}) | "
            f"{float(r['best_hold_pass']) * 100:.1f}% ({r['best_hold_spread']}) | "
            f"{float(r['hold_pass_delta']) * 100:+.1f}% | {'Yes' if r['overfit'] else 'No'} | "
            f"{early_label} | `{r['stop_reason']}` | {r['tokens']:,} | {r['wall_s']:.2f} |"
        )
    lines.append("")
    if already_solved:
        lines.append(
            "No improvement on tasks the base model already solves: "
            + ", ".join(f"`{t}`" for t in already_solved)
            + "."
        )
    if did_not_help:
        lines.append(
            "Tasks with zero or negative holdout pass-rate change (Prompalex did not help): "
            + ", ".join(f"`{t}`" for t in did_not_help)
            + "."
        )
    else:
        lines.append("All tasks in this set achieved positive holdout pass-rate gain.")
    lines.append("")
    return lines, hold_pass_delta_mean, round(mean_best_hold_score - mean_base_hold_score, 2)


def _build_code_report(
    *,
    standard_rows: list[dict[str, object]],
    hard_rows: list[dict[str, object]],
    config: AppConfig,
    used_docker: bool,
) -> str:
    lines = [
        f"_Generated on {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} from real runs "
        f"(3 runs/prompt at temp=0.2; max_tokens={config.code_executor_max_tokens}; "
        f"sandbox={'docker' if used_docker else 'subprocess'}; "
        f"benchmark circuit breaker={config.code_benchmark_circuit_breaker_seconds:.0f}s)._",
        "",
    ]

    std_hold_delta = 0.0
    hard_hold_delta = 0.0

    if standard_rows:
        std_lines, std_hold_delta, _ = _build_set_section(
            title="Standard Set (eval/code_tasks.json)",
            rows=standard_rows,
        )
        lines.extend(std_lines)

    if hard_rows:
        hard_lines, hard_hold_delta, hard_score_delta = _build_set_section(
            title="Hard Set (eval/code_tasks_hard.json)",
            rows=hard_rows,
        )
        lines.extend(hard_lines)
        if hard_hold_delta > 0.0:
            lines.append(
                f"Honest finding: on the hard set, Prompalex achieved a {hard_hold_delta:+.1f}% "
                f"mean holdout pass-rate gain ({hard_score_delta:+.2f} composite score)."
            )
        else:
            lines.append(
                f"Honest finding: on the hard set, mean holdout pass-rate delta was {hard_hold_delta:+.1f}% "
                f"({hard_score_delta:+.2f} composite score); Prompalex did not outperform the baseline here."
            )
        lines.append("")

    if standard_rows and not hard_rows and std_hold_delta <= 0.0:
        lines.append(
            f"Honest finding: standard-set mean holdout pass-rate delta was {std_hold_delta:+.1f}%."
        )
        lines.append("")

    lines.append(
        f"Models: executor=`{config.executor_model}`, architect=`{config.architect_model}`."
    )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- **Run parameters**: `executor_temperature={config.code_executor_temperature}`, "
            f"`architect_temperature={config.architect_temperature}`, `runs_per_prompt={config.code_runs_per_prompt}`, "
            f"`max_tokens={config.code_executor_max_tokens}`, `sandbox={'docker' if used_docker else 'subprocess'}` "
            f"(`python -I`, `{config.code_sandbox_timeout_seconds}s` timeout), "
            f"`benchmark_circuit_breaker={config.code_benchmark_circuit_breaker_seconds:.0f}s`.",
            "- **Seeds**: Groq does not expose fixed seeds for these endpoints; 3 repeated runs capture min–max pass-rate spread.",
            "",
            "### How to Reproduce",
            "",
            "```powershell",
            "python -m eval.smoke_test",
            "python -m eval.benchmark_code --dataset both",
            "```",
        ]
    )
    return "\n".join(lines)


def _update_readme_code_section(readme_path: Path, section_markdown: str) -> None:
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    if CODE_BENCH_START not in text or CODE_BENCH_END not in text:
        return
    pattern = re.compile(
        rf"{re.escape(CODE_BENCH_START)}.*?{re.escape(CODE_BENCH_END)}",
        flags=re.DOTALL,
    )
    updated = pattern.sub(
        f"{CODE_BENCH_START}\n{section_markdown}\n{CODE_BENCH_END}",
        text,
        count=1,
    )
    readme_path.write_text(updated, encoding="utf-8")


async def _run_task_list(
    tasks: list[dict],
    label: str,
    pipeline: CodePrompalexPipeline,
    config: AppConfig,
    *,
    use_docker: bool,
    resume: bool,
    progress: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, task in enumerate(tasks, start=1):
        fp = _task_fingerprint(task, config, use_docker)
        cache_id = f"{label}:{task['id']}"
        cached = progress.get(cache_id)
        if (
            resume
            and cached
            and cached.get("fingerprint") == fp
            and isinstance(cached.get("row"), dict)
        ):
            row = dict(cached["row"])
            rows.append(row)
            print(
                f"[{label} {idx}/{len(tasks)}] Resumed '{task['id']}': "
                f"holdout pass {float(row['base_hold_pass']) * 100:.1f}% -> {float(row['best_hold_pass']) * 100:.1f}% "
                f"(stop={row['stop_reason']}, early={row['stopped_early']})"
            )
            continue

        print(f"[{label} {idx}/{len(tasks)}] Benchmarking '{task['id']}' ({task['difficulty']})...")

        def _on_trace(ev: TraceEvent, _idx: int = idx, _total: int = len(tasks)) -> None:
            if ev.stage in {"baseline", "architect", "ratchet", "holdout"}:
                print(f"    [{label} {_idx}/{_total}] {ev.elapsed_s:.1f}s {ev.stage}: {ev.message}")

        analysis = CodeAnalysisResult(
            spec=CodeSpec(**task["spec"]),
            train_cases=[CodeTestCase(**c) for c in task["cases"] if c["split"] == "train"],
            holdout_cases=[CodeTestCase(**c) for c in task["cases"] if c["split"] == "holdout"],
            model_used="hand_written",
        )
        res = await pipeline.run(
            task["raw_request"],
            use_docker=use_docker,
            on_trace=_on_trace,
            use_analyzer_cache=False,
            save_run_cache=False,
            auto_resume=False,
            preset_analysis=analysis,
            preset_reference_code=task["reference_solution"],
            circuit_breaker_seconds=config.code_benchmark_circuit_breaker_seconds,
        )
        hr = res.holdout_report
        assert hr is not None
        base_train_eval = res.iterations[0].evaluation
        best_iter = next(
            (it for it in reversed(res.iterations) if it.kept_prompt), res.iterations[-1]
        )
        best_train_eval = best_iter.evaluation

        hold_pass_delta = round(hr.best_holdout_pass_rate - hr.baseline_holdout_pass_rate, 4)
        stopped_early = res.stop_reason in {"circuit_breaker", "tests_not_reliable"}
        row = {
            "id": task["id"],
            "difficulty": task["difficulty"],
            "base_train_pass": base_train_eval.mean_pass_rate,
            "best_train_pass": best_train_eval.mean_pass_rate,
            "base_train_spread": _fmt_spread(
                base_train_eval.pass_rate_min, base_train_eval.pass_rate_max
            ),
            "best_train_spread": _fmt_spread(
                best_train_eval.pass_rate_min, best_train_eval.pass_rate_max
            ),
            "base_hold_pass": hr.baseline_holdout_pass_rate,
            "best_hold_pass": hr.best_holdout_pass_rate,
            "base_hold_spread": _fmt_spread(*hr.baseline_pass_spread),
            "best_hold_spread": _fmt_spread(*hr.best_pass_spread),
            "hold_pass_delta": hold_pass_delta,
            "base_train_score": res.baseline_train_score,
            "best_train_score": res.best_train_score,
            "base_hold_score": hr.baseline_holdout_score,
            "best_hold_score": hr.best_holdout_score,
            "overfit": hr.overfitting_warning,
            "stopped_early": stopped_early,
            "tokens": res.total_tokens,
            "wall_s": res.wall_time_s,
            "stop_reason": res.stop_reason,
        }
        rows.append(row)
        progress[cache_id] = {"fingerprint": fp, "row": row}
        _save_progress(config, progress)
        print(
            f"  -> train pass {base_train_eval.mean_pass_rate * 100:.1f}% -> {best_train_eval.mean_pass_rate * 100:.1f}% | "
            f"holdout pass {hr.baseline_holdout_pass_rate * 100:.1f}% -> {hr.best_holdout_pass_rate * 100:.1f}% "
            f"(stop={res.stop_reason}, early={stopped_early}, time={res.wall_time_s:.2f}s)"
        )
        if idx < len(tasks):
            await asyncio.sleep(15.0)
    return rows


async def _run_code_benchmark(
    config: AppConfig,
    *,
    dataset: Literal["standard", "hard", "both"] = "both",
    use_docker: bool = False,
    resume: bool = False,
) -> int:
    llm = MultiProviderLLMClient(config)
    pipeline = CodePrompalexPipeline(llm, config)
    progress = _load_progress(config) if resume else {}

    standard_rows: list[dict[str, object]] = []
    hard_rows: list[dict[str, object]] = []

    if dataset in {"standard", "both"}:
        standard_rows = await _run_task_list(
            load_code_tasks(dataset="standard"),
            "Standard",
            pipeline,
            config,
            use_docker=use_docker,
            resume=resume,
            progress=progress,
        )
        if dataset == "both":
            await asyncio.sleep(15.0)

    if dataset in {"hard", "both"}:
        hard_rows = await _run_task_list(
            load_code_tasks(dataset="hard"),
            "Hard",
            pipeline,
            config,
            use_docker=use_docker,
            resume=resume,
            progress=progress,
        )

    section_md = _build_code_report(
        standard_rows=standard_rows,
        hard_rows=hard_rows,
        config=config,
        used_docker=use_docker,
    )
    out_path = config.results_dir / "benchmark_code.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"# Prompalex Code Mode Benchmark Results\n\n{section_md}\n", encoding="utf-8"
    )
    _update_readme_code_section(ROOT_DIR / "README.md", section_md)
    main_res_path = config.results_dir / "benchmark.md"
    readme_file = ROOT_DIR / "README.md"
    if (
        main_res_path.exists()
        and readme_file.exists()
        and "<!-- BENCHMARK_SUMMARY_START -->" in readme_file.read_text(encoding="utf-8")
    ):
        from eval.sync_readme import sync_readme

        sync_readme(readme_file, config.results_dir)
    print(f"Wrote {out_path} and updated README.md.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the Code Mode two-set benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark Code Mode across standard and hard Python task sets."
    )
    parser.add_argument(
        "--dataset",
        choices=["standard", "hard", "both"],
        default="both",
        help="Which task set to benchmark (default: both).",
    )
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Run candidate Python code inside hardened Docker containers instead of subprocess sandbox.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching completed task rows saved in cache/benchmark_code_progress.json.",
    )
    args = parser.parse_args(argv)

    config = load_config()
    missing = config.missing_keys()
    if missing:
        print(f"Missing required API key(s): {', '.join(missing)}. Add them to .env.")
        return 1
    try:
        return asyncio.run(
            _run_code_benchmark(
                config,
                dataset=args.dataset,
                use_docker=args.docker,
                resume=args.resume,
            )
        )
    except (LLMClientError, SandboxUnavailableError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
