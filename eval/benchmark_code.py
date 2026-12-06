"""Benchmark Code Mode on eval/code_tasks.json and eval/code_tasks_hard.json."""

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
from src.config import AppConfig, load_config
from src.llm import LLMClientError, MultiProviderLLMClient
from src.presets import load_code_tasks
from src.schemas import CodeAnalysisResult, CodeSpec, CodeTestCase, TraceEvent

CODE_BENCH_START = "<!-- BENCHMARK_CODE_START -->"
CODE_BENCH_END = "<!-- BENCHMARK_CODE_END -->"
COST_PROXY_PER_1M_TOKENS_USD = 0.20
HARD_CALIBRATION_THRESHOLD = 0.70


def _fmt_spread(lo: float, hi: float) -> str:
    return f"{lo * 100:.0f}–{hi * 100:.0f}%"


def _fmt_signed_pct_spread(deltas: list[float]) -> str:
    lo = min(deltas) * 100.0
    hi = max(deltas) * 100.0
    return f"{lo:+.1f}%..{hi:+.1f}%"


def _cost_proxy(tokens: int) -> float:
    return round(tokens * COST_PROXY_PER_1M_TOKENS_USD / 1_000_000.0, 5)


def _task_fingerprint(task: dict, config: AppConfig, use_docker: bool) -> str:
    payload = {
        "schema_version": 2,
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


def _build_single_report(
    *,
    title: str,
    rows: list[dict[str, object]],
    config: AppConfig,
    used_docker: bool,
    apply_calibration: bool = False,
) -> str:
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
    paired_task_deltas = [float(r["hold_pass_delta"]) for r in rows]
    paired_mean_diff = round(sum(paired_task_deltas) / n * 100.0, 2)
    paired_spread = _fmt_signed_pct_spread(paired_task_deltas)

    total_tokens = sum(int(r["tokens"]) for r in rows)
    total_time = round(sum(float(r["wall_s"]) for r in rows), 2)
    total_cost_usd = _cost_proxy(total_tokens)
    overfit_count = sum(1 for r in rows if bool(r["overfit"]))
    early_stop_count = sum(1 for r in rows if bool(r["stopped_early"]))

    already_solved = [
        str(r["id"])
        for r in rows
        if float(r["base_train_pass"]) >= 0.95 and float(r["hold_pass_delta"]) <= 0.0
    ]
    did_not_help = [str(r["id"]) for r in rows if float(r["hold_pass_delta"]) <= 0.0]

    run_date = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# {title}",
        "",
        f"_Generated on {run_date} from real runs "
        f"(3 runs/prompt at temp={config.code_executor_temperature}; "
        f"max_tokens={config.code_executor_max_tokens}; "
        f"sandbox={'docker' if used_docker else 'subprocess'}; "
        f"benchmark circuit breaker={config.code_benchmark_circuit_breaker_seconds:.0f}s)._",
        "",
        f"### Aggregate Summary ({n} Tasks)",
        "",
        "| Metric | Baseline | Prompalex Optimized | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean Train Pass Rate | {mean_base_train_pass:.1f}% | {mean_best_train_pass:.1f}% | {mean_best_train_pass - mean_base_train_pass:+.1f}% |",
        f"| Mean Holdout Pass Rate | {mean_base_hold_pass:.1f}% | {mean_best_hold_pass:.1f}% | {hold_pass_delta_mean:+.1f}% |",
        f"| Mean Train Composite Score | {mean_base_train_score:.2f} | {mean_best_train_score:.2f} | {mean_best_train_score - mean_base_train_score:+.2f} |",
        f"| Mean Holdout Composite Score | {mean_base_hold_score:.2f} | {mean_best_hold_score:.2f} | {mean_best_hold_score - mean_base_hold_score:+.2f} |",
        f"| Paired Holdout Diff (Mean / Spread) | — | {paired_mean_diff:+.1f}% ({paired_spread}) | Descriptive only |",
        f"| Stopped Early (Circuit Breaker / Unreliable) | — | {early_stop_count}/{n} | — |",
        f"| Overfitting Warnings | — | {overfit_count}/{n} | — |",
        f"| Total Tokens | — | {total_tokens:,} | — |",
        f"| Total Wall Time (s) | — | {total_time:.2f}s | — |",
        f"| Cost Proxy (USD @ $0.20/1M tok) | — | ${total_cost_usd:.5f} | — |",
        "",
    ]

    if apply_calibration:
        hard_rows = [r for r in rows if str(r.get("calibration")) == "hard"]
        ceil_rows = [r for r in rows if str(r.get("calibration")) == "ceiling"]
        lines.extend(
            [
                f"### Pre-Registered Calibration Split (< {HARD_CALIBRATION_THRESHOLD * 100:.0f}% Baseline Train = Hard)",
                "",
                f"- **Calibrated Hard Tasks ({len(hard_rows)}/{n})**: "
                + (
                    ", ".join(f"`{r['id']}`" for r in hard_rows)
                    if hard_rows
                    else "none (0 tasks below 70% baseline train pass rate)"
                ),
                f"- **Ceiling Tasks Excluded From Hard Improvement Claim ({len(ceil_rows)}/{n})**: "
                + (", ".join(f"`{r['id']}`" for r in ceil_rows) if ceil_rows else "none"),
            ]
        )
        if hard_rows:
            hn = len(hard_rows)
            h_base = round(sum(float(r["base_hold_pass"]) for r in hard_rows) / hn * 100.0, 2)
            h_best = round(sum(float(r["best_hold_pass"]) for r in hard_rows) / hn * 100.0, 2)
            h_deltas = [float(r["hold_pass_delta"]) for r in hard_rows]
            lines.append(
                f"- **Calibrated Hard Subset Holdout Pass Rate**: {h_base:.1f}% -> {h_best:.1f}% "
                f"(paired mean {sum(h_deltas) / hn * 100.0:+.1f}%, "
                f"spread {_fmt_signed_pct_spread(h_deltas)}; descriptive only, sample size n={hn})."
            )
        lines.append("")

    cal_col = " Calibration |" if apply_calibration else ""
    cal_sep = " --- |" if apply_calibration else ""
    lines.extend(
        [
            "### Per-Task Results (3 Runs Each)",
            "",
            f"| Task | Difficulty |{cal_col} Base Train Pass (Spread) | Best Train Pass (Spread) | Base Holdout Pass (Spread) | Best Holdout Pass (Spread) | Paired Holdout Diff (Run Spread) | Overfit | Stopped Early | Stop Reason | Tokens | Cost Proxy | Time (s) |",
            f"| --- | --- |{cal_sep} ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        early_label = f"Yes ({r['stop_reason']})" if r["stopped_early"] else "No"
        cal_cell = f" {r['calibration']} |" if apply_calibration else ""
        lines.append(
            f"| `{r['id']}` | {r['difficulty']} |{cal_cell} "
            f"{float(r['base_train_pass']) * 100:.1f}% ({r['base_train_spread']}) | "
            f"{float(r['best_train_pass']) * 100:.1f}% ({r['best_train_spread']}) | "
            f"{float(r['base_hold_pass']) * 100:.1f}% ({r['base_hold_spread']}) | "
            f"{float(r['best_hold_pass']) * 100:.1f}% ({r['best_hold_spread']}) | "
            f"{float(r['hold_pass_delta']) * 100:+.1f}% ({r['paired_run_spread']}) | "
            f"{'Yes' if r['overfit'] else 'No'} | "
            f"{early_label} | `{r['stop_reason']}` | {r['tokens']:,} | "
            f"${float(r['cost_proxy_usd']):.5f} | {r['wall_s']:.2f} |"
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
            "Tasks where Prompalex did not help (zero or negative holdout delta): "
            + ", ".join(f"`{t}`" for t in did_not_help)
            + "."
        )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- **Run date**: `{run_date}`",
            f"- **Model IDs**: executor=`{config.executor_model}`, architect=`{config.architect_model}` (hand-written specs/cases + reference solutions)",
            f"- **Temperatures & budgets**: `code_executor_temperature={config.code_executor_temperature}` (`3` runs/prompt), "
            f"`architect_temperature={config.architect_temperature}`, `code_executor_max_tokens={config.code_executor_max_tokens}`, "
            f"`sandbox={'docker' if used_docker else 'subprocess'}` (`python -I`, `{config.code_sandbox_timeout_seconds}s` timeout), "
            f"`code_benchmark_circuit_breaker_seconds={config.code_benchmark_circuit_breaker_seconds:.0f}`.",
            "- **Seeds**: Groq does not expose fixed seeds on these endpoints; `3` runs/prompt record min–max spread.",
            f"- **Cost proxy**: `total_tokens * ${COST_PROXY_PER_1M_TOKENS_USD:.2f} / 1,000,000` USD (rough comparative estimate only).",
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

        # Paired difference across corresponding holdout cases averaged per run
        case_diffs: list[float] = []
        base_case_map: dict[str, list[float]] = {}
        best_case_map: dict[str, list[float]] = {}
        for run in hr.baseline_eval.runs:
            for cr in run.case_results:
                base_case_map.setdefault(cr.case_id, []).append(1.0 if cr.passed else 0.0)
        for run in hr.best_eval.runs:
            for cr in run.case_results:
                best_case_map.setdefault(cr.case_id, []).append(1.0 if cr.passed else 0.0)
        for cid, bvals in base_case_map.items():
            ovals = best_case_map.get(cid, [])
            if bvals and ovals:
                case_diffs.append((sum(ovals) / len(ovals)) - (sum(bvals) / len(bvals)))

        run_diffs = [
            best_r.pass_rate - base_r.pass_rate
            for base_r, best_r in zip(hr.baseline_eval.runs, hr.best_eval.runs, strict=True)
        ]
        paired_run_spread = _fmt_signed_pct_spread(run_diffs or [0.0])

        hold_pass_delta = round(hr.best_holdout_pass_rate - hr.baseline_holdout_pass_rate, 4)
        stopped_early = res.stop_reason in {"circuit_breaker", "tests_not_reliable"}
        calibration = (
            "hard" if base_train_eval.mean_pass_rate < HARD_CALIBRATION_THRESHOLD else "ceiling"
        )
        row = {
            "id": task["id"],
            "difficulty": task["difficulty"],
            "calibration": calibration,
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
            "paired_case_spread": _fmt_signed_pct_spread(case_diffs or [0.0]),
            "paired_run_spread": paired_run_spread,
            "base_train_score": res.baseline_train_score,
            "best_train_score": res.best_train_score,
            "base_hold_score": hr.baseline_holdout_score,
            "best_hold_score": hr.best_holdout_score,
            "overfit": hr.overfitting_warning,
            "stopped_early": stopped_early,
            "tokens": res.total_tokens,
            "cost_proxy_usd": _cost_proxy(res.total_tokens),
            "wall_s": res.wall_time_s,
            "stop_reason": res.stop_reason,
        }
        rows.append(row)
        progress[cache_id] = {"fingerprint": fp, "row": row}
        _save_progress(config, progress)
        print(
            f"  -> train pass {base_train_eval.mean_pass_rate * 100:.1f}% -> {best_train_eval.mean_pass_rate * 100:.1f}% | "
            f"holdout pass {hr.baseline_holdout_pass_rate * 100:.1f}% -> {hr.best_holdout_pass_rate * 100:.1f}% "
            f"(stop={res.stop_reason}, early={stopped_early}, cal={calibration}, time={res.wall_time_s:.2f}s)"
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

    config.results_dir.mkdir(parents=True, exist_ok=True)

    if dataset in {"standard", "both"}:
        std_rows = await _run_task_list(
            load_code_tasks(dataset="standard"),
            "Standard",
            pipeline,
            config,
            use_docker=use_docker,
            resume=resume,
            progress=progress,
        )
        std_md = _build_single_report(
            title="Prompalex Code Mode Standard Benchmark (eval/code_tasks.json)",
            rows=std_rows,
            config=config,
            used_docker=use_docker,
            apply_calibration=False,
        )
        std_path = config.results_dir / "benchmark_code.md"
        std_path.write_text(f"{std_md}\n", encoding="utf-8")
        print(f"Wrote {std_path}.")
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
        hard_md = _build_single_report(
            title="Prompalex Code Mode Hard Benchmark (eval/code_tasks_hard.json)",
            rows=hard_rows,
            config=config,
            used_docker=use_docker,
            apply_calibration=True,
        )
        hard_path = config.results_dir / "benchmark_code_hard.md"
        hard_path.write_text(f"{hard_md}\n", encoding="utf-8")
        print(f"Wrote {hard_path}.")

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the Code Mode standard and hard benchmarks."""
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
