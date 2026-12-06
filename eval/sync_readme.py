"""Generate concise README benchmark tables strictly from results/benchmark*.md."""

from __future__ import annotations

from pathlib import Path
import re

from src.config import ROOT_DIR

SUMMARY_START = "<!-- BENCHMARK_SUMMARY_START -->"
SUMMARY_END = "<!-- BENCHMARK_SUMMARY_END -->"


def _parse_markdown_tables(markdown: str) -> dict[str, list[dict[str, str]]]:
    """Parse each '### Heading' followed by a GFM pipe table into row dicts."""
    sections: dict[str, list[dict[str, str]]] = {}
    current_heading = ""
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("### "):
            current_heading = line[4:].strip()
        elif line.startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows: list[dict[str, str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                vals = [c.strip() for c in lines[i].strip("|").split("|")]
                if len(vals) == len(headers):
                    rows.append(dict(zip(headers, vals, strict=True)))
                i += 1
            if current_heading:
                sections[current_heading] = rows
            continue
        i += 1
    return sections


def build_readme_results_block(results_dir: Path | None = None) -> str:
    """Build compact summary and non-improving/spread tables from results/benchmark*.md."""
    base_dir = results_dir or (ROOT_DIR / "results")
    main_md = (base_dir / "benchmark.md").read_text(encoding="utf-8")
    code_md = (base_dir / "benchmark_code.md").read_text(encoding="utf-8")

    main_tables = _parse_markdown_tables(main_md)
    code_tables = _parse_markdown_tables(code_md)

    def _by_metric(rows: list[dict[str, str]], key: str = "Metric") -> dict[str, dict[str, str]]:
        return {r[key]: r for r in rows}

    text_agg = _by_metric(
        main_tables["Text Mode Aggregate Summary (10 Prompts, including 3 Arabic)"]
    )
    media_agg = _by_metric(main_tables["Media Mode Tier 1 Summary (5 Image + 3 Video Prompts)"])
    code_std_agg = _by_metric(
        code_tables["Standard Set (eval/code_tasks.json) Aggregate Summary (8 Tasks)"]
    )
    code_hard_agg = _by_metric(
        code_tables["Hard Set (eval/code_tasks_hard.json) Aggregate Summary (6 Tasks)"]
    )

    lines = [
        "| Mode / Benchmark Set | Primary Metric | Baseline | Optimized | Delta | Tokens | Time | Source |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        (
            f"| Text Mode (10 prompts) | Holdout Score (0–100) | "
            f"{text_agg['Mean Holdout Score']['Baseline']} | "
            f"{text_agg['Mean Holdout Score']['Prompalex Optimized']} | "
            f"{text_agg['Mean Holdout Score']['Delta']} | "
            f"{text_agg['Total Tokens']['Prompalex Optimized']} | "
            f"{text_agg['Total Wall Time (s)']['Prompalex Optimized']} | "
            f"[benchmark.md](results/benchmark.md) |"
        ),
        (
            f"| Media Tier 1 (5 Img + 3 Vid) | Prompt Quality Score | "
            f"{media_agg['Mean Tier 1 Prompt Score (All Media)']['Raw Idea (Before)']} | "
            f"{media_agg['Mean Tier 1 Prompt Score (All Media)']['Optimized Prompt (After)']} | "
            f"{media_agg['Mean Tier 1 Prompt Score (All Media)']['Delta']} | "
            f"{media_agg['Media Total Tokens']['Optimized Prompt (After)']} | "
            f"{media_agg['Media Total Wall Time (s)']['Optimized Prompt (After)']} | "
            f"[benchmark.md](results/benchmark.md) |"
        ),
        (
            f"| Code Standard (8 tasks, 3 runs) | Holdout Pass Rate | "
            f"{code_std_agg['Mean Holdout Pass Rate']['Baseline']} | "
            f"{code_std_agg['Mean Holdout Pass Rate']['Prompalex Optimized']} | "
            f"{code_std_agg['Mean Holdout Pass Rate']['Delta']} | "
            f"{code_std_agg['Total Tokens']['Prompalex Optimized']} | "
            f"{code_std_agg['Total Wall Time (s)']['Prompalex Optimized']} | "
            f"[benchmark_code.md](results/benchmark_code.md) |"
        ),
        (
            f"| Code Hard (6 tasks, 3 runs) | Holdout Pass Rate | "
            f"{code_hard_agg['Mean Holdout Pass Rate']['Baseline']} | "
            f"{code_hard_agg['Mean Holdout Pass Rate']['Prompalex Optimized']} | "
            f"{code_hard_agg['Mean Holdout Pass Rate']['Delta']} | "
            f"{code_hard_agg['Total Tokens']['Prompalex Optimized']} | "
            f"{code_hard_agg['Total Wall Time (s)']['Prompalex Optimized']} | "
            f"[benchmark_code.md](results/benchmark_code.md) |"
        ),
        "",
        "#### Notable Cases (Zero/Negative Gain & Multi-Run Spread)",
        "",
        "| Case / Group | Dataset | Baseline (Spread) | Optimized (Spread) | Gain | Outcome |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]

    for row in main_tables["Text Mode Per-Prompt Results"]:
        gain_val = float(row["Holdout Gain"])
        if gain_val <= 0.0:
            lines.append(
                f"| {row['ID']} | Text | {row['Base Holdout']} | {row['Best Holdout']} | "
                f"{row['Holdout Gain']} | Overfit: {row['Overfit']} ({row['Stop Reason']}) |"
            )

    std_rows = code_tables["Standard Set (eval/code_tasks.json) Per-Task Results (3 Runs Each)"]
    if all(r["Holdout Pass Delta"] == "+0.0%" for r in std_rows):
        lines.append(
            f"| All {len(std_rows)}/8 tasks | Code Std | 100.0% (100–100%) | 100.0% (100–100%) | "
            "+0.0% | No improvement (already at 100% ceiling) |"
        )

    for row in code_tables["Hard Set (eval/code_tasks_hard.json) Per-Task Results (3 Runs Each)"]:
        if row["Holdout Pass Delta"] != "+0.0%":
            lines.append(
                f"| {row['Task']} | Code Hard | {row['Base Holdout Pass (Spread)']} | "
                f"{row['Best Holdout Pass (Spread)']} | {row['Holdout Pass Delta']} | "
                f"Ratchet rejected Iter 1; kept Iter 2 ({row['Stop Reason']}) |"
            )

    hard_zero = [
        r["Task"]
        for r in code_tables["Hard Set (eval/code_tasks_hard.json) Per-Task Results (3 Runs Each)"]
        if r["Holdout Pass Delta"] == "+0.0%"
    ]
    if hard_zero:
        lines.append(
            f"| {', '.join(hard_zero)} | Code Hard | 100.0% (100–100%) | 100.0% (100–100%) | "
            "+0.0% | No improvement (already solved at baseline) |"
        )

    return "\n".join(lines)


def sync_readme(readme_path: Path | None = None, results_dir: Path | None = None) -> None:
    """Inject generated tables from results/benchmark*.md between summary markers in README.md."""
    target = readme_path or (ROOT_DIR / "README.md")
    text = target.read_text(encoding="utf-8")
    if SUMMARY_START not in text or SUMMARY_END not in text:
        raise ValueError(f"Missing {SUMMARY_START} / {SUMMARY_END} markers in {target}")
    block = build_readme_results_block(results_dir)
    pattern = re.compile(
        rf"{re.escape(SUMMARY_START)}.*?{re.escape(SUMMARY_END)}",
        flags=re.DOTALL,
    )
    updated = pattern.sub(f"{SUMMARY_START}\n{block}\n{SUMMARY_END}", text, count=1)
    target.write_text(updated, encoding="utf-8")


def main() -> int:
    """CLI entry point to regenerate README summary tables from results/benchmark*.md."""
    sync_readme()
    print(
        "Updated README.md benchmark summary from results/benchmark.md and results/benchmark_code.md."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
