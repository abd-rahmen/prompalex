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


def _find_table(
    tables: dict[str, list[dict[str, str]]], prefix: str
) -> list[dict[str, str]] | None:
    for heading, rows in tables.items():
        if heading.startswith(prefix):
            return rows
    return None


def _by_metric(rows: list[dict[str, str]], key: str = "Metric") -> dict[str, dict[str, str]]:
    return {r[key]: r for r in rows}


def _extract_bullet_line(markdown: str, prefix: str) -> str | None:
    for line in markdown.splitlines():
        if line.strip().startswith(prefix):
            return line.strip()
    return None


def build_readme_results_block(results_dir: Path | None = None) -> str:
    """Build compact summary and non-improving/spread tables from results/benchmark*.md."""
    base_dir = results_dir or (ROOT_DIR / "results")
    code_std_path = base_dir / "benchmark_code.md"
    code_hard_path = base_dir / "benchmark_code_hard.md"
    text_path = base_dir / "benchmark_text.md"
    media_path = base_dir / "benchmark.md"

    lines = [
        "| Mode / Benchmark Set | Primary Metric | Baseline | Optimized | Delta | Tokens | Time | Source |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    text_tables: dict[str, list[dict[str, str]]] = {}
    if text_path.exists():
        text_tables = _parse_markdown_tables(text_path.read_text(encoding="utf-8"))
        text_rows = _find_table(text_tables, "Full Text Set Aggregate Summary")
        if text_rows:
            text_agg = _by_metric(text_rows)
            lines.append(
                f"| Text Mode (20 prompts, 3 runs) | Holdout Score (0–100) | "
                f"{text_agg['Mean Holdout Score']['Baseline']} | "
                f"{text_agg['Mean Holdout Score']['Prompalex Optimized']} | "
                f"{text_agg['Mean Holdout Score']['Delta']} | "
                f"{text_agg['Total Tokens']['Prompalex Optimized']} | "
                f"{text_agg['Total Wall Time (s)']['Prompalex Optimized']} | "
                f"[benchmark_text.md](results/benchmark_text.md) |"
            )
    else:
        lines.append(
            "| Text Mode (20 prompts, 3 runs) | Holdout Score (0–100) | Pending | Pending | Pending | Pending | Pending | Pending quota reset |"
        )

    if media_path.exists():
        media_tables = _parse_markdown_tables(media_path.read_text(encoding="utf-8"))
        media_rows = _find_table(media_tables, "Media Mode Tier 1 Summary")
        if media_rows:
            media_agg = _by_metric(media_rows)
            lines.append(
                f"| Media Tier 1 (5 Img + 3 Vid) | Prompt Quality Score | "
                f"{media_agg['Mean Tier 1 Prompt Score (All Media)']['Raw Idea (Before)']} | "
                f"{media_agg['Mean Tier 1 Prompt Score (All Media)']['Optimized Prompt (After)']} | "
                f"{media_agg['Mean Tier 1 Prompt Score (All Media)']['Delta']} | "
                f"{media_agg['Media Total Tokens']['Optimized Prompt (After)']} | "
                f"{media_agg['Media Total Wall Time (s)']['Optimized Prompt (After)']} | "
                f"[benchmark.md](results/benchmark.md) |"
            )

    code_std_tables: dict[str, list[dict[str, str]]] = {}
    if code_std_path.exists():
        code_std_tables = _parse_markdown_tables(code_std_path.read_text(encoding="utf-8"))
        std_agg_rows = _find_table(code_std_tables, "Aggregate Summary")
        if std_agg_rows:
            std_agg = _by_metric(std_agg_rows)
            lines.append(
                f"| Code Standard (8 tasks, 3 runs) | Holdout Pass Rate | "
                f"{std_agg['Mean Holdout Pass Rate']['Baseline']} | "
                f"{std_agg['Mean Holdout Pass Rate']['Prompalex Optimized']} | "
                f"{std_agg['Mean Holdout Pass Rate']['Delta']} | "
                f"{std_agg['Total Tokens']['Prompalex Optimized']} | "
                f"{std_agg['Total Wall Time (s)']['Prompalex Optimized']} | "
                f"[benchmark_code.md](results/benchmark_code.md) |"
            )

    code_hard_tables: dict[str, list[dict[str, str]]] = {}
    calibrated_note: str | None = None
    if code_hard_path.exists():
        hard_md = code_hard_path.read_text(encoding="utf-8")
        code_hard_tables = _parse_markdown_tables(hard_md)
        hard_agg_rows = _find_table(code_hard_tables, "Aggregate Summary")
        if hard_agg_rows:
            hard_agg = _by_metric(hard_agg_rows)
            lines.append(
                f"| Code Hard (8 tasks, 3 runs) | Holdout Pass Rate | "
                f"{hard_agg['Mean Holdout Pass Rate']['Baseline']} | "
                f"{hard_agg['Mean Holdout Pass Rate']['Prompalex Optimized']} | "
                f"{hard_agg['Mean Holdout Pass Rate']['Delta']} | "
                f"{hard_agg['Total Tokens']['Prompalex Optimized']} | "
                f"{hard_agg['Total Wall Time (s)']['Prompalex Optimized']} | "
                f"[benchmark_code_hard.md](results/benchmark_code_hard.md) |"
            )
        calibrated_note = _extract_bullet_line(
            hard_md, "- **Calibrated Hard Subset Holdout Pass Rate**:"
        )

    if calibrated_note:
        lines.extend(["", calibrated_note])

    lines.extend(
        [
            "",
            "#### Notable Cases (Zero/Negative Gain & Multi-Run Spread)",
            "",
            "| Case / Group | Dataset | Baseline (Spread) | Optimized (Spread) | Gain | Outcome |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )

    if text_tables:
        per_prompt = _find_table(text_tables, "Per-Prompt Results") or []
        for row in per_prompt:
            diff_head = row["Paired Holdout Diff (Run Spread)"].split()[0]
            if float(diff_head) <= 0.0:
                lines.append(
                    f"| {row['ID']} | Text (20p) | {row['Base Holdout (Spread)']} | "
                    f"{row['Best Holdout (Spread)']} | {row['Paired Holdout Diff (Run Spread)']} | "
                    f"Overfit runs: {row['Overfit Runs']} ({row['Stop Reasons']}) |"
                )
    else:
        lines.append(
            "| Pending (`20` prompts, `3` runs) | Text (20p) | — | — | — | Pending Groq daily quota reset (`python -u -m eval.benchmark --mode text --runs 3 --resume`) |"
        )

    std_rows = _find_table(code_std_tables, "Per-Task Results") or []
    if std_rows and all(
        r["Paired Holdout Diff (Run Spread)"].startswith("+0.0%") for r in std_rows
    ):
        lines.append(
            f"| All {len(std_rows)}/{len(std_rows)} tasks | Code Std | 100.0% (100–100%) | "
            "100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No gain (already at 100% baseline ceiling) |"
        )

    hard_rows = _find_table(code_hard_tables, "Per-Task Results") or []
    hard_zero: list[str] = []
    for row in hard_rows:
        if row.get("Calibration") == "hard":
            lines.append(
                f"| {row['Task']} | Code Hard (`<70%` cal.) | {row['Base Holdout Pass (Spread)']} | "
                f"{row['Best Holdout Pass (Spread)']} | {row['Paired Holdout Diff (Run Spread)']} | "
                f"Overfit: {row['Overfit']} ({row['Stop Reason']}) |"
            )
        elif row["Paired Holdout Diff (Run Spread)"].startswith("+0.0%"):
            hard_zero.append(row["Task"])

    if hard_zero:
        lines.append(
            f"| {', '.join(hard_zero)} | Code Hard (ceiling) | 100.0% (100–100%) | "
            "100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | Excluded ceiling (`>=70%` base train) |"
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
    print("Updated README.md benchmark summary from results/benchmark*.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
