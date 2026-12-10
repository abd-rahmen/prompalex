<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/logo-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo/logo-light.png" />
    <img alt="Prompalex Logo" src="docs/assets/logo/logo-light.png" width="140" />
  </picture>
</div>

# Prompalex

[![CI](https://github.com/abd-rahmen/prompalex/actions/workflows/ci.yml/badge.svg)](https://github.com/abd-rahmen/prompalex/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Prompalex improves LLM prompts by testing them. Give it a prompt and it builds a test suite, runs the prompt on a target model and scores the failures. It rewrites the prompt using only the training failures, keeps a rewrite only if the training score goes up, and checks the final version once on holdout cases that the rewriting step never saw.

It works on text prompts, image and video prompts, and Python code prompts. Every result exports to a `.txt` file and a portable `.json` bundle.

## Why

Hand-written prompts often fail unpredictably on small, fast models: strict JSON schemas, odd inputs, code corner cases. A manual tweak tends to fix the example you are looking at and silently break another one. Without a train/holdout split and deterministic checks, it is hard to tell a prompt that generalizes from one that memorized your examples.

## Quick start

You can run the whole test suite and the demo without any API key.

Windows PowerShell:

```powershell
# 1. Create a venv and install pinned dependencies
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements-dev.txt

# 2. Lint and test offline (mock LLM client, no API keys needed)
ruff check .
ruff format --check .
pytest -v

# 3. Launch the UI
streamlit run app.py
```

Linux and macOS:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements-dev.txt

ruff check .
ruff format --check .
pytest -v

streamlit run app.py
```

In the UI, click **Load saved example** to open a curated, read-only result. It works with networking disabled, and [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) lists the screenshot specs. UI captures in light, dark and RTL layouts are in [docs/assets/ui/](docs/assets/ui/).

For live runs, copy the example environment file, add your keys, and smoke-test the models first:

```powershell
Copy-Item .env.example .env   # add GROQ_API_KEY and GEMINI_API_KEY
python -m eval.smoke_test
```

The scripts in `scripts/` (`setup.ps1`, `test.ps1`, `run.ps1`, `benchmark.ps1`) and the [Makefile](Makefile) wrap these commands. The benchmarks run with `python -m eval.benchmark` and `python -m eval.benchmark_code`; Code Mode benchmarks require a running Docker daemon.

## How it works

```mermaid
flowchart LR
    Raw["Raw Input"] --> Ana["Analyzer (Constraints, Rubric, Train + Holdout)"]
    Ana --> Exec["Executor (Target Model)"]
    Exec --> Judge["Hybrid Judge (40% Python Checks + 60% Gemini Rubric)"]
    Judge -->|"TRAIN failures only"| Arch["Architect (Rewrite Prompt)"]
    Arch -->|"Train Ratchet: keep only if train > best"| Exec
    Judge -->|"Stop: target / plateau / breaker"| Hold["Single Hidden Holdout Evaluation"]
```

The Analyzer turns your prompt into constraints, a five-item rubric and a train/holdout split. The Executor runs the target model on the train cases, and the judge combines Python checks with a Gemini rubric score. Only train failures go to the Architect, which rewrites the prompt. A rewrite that does not strictly beat the best train score is discarded. The loop stops at the target score, on a plateau, or when the time breaker fires, and then the holdout runs once.

## Modes

Text mode generates five binary rubric items, deterministic checks (`require_json`, `required_keys`, `max_words`, `forbidden_substrings`) and 3 train and 3 holdout cases (1 normal + 2 adversarial). It skips empty and truncated responses early.

Media mode covers images and video. Tier 1 extracts scene, style, lighting and camera specs (plus 3 to 5 shots for video) and scores the quality of the prompt itself. It reports `Prompt quality verified. Output quality NOT verified.` Image mode has an optional Tier 2 that generates images and scores them with a vision judge (capped at 4 images, 2 runs each). Video mode never generates video and says so: `Video output is not generated or verified.`

Code mode supports Python only. It generates 6 train and 6 holdout data-only cases and validates them with an independent Reference Solver. If fewer than 4 train or fewer than 4 holdout cases survive, it reports `tests not reliable for this task`. Candidates run 3 times at `temp=0.2` inside Docker with the network disabled, read-only work files, resource limits, bounded output and timeout cleanup. If Docker is unavailable, Code mode is disabled.

## Results

Benchmarks use criteria fixed in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) before any run.

- Text mode, 20 prompts and 3 runs: mean holdout score from 71.38 to 90.89 (+19.51). The Arabic and Tunisian Arabic subset went from 78.67 to 95.41 (+16.74).
- Code, hard set (8 tasks, 3 runs): holdout pass rate from 90.8% to 96.7%.
- Code, standard set: already at 100% before optimization, so there was nothing to gain.
- Media Tier 1 measures prompt quality, not image quality, and uses 5 images and 3 videos, so read its jump (44.50 to 98.00) as a smoke test.

These figures predate the critical safety scoring and cache-version changes, and they have not been regenerated under the corrected metric. Treat them as historical until the benchmarks are rerun.

A post-hoc audit ([results/benchmark_text_posthoc.md](results/benchmark_text_posthoc.md)) attributes the text gain to task-specific compliance: making implicit schema and formatting expectations explicit, handling adversarial inputs, and keeping answers short enough to avoid truncation. The details are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

<details>
<summary>Full benchmark tables</summary>

Generated by [eval/sync_readme.py](eval/sync_readme.py) from `results/benchmark*.md`.

<!-- BENCHMARK_SUMMARY_START -->
| Mode / Benchmark Set | Primary Metric | Baseline | Optimized | Delta | Tokens | Time | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Text Mode (20 prompts, 3 runs) | Holdout Score (0–100) | 71.38 | 90.89 | +19.51 | 676,158 | 1884.43s | [benchmark_text.md](results/benchmark_text.md) |
| Media Tier 1 (5 Img + 3 Vid) | Prompt Quality Score | 44.50 | 98.00 | +53.50 | 32,017 | 61.18s | [benchmark.md](results/benchmark.md) |
| Code Standard (8 tasks, 3 runs) | Holdout Pass Rate | 100.0% | 100.0% | +0.0% | 12,757 | 306.41s | [benchmark_code.md](results/benchmark_code.md) |
| Code Hard (8 tasks, 3 runs) | Holdout Pass Rate | 90.8% | 96.7% | +5.8% | 52,503 | 1504.00s | [benchmark_code_hard.md](results/benchmark_code_hard.md) |

- **Calibrated Hard Subset Holdout Pass Rate**: 63.3% -> 86.7% (paired mean +23.3%, spread +13.3%..+33.3%; descriptive only, sample size n=2).

#### Notable Cases (Zero/Negative Gain & Multi-Run Spread)

| Case / Group | Dataset | Baseline (Spread) | Optimized (Spread) | Gain | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `ticket_triage_classify` | Text (20p) | 78.7 (76.0–84.0) | 78.7 (76.0–84.0) | +0.0 (+0.0..+0.0) | Overfit runs: 0/3 (`target_reached`) |
| `py_email_validator` | Text (20p) | 100.0 (100.0–100.0) | 96.0 (96.0–96.0) | -4.0 (-4.0..-4.0) | Overfit runs: 3/3 (`target_reached`) |
| `bug_severity_classify` | Text (20p) | 85.3 (84.0–88.0) | 85.3 (84.0–88.0) | +0.0 (+0.0..+0.0) | Overfit runs: 0/3 (`target_reached`) |
| `rewrite_formal_email` | Text (20p) | 65.3 (62.7–70.7) | 65.3 (62.7–70.7) | +0.0 (+0.0..+0.0) | Overfit runs: 0/3 (`target_reached`) |
| All 8/8 tasks | Code Std | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No gain (already at 100% baseline ceiling) |
| `expr_evaluator` | Code Hard (`<70%` cal.) | 66.7% (0–100%) | 100.0% (100–100%) | +33.3% (+0.0%..+100.0%) | Overfit: Yes (`target_reached`) |
| `rle_decode` | Code Hard (`<70%` cal.) | 60.0% (60–60%) | 73.3% (60–100%) | +13.3% (+0.0%..+40.0%) | Overfit: Yes (`target_reached`) |
| `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`, `matrix_spiral` | Code Hard (ceiling) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | Excluded ceiling (`>=70%` base train) |
<!-- BENCHMARK_SUMMARY_END -->

Per-prompt and per-task rows, model IDs, temperatures, dates and reproduction commands are in [results/benchmark_text.md](results/benchmark_text.md), [results/benchmark.md](results/benchmark.md), [results/benchmark_code.md](results/benchmark_code.md) and [results/benchmark_code_hard.md](results/benchmark_code_hard.md). UI preset qualification records are in [docs/PRESET_SELECTION.md](docs/PRESET_SELECTION.md).

</details>

## Design decisions

- Task lists, calibration cutoffs (`< 70%` baseline train), preset rules and model pairs were locked in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) before any benchmark ran, so thresholds could not be tuned after seeing scores.
- The writer is never the judge. The Executor (`qwen/qwen3.8-27b`) and the Architect (`openai/gpt-oss-120b`) run on Groq, and the Analyzer and Judge (`gemini-3.5-flash-lite`) run on Gemini. If a fallback makes the Architect and the Judge the same model, `independence_degraded` raises a UI warning.
- `build_train_failure_report()` reads train splits only. The holdout runs once after the loop and flags overfitting when `train_gain >= 10` and `holdout_gain < 0.5 * train_gain`.
- A candidate prompt that does not strictly beat `best_train_score` is discarded, and the next iteration restarts from `best_prompt`.
- Hard syntax, JSON, key and AST checks carry explicit weight (40% for Text and Media Tier 1, 20% for Code AST) before any external judge or sandboxed run.

The full reasoning is in [docs/DECISIONS.md](docs/DECISIONS.md).

## Limitations

- Samples are small. User runs use 3 to 6 cases per split. The benchmark sets have 20 text prompts and 8 code tasks (2 calibrated hard tasks in the hard set), and Tier 2 image verification caps at 4 images.
- Rubric scores come partly from LLM judges, so they carry model biases and stylistic preferences.
- Results shift with the model checkpoint, API rate limits and sampling (`temperature > 0` in Code mode, non-deterministic image generation).
- On user prompts, train and holdout cases come from the same Analyzer call. The holdout therefore measures overfitting to the examples, not behavior on an independent distribution.
- The Analyzer sometimes adds rules the original prompt never stated. In a 6-prompt spot check, 4 of 26 failed baseline criteria imposed unstated rules and 2 more imposed unstated formatting strictness.
- Code mode runs single-file Python functions only.
- Docker reduces the risk of running untrusted code but is not a complete security boundary. See [SECURITY.md](SECURITY.md).

The numbers behind each point are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## FAQ

Can Prompalex run offline for review? Yes. `pytest -v` uses `MockLLMClient`, and **Load saved example** in Streamlit works with networking disabled.

How are UI latency and benchmark budgets separated? Interactive UI runs enforce a 22 s circuit breaker (`circuit_breaker_seconds`). Text and Code benchmarks pass `code_benchmark_circuit_breaker_seconds = 900.0` so Groq cooldowns do not abort multi-iteration runs early.

Is Code mode safe for untrusted code? It requires Docker isolation and never falls back to a host subprocess. Docker is not a complete security boundary, so read [SECURITY.md](SECURITY.md) before running code you do not trust.

## Related work

- APE (Zhou et al., 2022) proposes instructions automatically and scores candidate prompts as a black box.
- DSPy (Khattab et al., 2023) optimizes prompts and demonstrations against evaluation metrics.
- OPRO (Yang et al., 2023) optimizes iteratively over scored prompt trajectories.
- Promptist (Hao et al., 2023) adapts user media ideas into stronger text-to-image prompts.
- HumanEval (Chen et al., 2021) evaluates functional code correctness with unit tests and multi-run `pass@k`.
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", documents judge biases such as self-enhancement, which is why the writer and the judge are kept apart here.

## Responsible use

Do not execute untrusted user-submitted code outside Docker or a VM, never put API keys inside prompts or test fixtures, and validate optimized prompts on domain-specific holdouts before relying on them downstream. See [SECURITY.md](SECURITY.md).

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## License

Released under the [MIT License](LICENSE).
