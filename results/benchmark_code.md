# Prompalex Code Mode Benchmark Results

_Generated on 2026-12-06 10:49 UTC from real runs (3 runs/prompt at temp=0.2; max_tokens=950; sandbox=subprocess; benchmark circuit breaker=900s)._

### Standard Set (eval/code_tasks.json) Aggregate Summary (8 Tasks)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Pass Rate | 100.0% | 100.0% | +0.0% |
| Mean Holdout Pass Rate | 100.0% | 100.0% | +0.0% |
| Mean Train Composite Score | 100.00 | 100.00 | +0.00 |
| Mean Holdout Composite Score | 100.00 | 100.00 | +0.00 |
| Stopped Early (Breaker / Unreliable) | — | 0/8 | — |
| Overfitting Warnings | — | 0/8 | — |
| Total Tokens | — | 12,390 | — |
| Total Wall Time (s) | — | 345.85s | — |

### Standard Set (eval/code_tasks.json) Per-Task Results (3 Runs Each)

| Task | Difficulty | Base Train Pass (Spread) | Best Train Pass (Spread) | Base Holdout Pass (Spread) | Best Holdout Pass (Spread) | Holdout Pass Delta | Overfit | Stopped Early | Stop Reason | Tokens | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: |
| `interval_merge` | easy-medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 1,673 | 57.19 |
| `balanced_brackets` | easy | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 1,130 | 14.29 |
| `parse_csv_line` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 2,540 | 90.95 |
| `roman_numerals` | easy | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 1,608 | 61.49 |
| `flatten_nested_list` | easy | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 870 | 14.06 |
| `top_k_frequent` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 1,212 | 4.02 |
| `tunisian_phone` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 2,043 | 54.03 |
| `date_difference` | easy-medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 1,314 | 49.81 |

No improvement on tasks the base model already solves: `interval_merge`, `balanced_brackets`, `parse_csv_line`, `roman_numerals`, `flatten_nested_list`, `top_k_frequent`, `tunisian_phone`, `date_difference`.
Tasks with zero or negative holdout pass-rate change (Prompalex did not help): `interval_merge`, `balanced_brackets`, `parse_csv_line`, `roman_numerals`, `flatten_nested_list`, `top_k_frequent`, `tunisian_phone`, `date_difference`.

### Hard Set (eval/code_tasks_hard.json) Aggregate Summary (6 Tasks)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Pass Rate | 97.8% | 100.0% | +2.2% |
| Mean Holdout Pass Rate | 88.9% | 94.4% | +5.5% |
| Mean Train Composite Score | 98.44 | 100.00 | +1.56 |
| Mean Holdout Composite Score | 90.56 | 96.11 | +5.55 |
| Stopped Early (Breaker / Unreliable) | — | 0/6 | — |
| Overfitting Warnings | — | 0/6 | — |
| Total Tokens | — | 37,756 | — |
| Total Wall Time (s) | — | 1304.13s | — |

### Hard Set (eval/code_tasks_hard.json) Per-Task Results (3 Runs Each)

| Task | Difficulty | Base Train Pass (Spread) | Best Train Pass (Spread) | Base Holdout Pass (Spread) | Best Holdout Pass (Spread) | Holdout Pass Delta | Overfit | Stopped Early | Stop Reason | Tokens | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: |
| `lru_cache` | hard | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 3,117 | 77.97 |
| `expr_evaluator` | hard | 86.7% (60–100%) | 100.0% (100–100%) | 33.3% (0–100%) | 66.7% (0–100%) | +33.3% | No | No | `target_reached` | 22,628 | 746.97 |
| `longest_palindrome` | medium-hard | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 2,309 | 127.83 |
| `topo_sort_cycle` | hard | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 3,057 | 106.31 |
| `wrap_text_greedy` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 3,386 | 115.70 |
| `compare_versions` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% | No | No | `target_reached` | 3,259 | 129.35 |

No improvement on tasks the base model already solves: `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`.
Tasks with zero or negative holdout pass-rate change (Prompalex did not help): `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`.

Honest finding: on the hard set, Prompalex achieved a +5.5% mean holdout pass-rate gain (+5.55 composite score).

Models: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b`.

## Reproducibility

- **Run date**: `2026-12-06 10:49 UTC`
- **Model IDs**: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b` (hand-authored specs/cases + reference solutions)
- **Temperatures & budgets**: `code_executor_temperature=0.2` (`3` runs per prompt), `architect_temperature=0.2`, `code_executor_max_tokens=950`, `sandbox=subprocess` (`python -I`, `5.0s` timeout), `code_benchmark_circuit_breaker_seconds=900.0`
- **Seeds**: Not supported/fixed by Groq on these endpoints; `3` runs per prompt capture min–max pass-rate spread.

### How to Reproduce

```powershell
python -m eval.smoke_test
python -m eval.benchmark_code --dataset both
```
