# Prompalex Code Mode Standard Benchmark (eval/code_tasks.json)

_Generated on 2026-12-06 11:17 UTC from real runs (3 runs/prompt at temp=0.2; max_tokens=950; sandbox=subprocess; benchmark circuit breaker=900s)._

### Aggregate Summary (8 Tasks)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Pass Rate | 100.0% | 100.0% | +0.0% |
| Mean Holdout Pass Rate | 100.0% | 100.0% | +0.0% |
| Mean Train Composite Score | 100.00 | 100.00 | +0.00 |
| Mean Holdout Composite Score | 100.00 | 100.00 | +0.00 |
| Paired Holdout Diff (Mean / Spread) | — | +0.0% (+0.0%..+0.0%) | Descriptive only |
| Stopped Early (Circuit Breaker / Unreliable) | — | 0/8 | — |
| Overfitting Warnings | — | 0/8 | — |
| Total Tokens | — | 12,757 | — |
| Total Wall Time (s) | — | 306.41s | — |
| Cost Proxy (USD @ $0.20/1M tok) | — | $0.00255 | — |

### Per-Task Results (3 Runs Each)

| Task | Difficulty | Base Train Pass (Spread) | Best Train Pass (Spread) | Base Holdout Pass (Spread) | Best Holdout Pass (Spread) | Paired Holdout Diff (Run Spread) | Overfit | Stopped Early | Stop Reason | Tokens | Cost Proxy | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: | ---: |
| `interval_merge` | easy-medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 1,754 | $0.00035 | 2.96 |
| `balanced_brackets` | easy | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 1,122 | $0.00022 | 30.00 |
| `parse_csv_line` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 2,852 | $0.00057 | 93.73 |
| `roman_numerals` | easy | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 1,594 | $0.00032 | 57.02 |
| `flatten_nested_list` | easy | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 870 | $0.00017 | 13.66 |
| `top_k_frequent` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 1,206 | $0.00024 | 18.89 |
| `tunisian_phone` | medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 2,045 | $0.00041 | 57.68 |
| `date_difference` | easy-medium | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 1,314 | $0.00026 | 32.46 |

No improvement on tasks the base model already solves: `interval_merge`, `balanced_brackets`, `parse_csv_line`, `roman_numerals`, `flatten_nested_list`, `top_k_frequent`, `tunisian_phone`, `date_difference`.
Tasks where Prompalex did not help (zero or negative holdout delta): `interval_merge`, `balanced_brackets`, `parse_csv_line`, `roman_numerals`, `flatten_nested_list`, `top_k_frequent`, `tunisian_phone`, `date_difference`.

## Reproducibility

- **Run date**: `2026-12-06 11:17 UTC`
- **Model IDs**: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b` (hand-written specs/cases + reference solutions)
- **Temperatures & budgets**: `code_executor_temperature=0.2` (`3` runs/prompt), `architect_temperature=0.2`, `code_executor_max_tokens=950`, `sandbox=subprocess` (`python -I`, `5.0s` timeout), `code_benchmark_circuit_breaker_seconds=900`.
- **Seeds**: Groq does not expose fixed seeds on these endpoints; `3` runs/prompt record min–max spread.
- **Cost proxy**: `total_tokens * $0.20 / 1,000,000` USD (rough comparative estimate only).

### How to Reproduce

```powershell
python -m eval.smoke_test
python -m eval.benchmark_code --dataset both
```
