# Prompalex Code Mode Hard Benchmark (eval/code_tasks_hard.json)

_Generated on 2026-12-06 11:46 UTC from real runs (3 runs/prompt at temp=0.2; max_tokens=950; sandbox=subprocess; benchmark circuit breaker=900s)._

### Aggregate Summary (8 Tasks)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Pass Rate | 80.0% | 100.0% | +20.0% |
| Mean Holdout Pass Rate | 90.8% | 96.7% | +5.8% |
| Mean Train Composite Score | 82.25 | 100.00 | +17.75 |
| Mean Holdout Composite Score | 92.33 | 97.67 | +5.34 |
| Paired Holdout Diff (Mean / Spread) | — | +5.8% (+0.0%..+33.3%) | Descriptive only |
| Stopped Early (Circuit Breaker / Unreliable) | — | 0/8 | — |
| Overfitting Warnings | — | 2/8 | — |
| Total Tokens | — | 52,503 | — |
| Total Wall Time (s) | — | 1504.00s | — |
| Cost Proxy (USD @ $0.20/1M tok) | — | $0.01050 | — |

### Pre-Registered Calibration Split (< 70% Baseline Train = Hard)

- **Calibrated Hard Tasks (2/8)**: `expr_evaluator`, `rle_decode`
- **Ceiling Tasks Excluded From Hard Improvement Claim (6/8)**: `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`, `matrix_spiral`
- **Calibrated Hard Subset Holdout Pass Rate**: 63.3% -> 86.7% (paired mean +23.3%, spread +13.3%..+33.3%; descriptive only, sample size n=2).

### Per-Task Results (3 Runs Each)

| Task | Difficulty | Calibration | Base Train Pass (Spread) | Best Train Pass (Spread) | Base Holdout Pass (Spread) | Best Holdout Pass (Spread) | Paired Holdout Diff (Run Spread) | Overfit | Stopped Early | Stop Reason | Tokens | Cost Proxy | Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: | ---: |
| `lru_cache` | hard | ceiling | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 3,517 | $0.00070 | 98.80 |
| `expr_evaluator` | hard | hard | 0.0% (0–0%) | 100.0% (100–100%) | 66.7% (0–100%) | 100.0% (100–100%) | +33.3% (+0.0%..+100.0%) | Yes | No | `target_reached` | 23,639 | $0.00473 | 599.17 |
| `longest_palindrome` | medium-hard | ceiling | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 2,024 | $0.00040 | 85.22 |
| `topo_sort_cycle` | hard | ceiling | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 3,125 | $0.00063 | 95.31 |
| `wrap_text_greedy` | medium | ceiling | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 3,171 | $0.00063 | 131.44 |
| `compare_versions` | medium | ceiling | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 3,108 | $0.00062 | 98.11 |
| `rle_decode` | hard | hard | 40.0% (0–60%) | 100.0% (100–100%) | 60.0% (60–60%) | 73.3% (60–100%) | +13.3% (+0.0%..+40.0%) | Yes | No | `target_reached` | 11,872 | $0.00237 | 331.03 |
| `matrix_spiral` | medium-hard | ceiling | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | 100.0% (100–100%) | +0.0% (+0.0%..+0.0%) | No | No | `target_reached` | 2,047 | $0.00041 | 64.90 |

No improvement on tasks the base model already solves: `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`, `matrix_spiral`.
Tasks where Prompalex did not help (zero or negative holdout delta): `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`, `matrix_spiral`.

## Reproducibility

- **Run date**: `2026-12-06 11:46 UTC`
- **Model IDs**: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b` (hand-written specs/cases + reference solutions)
- **Temperatures & budgets**: `code_executor_temperature=0.2` (`3` runs/prompt), `architect_temperature=0.2`, `code_executor_max_tokens=950`, `sandbox=subprocess` (`python -I`, `5.0s` timeout), `code_benchmark_circuit_breaker_seconds=900`.
- **Seeds**: Groq does not expose fixed seeds on these endpoints; `3` runs/prompt record min–max spread.
- **Cost proxy**: `total_tokens * $0.20 / 1,000,000` USD (rough comparative estimate only).

### How to Reproduce

```powershell
python -m eval.smoke_test
python -m eval.benchmark_code --dataset both
```
