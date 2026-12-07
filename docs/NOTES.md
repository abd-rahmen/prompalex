# Prompalex Engineering Notes (Plain-Language Guide)

Plain-English walkthrough of how each milestone works so anyone can explain or defend the design in an interview.

## Setup & Pre-Registration
- **Why pre-register before running benchmarks?** Writing the exact tasks, pass/fail thresholds (`< 70%` for hard tasks, `< 60` baseline / `+20` gain for UI presets), and models into `docs/PREREGISTRATION.md` before seeing numbers prevents cherry-picking tasks that happened to score well afterward.
- **Why keep separate train and holdout splits?** If an optimizer keeps trying rewrites until the training examples score 100%, it can memorize those examples instead of solving the real task. Keeping 3–6 holdout cases hidden until the very end catches memorization (overfitting).

## Phase 1: Code Benchmark Diagnosis
- **Why did `parse_csv_line` and `tunisian_phone` score `0.0%` at first?** Every hand-written reference solution already passed `10/10` tests (`100%`). Two real system bugs caused the baseline failures:
  1. `code_executor_max_tokens=320` cut off the model mid-docstring, leaving an unclosed ```` ```python ```` line that caused `SyntaxError at line 1`.
  2. Several raw prompts omitted rules the tests expected (e.g., whitespace trimming on `roman_numerals`, exact prefixes `{2,3,4,5,7,9}` on `tunisian_phone`), and the interactive `22s` UI timeout cut benchmarks short during API backoff.
- **Fix**: Increased Code output tokens (`950`), stripped unclosed fences on truncation, clarified raw prompts to state every tested rule fairly, and separated `code_benchmark_circuit_breaker_seconds = 900.0` from the `22s` interactive demo breaker.
- **Why Text benchmarks also need the `900s` timeout**: Repeating a 3-iteration optimization with real API rate-limit backoff takes longer than `22s`. Passing `circuit_breaker_seconds=900.0` inside `eval/benchmark.py` prevents offline batch runs from stopping prematurely on transient HTTP `429` waits while keeping the interactive Streamlit demo responsive at `22s`.

## Phase 5: Benchmark Stability & Evidence Audit
- **Multi-run spread**:
  - Text Mode (20 prompts × 3 runs, `executor_temp=0.0`, [results/benchmark_text.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/results/benchmark_text.md)): mean holdout moved from `71.38` to `90.89` (`+19.51`), with paired prompt holdout diffs spanning `-4.0` (`py_email_validator`) to `+61.3` (`support_json_extract`) and intra-prompt spread visible even at `temp=0.0` (e.g., `postgres_sql_gen` `42.7–70.7`, `tn_order_json` `74.7–100.0`, `ar_summary_35w` `81.3–100.0`). `7/20` prompts triggered overfitting warnings on at least one run, and `4/20` (`ticket_triage_classify`, `py_email_validator`, `bug_severity_classify`, `rewrite_formal_email`) did not gain on holdout.
  - Code Mode (`code_executor_temperature=0.2` × 3 runs, [results/benchmark_code_hard.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/results/benchmark_code_hard.md)): calibrated hard subset (`n=2`) variance was wide on baseline (`expr_evaluator` `0–100%` pass rate; `rle_decode` `60–60%`), shifting to `100–100%` and `60–100%` after optimization; 6/8 tasks hit the `100%` baseline ceiling.
  - Sensitivity (`max_tokens=600`, [results/benchmark_text_posthoc.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/results/benchmark_text_posthoc.md)): partial rerun (`6/20` complete + `postgres_sql_gen` `2/3` before Gemini `500` RPD cap) left `99.0%` of the gain intact on those `6` prompts (`+22.45` vs `+22.67`) while eliminating all `240`-token truncations.
- **Judge evidence audit (10-verdict random sample + corpus check)**: Across `1,200` cached non-skipped verdicts in the 20 benchmark `cache/runs/*.json` files, `2/1,200` quotes failed exact verbatim matching (`quote_verified=False`), and a seeded 10-verdict sample (`random.Random(42)`) found `0/10` non-verbatim quotes. Separate consistency scanning across `2,395` stored benchmark verdicts found `4` contradicted baseline verdicts (`0.17%`) where `failure_reason` noted a pass while recording `passed=False` (`0` reverse).
- **Secret scan**: Workspace scan (`tests/test_security_secrets.py`) and full git-history scan (`git rev-list --all`, 15 commits) found `0` exposed keys outside placeholder/regex definitions.
