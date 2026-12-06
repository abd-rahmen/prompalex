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
