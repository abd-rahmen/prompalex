# Senior Engineering Interview Q&A — Prompalex

25 technical questions and defensible answers grounded directly in Prompalex's verified implementation, benchmark artifacts, and failure modes.

---

## Architecture, Splits & Anti-Overfitting

### 1. How do you guarantee holdout test cases never leak into prompt rewrites or selection?
- **Answer**: `PrompalexPipeline.run` ([src/pipeline.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/pipeline.py)) evaluates `analysis.train_cases` on every iteration and only calls `build_train_failure_report(analysis, train_evaluations)` ([src/agents.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/agents.py#L109-L150)), which loops strictly over `analysis.train_cases`. Candidate acceptance compares `cand_train_score > best_train_score` only. Holdout runs **once** after the ratchet loop finishes, and `tests/test_pipeline.py::test_holdout_never_reaches_architect_and_never_influences_selection` fails if any holdout input, case ID, or score ever enters an Architect prompt or changes `best_prompt`.
- **Honest caveat**: Both `train_cases` and `holdout_cases` originate in the same `AnalyzerAgent.analyze()` call (`3+3` in Text, `6+6` in Code before filtering), so holdout guards against mutation memorization rather than true external distribution shift.

### 2. If holdout cases come from the same Analyzer call as train cases, why claim they prevent overfitting?
- **Answer**: They measure *prompt-level overfitting* to the training feedback signal — e.g., when `ArchitectAgent` over-specializes rules to passing `train_1..train_3` phrasing or drops generality. `compute_overfitting_warning()` ([src/pipeline.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/pipeline.py#L46-L51)) explicitly flags this when `train_gain >= 10.0` and `holdout_gain < 0.5 * train_gain` (which happened on `expr_evaluator` and `rle_decode` in Code Hard when train reached `100%` across runs while holdout didn't match train gains 1:1).
- **Mitigation**: For external evaluation, Prompalex pairs `Analyzer`-generated splits on user tasks with hand-written, pre-registered benchmarks (`eval/prompts.json`, `eval/code_tasks.json`, `eval/code_tasks_hard.json`, [docs/PREREGISTRATION.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/docs/PREREGISTRATION.md)).

### 3. Why accept a mutated prompt ONLY when `train_score > best_train_score` (strictly monotonic ratchet), and what is its failure mode?
- **Answer**: Without strict monotonicity, LLM prompt rewriters frequently fix one failing edge case while regressing JSON formatting or injection defense on another. Resetting subsequent mutations from `best_prompt` rather than the latest failing draft prevents destructive drift (`tests/test_pipeline.py::test_ratchet_keeps_baseline_when_all_mutations_are_worse`).
- **Trade-off / Failure mode**: With only `3` train cases in Text Mode (`4-6` in Code Mode) and stochastic model variance, a greedy ratchet behaves like noisy hill-climbing (`step size = 1` criterion worth `12` points out of `100`). A mutation that ties `best_train_score` while making wording cleaner is rejected (`tie -> keep old`), and a lucky noisy candidate on train can lock out later exploration until `plateau` stops the loop.

### 4. Why does Text Mode pass `0` prior prompt history or scores across iterations to `ArchitectAgent`?
- **Answer**: Passing long multi-iteration transcripts fills the `8,000` TPM Groq budget, increases latency, and anchors `openai/gpt-oss-120b` on previously failed edits. Instead, `ArchitectAgent.propose_mutation()` ([src/agents.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/agents.py#L153-L203)) sends only `<current_best_prompt>` and `<train_failure_report>` (`output_text[:280]`, failed deterministic checks, and failed criteria). That minimizes token burn and keeps each step Markovian around the current champion.

### 5. Explain the overfitting threshold (`train_gain >= 10` and `holdout_gain < 0.5 * train_gain`). Isn't `10` arbitrary?
- **Answer**: Yes, it is a heuristic (`overfitting_min_train_gain = 10.0`, `overfitting_holdout_ratio = 0.5` in [src/config.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/config.py)). Each of the 5 rubric items contributes `12` points (`60 / 5`) and each active deterministic check contributes up to `40 / k`. Requiring `train_gain >= 10` avoids false alarms from trivial single-digit jitter while flagging runs where train improves by at least ~1 rubric criterion (`>= 12` pts) yet less than half transfers to holdout.

---

## Models, Roles & Judges

### 6. Why separate Executor, Architect, Analyzer, and Judge across different providers and models?
- **Answer**: Prompt optimization fails silently when the prompt writer and grader share blind spots or self-preference bias ([README.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/README.md)). In Prompalex (`AppConfig.model_signature()` in [src/config.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/config.py#L157-L165)):
  - **Analyzer** & **Judge**: `gemini-3.5-flash-lite` (Google Gemini structured JSON output at `temp=0.1` / `0.0`).
  - **Architect** (writer): `openai/gpt-oss-120b` on Groq (`temp=0.2`).
  - **Executor** (target): `qwen/qwen3.8-27b` on Groq (`temp=0.0` Text, `temp=0.2` Code).
  Writer (`Architect`) and `Judge` never share a model family; if fallback causes overlap, `compute_independence_degraded()` ([src/pipeline.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/pipeline.py#L54-L60)) sets `independence_degraded=True` and surfaces a UI warning.

### 7. Why target `qwen/qwen3.8-27b` as the Executor instead of a frontier model?
- **Answer**: Prompt optimization has diminishing returns when the executor already scores `100%` on naive prompts (verified empirically in [results/benchmark_code.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/results/benchmark_code.md), where all 8 standard Code tasks hit `100.0%` baseline). Smaller/cheaper executors exhibit real schema violations, bilingual slips, and instruction-following gaps that explicit prompt constraints can fix. Originally configured `llama-3.1-8b-instant` was decommissioned on Groq (`404`) and `openai/gpt-oss-20b` emitted heavy hidden reasoning tokens triggering `429` throttling under `8,000` TPM, so [docs/DECISIONS.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/docs/DECISIONS.md#L12) standardized on `qwen/qwen3.8-27b` for English + Arabic support.

### 8. How does `HybridJudge` prevent hallucinated judge scores or broken-JSON "partial passes"?
- **Answer**: `HybridJudge.evaluate_batch()` ([src/judge.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/judge.py#L39-L222)) runs two layers:
  1. **Empty/Truncated Short-Circuit**: If `not output_text.strip()` or `is_truncated` (`finish_reason` `length` / `MAX_TOKENS`), `total_score = 0.0` immediately without spending a Gemini judge call.
  2. **Deterministic Python Checks (`40%` weight)**: `evaluate_deterministic()` ([src/validators.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/validators.py#L20-L100)) runs strict `json.loads(stripped)` *without* stripping markdown fences (Wait — why no fence stripping? See Question 9), checks `required_keys`, `max_words`, and case-insensitive `forbidden_substrings`.
  3. **Batched Rubric Judge (`60%` weight) + Verbatim Quote Audit**: One Gemini call scores all non-empty cases, re-mapped by `case_id` ("Right to reorder"), and marks `quote_verified = (not evidence_quote) or (evidence_quote in exec_item.output_text)`.

### 9. Why NOT strip markdown fences (` ```json ... ``` `) before calling `json.loads` in Text Mode?
- **Answer**: Downstream structured parsers (e.g., strict JSON webhooks or schema validators) reject ` ```json ` wrappers. Stripping fences inside `evaluate_deterministic()` would credit a broken prompt as valid JSON when it still failed strict JSON-only output (`docs/DECISIONS.md` entry `2026-12-05`). By failing deterministic JSON check on fences, `ArchitectAgent` learns to enforce raw JSON output explicitly.

### 10. What did your audit of cached judge `evidence_quote` strings actually find?
- **Answer**: Across `1,290` cached Text verdicts (`iterations` + `holdout_report` in `cache/runs/*.json`), an exact substring check found `3/1,290` non-verbatim quotes (`6a3a07ab` `iter_0`/`train_1`/`C1`, `7ee5eb1b` `best_cases`/`holdout_2`/`C5`, and `f6a4d89d` `iter_2`/`train_3`/`C1`), while a seeded 10-verdict sample (`random.Random(42)`) had `0/10` non-verbatim quotes. Critically, `HybridJudge.evaluate_batch()` had already detected all `3` automatically via `quote_verified=False` rather than hiding them (`src/judge.py#L179-L191`).

### 11. Why does `quote_verified` not automatically fail or zero out a criterion score?
- **Answer**: A minor quote formatting drift (like omitting a newline or shortening a long string with `...`) does not always mean the model's answer actually violated the criterion; zeroing the score would conflate judge citation formatting errors with executor failures. Exposing `quote_verified` in the schema, UI, and tests flags low-confidence judge rationales visibly for auditing without distorting train/holdout comparisons.

---

## Code Mode, Reference Validation & Security

### 12. How does Code Mode avoid testing generated code against hallucinated LLM tests?
- **Answer**: Three safeguards in [src/code_agents.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/code_agents.py) and [src/code_sandbox.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/code_sandbox.py):
  1. `CodeAnalyzerAgent` outputs **data only** (`CodeAnalyzerWirePayload` with `args_json` and `expected_json`, validated via `json.loads`), never executable assertion code (`validate_code_analyzer_payload` checks `6` train + `6` holdout).
  2. `ReferenceSolverAgent` (using the stronger `openai/gpt-oss-120b` from the spec only — never seeing `CodeAnalyzerAgent`'s test cases) writes a reference solution.
  3. `verify_cases_against_reference_code()` runs that reference in the sandbox against all 12 cases and **discards** any disagreeing or crashing case. If `< 4` train or `< 4` holdout survive, `CodePrompalexPipeline` stops cleanly and reports `"tests not reliable for this task"`.
- **Remaining risk**: If the raw user prompt itself is ambiguous and *both* `CodeAnalyzerAgent` and `ReferenceSolverAgent` independently adopt two different interpretations (false discards) or share the same wrong assumption (correlated error), validation either aborts cleanly or validates their shared assumption.

### 13. Why aren't `ast` filtering + `python -I` subprocess isolation a real security boundary?
- **Answer**: `scan_python_code()` ([src/code_sandbox.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/code_sandbox.py#L240-L399)) blocks `FORBIDDEN_MODULES` (`os`, `sys`, `subprocess`, `socket`, `builtins`, etc.), `FORBIDDEN_CALLS` (`eval`, `exec`, `__import__`), write `open()` modes, and dangerous dunder attributes (`__subclasses__`, `__globals__`), and `run_code_in_sandbox()` invokes `sys.executable -I` in a fresh temporary directory with `env={"PYTHONIOENCODING": "utf-8"}`, `stdin=DEVNULL`, `5.0s` timeout, and `32 KiB` output cap.
- **Why best-effort only**: Python object introspection gadgets (e.g., `().__class__.__bases__[0]` bypassing simple AST attribute names or deeply nested recursion/memory bombs before `5s`) run inside the host kernel and Python process space. Therefore [SECURITY.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/SECURITY.md), [README.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/README.md), and [app.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/app.py#L938-L946) all warn users to pass `--docker`, which runs `build_docker_command()` (`--network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m --memory 256m --cpus 1.0`).

### 14. Why does Code Mode score `70% tests + 20% hard checks + 10% efficiency` instead of pure pass@1?
- **Answer**: On small suites (`4-6` train tests), pure pass rate collapses structural bugs (multiple code blocks, syntax errors on truncation, forbidden imports, near-timeout infinite loops) into identical `0%` scores, giving `CodeArchitectAgent` weak signal. Separating `20%` AST hard checks (`scan_python_code`), `70%` functional test pass rate across `3` runs at `temperature=0.2` (`CodeExecutor.evaluate_prompt`), and `10%` clean non-timeout completion lets the ratchet prefer compiling, single-block code even before all edge tests pass.

### 15. Why run `3` samples at `temperature=0.2` in Code Mode instead of `1` greedy (`temp=0.0`) run?
- **Answer**: A single sample on an edge-case algorithm often flips between `0%` and `100%` depending on minor prompt wording, creating false gains (`0% -> 100%`) or false regressions (`100% -> 0%`). Averaging pass rates over `3` runs (`min–max` spread recorded per task) makes variance visible (e.g. `expr_evaluator` spread `0–100%` baseline vs `100–100%` optimized in [results/benchmark_code_hard.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/results/benchmark_code_hard.md)).

### 16. Why did Standard Code (`eval/code_tasks.json`) show `+0.0%` delta, and how did you handle the ceiling effect honestly?
- **Answer**: Once two genuine bugs were fixed (`code_executor_max_tokens=320 -> 950` stopping mid-docstring truncation, unclosed fence stripping in `extract_python_code`, and clarifying unstated tie-breaks/trimming rules in raw specs), `qwen/qwen3.8-27b` already solved all `8/8` standard tasks at `100.0%` baseline (`0.0%` gain). Instead of weakening prompts or changing thresholds, we pre-registered `eval/code_tasks_hard.json` (`8` harder tasks) with a `< 70%` baseline-train cutoff in [docs/PREREGISTRATION.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/docs/PREREGISTRATION.md): `6/8` solved at `100%` baseline were excluded as ceiling tasks, leaving `2/8` calibrated hard tasks (`expr_evaluator` `66.7% -> 100.0%`, `rle_decode` `60.0% -> 73.3%`, combined calibrated holdout `63.3% -> 86.7%`, `n=2`, explicitly flagged descriptive only).

---

## Media Mode & Verification Honesty

### 17. What does Media Mode actually verify vs NOT verify?
- **Answer**:
  - **Tier 1 (always on, Text + Video & Image)**: `evaluate_media_deterministic()` ([src/validators.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/validators.py#L247-L368)) scores `40%` prompt structure (subject, action, scene, lighting, camera, aspect ratio, video duration/shots, no forbidden words, no contradictions outside `Negative:` sections via `_split_positive_body`) + `60%` `MediaPromptJudge` on the **written prompt text itself**. Every Tier 1 result displays `"Prompt quality verified. Output quality NOT verified."`
  - **Video Mode**: Never calls a video model; always displays `"Video output is not generated or verified."`
  - **Image Mode Tier 2 (off by default)**: Optional toggle caps generation at `4` images (`2` baseline + `2` optimized) scored by `MediaVisionJudge` (`build_vision_criteria`). On free Gemini keys, image generation often returns `429 limit: 0`, which `src/llm.py` classifies immediately as non-retryable `QuotaLimitZeroError`.

### 18. Why ignore the `Negative:` section inside `detect_prompt_contradictions()`?
- **Answer**: A valid structured image prompt routinely says `"bright afternoon sunlight"` in `Lighting:` and `"dark night, neon shadows"` in `Negative:` to forbid unwanted themes. Early contradiction checks scanned the full prompt string and flagged valid prompts as contradicting `"daylight"` vs `"night"`. `_split_positive_body()` ([src/validators.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/validators.py#L223-L233)) strips lines after `Negative:` / `Negative elements:` before running `CONFLICT_PAIRS` (`docs/DECISIONS.md` entry `2026-12-05`).

---

## Reliability, Concurrency & Engineering Discipline

### 19. How does `MultiProviderLLMClient` avoid hammering Groq during HTTP 429 bursts?
- **Answer**: `AdaptiveConcurrencyGate` ([src/llm.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/llm.py)) starts at `max_concurrency=3` and calls `shrink_on_429()` on any `RateLimitError` / `429`, halving concurrent permits down to `1` for the rest of the client lifetime. `_backoff_delay()` honors server `Retry-After` / `"Please try again in Xs"` headers (capped at `65.0s`), and **latency is measured inside `async with self.gate.acquire():`** so backoff sleep never corrupts per-call inference latency telemetry.

### 20. Explain why latency-safe `22s` UI circuit breaking broke early benchmarks and how both budgets coexist now.
- **Answer**: In live Streamlit demos, waiting 150 seconds behind rate-limit retries ruins UX, so `AppConfig.circuit_breaker_seconds = 22.0` stops new iterations gracefully and scores `best_prompt` on holdout (`PrompalexPipeline.run` / `CodePrompalexPipeline.run`). Under `8,000` TPM batch benchmarks, however, hitting a single `429` cooldown easily exceeded `22s` and aborted tasks mid-run. Adding an explicit `circuit_breaker_seconds: float | None = None` override to `PrompalexPipeline.run()` lets `eval/benchmark.py` and `eval/benchmark_code.py` pass `code_benchmark_circuit_breaker_seconds = 900.0` (`docs/DECISIONS.md`) while keeping the interactive UI crisp at `22s` — plus our offline regression test `test_pipeline_run_circuit_breaker_override` caught and fixed a second hardcoded `self.config.circuit_breaker_seconds` check before candidate execution.

### 21. Why did `test_app_surfaces_missing_keys_empty_input_and_pipeline_errors_cleanly` catch a subtle `.env` vs `monkeypatch.delenv` pitfall?
- **Answer**: `load_config()` ([src/config.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/config.py#L177-L206)) calls `load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)`. On a developer machine with real keys in `.env`, `monkeypatch.delenv("GROQ_API_KEY")` leaves the env var unset, prompting `load_dotenv` to silently inject `.env`'s real key during `AppTest`! Setting `monkeypatch.setenv("GROQ_API_KEY", "")` keeps the key defined in `os.environ` (`override=False` leaves it untouched) while `_clean_env()` normalizes `""` to `None`, making missing-key UI tests deterministic on machines both with and without `.env`.

### 22. How does crash-safe resume work across Streamlit and benchmarks?
- **Answer**: Two separate checkpoint layers in [src/cache.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/cache.py) and `eval/`:
  1. `DiskCache.save_checkpoint()` writes `RunCheckpoint` / `CodeRunCheckpoint` / `MediaRunCheckpoint` atomically after every iteration using `_atomic_write_text()` (`*.tmp` + `os.replace()`). On restart, `find_incomplete_checkpoint()` resumes completed iterations from disk without repeating them.
  2. `compute_cache_key()` hashes `mode + raw_prompt.strip() + config.model_signature() (incl. image_model) + config_version` so model switches never serve stale cached runs. Benchmarks save per-item JSON progress (`cache/benchmark_text_progress.json`, `cache/benchmark_code_progress.json`) and invalidate cached Text rows if `stopped_early=True` or `"circuit_breaker"` appears on `--resume`.

### 23. What security checks enforce prompt-injection safety and secret hygiene?
- **Answer**:
  - **Prompt injection boundary**: `AnalyzerAgent`, `MediaAnalyzerAgent`, `HybridJudge`, and `CodeAnalyzerAgent` wrap untrusted user inputs and executor outputs inside explicit `<raw_prompt>...</raw_prompt>` / `<cases_json>...</cases_json>` XML data tags with explicit system-level "UNTRUSTED DATA" instructions (`tests/test_failure_modes.py::test_arabic_and_prompt_injection_inputs_handled_cleanly`).
  - **Secret hygiene**: `.env` is ignored in `.gitignore` (`git ls-files .env` empty), `build_export_bundle()` ([src/export.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/src/export.py#L28-L43)) exports only prompts, schemas, model IDs, and scores (no API keys or env), and `tests/test_security_secrets.py` + `git grep` scan the working tree and all commits for `AIza`, `gsk_`, `sk-`, and non-placeholder `api_key=` literals.

### 24. What does Streamlit UI threading (`_run_with_live_trace`) solve that naive `asyncio.run` in `app.py` does not?
- **Answer**: Running an async loop directly in Streamlit blocks script rendering until all LLM iterations finish. `_run_with_live_trace()` ([app.py](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/app.py)) executes the pipeline in a daemon thread pushing `TraceEvent` objects onto a `queue.Queue`, while the main Streamlit thread polls every loop tick to update elapsed timer, live score, model name, token counts, and `st.status(...)` without dropping worker exceptions (`worker_error` re-raised cleanly into `st.error`).

### 25. If you had two more weeks on Prompalex, what are the highest-leverage improvements backed by current evidence?
- **Answer**:
  1. **External non-Analyzer holdout sets**: Replace single-Analyzer synthetic holdouts with human-curated or cross-model-generated holdout suites so train and holdout failure modes are genuinely independent.
  2. **Larger non-ceiling benchmarks**: With the 20-prompt Text/Arabic benchmark complete in [results/benchmark_text.md](file:///c:/Users/alex/Desktop/Alex%20Project/prompalex/results/benchmark_text.md), expand calibrated Code Hard tasks (`< 70%` baseline) beyond `n=2` (`expr_evaluator`, `rle_decode`) and add confidence intervals over larger multi-domain sets rather than tiny-`n` descriptive spreads.
  3. **Multi-language & property-based Code Mode**: Extend `CodeAnalyzerAgent` / `scan_python_code` beyond single-file Python functions and add randomized Hypothesis-style invariant generators rather than only 12 discrete JSON test cases.
