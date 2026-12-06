# Prompalex Glossary

- **Analyzer**: LLM step (Gemini) that converts a raw prompt into structured rules, deterministic checks, 5 binary criteria, and `train`/`holdout` test cases while treating the raw prompt strictly as untrusted data inside tags.
- **Architect**: LLM step (Groq larger model) that receives only failing `train` cases (never holdouts) and rewrites the prompt to address those failures.
- **Executor**: Target fast model (Groq) being evaluated on test cases; in Code Mode it runs `3` times per prompt at `temperature=0.2`.
- **Hybrid Judge**: Scoring step combining deterministic Python checks (`40%` Text/Media Tier 1; `20%` Code AST) with LLM rubric criteria (`60%` Gemini) or executed Python unit tests (`70%` tests + `10%` time-limit check).
- **Ratchet**: Optimization rule that promotes a new prompt ONLY when its `train` score strictly beats `best_train_score`; worse or tied edits are discarded.
- **Train Split**: Cases used during optimization iterations to diagnose failures and decide whether to keep a candidate prompt.
- **Holdout Split**: Hidden cases never shown to the Architect and evaluated only once at the end to check generalization.
- **Overfitting Warning**: Triggered when `train_gain >= 10.0` points while `holdout_gain < 0.5 * train_gain`.
- **Independence Degraded**: Flag set to `True` when model fallbacks cause the prompt writer (Architect) and scorer (Judge) to use the same model ID.
- **Reference Solver**: Independent LLM step (`ReferenceSolverAgent`) in Code Mode that writes a solution strictly from the task spec to cross-check generated tests before optimization begins; stops with `"tests not reliable for this task"` if too many tests disagree.
- **Ceiling Effect**: Tasks where the baseline model already scores high (`>= 70%` pre-registered threshold in Code Hard calibration), leaving little or no room to measure gain.
- **Spread**: `min–max` range across repeated runs (`3` runs at non-zero temperature or independent optimization runs), showing run-to-run variance.
- **Circuit Breaker**: Wall-clock timeout that stops optimization early and returns the best prompt found so far (`22s` for interactive UI responsiveness; `900s` for multi-run offline benchmarks).
- **Cost Proxy**: Rough USD estimate calculated directly from token counts (`total_tokens * $0.20 / 1M`) reported solely as a comparative scale indicator alongside exact token counts.
- **Pre-registration**: Committing task lists, thresholds, and success rules in `docs/PREREGISTRATION.md` before executing the benchmark.
