# Limitations
 
This page holds the detail behind the short limitations list in the [README](../README.md).
 
## Sample sizes
 
User runs evaluate 3 to 6 cases per split. The pre-registered benchmark sets contain 20 text prompts and 8 code tasks per set, with 2 calibrated hard tasks in the hard set. Tier 2 image verification caps at 4 generated images.
 
## LLM judge bias
 
Automated text, prompt and vision rubric scores reflect model judgment biases and stylistic preferences. They are not deterministic ground truth. Hard checks (JSON, keys, word counts, AST) are weighted separately for that reason.
 
## Variation between runs
 
Outputs and pass rates shift across model checkpoints, API rate limits and sampling. Code mode samples at `temperature > 0`, and image generation is non-deterministic.
 
## Single-Analyzer holdout
 
On user prompts, train and holdout cases come from the same Analyzer call. The holdout measures prompt overfitting to the examples, and it says nothing about an independent external distribution.
 
## Rubric fairness
 
The Analyzer converts each raw prompt into deterministic constraints and 5 rubric criteria (`C1` to `C5`), so baseline scores can reflect unstated conventions as well as genuine misses.
 
A 6-prompt spot check of run 1 covered `support_json_extract`, `ar_invoice_json`, `intent_route_classify`, `summary_paper_40w`, `rewrite_formal_email` and `py_email_validator`. That is 30 criteria in total, and 26 of them failed at least once at baseline across train and holdout.
 
- 4 failed criteria imposed requirements the raw prompt never stated. `C2` to `C4` of `ar_invoice_json` invented English keys from an Arabic prompt and directly caused all 6 baseline case failures. `C3` of `intent_route_classify` invented a 0 to 1 bound for `confidence`.
- 2 more enforced unstated formatting strictness. `C1` of `support_json_extract` required exact `snake_case` keys and deterministically rejected Markdown `json` code fences on 4 cases. `C5` of `intent_route_classify` forbade extra text.
- The other 3 prompts tested stated requirements. `summary_paper_40w` (`holdout_1`, `C3`) also showed 1 self-contradictory judge false negative.
 
## How to read the gains
 
Post-hoc audits ([results/benchmark_text_posthoc.md](../results/benchmark_text_posthoc.md)) show that the `+19.51` mean text holdout gain (`71.38 -> 90.89`) reflects task-specific compliance more than general prose improvement.
 
Truncation. At `executor_max_tokens=240`, 10 stored baseline cases were truncated (`finish_reason=length`) and scored `0`: 9 of 180 3-run train cases across `ar_support_reply`, `py_email_validator` and `summary_paper_40w`, plus 1 of 60 run-1 holdout cases on `postgres_sql_gen`. One optimized case was truncated, the same run-1 holdout case on `postgres_sql_gen`.
 
Sensitivity rerun. A partial rerun at `max_tokens=600` covered 6 of 20 complete 3-run prompts plus 2 of 3 runs of `postgres_sql_gen`, before `gemini-3.5-flash-lite` hit its 500 RPD limit. It saw 0 truncations across all 20 completed runs. On the 6 complete prompts, 99.0% of the gain remained (`+22.45` at 600 tokens against `+22.67` at 240). `postgres_sql_gen` no longer truncated: `31.33 -> 52.00` at 600 against `36.44 -> 58.67` at 240, over 2 of 3 runs.
 
Judge consistency. 4 of 2,395 stored benchmark judge verdicts (0.17%, all at baseline, none in the reverse direction) contradicted their own reason text.
 
Rubric composition. 49 of 100 rubric criteria check countable properties: 36 core checks (word count, bullets, forbidden strings, valid JSON, key names) plus 13 strict schema, enum, type and bound rules. The other 51 are judgment-based. In the 6-prompt spot check, 4 of 26 failed baseline criteria imposed unstated rules and 2 of 26 imposed unstated formatting strictness.
 
Taken together, the measured gains come from making implicit schema and formatting expectations explicit, handling adversarial inputs, and keeping outputs concise under token limits.
 
## Python only
 
Code mode validates and runs single-file Python functions. Multi-file repositories and other languages are not supported.
 
## Sandbox
 
Code mode requires Docker (`--network none`, read-only work files, resource limits) for execution. Docker is not a complete security boundary. See [SECURITY.md](../SECURITY.md).
 
