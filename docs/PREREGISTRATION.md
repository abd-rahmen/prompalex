# Prompalex Benchmark Pre-Registration

**Pre-registered at**: `2026-12-06` (committed prior to running Phase 1 and Phase 2 live evaluations).
**Rule**: Task lists, test cases, calibration cutoffs, preset rules, temperatures, and stopping thresholds below are locked and MUST NOT change after live results are observed. Any task showing zero or negative gain is reported verbatim.

---

## 1. Configured Models & Fixed Parameters

- **Executor (`EXECUTOR_MODEL`)**: `qwen/qwen3.8-27b` (`text temperature = 0.0`, `max_tokens = 240`; `code temperature = 0.2`, `code_executor_max_tokens = 950`, `runs_per_prompt = 3`)
- **Architect (`ARCHITECT_MODEL`)**: `openai/gpt-oss-120b` (`temperature = 0.2`)
- **Analyzer (`ANALYZER_MODEL`)**: `gemini-3.5-flash-lite` (`temperature = 0.1`)
- **Judge (`JUDGE_MODEL`)**: `gemini-3.5-flash-lite` (`temperature = 0.0`)
- **Loop limits**: `max_iterations = 3`, `plateau_patience = 2`, UI demo `circuit_breaker_seconds = 22.0`, Code benchmark `code_benchmark_circuit_breaker_seconds = 900.0`, `target_train_score = 90.0` (Text), `code_target_train_score = 95.0` (Code).
- **Overfitting rule**: flagged when `train_gain >= 10.0` and `holdout_gain < 0.5 * train_gain`.
- **Cost proxy formula (estimate only)**: `$0.20 / 1,000,000` total tokens across models (`total_tokens * 2e-7` USD), reported transparently as a proxy alongside exact token counts.

---

## 2. Locked Task & Prompt Lists

### Code Standard Set (`eval/code_tasks.json`, 8 tasks, 10 hand-written tests each)
1. `interval_merge` (`merge_intervals`)
2. `balanced_brackets` (`is_balanced`)
3. `parse_csv_line` (`parse_csv_line`)
4. `roman_numerals` (`roman_to_int`)
5. `flatten_nested_list` (`flatten_list`)
6. `top_k_frequent` (`top_k_frequent`)
7. `tunisian_phone` (`is_valid_tunisian_phone`)
8. `date_difference` (`days_between`)

### Code Hard Set (`eval/code_tasks_hard.json`, 8 tasks, 10 hand-written tests each)
1. `lru_cache` (`lru_cache_ops` + `class LRUCache`)
2. `expr_evaluator` (`eval_expr`)
3. `longest_palindrome` (`longest_palindrome`)
4. `topo_sort_cycle` (`topo_sort`)
5. `wrap_text_greedy` (`wrap_text`)
6. `compare_versions` (`compare_versions`)
7. `rle_decode` (`decode_rle`)
8. `matrix_spiral` (`spiral_order`)

### Text Benchmark Set (`eval/prompts.json`, 20 prompts: 14 EN + 6 AR/Tunisian AR)
- **English (14)**: `support_json_extract`, `ticket_triage_classify`, `py_email_validator`, `invoice_entities_json`, `moderation_json_judge`, `postgres_sql_gen`, `release_notes_concise`, `meeting_notes_json`, `job_posting_json`, `bug_severity_classify`, `intent_route_classify`, `rewrite_formal_email`, `summary_incident_35w`, `summary_paper_40w`.
- **Arabic & Tunisian Arabic Subset (6)**: `ar_support_reply`, `ar_invoice_json`, `ar_review_sentiment`, `tn_order_json`, `tn_complaint_classify`, `ar_summary_35w`.

---

## 3. Pre-Registered Calibration, Preset & Gate Criteria

- **Phase 1 (`GATE 1`)**: All `8/8` reference solutions in `eval/code_tasks.json` pass `10/10` (`100%`) in `run_code_in_sandbox()`, and `0/8` standard-set runs stop early due to `circuit_breaker` when using `code_benchmark_circuit_breaker_seconds = 900.0`.
- **Phase 2 Calibration Rule (`eval/code_tasks_hard.json`)**:
  - A task is classified as **hard** ONLY if the raw-request baseline passes **`< 70%`** of tests averaged over `3` runs (`mean_pass_rate < 0.70`).
  - Tasks with baseline `mean_pass_rate >= 70%` are labeled **`ceiling`** and excluded from aggregate gain claims over hard tasks, though ALL 8 tasks remain reported in the full table.
- **Phase 2 Evaluation Protocol**: `3` repeated runs each for baseline and Prompalex on fixed temperatures, reporting mean, min–max spread, tokens, wall time, cost proxy, paired per-item differences with spread (no statistical significance claimed), and Arabic subset metrics separately.
- **Phase 3 Preset Selection Rule**: Candidate UI demo presets qualify only when real runs satisfy:
  1. `baseline_train_score < 60.0`
  2. `best_train_score >= baseline_train_score + 20.0`
  3. `holdout_best >= holdout_baseline` (not lower than baseline)
  All evaluated candidates—accepted and rejected—must be recorded in `docs/PRESET_SELECTION.md`.
