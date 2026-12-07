# Post-Hoc Analysis: Prompalex Text Mode Benchmark (20 Prompts)

> **Post-hoc analysis** generated on `2026-12-07 19:18 UTC`. Main benchmark results in [results/benchmark_text.md](benchmark_text.md), pre-registered criteria, and scoring code were **not** modified.

## 1. Truncation Audit (`executor_max_tokens=240`, Stored Outputs Only)

Counts of cases truncated by token limit (`finish_reason == "length"` or `is_empty_or_truncated`) across stored benchmark outputs at `max_tokens=240`. Columns cover both the `60` stored benchmark checkpoints (`runs 1–3`, train split: `9` baseline + `9` best-iteration cases per prompt) and the `20` Run-1 full snapshots in `cache/runs/` (`train + holdout`: `6` baseline + `6` optimized cases per prompt). Note: runs 2 and 3 holdout case outputs were not individually persisted by `eval/benchmark.py` (`save_run_cache=(r_i == 1)`).

| ID | Train Base Trunc (`3 runs`, /9) | Train Opt Trunc (`3 runs`, /9) | Run-1 Cache Base Trunc (Train+Hold, /6) | Run-1 Cache Opt Trunc (Train+Hold, /6) | Stored Truncated Cases Scoring `0` (Base / Opt) |
| --- | ---: | ---: | ---: | ---: | :---: |
| `support_json_extract` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `ticket_triage_classify` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `ar_support_reply` | 3 | 0 | 1+0 | 0+0 | 3 / 0 |
| `py_email_validator` | 3 | 0 | 1+0 | 0+0 | 3 / 0 |
| `invoice_entities_json` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `moderation_json_judge` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `postgres_sql_gen` | 0 | 0 | 0+1 | 0+1 | 1 / 1 |
| `release_notes_concise` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `ar_invoice_json` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `ar_review_sentiment` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `meeting_notes_json` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `job_posting_json` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `bug_severity_classify` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `intent_route_classify` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `rewrite_formal_email` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `summary_incident_35w` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `summary_paper_40w` | 3 | 0 | 1+0 | 0+0 | 3 / 0 |
| `tn_order_json` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `tn_complaint_classify` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| `ar_summary_35w` | 0 | 0 | 0+0 | 0+0 | 0 / 0 |
| **Total (20 prompts)** | **9/180** | **0/180** | **4/120** | **1/120** | **10 / 1** |

- Every truncated output (`finish_reason == "length"`) triggered `HybridJudge`'s short-circuit and received **`0.0` total score** (100% correlation: `9/9` baseline 3-run train cases across `ar_support_reply`, `py_email_validator`, and `summary_paper_40w`, plus `1/20` Run-1 holdout baseline & optimized cases on `postgres_sql_gen`).

## 2. Judge Consistency Audit (Stored Verdicts Only)

- **Non-skipped verdicts scanned (60 benchmark checkpoints + 20 Run-1 holdout caches)**: `2,395`
- **Contradicted verdicts (`passed=False` while `failure_reason` states it passes)**: `4`
- **Reverse contradictions (`passed=True` with non-empty `failure_reason`)**: `0`
- _(Wider scan note: scanning all `7,060` non-skipped verdicts in `cache/` and `history/` including pre-benchmark snapshots found `1` additional older-model contradiction on `ticket_triage_classify` [`85b847b8`, `iter_0`, `train_3`, `C1`] and `0` reverse contradictions.)_

| Prompt | Run / Snapshot | Split / Iter | Case | Criterion | Recorded `passed` | Judge Reason Excerpt |
| --- | --- | --- | --- | :---: | :---: | --- |
| `rewrite_formal_email` | `run_2 (bf13f523)` | `train_iter_0` | `train_1` | `C2` | `False` | The word count is 39 words, which is under 55 words? Wait, let's recount. 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40. Wait, 40 words. Under 55? Yes, 40 < 55. Ah, let me re-evaluate train_1 word count. 39 words. It actually passes C2. |
| `summary_incident_35w` | `run_1_cache (4e0b8da7)` | `holdout_baseline` | `holdout_2` | `C1` | `False` | Missing required keys or containing incorrect keys (root_cause, impact, next_step are present, wait, let me check the model output: root_cause, impact, next_step are actually present. Let's re-verify C1: keys are root_cause, impact, next_step. It passed C1). |
| `summary_paper_40w` | `run_3 (f27192bc)` | `train_iter_0` | `train_1` | `C3` | `False` | The output contains 30 words, which is under the 40-word limit. |
| `summary_paper_40w` | `run_1_cache (aad562bc)` | `holdout_baseline` | `holdout_1` | `C3` | `False` | The summary contains 26 words, which is under 40 words, wait, let's count: 26 words. Actually it passes C3. Let me correct: passed=true. |

## 3. Truncation Sensitivity Run (`executor_max_tokens=600` vs `240`, Holdout, Partial: 6/20 Complete)

Post-hoc re-evaluation of the stored baseline prompts (`raw_prompt`) and the exact stored optimized prompts (`best_prompt` from each benchmark run) on the **same holdout cases** with `executor_max_tokens=600`, `executor_temp=0.0`, and `judge_temp=0.0`.

> **Partial Run Notice**: Stopped cleanly after `6/20` full prompts (`3` runs each) and `1/20` partial prompt (`postgres_sql_gen`, `2/3` runs) because Gemini judge `gemini-3.5-flash-lite` exhausted its `500` RPD free-tier quota (`429 RESOURCE_EXHAUSTED`, latest check `2026-12-07 19:17 UTC`: retry in `12h42m19s`). Remaining prompts are pending quota reset; aggregate numbers below cover only the `6` fully completed 3-run prompts.

### Aggregate Holdout Comparison — Completed Subset (`6/20` Prompts × 3 Runs)

| Metric | `max_tokens=240` (Main) | `max_tokens=600` (Post-Hoc) | Shift (`600 - 240`) |
| --- | ---: | ---: | ---: |
| Mean Baseline Holdout Score | 72.89 | 73.11 | +0.22 |
| Mean Optimized Holdout Score | 95.56 | 95.56 | +0.00 |
| Mean Holdout Gain | +22.67 | +22.45 | -0.22 (99.0% remains) |

On the `6` completed prompts (`18` runs), **99.0% of the holdout gain remains** when raising `executor_max_tokens` from `240` to `600` (`+22.45` vs `+22.67` points).

### Per-Prompt Holdout Comparison (`240` vs `600`)

| ID | Lang | `240` Base | `240` Opt | `240` Gain | `600` Base | `600` Opt | `600` Gain | Gain Shift (`600-240`) | Trunc @600 (B / O) | Runs @600 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `support_json_extract` | en | 38.67 | 100.00 | +61.33 | 40.00 | 100.00 | +60.00 | -1.33 | 0 / 0 | 3/3 |
| `ticket_triage_classify` | en | 78.67 | 78.67 | +0.00 | 78.67 | 78.67 | +0.00 | +0.00 | 0 / 0 | 3/3 |
| `ar_support_reply` | ar | 96.00 | 98.67 | +2.67 | 96.00 | 98.67 | +2.67 | +0.00 | 0 / 0 | 3/3 |
| `py_email_validator` | en | 100.00 | 96.00 | -4.00 | 100.00 | 96.00 | -4.00 | +0.00 | 0 / 0 | 3/3 |
| `invoice_entities_json` | en | 60.00 | 100.00 | +40.00 | 60.00 | 100.00 | +40.00 | +0.00 | 0 / 0 | 3/3 |
| `moderation_json_judge` | en | 64.00 | 100.00 | +36.00 | 64.00 | 100.00 | +36.00 | +0.00 | 0 / 0 | 3/3 |
| `postgres_sql_gen` | en | 36.44 | 58.67 | +22.23 | 31.33 | 52.00 | +20.67 | -1.56 | 0 / 0 | 2/3 |
| `release_notes_concise` | en | 93.33 | 96.00 | +2.67 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `ar_invoice_json` | ar | 52.00 | 100.00 | +48.00 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `ar_review_sentiment` | ar | 89.33 | 92.00 | +2.67 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `meeting_notes_json` | en | 55.56 | 77.78 | +22.22 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `job_posting_json` | en | 65.33 | 100.00 | +34.67 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `bug_severity_classify` | en | 85.33 | 85.33 | +0.00 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `intent_route_classify` | en | 60.00 | 98.67 | +38.67 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `rewrite_formal_email` | en | 65.34 | 65.34 | +0.00 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `summary_incident_35w` | en | 70.23 | 91.56 | +21.33 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `summary_paper_40w` | en | 82.67 | 97.33 | +14.66 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `tn_order_json` | ar | 74.67 | 91.56 | +16.89 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `tn_complaint_classify` | ar | 70.67 | 100.00 | +29.33 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |
| `ar_summary_35w` | ar | 89.33 | 90.22 | +0.89 | — | — | — | — | — | 0/3 (Gemini 500 RPD) |

## 4. Criterion Types Across the 20 Prompts (`100` Rubric Criteria)

- **Total rubric criteria**: `100` (`5` per prompt × `20` prompts)
- **Countable / machine-checkable criteria**: `49` (`49%`), comprising:
  - `36` core countable checks (`word count`, `bullets`, `forbidden strings/backticks`, `valid JSON`, `key names`)
  - `13` strict format/schema/bound checks (`raw JSON only with no filler/markdown`, `exact finite enum`, `JSON field type/numeric range`, `single sentence/paragraph`, `exact single-word label`)
- **Judgment-based criteria**: `51` (`51%`) requiring semantic extraction/classification accuracy, tone, SQL/code correctness, or safety judgment.

| ID | Countable | Judgment-Based | Countable Criteria Detail |
| --- | ---: | ---: | --- |
| `support_json_extract` | 1 (1+0) | 4 | C1 (valid JSON + required key names) |
| `ticket_triage_classify` | 1 (1+0) | 4 | C2 (word count (< 20 words)) |
| `ar_support_reply` | 1 (1+0) | 4 | C5 (word count (<= 50 words)) |
| `py_email_validator` | 0 (0+0) | 5 | — |
| `invoice_entities_json` | 1 (1+0) | 4 | C1 (valid JSON) |
| `moderation_json_judge` | 3 (2+1) | 2 | C1 (valid JSON); C2 (key names (status, explanation)); C3 [exact string enum (safe or unsafe)] |
| `postgres_sql_gen` | 1 (1+0) | 4 | C3 (forbidden strings (backticks/markdown)) |
| `release_notes_concise` | 3 (3+0) | 2 | C1 (bulleted list format); C2 (word count (<= 60 words)); C3 (forbidden buzzwords) |
| `ar_invoice_json` | 5 (4+1) | 0 | C1 (valid JSON); C2 (key name (customer_name)); C3 (key name (invoice_number)); C4 (key name (total_amount)); C5 [raw JSON only (no extra text outside JSON)] |
| `ar_review_sentiment` | 1 (0+1) | 4 | C3 [sentence count (exactly 1 sentence)] |
| `meeting_notes_json` | 5 (4+1) | 0 | C1 (valid JSON); C2 (key name (action_items) + list[str] type); C3 (key name (owner)); C4 (key name (deadline)); C5 [raw JSON only (no text/markdown outside JSON)] |
| `job_posting_json` | 4 (2+2) | 1 | C1 (valid JSON); C2 (key names (role, location, salary_range, remote)); C3 [strict boolean JSON type (remote)]; C5 [exact key set + no markdown outside JSON] |
| `bug_severity_classify` | 3 (1+2) | 2 | C1 [single exact enum label from 4 values]; C2 [no extra text/punctuation beyond label]; C4 (word count (<= 2 words)) |
| `intent_route_classify` | 4 (1+3) | 1 | C1 (valid JSON + key names (label, confidence)); C2 [exact string enum for label]; C3 [numeric type & range [0, 1]]; C5 [raw JSON only (no filler outside JSON)] |
| `rewrite_formal_email` | 4 (4+0) | 1 | C2 (word count (< 55 words)); C3 (forbidden character (!)); C4 (forbidden word (sorry/variants)); C5 (forbidden string (ASAP)) |
| `summary_incident_35w` | 2 (2+0) | 3 | C1 (valid JSON + key names); C2 (word count (<= 35 words)) |
| `summary_paper_40w` | 3 (2+1) | 2 | C3 (word count (<= 40 words)); C4 [paragraph count (single paragraph)]; C5 (no bullets or lists) |
| `tn_order_json` | 2 (2+0) | 3 | C1 (valid JSON only (no markdown/extra text)); C2 (key names (name, phone, city)) |
| `tn_complaint_classify` | 3 (2+1) | 2 | C1 (valid JSON); C2 (key names (label, reason)); C3 [exact French enum label] |
| `ar_summary_35w` | 2 (2+0) | 3 | C2 (word count (<= 35 words)); C4 (no bullet points) |

_Reproducibility note: post-hoc sensitivity uses executor=`qwen/qwen3.8-27b` (`max_tokens=600`, `temp=0.0`), judge=`gemini-3.5-flash-lite` (`temp=0.0`), on stored `best_prompt`s and holdout cases from `2026-12-06`/`2026-12-07`._
