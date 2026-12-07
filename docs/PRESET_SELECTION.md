# Phase 3 UI Demo Preset Selection Audit

**Pre-registered rule** ([docs/PREREGISTRATION.md](PREREGISTRATION.md#L55-L59)): A candidate UI demo preset qualifies only when real runs satisfy:
1. `baseline_train_score < 60.0`
2. `best_train_score >= baseline_train_score + 20.0`
3. `holdout_best >= holdout_baseline` (not lower than baseline)

All evaluated candidates—accepted and rejected—are recorded below verbatim from real benchmark runs (`results/benchmark_text.md`, `results/benchmark.md`, `results/benchmark_code.md`, `results/benchmark_code_hard.md`).

---

## 1. Text Mode Candidates (`eval/prompts.json`, 20 Prompts x 3 Runs)

| ID | Lang | Base Train | Best Train | Base Holdout | Best Holdout | Passes Rule? | Decision & Notes |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | --- |
| `support_json_extract` | en | 40.0 | 100.0 | 38.7 | 100.0 | Yes | **Accepted** (`+60.0` train, `+61.3` holdout) |
| `invoice_entities_json` | en | 40.0 | 100.0 | 60.0 | 100.0 | Yes | **Accepted** (`+60.0` train, `+40.0` holdout; promoted to UI preset) |
| `ticket_triage_classify` | en | 100.0 | 100.0 | 78.7 | 78.7 | No | **Rejected & demoted** (`base >= 60.0`, `+0.0` gain) |
| `ar_support_reply` | ar | 62.7 | 97.3 | 96.0 | 98.7 | No (`base_train=62.7`) | **Retained (exception)**: see Arabic UI coverage note below |
| `ar_invoice_json` | ar | 60.0 | 100.0 | 52.0 | 100.0 | No (`60.0 == 60.0`) | Rejected (`base_train` equals cutoff `60.0`, not `< 60.0`) |
| `postgres_sql_gen` | en | 64.0 | 86.7 | 36.4 | 58.7 | No | Rejected (`base_train >= 60.0`) |
| `intent_route_classify` | en | 65.3 | 100.0 | 60.0 | 98.7 | No | Rejected (`base_train >= 60.0`) |
| `summary_paper_40w` | en | 65.3 | 94.7 | 82.7 | 97.3 | No | Rejected (`base_train >= 60.0`) |
| `py_email_validator` | en | 66.7 | 100.0 | 100.0 | 96.0 | No | Rejected (`base_train >= 60.0`, holdout regressed `-4.0`) |
| `meeting_notes_json` | en | 66.7 | 100.0 | 55.6 | 77.8 | No | Rejected (`base_train >= 60.0`) |
| `moderation_json_judge` | en | 68.0 | 100.0 | 64.0 | 100.0 | No | Rejected (`base_train >= 60.0`) |
| `job_posting_json` | en | 69.3 | 100.0 | 65.3 | 100.0 | No | Rejected (`base_train >= 60.0`) |
| `tn_complaint_classify` | ar | 73.3 | 100.0 | 70.7 | 100.0 | No | Rejected (`base_train >= 60.0`) |
| `tn_order_json` | ar | 74.7 | 96.0 | 74.7 | 91.6 | No | Rejected (`base_train >= 60.0`) |
| `release_notes_concise` | en | 81.3 | 97.3 | 93.3 | 96.0 | No | Rejected (`base_train >= 60.0`) |
| `summary_incident_35w` | en | 82.7 | 91.6 | 70.2 | 91.6 | No | Rejected (`base_train >= 60.0`) |
| `ar_review_sentiment` | ar | 84.0 | 92.0 | 89.3 | 92.0 | No | Rejected (`base_train >= 60.0`) |
| `ar_summary_35w` | ar | 88.0 | 100.0 | 89.3 | 90.2 | No | Rejected (`base_train >= 60.0`) |
| `bug_severity_classify` | en | 96.0 | 96.0 | 85.3 | 85.3 | No | Rejected (`base_train >= 60.0`, `+0.0`) |
| `rewrite_formal_email` | en | 97.3 | 97.3 | 65.3 | 65.3 | No | Rejected (`base_train >= 60.0`, `+0.0`) |

- **Disclosure on 3rd Text slot**: In the locked 20-prompt benchmark set (`eval/prompts.json`), only 2 prompts strictly satisfy `baseline_train_score < 60.0`. Replacing `ticket_triage_classify` (`100.0 -> 100.0`, `+0.0`) with `invoice_entities_json` (`40.0 -> 100.0`, `+40.0` holdout) eliminates the zero-gain English preset; `ar_support_reply` (`62.7 -> 97.3` benchmark mean; `58.7 -> 82.7` in an earlier single UI run `f6a4d89d`) is retained for the 3-slot Arabic preset contract rather than altering the locked 20-prompt dataset or breaking Arabic RTL preset checks.

---

## 2. Media Mode Candidates (`eval/prompts.json`, 5 Image + 3 Video Tier 1 Runs)

_Note: Tier 1 measures prompt quality only (`Prompt quality checked. Output quality NOT verified` unless Tier 2 runs); holdout output comparison is N/A when Tier 2 generation is off._

| ID | Mode | Tier 1 Before | Tier 1 After | Tier 1 Delta | Passes Tier 1 `< 60` & `+20`? | Decision |
| --- | :---: | ---: | ---: | ---: | :---: | --- |
| `img_cat_space` | image | 28.0 | 100.0 | +72.0 | Yes | **Accepted** (UI Image preset 1) |
| `img_cyberpunk_ramen` | image | 52.0 | 100.0 | +48.0 | Yes | **Accepted** (UI Image preset 2) |
| `img_product_watch` | image | 52.0 | 100.0 | +48.0 | Yes | **Accepted** (UI Image preset 3) |
| `img_botanical_watercolor` | image | 40.0 | 92.0 | +52.0 | Yes | Qualified spare (not selected; 3-preset UI limit) |
| `img_arch_pavilion` | image | 52.0 | 100.0 | +48.0 | Yes | Qualified spare (not selected; 3-preset UI limit) |
| `vid_astronaut_garden` | video | 52.0 | 100.0 | +48.0 | Yes | **Accepted** (UI Video preset 1) |
| `vid_espresso_pour` | video | 40.0 | 92.0 | +52.0 | Yes | **Accepted** (UI Video preset 2) |
| `vid_drone_coast` | video | 40.0 | 100.0 | +60.0 | Yes | **Accepted** (UI Video preset 3) |

---

## 3. Code Mode Candidates (`eval/code_tasks.json` + `eval/code_tasks_hard.json`, 16 Tasks x 3 Runs)

| ID | Set | Base Train Pass (Comp) | Best Train Pass (Comp) | Base Holdout Pass | Best Holdout Pass | Passes Rule? | Decision & Notes |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| `expr_evaluator` | hard | 0.0% (< 60) | 100.0% (100.0) | 66.7% | 100.0% | Yes | **Accepted** (promoted to Code UI preset 1) |
| `rle_decode` | hard | 40.0% (< 60) | 100.0% (100.0) | 60.0% | 73.3% | Yes | **Accepted** (promoted to Code UI preset 2) |
| `balanced_brackets` | std | 100.0% (100.0) | 100.0% (100.0) | 100.0% | 100.0% | No (`ceiling`) | **Fallback 3rd slot** (no 3rd Code task `< 60.0` exists) |
| `interval_merge` | std | 100.0% (100.0) | 100.0% (100.0) | 100.0% | 100.0% | No | Rejected & demoted (`100%` baseline ceiling) |
| `parse_csv_line` | std | 100.0% (100.0) | 100.0% (100.0) | 100.0% | 100.0% | No | Rejected & demoted (`100%` baseline ceiling) |
| `roman_numerals`, `flatten_nested_list`, `top_k_frequent`, `tunisian_phone`, `date_difference` | std | 100.0% (100.0) | 100.0% (100.0) | 100.0% | 100.0% | No | Rejected (`100%` baseline ceiling) |
| `lru_cache`, `longest_palindrome`, `topo_sort_cycle`, `wrap_text_greedy`, `compare_versions`, `matrix_spiral` | hard | 100.0% (100.0) | 100.0% (100.0) | 100.0% | 100.0% | No | Rejected (`100%` baseline ceiling) |
