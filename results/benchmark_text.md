# Prompalex Text Mode Benchmark Results (20 Prompts)

_Generated on 2026-12-07 14:12 UTC from real runs (3 repeated runs/prompt; executor_temp=0.0, judge_temp=0.0, analyzer_temp=0.1, architect_temp=0.2; circuit_breaker=900s)._

### Full Text Set Aggregate Summary (20 Prompts, 3 Runs Each)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Score | 72.27 | 97.44 | +25.17 |
| Mean Holdout Score | 71.38 | 90.89 | +19.51 |
| Paired Holdout Diff (Mean / Spread) | — | +19.51 (-4.0..+61.3) | Descriptive only |
| Stopped Early (Circuit Breaker) | — | 0/20 | — |
| Overfitting Warnings (Any Run) | — | 7/20 | — |
| Total Tokens | — | 676,158 | — |
| Total Wall Time (s) | — | 1884.43s | — |
| Cost Proxy (USD @ $0.20/1M tok) | — | $0.13523 | — |

### Arabic & Tunisian Arabic Subset Summary (6 Prompts, 3 Runs Each)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Score | 73.78 | 97.56 | +23.78 |
| Mean Holdout Score | 78.67 | 95.41 | +16.74 |
| Paired Holdout Diff (Mean / Spread) | — | +16.74 (+0.9..+48.0) | Descriptive only |
| Stopped Early (Circuit Breaker) | — | 0/6 | — |
| Overfitting Warnings (Any Run) | — | 3/6 | — |
| Total Tokens | — | 221,853 | — |
| Total Wall Time (s) | — | 596.97s | — |
| Cost Proxy (USD @ $0.20/1M tok) | — | $0.04437 | — |

### Per-Prompt Results (3 Runs Each)

| ID | Lang | Category | Base Train (Spread) | Best Train (Spread) | Base Holdout (Spread) | Best Holdout (Spread) | Paired Holdout Diff (Run Spread) | Overfit Runs | Stopped Early | Stop Reasons | Tokens | Cost Proxy | Time (s) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- | ---: | ---: | ---: |
| `support_json_extract` | en | extraction | 40.0 (40.0–40.0) | 100.0 (100.0–100.0) | 38.7 (36.0–40.0) | 100.0 (100.0–100.0) | +61.3 (+60.0..+64.0) | 0/3 | No | `target_reached` | 38,395 | $0.00768 | 61.16 |
| `ticket_triage_classify` | en | classification | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 78.7 (76.0–84.0) | 78.7 (76.0–84.0) | +0.0 (+0.0..+0.0) | 0/3 | No | `target_reached` | 11,577 | $0.00232 | 20.29 |
| `ar_support_reply` | ar | writing | 62.7 (62.7–62.7) | 97.3 (92.0–100.0) | 96.0 (96.0–96.0) | 98.7 (96.0–100.0) | +2.7 (+0.0..+4.0) | 3/3 | No | `target_reached` | 35,126 | $0.00703 | 93.71 |
| `py_email_validator` | en | coding | 66.7 (66.7–66.7) | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 96.0 (96.0–96.0) | -4.0 (-4.0..-4.0) | 3/3 | No | `target_reached` | 38,940 | $0.00779 | 147.03 |
| `invoice_entities_json` | en | extraction | 40.0 (36.0–44.0) | 100.0 (100.0–100.0) | 60.0 (60.0–60.0) | 100.0 (100.0–100.0) | +40.0 (+40.0..+40.0) | 0/3 | No | `target_reached` | 39,539 | $0.00791 | 122.02 |
| `moderation_json_judge` | en | classification | 68.0 (68.0–68.0) | 100.0 (100.0–100.0) | 64.0 (64.0–64.0) | 100.0 (100.0–100.0) | +36.0 (+36.0..+36.0) | 0/3 | No | `target_reached` | 32,518 | $0.00650 | 106.38 |
| `postgres_sql_gen` | en | coding | 64.0 (64.0–64.0) | 86.7 (64.0–100.0) | 36.4 (33.3–42.7) | 58.7 (42.7–70.7) | +22.2 (+0.0..+37.3) | 0/3 | No | `plateau, target_reached` | 44,467 | $0.00889 | 125.37 |
| `release_notes_concise` | en | writing | 81.3 (81.3–81.3) | 97.3 (92.0–100.0) | 93.3 (93.3–93.3) | 96.0 (92.0–100.0) | +2.7 (-1.3..+6.7) | 3/3 | No | `target_reached` | 38,106 | $0.00762 | 82.98 |
| `ar_invoice_json` | ar | extraction | 60.0 (60.0–60.0) | 100.0 (100.0–100.0) | 52.0 (52.0–52.0) | 100.0 (100.0–100.0) | +48.0 (+48.0..+48.0) | 0/3 | No | `target_reached` | 34,200 | $0.00684 | 85.72 |
| `ar_review_sentiment` | ar | classification | 84.0 (76.0–92.0) | 92.0 (84.0–100.0) | 89.3 (88.0–92.0) | 92.0 (88.0–100.0) | +2.7 (+0.0..+8.0) | 1/3 | No | `target_reached, plateau` | 27,588 | $0.00552 | 81.31 |
| `meeting_notes_json` | en | extraction | 66.7 (66.7–66.7) | 100.0 (100.0–100.0) | 55.6 (33.3–66.7) | 77.8 (66.7–100.0) | +22.2 (+0.0..+66.7) | 2/3 | No | `target_reached` | 33,904 | $0.00678 | 77.03 |
| `job_posting_json` | en | extraction | 69.3 (66.7–70.7) | 100.0 (100.0–100.0) | 65.3 (65.3–65.3) | 100.0 (100.0–100.0) | +34.7 (+34.7..+34.7) | 0/3 | No | `target_reached` | 37,567 | $0.00751 | 120.61 |
| `bug_severity_classify` | en | classification | 96.0 (96.0–96.0) | 96.0 (96.0–96.0) | 85.3 (84.0–88.0) | 85.3 (84.0–88.0) | +0.0 (+0.0..+0.0) | 0/3 | No | `target_reached` | 10,916 | $0.00218 | 32.56 |
| `intent_route_classify` | en | classification | 65.3 (62.7–66.7) | 100.0 (100.0–100.0) | 60.0 (60.0–60.0) | 98.7 (96.0–100.0) | +38.7 (+36.0..+40.0) | 0/3 | No | `target_reached` | 32,797 | $0.00656 | 82.44 |
| `rewrite_formal_email` | en | writing | 97.3 (92.0–100.0) | 97.3 (92.0–100.0) | 65.3 (62.7–70.7) | 65.3 (62.7–70.7) | +0.0 (+0.0..+0.0) | 0/3 | No | `target_reached` | 17,030 | $0.00341 | 101.75 |
| `summary_incident_35w` | en | summarization | 82.7 (82.7–82.7) | 91.6 (91.6–91.6) | 70.2 (63.6–75.6) | 91.6 (91.6–91.6) | +21.3 (+16.0..+28.0) | 0/3 | No | `target_reached` | 35,462 | $0.00709 | 94.26 |
| `summary_paper_40w` | en | summarization | 65.3 (62.7–66.7) | 94.7 (92.0–100.0) | 82.7 (80.0–84.0) | 97.3 (92.0–100.0) | +14.7 (+8.0..+20.0) | 2/3 | No | `target_reached` | 43,087 | $0.00862 | 113.58 |
| `tn_order_json` | ar | extraction | 74.7 (66.7–82.7) | 96.0 (88.0–100.0) | 74.7 (70.7–82.7) | 91.6 (74.7–100.0) | +16.9 (+4.0..+29.3) | 0/3 | No | `plateau, target_reached` | 45,769 | $0.00915 | 114.93 |
| `tn_complaint_classify` | ar | classification | 73.3 (73.3–73.3) | 100.0 (100.0–100.0) | 70.7 (70.7–70.7) | 100.0 (100.0–100.0) | +29.3 (+29.3..+29.3) | 0/3 | No | `target_reached` | 37,160 | $0.00743 | 133.21 |
| `ar_summary_35w` | ar | summarization | 88.0 (85.3–89.3) | 100.0 (100.0–100.0) | 89.3 (89.3–89.3) | 90.2 (81.3–100.0) | +0.9 (-8.0..+10.7) | 2/3 | No | `target_reached` | 42,010 | $0.00840 | 88.09 |

Prompts where Prompalex did not gain on holdout (<= 0.0): `ticket_triage_classify`, `py_email_validator`, `bug_severity_classify`, `rewrite_formal_email`.

## Reproducibility

- **Run date**: `2026-12-07 14:12 UTC`
- **Model IDs**: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b`, analyzer=`gemini-3.5-flash-lite`, judge=`gemini-3.5-flash-lite`.
- **Temperatures & budgets**: `executor=0.0`, `judge=0.0`, `analyzer=0.1`, `architect=0.2`, `executor_max_tokens=240`, `circuit_breaker_seconds=900.0`.
- **Seeds**: Groq and Gemini do not expose fixed deterministic seeds on these endpoints; repeated runs measure spread.
- **Cost proxy**: `total_tokens * $0.20 / 1,000,000` USD (rough comparative estimate only).

### How to Reproduce

```powershell
python -m eval.smoke_test
python -m eval.benchmark --mode text --runs 3
```
