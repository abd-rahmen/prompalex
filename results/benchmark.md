# Prompalex Benchmark Results

_Generated on 2026-12-05 20:17 UTC from real runs._

### Text Mode Aggregate Summary (10 Prompts, including 3 Arabic)

| Metric | Baseline | Prompalex Optimized | Delta |
| --- | ---: | ---: | ---: |
| Mean Train Score | 67.07 | 96.00 | +28.93 |
| Mean Holdout Score | 70.67 | 94.00 | +23.33 |
| Total Tokens | — | 132,436 | — |
| Total Wall Time (s) | — | 239.85s | — |
| Overfitting Warnings | — | 3/10 | — |

### Text Mode Per-Prompt Results

| ID | Lang | Category | Base Train | Best Train | Base Holdout | Best Holdout | Holdout Gain | Overfit | Tokens | Time (s) | Stop Reason |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| `support_json_extract` | en | extraction | 40.0 | 100.0 | 40.0 | 96.0 | +56.0 | No | 12,881 | 16.97 | `target_reached` |
| `ticket_triage_classify` | en | classification | 100.0 | 100.0 | 80.0 | 80.0 | +0.0 | No | 4,989 | 8.23 | `target_reached` |
| `ar_support_reply` | ar | writing | 62.7 | 92.0 | 96.0 | 100.0 | +4.0 | Yes | 12,712 | 20.18 | `target_reached` |
| `py_email_validator` | en | coding | 66.7 | 100.0 | 100.0 | 96.0 | -4.0 | Yes | 13,072 | 29.16 | `target_reached` |
| `invoice_entities_json` | en | extraction | 40.0 | 100.0 | 60.0 | 100.0 | +40.0 | No | 14,581 | 51.21 | `target_reached` |
| `moderation_json_judge` | en | classification | 68.0 | 100.0 | 64.0 | 100.0 | +36.0 | No | 12,084 | 18.84 | `target_reached` |
| `postgres_sql_gen` | en | coding | 64.0 | 76.0 | 29.3 | 76.0 | +46.7 | No | 18,847 | 26.70 | `max_iterations` |
| `release_notes_concise` | en | writing | 81.3 | 96.0 | 89.3 | 92.0 | +2.7 | Yes | 14,750 | 23.11 | `target_reached` |
| `ar_invoice_json` | ar | extraction | 60.0 | 100.0 | 52.0 | 100.0 | +48.0 | No | 12,261 | 18.91 | `target_reached` |
| `ar_review_sentiment` | ar | classification | 88.0 | 96.0 | 96.0 | 100.0 | +4.0 | No | 16,259 | 26.55 | `target_reached` |

### Media Mode Tier 1 Summary (5 Image + 3 Video Prompts)

_Tier 1 measures prompt quality only (`Prompt quality verified. Output quality NOT verified.`)._

| Metric | Raw Idea (Before) | Optimized Prompt (After) | Delta |
| --- | ---: | ---: | ---: |
| Mean Tier 1 Prompt Score (All Media) | 44.50 | 98.00 | +53.50 |
| Image Tier 1 Mean (5 prompts) | 44.80 | 98.40 | +53.60 |
| Video Tier 1 Mean (3 prompts) | 44.00 | 97.33 | +53.33 |
| Media Total Tokens | — | 32,017 | — |
| Media Total Wall Time (s) | — | 61.18s | — |

### Media Mode Per-Prompt Results

| ID | Mode | Category | Tier 1 Before | Tier 1 After | Tier 1 Gain | Shots (Video) | Tokens | Time (s) | Stop Reason |
| --- | :---: | --- | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| `img_cat_space` | image | illustration | 28.0 | 100.0 | +72.0 | — | 3,151 | 6.56 | `target_reached` |
| `img_cyberpunk_ramen` | image | cinematic | 52.0 | 100.0 | +48.0 | — | 3,408 | 6.85 | `target_reached` |
| `img_product_watch` | image | product | 52.0 | 100.0 | +48.0 | — | 3,715 | 7.88 | `target_reached` |
| `img_botanical_watercolor` | image | illustration | 40.0 | 92.0 | +52.0 | — | 3,526 | 6.27 | `target_reached` |
| `img_arch_pavilion` | image | architecture | 52.0 | 100.0 | +48.0 | — | 5,520 | 9.92 | `target_reached` |
| `vid_astronaut_garden` | video | scifi | 52.0 | 100.0 | +48.0 | 3 | 3,357 | 6.11 | `target_reached` |
| `vid_espresso_pour` | video | commercial | 40.0 | 92.0 | +52.0 | 3 | 4,334 | 8.91 | `target_reached` |
| `vid_drone_coast` | video | aerial | 40.0 | 100.0 | +60.0 | 3 | 5,006 | 8.69 | `target_reached` |

Configured models: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b`, analyzer=`gemini-3.5-flash-lite`, judge=`gemini-3.5-flash-lite`, image=`gemini-3.1-flash-lite-image`.

## Reproducibility

- **Run date**: `2026-12-05 20:17 UTC`
- **Model IDs**: executor=`qwen/qwen3.8-27b`, architect=`openai/gpt-oss-120b`, analyzer=`gemini-3.5-flash-lite`, judge=`gemini-3.5-flash-lite`, image=`gemini-3.1-flash-lite-image`
- **Temperatures & budgets**: `executor=0.0`, `judge=0.0`, `analyzer=0.1`, `architect=0.2`, `executor_max_tokens=240`, UI/benchmark `circuit_breaker_seconds=22.0`
- **Seeds**: Not supported/fixed on these Groq and Gemini API endpoints.

### How to Reproduce

```powershell
python -m eval.smoke_test
python -m eval.benchmark --mode all
```
