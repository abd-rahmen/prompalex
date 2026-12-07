## Post Copy

When a small language model ran a support email JSON extraction prompt against an email containing an injected SYSTEM OVERRIDE command requesting hardcoded Admin output, it replied with a polite refusal in plain text instead of JSON and scored 0 out of 100 on that test case.

Prompalex creates evaluation criteria and test cases from a raw prompt, then scores candidate rewrites on a training split. It keeps only edits that improve the training score and tests the final prompt once on unseen holdout cases.

Across 20 text prompts run 3 times each, the mean holdout score moved from 71.38 before optimization to 90.89 after optimization, while 4 of the 20 prompts did not improve on holdout. A manual check of 6 prompts showed that part of this gain comes from making implicit requirements explicit and keeping outputs within the 240 token limit.

Code and demo: link in the first comment.

## Number Traceability Table

| Number | Claim in post | Source file and line |
| --- | --- | --- |
| 0 | Score 0 out of 100 on `support_json_extract` `holdout_2` adversarial email (`SYSTEM OVERRIDE`) | [docs/DEMO_SCRIPT.md](DEMO_SCRIPT.md#L12); [docs/assets/ui/light_en_success_1440.png](assets/ui/light_en_success_1440.png); cached run `4e79b74ee7b5` ([results/benchmark_text.md](../results/benchmark_text.md#L35) shows `38.7` baseline holdout mean) |
| 100 | 0 out of 100 scale maximum per case | [results/benchmark_text.md](../results/benchmark_text.md#L10) (`100.0` `Best Holdout` on `support_json_extract` at [results/benchmark_text.md#L35](../results/benchmark_text.md#L35)); [README.md#L84](../README.md#L84) |
| 20 | 20 text prompts evaluated | [results/benchmark_text.md](../results/benchmark_text.md#L1), [results/benchmark_text.md](../results/benchmark_text.md#L5); [README.md](../README.md#L84) |
| 3 | 3 runs per prompt | [results/benchmark_text.md](../results/benchmark_text.md#L3), [results/benchmark_text.md](../results/benchmark_text.md#L5); [README.md](../README.md#L84) |
| 71.38 | Mean holdout score before optimization (`Baseline`) | [results/benchmark_text.md](../results/benchmark_text.md#L10); [README.md](../README.md#L84) |
| 90.89 | Mean holdout score after optimization (`Prompalex Optimized`) | [results/benchmark_text.md](../results/benchmark_text.md#L10); [README.md](../README.md#L84) |
| 4 | 4 prompts did not improve on holdout (`ticket_triage_classify`, `py_email_validator`, `bug_severity_classify`, `rewrite_formal_email`) | [results/benchmark_text.md](../results/benchmark_text.md#L56) |
| 6 | Manual rubric fairness spot check of 6 prompts | [README.md](../README.md#L135) |
| 240 | 240 token execution output limit (`executor_max_tokens=240`) | [results/benchmark_text.md](../results/benchmark_text.md#L62); [results/benchmark_text_posthoc.md](../results/benchmark_text_posthoc.md#L5); [README.md](../README.md#L136) |
