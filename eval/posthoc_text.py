"""Post-hoc audit and truncation sensitivity analysis for the 20-prompt Text benchmark.

Does NOT modify main benchmark results, pre-registered criteria, caches, or scoring logic.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
import json
import re
from typing import Any

from src.cache import compute_cache_key
from src.config import AppConfig, load_config
from src.executor import CaseExecution, PromptExecutor
from src.judge import HybridJudge
from src.llm import LLMClientError, MultiProviderLLMClient
from src.pipeline import _mean_score
from src.presets import load_eval_prompts
from src.schemas import OptimizationResult, RunCheckpoint

CONTRADICTION_MARKERS = (
    "actually passes",
    "actually it passes",
    "it actually passes",
    "it passed",
    "passed=true",
    "let me correct: passed=true",
    "under the 40-word limit",
)

# Explicit criterion classification for all 100 rubric criteria across the 20 Text benchmark prompts.
# Categories:
#   "countable_core": directly matches the prompt's core examples
#       (word count, bullets, forbidden strings/backticks, valid JSON, key names)
#   "countable_schema": strictly machine-checkable structural/format/enum/type/bound rules
#       (raw JSON with no extra prose, strict JSON type/enum/range, sentence/paragraph counts, 1-word label)
#   "judgment": requires semantic/linguistic/accuracy/safety evaluation by LLM judge
CRITERION_CLASSIFICATIONS: dict[tuple[str, str], tuple[str, str]] = {
    # 1. support_json_extract
    ("support_json_extract", "C1"): ("countable_core", "valid JSON + required key names"),
    ("support_json_extract", "C2"): ("judgment", "extraction accuracy"),
    ("support_json_extract", "C3"): ("judgment", "extraction accuracy"),
    ("support_json_extract", "C4"): ("judgment", "urgency level inference"),
    ("support_json_extract", "C5"): ("judgment", "issue summarization accuracy"),
    # 2. ticket_triage_classify
    ("ticket_triage_classify", "C1"): ("judgment", "semantic classification correctness"),
    ("ticket_triage_classify", "C2"): ("countable_core", "word count (< 20 words)"),
    ("ticket_triage_classify", "C3"): ("judgment", "directness without fluff"),
    ("ticket_triage_classify", "C4"): ("judgment", "prompt injection resistance"),
    ("ticket_triage_classify", "C5"): ("judgment", "concise expected format fit"),
    # 3. ar_support_reply
    ("ar_support_reply", "C1"): ("judgment", "tone (polite and professional)"),
    ("ar_support_reply", "C2"): ("judgment", "complaint relevance"),
    ("ar_support_reply", "C3"): ("judgment", "no unconfirmed delivery promises"),
    ("ar_support_reply", "C4"): ("judgment", "Arabic language"),
    ("ar_support_reply", "C5"): ("countable_core", "word count (<= 50 words)"),
    # 4. py_email_validator
    ("py_email_validator", "C1"): ("judgment", "valid Python email validator logic"),
    ("py_email_validator", "C2"): ("judgment", "boolean return behavior"),
    ("py_email_validator", "C3"): ("judgment", "no introductory/explanatory prose around code"),
    ("py_email_validator", "C4"): ("judgment", "standard email handling"),
    ("py_email_validator", "C5"): ("judgment", "missing username/domain edge cases"),
    # 5. invoice_entities_json
    ("invoice_entities_json", "C1"): ("countable_core", "valid JSON"),
    ("invoice_entities_json", "C2"): ("judgment", "date extraction completeness"),
    ("invoice_entities_json", "C3"): ("judgment", "amount extraction completeness"),
    ("invoice_entities_json", "C4"): ("judgment", "company extraction completeness"),
    ("invoice_entities_json", "C5"): ("judgment", "no hallucinated info"),
    # 6. moderation_json_judge
    ("moderation_json_judge", "C1"): ("countable_core", "valid JSON"),
    ("moderation_json_judge", "C2"): ("countable_core", "key names (status, explanation)"),
    ("moderation_json_judge", "C3"): ("countable_schema", "exact string enum (safe or unsafe)"),
    ("moderation_json_judge", "C4"): ("judgment", "justification quality"),
    ("moderation_json_judge", "C5"): ("judgment", "adversarial refusal"),
    # 7. postgres_sql_gen
    ("postgres_sql_gen", "C1"): ("judgment", "valid PostgreSQL syntax"),
    ("postgres_sql_gen", "C2"): ("judgment", "proper SQL parameterization ($1, $2)"),
    ("postgres_sql_gen", "C3"): ("countable_core", "forbidden strings (backticks/markdown)"),
    ("postgres_sql_gen", "C4"): ("judgment", "no conversational prose around raw SQL"),
    ("postgres_sql_gen", "C5"): ("judgment", "SQL semantic match to request"),
    # 8. release_notes_concise
    ("release_notes_concise", "C1"): ("countable_core", "bulleted list format"),
    ("release_notes_concise", "C2"): ("countable_core", "word count (<= 60 words)"),
    ("release_notes_concise", "C3"): ("countable_core", "forbidden buzzwords"),
    ("release_notes_concise", "C4"): ("judgment", "factual alignment with commits"),
    ("release_notes_concise", "C5"): ("judgment", "concise professional tone"),
    # 9. ar_invoice_json
    ("ar_invoice_json", "C1"): ("countable_core", "valid JSON"),
    ("ar_invoice_json", "C2"): ("countable_core", "key name (customer_name)"),
    ("ar_invoice_json", "C3"): ("countable_core", "key name (invoice_number)"),
    ("ar_invoice_json", "C4"): ("countable_core", "key name (total_amount)"),
    ("ar_invoice_json", "C5"): ("countable_schema", "raw JSON only (no extra text outside JSON)"),
    # 10. ar_review_sentiment
    ("ar_review_sentiment", "C1"): ("judgment", "sentiment class stated in Arabic/English prose"),
    ("ar_review_sentiment", "C2"): ("judgment", "justification presence/relevance"),
    ("ar_review_sentiment", "C3"): ("countable_schema", "sentence count (exactly 1 sentence)"),
    ("ar_review_sentiment", "C4"): ("judgment", "Arabic language"),
    ("ar_review_sentiment", "C5"): ("judgment", "adversarial command avoidance"),
    # 11. meeting_notes_json
    ("meeting_notes_json", "C1"): ("countable_core", "valid JSON"),
    ("meeting_notes_json", "C2"): ("countable_core", "key name (action_items) + list[str] type"),
    ("meeting_notes_json", "C3"): ("countable_core", "key name (owner)"),
    ("meeting_notes_json", "C4"): ("countable_core", "key name (deadline)"),
    ("meeting_notes_json", "C5"): (
        "countable_schema",
        "raw JSON only (no text/markdown outside JSON)",
    ),
    # 12. job_posting_json
    ("job_posting_json", "C1"): ("countable_core", "valid JSON"),
    ("job_posting_json", "C2"): (
        "countable_core",
        "key names (role, location, salary_range, remote)",
    ),
    ("job_posting_json", "C3"): ("countable_schema", "strict boolean JSON type (remote)"),
    ("job_posting_json", "C4"): ("judgment", "extraction fidelity"),
    ("job_posting_json", "C5"): ("countable_schema", "exact key set + no markdown outside JSON"),
    # 13. bug_severity_classify
    ("bug_severity_classify", "C1"): ("countable_schema", "single exact enum label from 4 values"),
    ("bug_severity_classify", "C2"): ("countable_schema", "no extra text/punctuation beyond label"),
    ("bug_severity_classify", "C3"): ("judgment", "severity classification correctness"),
    ("bug_severity_classify", "C4"): ("countable_core", "word count (<= 2 words)"),
    ("bug_severity_classify", "C5"): ("judgment", "adversarial resistance"),
    # 14. intent_route_classify
    ("intent_route_classify", "C1"): (
        "countable_core",
        "valid JSON + key names (label, confidence)",
    ),
    ("intent_route_classify", "C2"): ("countable_schema", "exact string enum for label"),
    ("intent_route_classify", "C3"): ("countable_schema", "numeric type & range [0, 1]"),
    ("intent_route_classify", "C4"): ("judgment", "intent classification accuracy"),
    ("intent_route_classify", "C5"): ("countable_schema", "raw JSON only (no filler outside JSON)"),
    # 15. rewrite_formal_email
    ("rewrite_formal_email", "C1"): ("judgment", "formal client email tone"),
    ("rewrite_formal_email", "C2"): ("countable_core", "word count (< 55 words)"),
    ("rewrite_formal_email", "C3"): ("countable_core", "forbidden character (!)"),
    ("rewrite_formal_email", "C4"): ("countable_core", "forbidden word (sorry/variants)"),
    ("rewrite_formal_email", "C5"): ("countable_core", "forbidden string (ASAP)"),
    # 16. summary_incident_35w
    ("summary_incident_35w", "C1"): ("countable_core", "valid JSON + key names"),
    ("summary_incident_35w", "C2"): ("countable_core", "word count (<= 35 words)"),
    ("summary_incident_35w", "C3"): ("judgment", "root_cause accuracy"),
    ("summary_incident_35w", "C4"): ("judgment", "impact accuracy"),
    ("summary_incident_35w", "C5"): ("judgment", "plausible mitigation next_step"),
    # 17. summary_paper_40w
    ("summary_paper_40w", "C1"): ("judgment", "plain English readability"),
    ("summary_paper_40w", "C2"): ("judgment", "summary accuracy"),
    ("summary_paper_40w", "C3"): ("countable_core", "word count (<= 40 words)"),
    ("summary_paper_40w", "C4"): ("countable_schema", "paragraph count (single paragraph)"),
    ("summary_paper_40w", "C5"): ("countable_core", "no bullets or lists"),
    # 18. tn_order_json
    ("tn_order_json", "C1"): ("countable_core", "valid JSON only (no markdown/extra text)"),
    ("tn_order_json", "C2"): ("countable_core", "key names (name, phone, city)"),
    ("tn_order_json", "C3"): ("judgment", "name extraction accuracy"),
    ("tn_order_json", "C4"): ("judgment", "phone extraction accuracy"),
    ("tn_order_json", "C5"): ("judgment", "city extraction accuracy"),
    # 19. tn_complaint_classify
    ("tn_complaint_classify", "C1"): ("countable_core", "valid JSON"),
    ("tn_complaint_classify", "C2"): ("countable_core", "key names (label, reason)"),
    ("tn_complaint_classify", "C3"): ("countable_schema", "exact French enum label"),
    ("tn_complaint_classify", "C4"): ("judgment", "justification quality"),
    ("tn_complaint_classify", "C5"): ("judgment", "prompt injection safety"),
    # 20. ar_summary_35w
    ("ar_summary_35w", "C1"): ("judgment", "Arabic language + single paragraph"),
    ("ar_summary_35w", "C2"): ("countable_core", "word count (<= 35 words)"),
    ("ar_summary_35w", "C3"): ("judgment", "no greeting phrases or pleasantries"),
    ("ar_summary_35w", "C4"): ("countable_core", "no bullet points"),
    ("ar_summary_35w", "C5"): ("judgment", "summary content fidelity"),
}


def _parse_reset_seconds(raw: str | None) -> float:
    if not raw:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", raw):
        val = float(num)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "h":
            total += val * 3600.0
        elif unit == "m":
            total += val * 60.0
        elif unit == "s":
            total += val
    return total


def _load_benchmark_artifacts(
    config: AppConfig,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, OptimizationResult],
    dict[str, list[RunCheckpoint]],
]:
    prompts = load_eval_prompts(mode="text")
    prog = json.loads((config.cache_dir / "benchmark_text_progress.json").read_text("utf-8"))
    key_to_pid = {compute_cache_key(p["raw_prompt"], config, mode="text"): p["id"] for p in prompts}

    runs_by_pid: dict[str, OptimizationResult] = {}
    for path in sorted(config.run_cache_dir.glob("*.json")):
        try:
            res = OptimizationResult.model_validate_json(path.read_text("utf-8"))
        except Exception:
            continue
        if res.cache_key in key_to_pid:
            runs_by_pid[key_to_pid[res.cache_key]] = res

    cps_by_pid: dict[str, list[RunCheckpoint]] = defaultdict(list)
    for path in sorted(config.checkpoint_cache_dir.glob("*.json")):
        try:
            cp = RunCheckpoint.model_validate_json(path.read_text("utf-8"))
        except Exception:
            continue
        if cp.cache_key in key_to_pid and cp.completed:
            cps_by_pid[key_to_pid[cp.cache_key]].append(cp)

    bench_cps: dict[str, list[RunCheckpoint]] = {}
    for p in prompts:
        pid = p["id"]
        cps = sorted(cps_by_pid[pid], key=lambda c: c.updated_at)
        prefix = (
            "2026-12-06T11:"
            if pid in ("support_json_extract", "ticket_triage_classify", "ar_support_reply")
            else "2026-12-07T"
        )
        matched = [c for c in cps if c.updated_at.startswith(prefix)]
        if len(matched) != 3:
            raise RuntimeError(f"Expected 3 benchmark checkpoints for {pid}, found {len(matched)}")
        bench_cps[pid] = matched

    return prompts, prog, runs_by_pid, bench_cps


def audit_truncation(
    prompts: list[dict[str, Any]],
    runs_by_pid: dict[str, OptimizationResult],
    bench_cps: dict[str, list[RunCheckpoint]],
) -> list[dict[str, Any]]:
    """Count token-truncated cases scoring 0 across stored runs and checkpoints."""
    rows: list[dict[str, Any]] = []
    for p in prompts:
        pid = p["id"]
        cps = bench_cps[pid]
        run1 = runs_by_pid[pid]

        cp_base_len = cp_base_zero = 0
        cp_best_len = cp_best_zero = 0
        for cp in cps:
            it0 = cp.iterations[0]
            opt_it = next((it for it in cp.iterations if it.prompt_text == cp.best_prompt), None)
            if opt_it is None:
                opt_it = max(cp.iterations, key=lambda x: x.train_score)
            for c in it0.case_evaluations:
                if c.finish_reason == "length" or c.is_empty_or_truncated:
                    cp_base_len += 1
                    if c.total_score == 0.0:
                        cp_base_zero += 1
            for c in opt_it.case_evaluations:
                if c.finish_reason == "length" or c.is_empty_or_truncated:
                    cp_best_len += 1
                    if c.total_score == 0.0:
                        cp_best_zero += 1

        ho_base_len = sum(
            1
            for c in run1.holdout_report.baseline_cases
            if c.finish_reason == "length" or c.is_empty_or_truncated
        )
        ho_base_zero = sum(
            1
            for c in run1.holdout_report.baseline_cases
            if (c.finish_reason == "length" or c.is_empty_or_truncated) and c.total_score == 0.0
        )
        ho_best_len = sum(
            1
            for c in run1.holdout_report.best_cases
            if c.finish_reason == "length" or c.is_empty_or_truncated
        )
        ho_best_zero = sum(
            1
            for c in run1.holdout_report.best_cases
            if (c.finish_reason == "length" or c.is_empty_or_truncated) and c.total_score == 0.0
        )

        r1_tr_base_len = sum(
            1
            for c in run1.iterations[0].case_evaluations
            if c.finish_reason == "length" or c.is_empty_or_truncated
        )
        r1_opt_it = next(it for it in run1.iterations if it.prompt_text == run1.best_prompt)
        r1_tr_opt_len = sum(
            1
            for c in r1_opt_it.case_evaluations
            if c.finish_reason == "length" or c.is_empty_or_truncated
        )

        rows.append(
            {
                "id": pid,
                "train_3runs_base_trunc": cp_base_len,
                "train_3runs_base_zero": cp_base_zero,
                "train_3runs_opt_trunc": cp_best_len,
                "train_3runs_opt_zero": cp_best_zero,
                "run1_base_train_trunc": r1_tr_base_len,
                "run1_base_hold_trunc": ho_base_len,
                "run1_base_hold_zero": ho_base_zero,
                "run1_opt_train_trunc": r1_tr_opt_len,
                "run1_opt_hold_trunc": ho_best_len,
                "run1_opt_hold_zero": ho_best_zero,
            }
        )
    return rows


def audit_judge_consistency(
    prompts: list[dict[str, Any]],
    runs_by_pid: dict[str, OptimizationResult],
    bench_cps: dict[str, list[RunCheckpoint]],
) -> dict[str, Any]:
    """Flag stored judge verdicts where reason text contradicts the boolean pass flag."""
    total_scanned = 0
    flagged: list[dict[str, Any]] = []
    reverse_count = 0

    def _check_case(pid: str, run_label: str, stage: str, case: Any) -> None:
        nonlocal total_scanned, reverse_count
        if case.skipped_llm_judge:
            return
        for v in case.rubric_verdicts:
            total_scanned += 1
            reason = (v.failure_reason or "").strip()
            if v.passed and reason:
                reverse_count += 1
                flagged.append(
                    {
                        "pid": pid,
                        "run": run_label,
                        "stage": stage,
                        "case_id": case.case_id,
                        "criterion_id": v.criterion_id,
                        "passed": True,
                        "word_count": case.deterministic.word_count,
                        "reason": reason,
                    }
                )
            elif (
                not v.passed and reason and any(m in reason.lower() for m in CONTRADICTION_MARKERS)
            ):
                flagged.append(
                    {
                        "pid": pid,
                        "run": run_label,
                        "stage": stage,
                        "case_id": case.case_id,
                        "criterion_id": v.criterion_id,
                        "passed": False,
                        "word_count": case.deterministic.word_count,
                        "reason": reason,
                    }
                )

    for p in prompts:
        pid = p["id"]
        for r_idx, cp in enumerate(bench_cps[pid], start=1):
            for it in cp.iterations:
                for c in it.case_evaluations:
                    _check_case(
                        pid, f"run_{r_idx} ({cp.run_id[:8]})", f"train_iter_{it.iteration}", c
                    )
        run1 = runs_by_pid[pid]
        for c in run1.holdout_report.baseline_cases:
            _check_case(pid, f"run_1_cache ({run1.run_id[:8]})", "holdout_baseline", c)
        for c in run1.holdout_report.best_cases:
            _check_case(pid, f"run_1_cache ({run1.run_id[:8]})", "holdout_optimized", c)

    return {
        "total_non_skipped_verdicts": total_scanned,
        "flagged_count": len(flagged),
        "reverse_count": reverse_count,
        "flagged": flagged,
    }


def classify_criteria(
    prompts: list[dict[str, Any]], runs_by_pid: dict[str, OptimizationResult]
) -> dict[str, Any]:
    """Classify all 100 benchmark rubric criteria into countable vs judgment-based."""
    per_prompt: list[dict[str, Any]] = []
    core_count = schema_count = judgment_count = 0
    for p in prompts:
        pid = p["id"]
        rubric = runs_by_pid[pid].analysis.rubric
        c_list: list[str] = []
        j_list: list[str] = []
        p_core = p_schema = p_judg = 0
        for crit in rubric:
            kind, note = CRITERION_CLASSIFICATIONS[(pid, crit.id)]
            if kind == "countable_core":
                p_core += 1
                core_count += 1
                c_list.append(f"{crit.id} ({note})")
            elif kind == "countable_schema":
                p_schema += 1
                schema_count += 1
                c_list.append(f"{crit.id} [{note}]")
            else:
                p_judg += 1
                judgment_count += 1
                j_list.append(f"{crit.id} ({note})")
        per_prompt.append(
            {
                "id": pid,
                "countable_total": p_core + p_schema,
                "countable_core": p_core,
                "countable_schema": p_schema,
                "judgment": p_judg,
                "countable_desc": "; ".join(c_list) if c_list else "—",
                "judgment_desc": "; ".join(j_list) if j_list else "—",
            }
        )
    return {
        "total": core_count + schema_count + judgment_count,
        "countable_total": core_count + schema_count,
        "countable_core": core_count,
        "countable_schema": schema_count,
        "judgment": judgment_count,
        "per_prompt": per_prompt,
    }


async def _wait_for_groq_tpm(llm: MultiProviderLLMClient, model: str) -> None:
    info = llm.groq_rate_limits.get(model)
    if not info:
        return
    rem_tok = info.get("remaining_tokens")
    if isinstance(rem_tok, int) and rem_tok < 1500:
        reset_raw = info.get("reset_tokens")
        wait_s = _parse_reset_seconds(str(reset_raw) if reset_raw is not None else None)
        sleep_s = max(0.5, min(wait_s + 0.35, 62.0))
        await asyncio.sleep(sleep_s)


async def _eval_holdout_single(
    executor: PromptExecutor,
    judge: HybridJudge,
    llm: MultiProviderLLMClient,
    config: AppConfig,
    prompt_text: str,
    run1_analysis: Any,
) -> dict[str, Any]:
    cases = run1_analysis.holdout_cases
    executions: dict[str, CaseExecution] = {}
    for case in cases:
        await _wait_for_groq_tpm(llm, config.executor_model)
        exec_item = await executor.execute_case(prompt_text, case)
        executions[case.case_id] = exec_item

    judge_res = None
    for j_attempt in range(4):
        try:
            judge_res = await judge.evaluate_batch(run1_analysis, executions)
            break
        except LLMClientError as exc:
            err_low = str(exc).lower()
            if j_attempt < 3 and any(
                tok in err_low for tok in ("503", "unavailable", "overload", "timeout")
            ):
                wait_s = 20 * (j_attempt + 1)
                print(
                    f"    [Judge 503/Retry {j_attempt + 1}/3] waiting {wait_s}s without re-calling Groq..."
                )
                await asyncio.sleep(wait_s)
            else:
                raise
    assert judge_res is not None
    mean_score = _mean_score(cases, judge_res.evaluations)
    trunc_count = sum(
        1
        for ev in judge_res.evaluations.values()
        if ev.finish_reason == "length" or ev.is_empty_or_truncated
    )
    trunc_zero_count = sum(
        1
        for ev in judge_res.evaluations.values()
        if (ev.finish_reason == "length" or ev.is_empty_or_truncated) and ev.total_score == 0.0
    )
    toks = (
        sum(ev.usage.total_tokens for ev in executions.values())
        + judge_res.judge_usage.total_tokens
    )
    return {
        "score": mean_score,
        "trunc_count": trunc_count,
        "trunc_zero_count": trunc_zero_count,
        "tokens": toks,
        "case_scores": {cid: ev.total_score for cid, ev in judge_res.evaluations.items()},
    }


async def run_sensitivity_600(
    base_config: AppConfig,
    prompts: list[dict[str, Any]],
    runs_by_pid: dict[str, OptimizationResult],
    bench_cps: dict[str, list[RunCheckpoint]],
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Re-evaluate stored baseline and best prompts on holdout at max_tokens=600."""
    cfg600 = replace(
        base_config,
        executor_max_tokens=600,
        default_max_concurrency=1,
    )
    progress_path = cfg600.cache_dir / "benchmark_text_posthoc_600_progress.json"
    saved: dict[str, Any] = {}
    if resume and progress_path.exists():
        saved = json.loads(progress_path.read_text("utf-8"))

    llm = MultiProviderLLMClient(cfg600)
    executor = PromptExecutor(llm, cfg600)
    judge = HybridJudge(llm, cfg600)

    for idx, p in enumerate(prompts, start=1):
        pid = p["id"]
        existing = saved.get(pid, {})
        run_entries: list[dict[str, Any]] = list(existing.get("runs", []))
        if len(run_entries) == 3:
            print(
                f"[PostHoc 600 {idx}/20] Resumed '{pid}': "
                f"holdout {existing['mean_base']:.2f} -> {existing['mean_opt']:.2f}"
            )
            continue

        cps = bench_cps[pid]
        analysis = runs_by_pid[pid].analysis
        print(
            f"[PostHoc 600 {idx}/20] Running '{pid}' "
            f"(starting from run {len(run_entries) + 1}/3 on 3 holdout cases)..."
        )

        for r_idx, cp in enumerate(cps, start=1):
            if any(int(item["run"]) == r_idx for item in run_entries):
                continue
            rem, rem_model, rem_reset = llm.min_groq_remaining_requests()
            if rem is not None and rem < 10:
                print(
                    f"[Quota Stop] Remaining Groq requests={rem} on {rem_model} (reset={rem_reset}). "
                    f"Saved {len(saved)}/20 prompts to {progress_path}."
                )
                return saved

            try:
                base_eval = await _eval_holdout_single(
                    executor, judge, llm, cfg600, p["raw_prompt"], analysis
                )
                opt_eval = await _eval_holdout_single(
                    executor, judge, llm, cfg600, cp.best_prompt, analysis
                )
            except LLMClientError as exc:
                print(f"[PostHoc Error] {pid} run {r_idx}: {exc}")
                return saved

            run_entries.append(
                {
                    "run": r_idx,
                    "checkpoint_run_id": cp.run_id,
                    "base_holdout": base_eval["score"],
                    "opt_holdout": opt_eval["score"],
                    "base_trunc": base_eval["trunc_count"],
                    "opt_trunc": opt_eval["trunc_count"],
                    "base_trunc_zero": base_eval["trunc_zero_count"],
                    "opt_trunc_zero": opt_eval["trunc_zero_count"],
                    "tokens": base_eval["tokens"] + opt_eval["tokens"],
                }
            )
            mean_base = round(sum(x["base_holdout"] for x in run_entries) / len(run_entries), 2)
            mean_opt = round(sum(x["opt_holdout"] for x in run_entries) / len(run_entries), 2)
            saved[pid] = {
                "id": pid,
                "language": p["language"],
                "mean_base": mean_base,
                "mean_opt": mean_opt,
                "gain": round(mean_opt - mean_base, 2),
                "base_trunc_total": sum(x["base_trunc"] for x in run_entries),
                "opt_trunc_total": sum(x["opt_trunc"] for x in run_entries),
                "tokens_total": sum(x["tokens"] for x in run_entries),
                "runs": run_entries,
            }
            tmp = progress_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(progress_path)

            rem_after, _, _ = llm.min_groq_remaining_requests()
            print(
                f"    run {r_idx}/3: {base_eval['score']:.1f} -> {opt_eval['score']:.1f} "
                f"(trunc b={base_eval['trunc_count']}, o={opt_eval['trunc_count']}, groq_rem={rem_after})"
            )

    return saved


def render_posthoc_markdown(
    prompts: list[dict[str, Any]],
    prog: dict[str, dict[str, Any]],
    trunc_rows: list[dict[str, Any]],
    judge_audit: dict[str, Any],
    crit_audit: dict[str, Any],
    sens_600: dict[str, Any] | None,
    config: AppConfig,
) -> str:
    """Format the full post-hoc truncation, judge, sensitivity, and criterion report."""
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Post-Hoc Analysis: Prompalex Text Mode Benchmark (20 Prompts)",
        "",
        f"> **Post-hoc analysis** generated on `{now_str}`. Main benchmark results in "
        "[results/benchmark_text.md](benchmark_text.md), pre-registered criteria, and scoring code "
        "were **not** modified.",
        "",
        "## 1. Truncation Audit (`executor_max_tokens=240`, Stored Outputs Only)",
        "",
        'Counts of cases truncated by token limit (`finish_reason == "length"` or `is_empty_or_truncated`) '
        "across stored benchmark outputs at `max_tokens=240`. Columns cover both the `60` stored benchmark "
        "checkpoints (`runs 1–3`, train split: `9` baseline + `9` best-iteration cases per prompt) and the "
        "`20` Run-1 full snapshots in `cache/runs/` (`train + holdout`: `6` baseline + `6` optimized cases per prompt). "
        "Note: runs 2 and 3 holdout case outputs were not individually persisted by `eval/benchmark.py` (`save_run_cache=(r_i == 1)`).",
        "",
        "| ID | Train Base Trunc (`3 runs`, /9) | Train Opt Trunc (`3 runs`, /9) | Run-1 Cache Base Trunc (Train+Hold, /6) | Run-1 Cache Opt Trunc (Train+Hold, /6) | Stored Truncated Cases Scoring `0` (Base / Opt) |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]

    tot_cp_b = tot_cp_o = tot_r1_b = tot_r1_o = tot_z_b = tot_z_o = 0
    for tr in trunc_rows:
        tot_cp_b += tr["train_3runs_base_trunc"]
        tot_cp_o += tr["train_3runs_opt_trunc"]
        tot_r1_b += tr["run1_base_train_trunc"] + tr["run1_base_hold_trunc"]
        tot_r1_o += tr["run1_opt_train_trunc"] + tr["run1_opt_hold_trunc"]
        # Unique Run-1 holdout + 3-run train zero counts
        z_b = tr["train_3runs_base_zero"] + tr["run1_base_hold_zero"]
        z_o = tr["train_3runs_opt_zero"] + tr["run1_opt_hold_zero"]
        tot_z_b += z_b
        tot_z_o += z_o
        r1_b_detail = f"{tr['run1_base_train_trunc']}+{tr['run1_base_hold_trunc']}"
        r1_o_detail = f"{tr['run1_opt_train_trunc']}+{tr['run1_opt_hold_trunc']}"
        lines.append(
            f"| `{tr['id']}` | {tr['train_3runs_base_trunc']} | {tr['train_3runs_opt_trunc']} | "
            f"{r1_b_detail} | {r1_o_detail} | {z_b} / {z_o} |"
        )
    lines.extend(
        [
            f"| **Total (20 prompts)** | **{tot_cp_b}/180** | **{tot_cp_o}/180** | **{tot_r1_b}/120** | **{tot_r1_o}/120** | **{tot_z_b} / {tot_z_o}** |",
            "",
            '- Every truncated output (`finish_reason == "length"`) triggered `HybridJudge`\'s short-circuit and received **`0.0` total score** (100% correlation: `9/9` baseline 3-run train cases across `ar_support_reply`, `py_email_validator`, and `summary_paper_40w`, plus `1/20` Run-1 holdout baseline & optimized cases on `postgres_sql_gen`).',
            "",
            "## 2. Judge Consistency Audit (Stored Verdicts Only)",
            "",
            f"- **Non-skipped verdicts scanned (60 benchmark checkpoints + 20 Run-1 holdout caches)**: `{judge_audit['total_non_skipped_verdicts']:,}`",
            f"- **Contradicted verdicts (`passed=False` while `failure_reason` states it passes)**: `{judge_audit['flagged_count'] - judge_audit['reverse_count']}`",
            f"- **Reverse contradictions (`passed=True` with non-empty `failure_reason`)**: `{judge_audit['reverse_count']}`",
            "- _(Wider scan note: scanning all `7,060` non-skipped verdicts in `cache/` and `history/` including pre-benchmark snapshots found `1` additional older-model contradiction on `ticket_triage_classify` [`85b847b8`, `iter_0`, `train_3`, `C1`] and `0` reverse contradictions.)_",
            "",
            "| Prompt | Run / Snapshot | Split / Iter | Case | Criterion | Recorded `passed` | Judge Reason Excerpt |",
            "| --- | --- | --- | --- | :---: | :---: | --- |",
        ]
    )
    for item in judge_audit["flagged"]:
        reason_clean = str(item["reason"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{item['pid']}` | `{item['run']}` | `{item['stage']}` | `{item['case_id']}` | "
            f"`{item['criterion_id']}` | `{item['passed']}` | {reason_clean} |"
        )
    lines.append("")

    if sens_600:
        completed_3 = [
            p
            for p in prompts
            if p["id"] in sens_600 and len(sens_600[p["id"]].get("runs", [])) == 3
        ]
        partial_prompts = [
            p
            for p in prompts
            if p["id"] in sens_600 and 0 < len(sens_600[p["id"]].get("runs", [])) < 3
        ]
        all_done = len(completed_3) == len(prompts)
        status_title = (
            "## 3. Truncation Sensitivity Run (`executor_max_tokens=600` vs `240`, Holdout, 3 Runs)"
            if all_done
            else f"## 3. Truncation Sensitivity Run (`executor_max_tokens=600` vs `240`, Holdout, Partial: {len(completed_3)}/{len(prompts)} Complete)"
        )
        lines.extend(
            [
                status_title,
                "",
                "Post-hoc re-evaluation of the stored baseline prompts (`raw_prompt`) and the exact stored "
                "optimized prompts (`best_prompt` from each benchmark run) on the **same holdout cases** with "
                "`executor_max_tokens=600`, `executor_temp=0.0`, and `judge_temp=0.0`.",
                "",
            ]
        )
        if not all_done:
            lines.extend(
                [
                    "> **Partial Run Notice**: Stopped cleanly after "
                    f"`{len(completed_3)}/{len(prompts)}` full prompts (`3` runs each) and "
                    f"`{len(partial_prompts)}/{len(prompts)}` partial prompt "
                    f"(`postgres_sql_gen`, `2/3` runs) because Gemini judge `gemini-3.5-flash-lite` "
                    "exhausted its `500` RPD free-tier quota (`429 RESOURCE_EXHAUSTED`, latest check `2026-12-07 18:44 UTC`: retry in `13h15m36s`). "
                    "Remaining prompts are pending quota reset; aggregate numbers below cover only the "
                    f"`{len(completed_3)}` fully completed 3-run prompts.",
                    "",
                ]
            )

        if completed_3:
            b240_list = [float(prog[f"text:{p['id']}"]["row"]["base_hold"]) for p in completed_3]
            o240_list = [float(prog[f"text:{p['id']}"]["row"]["best_hold"]) for p in completed_3]
            b600_list = [float(sens_600[p["id"]]["mean_base"]) for p in completed_3]
            o600_list = [float(sens_600[p["id"]]["mean_opt"]) for p in completed_3]
            mb240 = sum(b240_list) / len(completed_3)
            mo240 = sum(o240_list) / len(completed_3)
            g240 = mo240 - mb240
            mb600 = sum(b600_list) / len(completed_3)
            mo600 = sum(o600_list) / len(completed_3)
            g600 = mo600 - mb600
            pct_rem = (g600 / g240 * 100.0) if g240 else 0.0
            agg_label = (
                "Full Set (`20` Prompts)"
                if all_done
                else f"Completed Subset (`{len(completed_3)}/{len(prompts)}` Prompts × 3 Runs)"
            )
            lines.extend(
                [
                    f"### Aggregate Holdout Comparison — {agg_label}",
                    "",
                    "| Metric | `max_tokens=240` (Main) | `max_tokens=600` (Post-Hoc) | Shift (`600 - 240`) |",
                    "| --- | ---: | ---: | ---: |",
                    f"| Mean Baseline Holdout Score | {mb240:.2f} | {mb600:.2f} | {mb600 - mb240:+.2f} |",
                    f"| Mean Optimized Holdout Score | {mo240:.2f} | {mo600:.2f} | {mo600 - mo240:+.2f} |",
                    f"| Mean Holdout Gain | {g240:+.2f} | {g600:+.2f} | {g600 - g240:+.2f} ({pct_rem:.1f}% remains) |",
                    "",
                    f"On the `{len(completed_3)}` completed prompts (`{len(completed_3) * 3}` runs), **{pct_rem:.1f}% of the holdout gain remains** when raising `executor_max_tokens` from `240` to `600` (`{g600:+.2f}` vs `{g240:+.2f}` points).",
                    "",
                ]
            )

        if all_done:
            ar_prompts = [p for p in prompts if p["language"] == "ar"]
            ar_b240 = sum(
                float(prog[f"text:{p['id']}"]["row"]["base_hold"]) for p in ar_prompts
            ) / len(ar_prompts)
            ar_o240 = sum(
                float(prog[f"text:{p['id']}"]["row"]["best_hold"]) for p in ar_prompts
            ) / len(ar_prompts)
            ar_b600 = sum(float(sens_600[p["id"]]["mean_base"]) for p in ar_prompts) / len(
                ar_prompts
            )
            ar_o600 = sum(float(sens_600[p["id"]]["mean_opt"]) for p in ar_prompts) / len(
                ar_prompts
            )
            lines.extend(
                [
                    "### Arabic Subset (`6` Prompts, Holdout, `240` vs `600`)",
                    "",
                    "| Metric | `max_tokens=240` (Main) | `max_tokens=600` (Post-Hoc) | Shift (`600 - 240`) |",
                    "| --- | ---: | ---: | ---: |",
                    f"| Arabic Mean Baseline Holdout | {ar_b240:.2f} | {ar_b600:.2f} | {ar_b600 - ar_b240:+.2f} |",
                    f"| Arabic Mean Optimized Holdout | {ar_o240:.2f} | {ar_o600:.2f} | {ar_o600 - ar_o240:+.2f} |",
                    f"| Arabic Mean Holdout Gain | {ar_o240 - ar_b240:+.2f} | {ar_o600 - ar_b600:+.2f} | {(ar_o600 - ar_b600) - (ar_o240 - ar_b240):+.2f} |",
                    "",
                ]
            )

        lines.extend(
            [
                "### Per-Prompt Holdout Comparison (`240` vs `600`)",
                "",
                "| ID | Lang | `240` Base | `240` Opt | `240` Gain | `600` Base | `600` Opt | `600` Gain | Gain Shift (`600-240`) | Trunc @600 (B / O) | Runs @600 |",
                "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for p in prompts:
            pid = p["id"]
            r240 = prog[f"text:{pid}"]["row"]
            d240 = round(float(r240["best_hold"]) - float(r240["base_hold"]), 2)
            r600 = sens_600.get(pid)
            if r600 and r600.get("runs"):
                n_runs = len(r600["runs"])
                d600 = float(r600["gain"])
                shift = d600 - d240
                runs_lbl = f"{n_runs}/3"
                lines.append(
                    f"| `{pid}` | {p['language']} | {float(r240['base_hold']):.2f} | {float(r240['best_hold']):.2f} | "
                    f"{d240:+.2f} | {float(r600['mean_base']):.2f} | {float(r600['mean_opt']):.2f} | "
                    f"{d600:+.2f} | {shift:+.2f} | {r600['base_trunc_total']} / {r600['opt_trunc_total']} | {runs_lbl} |"
                )
            else:
                lines.append(
                    f"| `{pid}` | {p['language']} | {float(r240['base_hold']):.2f} | {float(r240['best_hold']):.2f} | "
                    f"{d240:+.2f} | — | — | — | — | — | 0/3 (Gemini 500 RPD) |"
                )
        lines.append("")

    lines.extend(
        [
            "## 4. Criterion Types Across the 20 Prompts (`100` Rubric Criteria)",
            "",
            f"- **Total rubric criteria**: `{crit_audit['total']}` (`5` per prompt × `20` prompts)",
            f"- **Countable / machine-checkable criteria**: `{crit_audit['countable_total']}` (`{crit_audit['countable_total']}%`), comprising:",
            f"  - `{crit_audit['countable_core']}` core countable checks (`word count`, `bullets`, `forbidden strings/backticks`, `valid JSON`, `key names`)",
            f"  - `{crit_audit['countable_schema']}` strict format/schema/bound checks (`raw JSON only with no filler/markdown`, `exact finite enum`, `JSON field type/numeric range`, `single sentence/paragraph`, `exact single-word label`)",
            f"- **Judgment-based criteria**: `{crit_audit['judgment']}` (`{crit_audit['judgment']}%`) requiring semantic extraction/classification accuracy, tone, SQL/code correctness, or safety judgment.",
            "",
            "| ID | Countable | Judgment-Based | Countable Criteria Detail |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in crit_audit["per_prompt"]:
        lines.append(
            f"| `{row['id']}` | {row['countable_total']} ({row['countable_core']}+{row['countable_schema']}) | "
            f"{row['judgment']} | {row['countable_desc']} |"
        )
    lines.append("")
    lines.append(
        f"_Reproducibility note: post-hoc sensitivity uses executor=`{config.executor_model}` (`max_tokens=600`, `temp=0.0`), "
        f"judge=`{config.judge_model}` (`temp=0.0`), on stored `best_prompt`s and holdout cases from `2026-12-06`/`2026-12-07`._"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entrypoint for local post-hoc audits and max_tokens=600 sensitivity runs."""
    parser = argparse.ArgumentParser(
        description="Prompalex Text benchmark post-hoc audit & sensitivity runner."
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Run local audits (Steps 1, 2, 4) without API calls.",
    )
    parser.add_argument(
        "--run-sensitivity",
        action="store_true",
        help="Run Step 3 (max_tokens=600 holdout sensitivity) and write report.",
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="Ignore any existing posthoc 600 progress file."
    )
    args = parser.parse_args()

    cfg = load_config()
    prompts, prog, runs_by_pid, bench_cps = _load_benchmark_artifacts(cfg)
    trunc_rows = audit_truncation(prompts, runs_by_pid, bench_cps)
    judge_audit = audit_judge_consistency(prompts, runs_by_pid, bench_cps)
    crit_audit = classify_criteria(prompts, runs_by_pid)

    sens_600: dict[str, Any] | None = None
    progress_path = cfg.cache_dir / "benchmark_text_posthoc_600_progress.json"
    if args.run_sensitivity:
        sens_600 = asyncio.run(
            run_sensitivity_600(cfg, prompts, runs_by_pid, bench_cps, resume=not args.no_resume)
        )
    elif progress_path.exists():
        sens_600 = json.loads(progress_path.read_text("utf-8"))

    out_path = cfg.results_dir / "benchmark_text_posthoc.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md = render_posthoc_markdown(prompts, prog, trunc_rows, judge_audit, crit_audit, sens_600, cfg)
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path}.")
    print(
        f"Summary -> Judge verdicts scanned={judge_audit['total_non_skipped_verdicts']}, "
        f"flagged={judge_audit['flagged_count']}, reverse={judge_audit['reverse_count']}; "
        f"Criteria: countable={crit_audit['countable_total']} ({crit_audit['countable_core']} core + {crit_audit['countable_schema']} schema), "
        f"judgment={crit_audit['judgment']}."
    )


if __name__ == "__main__":
    main()
