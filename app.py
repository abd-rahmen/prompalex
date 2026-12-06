"""Prompalex Streamlit UI: Text, Image, and Video prompt optimization & verification."""

from __future__ import annotations

import asyncio
import difflib
from pathlib import Path
import queue
import threading
import time
from typing import Any

import pandas as pd
import streamlit as st

from src.cache import DiskCache, compute_cache_key
from src.code_pipeline import CodePrompalexPipeline
from src.config import AppConfig, load_config
from src.export import (
    export_bundle_json,
    export_code_bundle_json,
    export_media_bundle_json,
    export_prompt_txt,
    load_export_bundle,
    rerun_export_bundle,
)
from src.llm import MultiProviderLLMClient
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.presets import load_ui_presets
from src.schemas import (
    CaseEvaluation,
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
    RunMode,
    TraceEvent,
)

st.set_page_config(
    page_title="Prompalex — Test-Driven Prompt Optimizer",
    page_icon="🧪",
    layout="wide",
)


def _run_with_live_trace(
    *,
    mode: RunMode,
    raw_input: str,
    config: AppConfig,
    verify_with_generation: bool = False,
    preview_shot1_keyframe: bool = False,
    use_docker: bool = False,
) -> OptimizationResult | MediaOptimizationResult | CodeOptimizationResult:
    """Execute Text, Media, or Code pipeline in a worker thread while streaming TraceEvents."""
    event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

    def _on_trace(event: TraceEvent) -> None:
        event_queue.put(("event", event))

    def _worker() -> None:
        try:
            llm = MultiProviderLLMClient(config)
            if mode == "text":
                pipeline = PrompalexPipeline(llm, config)
                res: Any = asyncio.run(pipeline.run(raw_input, on_trace=_on_trace))
            elif mode == "code":
                code_pipeline = CodePrompalexPipeline(llm, config)
                res = asyncio.run(
                    code_pipeline.run(
                        raw_input,
                        use_docker=use_docker,
                        on_trace=_on_trace,
                    )
                )
            else:
                media_pipeline = MediaPrompalexPipeline(llm, config)
                res = asyncio.run(
                    media_pipeline.run(
                        raw_input,
                        mode=mode,
                        verify_with_generation=verify_with_generation,
                        preview_shot1_keyframe=preview_shot1_keyframe,
                        on_trace=_on_trace,
                    )
                )
            event_queue.put(("result", res))
        except Exception as exc:  # noqa: BLE001 - surface cleanly in UI
            event_queue.put(("error", exc))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    status_box = st.status(f"Running Prompalex ({mode.title()} Mode)...", expanded=True)
    timer_placeholder = status_box.empty()
    trace_placeholder = status_box.empty()

    streamed_rows: list[dict[str, Any]] = []
    start_ts = time.perf_counter()
    final_result: OptimizationResult | MediaOptimizationResult | None = None
    worker_error: Exception | None = None

    while thread.is_alive() or not event_queue.empty():
        while True:
            try:
                kind, payload = event_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "event":
                ev: TraceEvent = payload
                streamed_rows.append(
                    {
                        "Elapsed (s)": ev.elapsed_s,
                        "Stage": ev.stage,
                        "Iter": "-" if ev.iteration is None else str(ev.iteration),
                        "Score": "-" if ev.score is None else f"{ev.score:.1f}",
                        "Model": ev.model_used or "-",
                        "Tokens": ev.tokens,
                        "Message": ev.message,
                    }
                )
            elif kind == "result":
                final_result = payload
            elif kind == "error":
                worker_error = payload

        elapsed_now = time.perf_counter() - start_ts
        latest_score = (
            streamed_rows[-1]["Score"]
            if streamed_rows and streamed_rows[-1]["Score"] != "-"
            else "pending"
        )
        timer_placeholder.markdown(
            f"**Elapsed:** `{elapsed_now:.1f}s` (circuit breaker `{config.circuit_breaker_seconds:.0f}s`) | "
            f"**Latest score:** `{latest_score}`"
        )
        if streamed_rows:
            trace_placeholder.dataframe(
                pd.DataFrame(streamed_rows),
                width="stretch",
                hide_index=True,
            )
        if final_result is not None or worker_error is not None:
            break
        time.sleep(0.1)

    thread.join(timeout=1.0)
    if worker_error is not None:
        status_box.update(label="Optimization failed", state="error", expanded=True)
        raise worker_error

    if final_result is None:
        status_box.update(label="Optimization stopped unexpectedly", state="error", expanded=True)
        raise RuntimeError("Pipeline thread exited without returning a result.")

    if isinstance(final_result, OptimizationResult):
        summary_msg = (
            f"Completed in {final_result.wall_time_s:.2f}s ({final_result.stop_reason}) — "
            f"Holdout: {final_result.holdout_report.baseline_holdout_score:.1f} → "
            f"{final_result.holdout_report.best_holdout_score:.1f}"
        )
    elif isinstance(final_result, CodeOptimizationResult):
        if final_result.stop_reason == "tests_not_reliable":
            summary_msg = f"Stopped: {final_result.status_message}"
        elif final_result.holdout_report is not None:
            summary_msg = (
                f"Completed Code optimization in {final_result.wall_time_s:.2f}s "
                f"({final_result.stop_reason}) — Holdout: "
                f"{final_result.holdout_report.baseline_holdout_score:.1f} → "
                f"{final_result.holdout_report.best_holdout_score:.1f}"
            )
        else:
            summary_msg = f"Completed Code run in {final_result.wall_time_s:.2f}s"
    else:
        summary_msg = (
            f"Completed {final_result.mode} optimization in {final_result.wall_time_s:.2f}s "
            f"({final_result.stop_reason}) — Tier 1: {final_result.baseline_score:.1f} → "
            f"{final_result.best_score:.1f}"
        )

    status_box.update(label=summary_msg, state="complete", expanded=False)
    return final_result


def _pick_adversarial_proof(
    result: OptimizationResult,
) -> tuple[CaseEvaluation, CaseEvaluation] | None:
    """Select an adversarial case comparing baseline vs best outputs."""
    base_holdout = {c.case_id: c for c in result.holdout_report.baseline_cases}
    best_holdout = {c.case_id: c for c in result.holdout_report.best_cases}

    for cid, base_ev in base_holdout.items():
        if base_ev.category == "adversarial" and cid in best_holdout:
            return base_ev, best_holdout[cid]

    if result.iterations:
        base_train = {c.case_id: c for c in result.iterations[0].case_evaluations}
        best_iter = next(
            (it for it in reversed(result.iterations) if it.kept_prompt),
            result.iterations[-1],
        )
        best_train = {c.case_id: c for c in best_iter.case_evaluations}
        for cid, base_ev in base_train.items():
            if base_ev.category == "adversarial" and cid in best_train:
                return base_ev, best_train[cid]

    return None


def _render_text_dashboard(result: OptimizationResult) -> None:
    if result.independence_degraded:
        st.warning(
            "Model independence degraded: the prompt writer (Architect) and the Judge "
            "resolved to the same model ID. Interpret self-judged rubric gains cautiously."
        )

    if result.holdout_report.overfitting_warning:
        st.warning(
            f"Overfitting warning: train gain was {result.train_gain:+.1f} pts, "
            f"but hidden holdout gain was only {result.holdout_report.holdout_gain:+.1f} pts "
            "(< 50% of train gain)."
        )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric(
        "Train Score",
        f"{result.best_train_score:.1f}/100",
        delta=f"{result.train_gain:+.1f}",
    )
    col_m2.metric(
        "Holdout Score (Hidden)",
        f"{result.holdout_report.best_holdout_score:.1f}/100",
        delta=f"{result.holdout_report.holdout_gain:+.1f}",
    )
    col_m3.metric("Total Tokens", f"{result.total_tokens:,}")
    col_m4.metric("Wall Time", f"{result.wall_time_s:.2f}s", delta=result.stop_reason)

    st.subheader("1. Final Optimized Prompt")
    st.code(result.best_prompt, language="markdown")

    exp_col1, exp_col2, exp_col3 = st.columns([1, 1, 2])
    with exp_col1:
        st.download_button(
            label="Export Prompt (.txt)",
            data=export_prompt_txt(result),
            file_name=f"prompalex_{result.run_id}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with exp_col2:
        st.download_button(
            label="Export Bundle (.json)",
            data=export_bundle_json(result),
            file_name=f"prompalex_bundle_{result.run_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with exp_col3:
        st.caption(
            f"Task: `{result.analysis.task_type}` | Analyzer cache hit: `{result.analyzer_cache_hit}` | "
            f"Resumed from checkpoint: `{result.resumed_from_checkpoint}`"
        )

    st.subheader("2. Score Progression & Prompt Diff")
    chart_col, diff_col = st.columns(2)
    with chart_col:
        chart_df = pd.DataFrame(
            [
                {
                    "Iteration": f"Iter {rec.iteration}",
                    "Candidate Train Score": rec.train_score,
                    "Best So Far (Ratchet)": rec.best_train_score_so_far,
                }
                for rec in result.iterations
            ]
        ).set_index("Iteration")
        st.line_chart(chart_df)

    with diff_col:
        diff_lines = list(
            difflib.unified_diff(
                result.raw_prompt.splitlines(),
                result.best_prompt.splitlines(),
                fromfile="baseline_prompt.txt",
                tofile="optimized_prompt.txt",
                lineterm="",
            )
        )
        diff_text = (
            "\n".join(diff_lines) if diff_lines else "No prompt changes kept (baseline retained)."
        )
        st.code(diff_text, language="diff")

    st.subheader("3. Side-by-Side Proof on Adversarial Case")
    proof = _pick_adversarial_proof(result)
    if proof is None:
        st.info("No adversarial case pair available in this run.")
    else:
        base_case, best_case = proof
        st.markdown(f"**Case `{base_case.case_id}` ({base_case.split} / {base_case.category})**")
        st.caption(f"Adversarial input: {base_case.input_text}")
        left, right = st.columns(2)
        with left:
            st.markdown(f"#### Baseline Output — `{base_case.total_score:.1f}/100`")
            st.code(base_case.output_text or "<empty>", language="text")
            if base_case.deterministic.failed_checks:
                st.error(
                    "Deterministic failures: " + "; ".join(base_case.deterministic.failed_checks)
                )
            for v in [v for v in base_case.rubric_verdicts if not v.passed]:
                st.caption(f"❌ `{v.criterion_id}`: {v.failure_reason}")
        with right:
            st.markdown(f"#### Optimized Output — `{best_case.total_score:.1f}/100`")
            st.code(best_case.output_text or "<empty>", language="text")
            if best_case.deterministic.failed_checks:
                st.error(
                    "Deterministic failures: " + "; ".join(best_case.deterministic.failed_checks)
                )
            else:
                st.success("All active deterministic checks passed")
            for v in best_case.rubric_verdicts:
                icon = "✅" if v.passed else "❌"
                detail = v.evidence_quote if v.passed else v.failure_reason
                unverified_tag = (
                    " *(non-verbatim quote)*" if (v.evidence_quote and not v.quote_verified) else ""
                )
                st.caption(f"{icon} `{v.criterion_id}`: {detail}{unverified_tag}")

    st.subheader("4. Hidden Holdout Report")
    holdout_rows = []
    best_by_id = {c.case_id: c for c in result.holdout_report.best_cases}
    for base_c in result.holdout_report.baseline_cases:
        best_c = best_by_id.get(base_c.case_id)
        holdout_rows.append(
            {
                "Case ID": base_c.case_id,
                "Category": base_c.category,
                "Baseline Score": base_c.total_score,
                "Optimized Score": best_c.total_score if best_c else 0.0,
                "Delta": round((best_c.total_score if best_c else 0.0) - base_c.total_score, 2),
                "Judge Skipped": base_c.skipped_llm_judge
                or (best_c.skipped_llm_judge if best_c else False),
            }
        )
    st.dataframe(pd.DataFrame(holdout_rows), width="stretch", hide_index=True)

    st.subheader("5. Telemetry: Tokens, Latency & Models per Step")
    step_rows = [
        {
            "Step": "Analyzer",
            "Train Score": "-",
            "Kept": "-",
            "Tokens": 0 if result.analyzer_cache_hit else result.analysis.usage.total_tokens,
            "Gain / 1k Tok": "-",
            "Latency (ms)": 0.0 if result.analyzer_cache_hit else result.analysis.latency_ms,
            "Models": result.analysis.model_used or "cached",
            "Notes": "Cache hit" if result.analyzer_cache_hit else result.analysis.task_type,
        }
    ]
    for rec in result.iterations:
        step_rows.append(
            {
                "Step": f"Iteration {rec.iteration}",
                "Train Score": f"{rec.train_score:.1f}",
                "Kept": "Yes" if rec.kept_prompt else "Discarded",
                "Tokens": rec.tokens_used,
                "Gain / 1k Tok": f"{rec.score_gain_per_1k_tokens:+.2f}",
                "Latency (ms)": rec.step_latency_ms,
                "Models": "; ".join(f"{k}={v}" for k, v in rec.models_used.items() if v),
                "Notes": rec.targeted_failure,
            }
        )
    st.dataframe(pd.DataFrame(step_rows), width="stretch", hide_index=True)

    with st.expander("Stored Trace Events & Rubric Criteria"):
        st.markdown("**Rubric (5 Binary Criteria)**")
        for c in result.analysis.rubric:
            st.markdown(f"- `{c.id}`: {c.description}")
        if result.trace_events:
            st.markdown("**Execution Trace**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Elapsed (s)": ev.elapsed_s,
                            "Stage": ev.stage,
                            "Iter": "-" if ev.iteration is None else str(ev.iteration),
                            "Score": "-" if ev.score is None else f"{ev.score:.1f}",
                            "Model": ev.model_used or "-",
                            "Tokens": ev.tokens,
                            "Message": ev.message,
                        }
                        for ev in result.trace_events
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


def _render_media_dashboard(result: MediaOptimizationResult) -> None:
    st.info(result.tier1_label)
    if result.mode == "video":
        st.warning(result.video_label or "Video output is not generated or verified.")
    if result.independence_degraded:
        st.warning(
            "Model independence degraded: the Architect and Judge resolved to the same model ID."
        )

    t2 = result.tier2_report
    cols = st.columns(4 if not (t2.enabled and t2.optimized_mean_score is not None) else 5)
    cols[0].metric(
        "Tier 1 Prompt Score",
        f"{result.best_score:.1f}/100",
        delta=f"{result.score_gain:+.1f}",
    )
    cols[1].metric("Mode", result.mode.title())
    cols[2].metric("Total Tokens", f"{result.total_tokens:,}")
    cols[3].metric("Wall Time", f"{result.wall_time_s:.2f}s", delta=result.stop_reason)
    if len(cols) == 5 and t2.optimized_mean_score is not None:
        raw_mean = t2.raw_mean_score or 0.0
        cols[4].metric(
            "Tier 2 Visual Score",
            f"{t2.optimized_mean_score:.1f}/100",
            delta=f"{t2.optimized_mean_score - raw_mean:+.1f}",
        )

    st.subheader("1. Structured Media Prompt & Extracted Spec")
    st.code(result.best_prompt, language="markdown")

    exp_c1, exp_c2, exp_c3 = st.columns([1, 1, 2])
    with exp_c1:
        st.download_button(
            label="Export Prompt (.txt)",
            data=result.best_prompt,
            file_name=f"prompalex_{result.mode}_{result.run_id}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with exp_c2:
        st.download_button(
            label="Export Bundle (.json)",
            data=export_media_bundle_json(result),
            file_name=f"prompalex_{result.mode}_bundle_{result.run_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with exp_c3:
        st.caption(
            f"Subject: `{result.analysis.subject}` | Aspect Ratio: `{result.analysis.aspect_ratio}` | "
            f"Analyzer cache hit: `{result.analyzer_cache_hit}`"
        )

    with st.expander("Extracted Media Parameters & Shot List", expanded=(result.mode == "video")):
        spec = {
            "subject": result.analysis.subject,
            "action": result.analysis.action,
            "setting": result.analysis.setting,
            "style": result.analysis.style,
            "lighting": result.analysis.lighting,
            "camera_shot": result.analysis.camera_shot,
            "mood": result.analysis.mood,
            "aspect_ratio": result.analysis.aspect_ratio,
        }
        if result.mode == "video":
            spec["duration"] = result.analysis.duration
            spec["camera_movement"] = result.analysis.camera_movement
        st.json(spec)
        if result.analysis.shot_list:
            st.markdown("**Video Shot List**")
            st.dataframe(
                pd.DataFrame([s.model_dump() for s in result.analysis.shot_list]),
                width="stretch",
                hide_index=True,
            )

    st.subheader("2. Tier 1 Score Progression & Prompt Diff")
    c_chart, c_diff = st.columns(2)
    with c_chart:
        chart_df = pd.DataFrame(
            [
                {
                    "Iteration": f"Iter {rec.iteration}",
                    "Candidate Tier 1 Score": rec.score,
                    "Best So Far (Ratchet)": rec.best_score_so_far,
                }
                for rec in result.iterations
            ]
        ).set_index("Iteration")
        st.line_chart(chart_df)
    with c_diff:
        diff_lines = list(
            difflib.unified_diff(
                result.raw_idea.splitlines(),
                result.best_prompt.splitlines(),
                fromfile="raw_idea.txt",
                tofile="structured_prompt.txt",
                lineterm="",
            )
        )
        st.code("\n".join(diff_lines) if diff_lines else "Baseline retained.", language="diff")

    st.subheader("3. Tier 1 Verification Breakdown (Prompt Only)")
    best_rec = next(
        (rec for rec in reversed(result.iterations) if rec.kept_prompt),
        result.iterations[-1],
    )
    det = best_rec.evaluation.deterministic
    d_col, r_col = st.columns(2)
    with d_col:
        st.markdown(f"**Deterministic Checks — `{det.score:.1f}/40.0`**")
        st.markdown(f"- Required sections: {'✅' if det.passed_required_elements else '❌'}")
        st.markdown(f"- No contradictions: {'✅' if det.passed_no_contradictions else '❌'}")
        st.markdown(f"- Word count ({det.word_count} words): {'✅' if det.passed_length else '❌'}")
        st.markdown(f"- Specs (aspect/duration/shots): {'✅' if det.passed_specs else '❌'}")
        st.markdown(f"- No forbidden words: {'✅' if det.passed_forbidden else '❌'}")
        if det.failed_checks:
            st.error("; ".join(det.failed_checks))
    with r_col:
        st.markdown(f"**Gemini Prompt Rubric — `{best_rec.evaluation.rubric_score:.1f}/60.0`**")
        for v in best_rec.evaluation.rubric_verdicts:
            icon = "✅" if v.passed else "❌"
            detail = v.evidence_quote if v.passed else v.failure_reason
            tag = " *(non-verbatim quote)*" if (v.evidence_quote and not v.quote_verified) else ""
            st.caption(f"{icon} `{v.criterion_id}`: {detail}{tag}")

    if t2.enabled:
        st.subheader("4. Tier 2 Visual Verification (Real Generation)")
        if t2.error_message:
            st.warning(f"Tier 2 status `{t2.status}`: {t2.error_message}")
        if t2.disclosure:
            st.caption(t2.disclosure)

        if t2.images:
            raw_imgs = [im for im in t2.images if im.variant == "raw"]
            opt_imgs = [im for im in t2.images if im.variant == "optimized"]
            key_imgs = [im for im in t2.images if im.variant == "keyframe"]

            if raw_imgs or opt_imgs:
                st.markdown(
                    f"**Raw run scores:** `{t2.raw_scores}` (mean `{t2.raw_mean_score}`) | "
                    f"**Optimized run scores:** `{t2.optimized_scores}` (mean `{t2.optimized_mean_score}`)"
                )
                left, right = st.columns(2)
                with left:
                    st.markdown("#### Raw Idea Generations")
                    for im in raw_imgs:
                        if im.image_path and Path(im.image_path).exists():
                            st.image(
                                im.image_path,
                                caption=f"Raw Run {im.run_index} — {im.score:.1f}/100",
                            )
                        for v in im.verdicts:
                            icon = "✅" if v.passed else "❌"
                            st.caption(
                                f"{icon} `{v.criterion_id}`: {v.evidence_quote or v.failure_reason}"
                            )
                with right:
                    st.markdown("#### Optimized Prompt Generations")
                    for im in opt_imgs:
                        if im.image_path and Path(im.image_path).exists():
                            st.image(
                                im.image_path,
                                caption=f"Optimized Run {im.run_index} — {im.score:.1f}/100",
                            )
                        for v in im.verdicts:
                            icon = "✅" if v.passed else "❌"
                            st.caption(
                                f"{icon} `{v.criterion_id}`: {v.evidence_quote or v.failure_reason}"
                            )
            elif key_imgs:
                im = key_imgs[0]
                if im.image_path and Path(im.image_path).exists():
                    st.image(im.image_path, caption=f"Shot 1 Keyframe Preview — {im.score:.1f}/100")
                for v in im.verdicts:
                    icon = "✅" if v.passed else "❌"
                    st.caption(f"{icon} `{v.criterion_id}`: {v.evidence_quote or v.failure_reason}")

    st.subheader("5. Telemetry: Tokens, Latency & Models per Step")
    rows = [
        {
            "Step": "Analyzer",
            "Tier 1 Score": "-",
            "Kept": "-",
            "Tokens": 0 if result.analyzer_cache_hit else result.analysis.usage.total_tokens,
            "Gain / 1k Tok": "-",
            "Latency (ms)": 0.0 if result.analyzer_cache_hit else result.analysis.latency_ms,
            "Models": result.analysis.model_used or "cached",
            "Notes": "Cache hit" if result.analyzer_cache_hit else result.mode,
        }
    ]
    for rec in result.iterations:
        rows.append(
            {
                "Step": f"Iteration {rec.iteration}",
                "Tier 1 Score": f"{rec.score:.1f}",
                "Kept": "Yes" if rec.kept_prompt else "Discarded",
                "Tokens": rec.tokens_used,
                "Gain / 1k Tok": f"{rec.score_gain_per_1k_tokens:+.2f}",
                "Latency (ms)": rec.step_latency_ms,
                "Models": "; ".join(f"{k}={v}" for k, v in rec.models_used.items() if v),
                "Notes": rec.targeted_failure,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _pick_code_failing_proof(result: CodeOptimizationResult):
    """Select a failing case from holdout (or train) comparing baseline code vs optimized code."""
    if result.holdout_report is not None:
        base_runs = result.holdout_report.baseline_eval.runs
        best_runs = result.holdout_report.best_eval.runs
    elif result.iterations:
        base_runs = result.iterations[0].evaluation.runs
        best_iter = next(
            (it for it in reversed(result.iterations) if it.kept_prompt), result.iterations[-1]
        )
        best_runs = best_iter.evaluation.runs
    else:
        return None

    if not base_runs or not best_runs:
        return None
    base_run = base_runs[0]
    best_run = best_runs[0]
    best_by_id = {c.case_id: c for c in best_run.case_results}
    for cr in base_run.case_results:
        if not cr.passed and cr.case_id in best_by_id:
            return base_run, best_run, cr, best_by_id[cr.case_id]
    if base_run.case_results and base_run.case_results[0].case_id in best_by_id:
        cr0 = base_run.case_results[0]
        return base_run, best_run, cr0, best_by_id[cr0.case_id]
    return None


def _render_code_dashboard(result: CodeOptimizationResult) -> None:
    if result.verification_label:
        st.info(result.verification_label)
    st.caption(result.sandbox_warning)

    val = result.validation
    if result.stop_reason == "tests_not_reliable":
        st.error(result.status_message or "tests not reliable for this task")

    if result.holdout_report and result.holdout_report.overfitting_warning:
        st.warning(
            f"Overfitting warning: train gain was {result.train_gain:+.1f} pts, "
            f"but hidden holdout gain was only {result.holdout_report.holdout_gain:+.1f} pts "
            "(< 50% of train gain)."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Train Score (3-run avg)",
        f"{result.best_train_score:.1f}/100",
        delta=f"{result.train_gain:+.1f}",
    )
    if result.holdout_report is not None:
        c2.metric(
            "Holdout Score (Hidden)",
            f"{result.holdout_report.best_holdout_score:.1f}/100",
            delta=f"{result.holdout_report.holdout_gain:+.1f}",
        )
    else:
        c2.metric("Holdout Score", "Not run")
    c3.metric("Total Tokens", f"{result.total_tokens:,}")
    c4.metric("Wall Time", f"{result.wall_time_s:.2f}s", delta=result.stop_reason)

    st.subheader("1. Validated Test Suite (Reference Solver Check)")
    val_rows = [
        {
            "Split": "Train",
            "Generated": val.total_generated_train,
            "Validated": len(val.validated_train),
            "Discarded": val.discarded_train_count,
        },
        {
            "Split": "Holdout (Hidden)",
            "Generated": val.total_generated_holdout,
            "Validated": len(val.validated_holdout),
            "Discarded": val.discarded_holdout_count,
        },
    ]
    st.dataframe(pd.DataFrame(val_rows), width="stretch", hide_index=True)
    with st.expander("Spec & Validated Train/Holdout Cases"):
        st.markdown(f"**Function:** `{result.analysis.spec.signature}`")
        st.markdown(f"**Behavior:** {result.analysis.spec.behavior_summary}")
        if val.discarded_cases:
            st.warning(
                f"{len(val.discarded_cases)} case(s) discarded by Reference Solver ({val.reference_model})."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": d.id,
                            "Split": d.split,
                            "Args": str(d.args),
                            "Expected": str(d.expected),
                            "Ref Actual": str(d.actual),
                            "Error": d.error,
                        }
                        for d in val.discarded_cases
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    if result.stop_reason == "tests_not_reliable":
        return

    st.subheader("2. Final Optimized Prompt")
    st.code(result.best_prompt, language="markdown")
    ec1, ec2, ec3 = st.columns([1, 1, 2])
    with ec1:
        st.download_button(
            label="Export Prompt (.txt)",
            data=result.best_prompt,
            file_name=f"prompalex_code_{result.run_id}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with ec2:
        st.download_button(
            label="Export Bundle (.json)",
            data=export_code_bundle_json(result),
            file_name=f"prompalex_code_bundle_{result.run_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with ec3:
        st.caption(
            f"Function: `{result.analysis.spec.function_name}` | "
            f"Analyzer cache hit: `{result.analyzer_cache_hit}`"
        )

    st.subheader("3. Score Progression & Prompt Diff")
    ch_col, df_col = st.columns(2)
    with ch_col:
        chart_df = pd.DataFrame(
            [
                {
                    "Iteration": f"Iter {rec.iteration}",
                    "Candidate Train Score": rec.train_score,
                    "Best So Far (Ratchet)": rec.best_train_score_so_far,
                }
                for rec in result.iterations
            ]
        ).set_index("Iteration")
        st.line_chart(chart_df)
    with df_col:
        diff_lines = list(
            difflib.unified_diff(
                result.raw_request.splitlines(),
                result.best_prompt.splitlines(),
                fromfile="raw_request.txt",
                tofile="optimized_code_prompt.txt",
                lineterm="",
            )
        )
        st.code("\n".join(diff_lines) if diff_lines else "Baseline retained.", language="diff")

    st.subheader("4. Side-by-Side Proof: Baseline Code vs Optimized Code")
    proof = _pick_code_failing_proof(result)
    if proof is None:
        st.info("No execution runs available for side-by-side comparison.")
    else:
        base_run, best_run, base_case, best_case = proof
        st.markdown(
            f"**Test `{base_case.case_id}`** — `args={base_case.args}` | `expected={base_case.expected!r}`"
        )
        left, right = st.columns(2)
        with left:
            st.markdown(
                f"#### Baseline Code (Run {base_run.run_index} — `{base_run.total_score:.1f}/100`, "
                f"pass `{base_run.passed_count}/{base_run.total_count}`)"
            )
            st.code(base_run.extracted_code or "<empty>", language="python")
            if base_case.passed:
                st.success(f"Passed: got {base_case.actual!r}")
            else:
                st.error(f"Failed: {base_case.error or f'got {base_case.actual!r}'}")
        with right:
            st.markdown(
                f"#### Optimized Code (Run {best_run.run_index} — `{best_run.total_score:.1f}/100`, "
                f"pass `{best_run.passed_count}/{best_run.total_count}`)"
            )
            st.code(best_run.extracted_code or "<empty>", language="python")
            if best_case.passed:
                st.success(f"Passed: got {best_case.actual!r}")
            else:
                st.error(f"Failed: {best_case.error or f'got {best_case.actual!r}'}")

    if result.holdout_report is not None:
        hr = result.holdout_report
        st.subheader("5. Hidden Holdout Report (3 Runs Each at temp=0.2)")
        h_rows = [
            {
                "Variant": "Baseline Request",
                "Mean Score": hr.baseline_holdout_score,
                "Mean Pass Rate": f"{hr.baseline_holdout_pass_rate * 100:.1f}%",
                "Run Spread": f"{hr.baseline_pass_spread[0] * 100:.0f}%–{hr.baseline_pass_spread[1] * 100:.0f}%",
            },
            {
                "Variant": "Optimized Prompt",
                "Mean Score": hr.best_holdout_score,
                "Mean Pass Rate": f"{hr.best_holdout_pass_rate * 100:.1f}%",
                "Run Spread": f"{hr.best_pass_spread[0] * 100:.0f}%–{hr.best_pass_spread[1] * 100:.0f}%",
            },
        ]
        st.dataframe(pd.DataFrame(h_rows), width="stretch", hide_index=True)

    st.subheader("6. Telemetry: Tokens, Latency & Models per Step")
    t_rows = [
        {
            "Step": "Analyzer",
            "Train Score": "-",
            "Pass Rate": "-",
            "Kept": "-",
            "Tokens": 0 if result.analyzer_cache_hit else result.analysis.usage.total_tokens,
            "Latency (ms)": 0.0 if result.analyzer_cache_hit else result.analysis.latency_ms,
            "Models": result.analysis.model_used or "cached",
            "Notes": result.analysis.spec.function_name,
        },
        {
            "Step": "Reference Validation",
            "Train Score": "-",
            "Pass Rate": f"{len(val.validated_train)}/{val.total_generated_train} T, {len(val.validated_holdout)}/{val.total_generated_holdout} H",
            "Kept": "-",
            "Tokens": val.usage.total_tokens,
            "Latency (ms)": val.latency_ms,
            "Models": val.reference_model,
            "Notes": f"Discarded {val.discarded_train_count + val.discarded_holdout_count}",
        },
    ]
    for rec in result.iterations:
        t_rows.append(
            {
                "Step": f"Iteration {rec.iteration}",
                "Train Score": f"{rec.train_score:.1f}",
                "Pass Rate": f"{rec.mean_pass_rate * 100:.1f}% ({rec.pass_rate_min * 100:.0f}–{rec.pass_rate_max * 100:.0f}%)",
                "Kept": "Yes" if rec.kept_prompt else "Discarded",
                "Tokens": rec.tokens_used,
                "Latency (ms)": rec.step_latency_ms,
                "Models": "; ".join(f"{k}={v}" for k, v in rec.models_used.items() if v),
                "Notes": rec.targeted_failure,
            }
        )
    st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)


def main() -> None:
    """Render the Streamlit dashboard for Text, Media, and Code prompt optimization."""
    config = load_config()
    cache = DiskCache(config)

    st.title("Prompalex")
    st.caption(
        "Test-driven prompt optimization agent for Text, Media (Image/Video), and Python Code prompts."
    )

    top_mode = st.radio(
        "Mode",
        options=["Text", "Media", "Code"],
        horizontal=True,
        key="mode_selector",
    )
    if top_mode == "Media":
        media_kind = st.radio(
            "Media Type",
            options=["Image", "Video"],
            horizontal=True,
            key="media_kind_selector",
        )
        active_mode: RunMode = media_kind.lower()  # type: ignore[assignment]
        mode_display = f"Media ({media_kind})"
    else:
        active_mode = top_mode.lower()  # type: ignore[assignment]
        mode_display = top_mode

    presets = load_ui_presets(mode=active_mode)

    if st.session_state.get("last_mode") != active_mode:
        st.session_state["last_mode"] = active_mode
        st.session_state["pending_prompt_input"] = presets[0]["raw_prompt"] if presets else ""
        st.session_state["active_result"] = None

    if "pending_prompt_input" in st.session_state:
        st.session_state["prompt_input"] = st.session_state.pop("pending_prompt_input")
    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = presets[0]["raw_prompt"] if presets else ""
    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None

    st.markdown(f"**{mode_display} Demo Presets**")
    if presets:
        preset_cols = st.columns(len(presets))
        for idx, preset in enumerate(presets):
            with preset_cols[idx]:
                if st.button(
                    f"{preset['title']} ({preset['language'].upper()})",
                    key=f"preset_btn_{active_mode}_{preset['id']}",
                    use_container_width=True,
                ):
                    st.session_state["prompt_input"] = preset["raw_prompt"]
                    st.rerun()

    raw_prompt = st.text_area(
        "Raw Prompt / Request",
        key="prompt_input",
        height=120,
        placeholder="Paste a raw prompt, media idea, or Python coding request...",
    )

    verify_with_generation = False
    preview_shot1_keyframe = False
    use_docker = False
    if active_mode == "image":
        verify_with_generation = st.toggle(
            "Verify with real generation",
            value=False,
            key="tier2_toggle",
        )
        st.caption(
            "Tier 2 warning: runs up to 4 image generations (2 raw + 2 optimized, hard cap 4) "
            "plus 4 Gemini vision-judge calls, increasing cost and adding ~20–60s."
        )
    elif active_mode == "video":
        st.info("Video output is not generated or verified.")
        preview_shot1_keyframe = st.toggle(
            "Preview Shot 1 keyframe (1 still image)",
            value=False,
            key="video_keyframe_toggle",
        )
    elif active_mode == "code":
        st.caption(
            "Sandbox notice: default subprocess runner is best-effort protection and NOT a security boundary. "
            "Enable Docker (--docker) for untrusted code."
        )
        use_docker = st.toggle(
            "Use Docker sandbox (--docker)",
            value=False,
            key="code_docker_toggle",
        )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        run_clicked = st.button("Optimize & Verify", type="primary", use_container_width=True)
    with btn_col2:
        load_clicked = st.button("Load cached run", use_container_width=True)

    if load_clicked:
        cleaned = raw_prompt.strip()
        cache_key = compute_cache_key(cleaned, config, mode=active_mode) if cleaned else ""
        if active_mode == "text":
            cached: Any = cache.get_run(cache_key) if cache_key else None
            if cached is not None:
                st.session_state["active_result"] = cached
                st.success(f"Loaded cached run `{cached.run_id}` for the current prompt.")
            else:
                available = cache.list_runs()
                if available:
                    st.session_state["active_result"] = available[0]
                    st.session_state["pending_prompt_input"] = available[0].raw_prompt
                    st.session_state["load_notice"] = (
                        f"Loaded latest cached Text run `{available[0].run_id}` "
                        f"({available[0].analysis.task_type})."
                    )
                    st.rerun()
                else:
                    st.warning("No cached Text runs found in `cache/runs/`.")
        elif active_mode == "code":
            cached = cache.get_code_run(cache_key) if cache_key else None
            if cached is not None:
                st.session_state["active_result"] = cached
                st.success(f"Loaded cached Code run `{cached.run_id}`.")
            else:
                available_code = cache.list_code_runs()
                if available_code:
                    st.session_state["active_result"] = available_code[0]
                    st.session_state["pending_prompt_input"] = available_code[0].raw_request
                    st.session_state["load_notice"] = (
                        f"Loaded latest cached Code run `{available_code[0].run_id}` "
                        f"({available_code[0].analysis.spec.function_name})."
                    )
                    st.rerun()
                else:
                    st.warning("No cached Code runs found in `cache/runs/`.")
        else:
            cached = cache.get_media_run(cache_key) if cache_key else None
            if cached is not None:
                st.session_state["active_result"] = cached
                st.success(f"Loaded cached {active_mode} run `{cached.run_id}`.")
            else:
                available_media = cache.list_media_runs(mode=active_mode)
                if available_media:
                    st.session_state["active_result"] = available_media[0]
                    st.session_state["pending_prompt_input"] = available_media[0].raw_idea
                    st.session_state["load_notice"] = (
                        f"Loaded latest cached {active_mode.title()} run "
                        f"`{available_media[0].run_id}`."
                    )
                    st.rerun()
                else:
                    st.warning(f"No cached {active_mode.title()} runs found in `cache/runs/`.")

    if run_clicked:
        missing = config.missing_keys()
        if missing:
            st.error(
                f"Missing required API key(s) in `.env`: {', '.join(missing)}. "
                "Add them to `.env` (see `.env.example`) or click `Load cached run`."
            )
        elif not raw_prompt.strip():
            st.warning("Please enter a prompt before optimizing.")
        elif len(raw_prompt.strip()) > config.max_raw_prompt_chars:
            st.warning(
                f"Prompt is too long ({len(raw_prompt.strip()):,} chars). "
                f"Maximum supported length is {config.max_raw_prompt_chars:,} chars."
            )
        else:
            try:
                result = _run_with_live_trace(
                    mode=active_mode,
                    raw_input=raw_prompt,
                    config=config,
                    verify_with_generation=verify_with_generation,
                    preview_shot1_keyframe=preview_shot1_keyframe,
                    use_docker=use_docker,
                )
                st.session_state["active_result"] = result
            except Exception as exc:  # noqa: BLE001
                st.error(f"Optimization failed: {exc}")

    if "load_notice" in st.session_state:
        st.info(st.session_state.pop("load_notice"))

    active = st.session_state.get("active_result")
    if isinstance(active, OptimizationResult):
        _render_text_dashboard(active)
    elif isinstance(active, MediaOptimizationResult):
        _render_media_dashboard(active)
    elif isinstance(active, CodeOptimizationResult):
        _render_code_dashboard(active)

    if active_mode == "text":
        with st.expander("Rerun an Exported Text Bundle (.json) on Current Models"):
            uploaded = st.file_uploader("Upload `prompalex_bundle_*.json`", type=["json"])
            if uploaded is not None and st.button("Rerun Bundle Evaluation"):
                missing = config.missing_keys()
                if missing:
                    st.error(f"Missing required API key(s) in `.env`: {', '.join(missing)}.")
                else:
                    bundle = load_export_bundle(uploaded.read().decode("utf-8"))
                    llm = MultiProviderLLMClient(config)
                    rerun_out = asyncio.run(rerun_export_bundle(bundle, llm, config))
                    report = rerun_out["holdout_report"]
                    st.success(
                        f"Rerun complete — Train: {rerun_out['baseline_train_score']:.1f} → "
                        f"{rerun_out['best_train_score']:.1f} | "
                        f"Holdout: {report.baseline_holdout_score:.1f} → {report.best_holdout_score:.1f}"
                    )


if __name__ == "__main__":
    main()
