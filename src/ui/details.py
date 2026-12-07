"""Collapsed Details expander: rubric, tests, tokens, latency, models, and independence warning."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import streamlit as st

from src.run_explainer import build_agent_report_rows
from src.schemas import (
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
)
from src.ui.i18n import UILang, t
from src.ui.timeline import extract_role_rows_from_result, render_role_rows_html


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    th = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        tds = "".join(f"<td>{escape(str(cell))}</td>" for cell in row)
        body_rows.append(f"<tr>{tds}</tr>")
    return (
        f'<div class="pp-table-wrap"><table class="pp-table">'
        f"<thead><tr>{th}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )


def render_details(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    lang: UILang,
) -> None:
    """Render collapsed Details expander with rubric, tests, telemetry, and model warnings."""
    with st.expander(t(lang, "details"), expanded=False):
        if result.independence_degraded:
            st.warning(
                "Model independence degraded: Architect and Judge resolved to the same model ID."
            )

        if isinstance(result, OptimizationResult):
            st.subheader("Hidden Holdout Report")
            best_by_id = {c.case_id: c for c in result.holdout_report.best_cases}
            h_rows = []
            for base_c in result.holdout_report.baseline_cases:
                best_c = best_by_id.get(base_c.case_id)
                b_score = best_c.total_score if best_c else 0.0
                skipped = base_c.skipped_llm_judge or (
                    best_c.skipped_llm_judge if best_c else False
                )
                h_rows.append(
                    [
                        base_c.case_id,
                        base_c.category,
                        f"{base_c.total_score:.1f}",
                        f"{b_score:.1f}",
                        f"{b_score - base_c.total_score:+.1f}",
                        "Yes" if skipped else "No",
                    ]
                )
            st.html(
                _html_table(
                    ["Case", "Category", "Baseline", "Optimized", "Delta", "Judge skipped"],
                    h_rows,
                )
            )

            rubric_items = "".join(
                f"<li>{escape(c.description)}</li>" for c in result.analysis.rubric
            )
            st.html(f"<p><strong>Rubric Criteria</strong></p><ul>{rubric_items}</ul>")

            step_rows: list[list[str]] = [
                [
                    "Analyzer",
                    "-",
                    "-",
                    str(0 if result.analyzer_cache_hit else result.analysis.usage.total_tokens),
                    f"{0.0 if result.analyzer_cache_hit else result.analysis.latency_ms:.0f} ms",
                    result.analysis.model_used or "cached",
                    "Cache hit" if result.analyzer_cache_hit else result.analysis.task_type,
                ]
            ]
            for rec in result.iterations:
                step_rows.append(
                    [
                        f"Iter {rec.iteration}",
                        f"{rec.train_score:.1f}",
                        "Kept" if rec.kept_prompt else "Discarded",
                        f"{rec.tokens_used:,}",
                        f"{rec.step_latency_ms:.0f} ms",
                        "; ".join(f"{k}={v}" for k, v in rec.models_used.items() if v),
                        rec.targeted_failure,
                    ]
                )
            st.html(
                "<p><strong>Tokens, Latency &amp; Models per Step</strong></p>"
                + _html_table(
                    ["Step", "Train", "Status", "Tokens", "Latency", "Models", "Notes"],
                    step_rows,
                )
            )

        elif isinstance(result, CodeOptimizationResult):
            val = result.validation
            st.subheader("Validated Test Suite")
            val_rows = [
                [
                    "Train",
                    str(val.total_generated_train),
                    str(len(val.validated_train)),
                    str(val.discarded_train_count),
                ],
                [
                    "Holdout (Hidden)",
                    str(val.total_generated_holdout),
                    str(len(val.validated_holdout)),
                    str(val.discarded_holdout_count),
                ],
            ]
            st.html(_html_table(["Split", "Generated", "Validated", "Discarded"], val_rows))
            st.markdown(
                f"**Function:** `{result.analysis.spec.signature}` — {result.analysis.spec.behavior_summary}"
            )
            if val.discarded_cases:
                d_rows = [
                    [d.id, d.split, str(d.args), repr(d.expected), repr(d.actual), d.error]
                    for d in val.discarded_cases
                ]
                st.html(
                    f"<p><strong>Discarded cases ({escape(val.reference_model)})</strong></p>"
                    + _html_table(
                        ["ID", "Split", "Args", "Expected", "Ref Actual", "Error"],
                        d_rows,
                    )
                )

            if result.holdout_report is not None:
                hr = result.holdout_report
                st.html(
                    "<p><strong>Hidden Holdout Summary (3 runs at temp=0.2)</strong></p>"
                    + _html_table(
                        ["Variant", "Mean Score", "Pass Rate", "Run Spread"],
                        [
                            [
                                "Baseline",
                                f"{hr.baseline_holdout_score:.1f}",
                                f"{hr.baseline_holdout_pass_rate * 100:.1f}%",
                                f"{hr.baseline_pass_spread[0] * 100:.0f}%–{hr.baseline_pass_spread[1] * 100:.0f}%",
                            ],
                            [
                                "Optimized",
                                f"{hr.best_holdout_score:.1f}",
                                f"{hr.best_holdout_pass_rate * 100:.1f}%",
                                f"{hr.best_pass_spread[0] * 100:.0f}%–{hr.best_pass_spread[1] * 100:.0f}%",
                            ],
                        ],
                    )
                )

            c_rows: list[list[str]] = [
                [
                    "Analyzer",
                    "-",
                    "-",
                    "-",
                    str(0 if result.analyzer_cache_hit else result.analysis.usage.total_tokens),
                    f"{0.0 if result.analyzer_cache_hit else result.analysis.latency_ms:.0f} ms",
                    result.analysis.model_used or "cached",
                ],
                [
                    "Ref Solver",
                    "-",
                    f"{len(val.validated_train)}T / {len(val.validated_holdout)}H",
                    "-",
                    f"{val.usage.total_tokens:,}",
                    f"{val.latency_ms:.0f} ms",
                    val.reference_model,
                ],
            ]
            for rec in result.iterations:
                c_rows.append(
                    [
                        f"Iter {rec.iteration}",
                        f"{rec.train_score:.1f}",
                        f"{rec.mean_pass_rate * 100:.1f}% ({rec.pass_rate_min * 100:.0f}–{rec.pass_rate_max * 100:.0f}%)",
                        "Kept" if rec.kept_prompt else "Discarded",
                        f"{rec.tokens_used:,}",
                        f"{rec.step_latency_ms:.0f} ms",
                        "; ".join(f"{k}={v}" for k, v in rec.models_used.items() if v),
                    ]
                )
            st.html(
                "<p><strong>Tokens, Latency &amp; Models per Step</strong></p>"
                + _html_table(
                    ["Step", "Train", "Pass Rate", "Status", "Tokens", "Latency", "Models"],
                    c_rows,
                )
            )

        else:
            spec_rows = [
                ["Target Generator", result.target_generator],
                ["Subject", result.analysis.subject],
                ["Action", result.analysis.action],
                ["Setting", result.analysis.setting],
                ["Style", result.analysis.style],
                ["Lighting", result.analysis.lighting],
                ["Camera", result.analysis.camera_shot],
                ["Mood", result.analysis.mood],
                ["Aspect Ratio", result.analysis.aspect_ratio],
            ]
            if result.mode == "video":
                spec_rows.append(["Duration", result.analysis.duration or "-"])
                spec_rows.append(["Camera Movement", result.analysis.camera_movement or "-"])
            st.html(
                "<p><strong>Extracted Media Spec</strong></p>"
                + _html_table(["Field", "Value"], spec_rows)
            )
            if result.analysis.shot_list:
                shot_rows = [
                    [str(s.shot_number), s.duration, s.camera_movement, s.description]
                    for s in result.analysis.shot_list
                ]
                st.html(
                    "<p><strong>Video Shot List</strong></p>"
                    + _html_table(["Shot", "Duration", "Camera", "Description"], shot_rows)
                )

            m_rows: list[list[str]] = [
                [
                    "Analyzer",
                    "-",
                    "-",
                    str(0 if result.analyzer_cache_hit else result.analysis.usage.total_tokens),
                    f"{0.0 if result.analyzer_cache_hit else result.analysis.latency_ms:.0f} ms",
                    result.analysis.model_used or "cached",
                ]
            ]
            for rec in result.iterations:
                m_rows.append(
                    [
                        f"Iter {rec.iteration}",
                        f"{rec.score:.1f}",
                        "Kept" if rec.kept_prompt else "Discarded",
                        f"{rec.tokens_used:,}",
                        f"{rec.step_latency_ms:.0f} ms",
                        "; ".join(f"{k}={v}" for k, v in rec.models_used.items() if v),
                    ]
                )
            st.html(
                "<p><strong>Tokens, Latency &amp; Models per Step</strong></p>"
                + _html_table(
                    ["Step", "Score", "Status", "Tokens", "Latency", "Models"],
                    m_rows,
                )
            )

        _render_agent_report(result, lang=lang)


def _render_agent_report(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    lang: UILang,
) -> None:
    """Render visible 4-role summary and per-iteration Architect & Ratchet report."""
    title = t(lang, "agent_report")
    role_rows = extract_role_rows_from_result(result, lang=lang)
    st.html(
        f"<p><strong>{escape(title)}</strong></p>"
        + render_role_rows_html(role_rows, heading=t(lang, "role_activity_heading"), lang=lang)
    )

    iter_rows = build_agent_report_rows(result)
    if not iter_rows:
        return
    report_table: list[list[str]] = []
    for row in iter_rows:
        changes_txt = "; ".join(row.changes_made) if row.changes_made else "—"
        status_label = {
            "baseline": "Baseline" if lang == "en" else "أساس",
            "kept": "KEPT" if lang == "en" else "مقبول",
            "discarded": "DISCARDED" if lang == "en" else "مرفوض",
        }.get(row.status, row.status)
        report_table.append(
            [
                row.version_label,
                status_label,
                f"{row.score:.1f}",
                row.targeted_failure or "—",
                changes_txt,
                row.reason,
            ]
        )
    headers = (
        ["Version", "Status", "Score", "Targeted failure", "Changes proposed", "Ratchet decision"]
        if lang == "en"
        else [
            "الإصدار",
            "الحالة",
            "النتيجة",
            "المشكلة المستهدفة",
            "التغييرات المقترحة",
            "قرار التثبيت",
        ]
    )
    st.html(_html_table(headers, report_table))
