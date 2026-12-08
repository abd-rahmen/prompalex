"""Editorial result sections: verdict, final prompt, side-by-side proof, diff, and chart."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import difflib
from html import escape
from pathlib import Path

import streamlit as st

from src.config import AppConfig, load_config
from src.export import (
    export_bundle_json,
    export_code_bundle_json,
    export_media_bundle_json,
    export_prompt_txt,
)
from src.history import HistoryRunRecord, HistoryVersion, extract_versions
from src.llm import LLMClient, MultiProviderLLMClient
from src.media_formatter import hydrate_media_result_view, regenerate_media_from_assumptions
from src.run_explainer import (
    FALLBACK_NOTICE_AR,
    FALLBACK_NOTICE_EN,
    RunExplanation,
    RunQAResult,
    answer_run_question,
    answer_run_question_sync,
    generate_run_explanation,
    generate_run_explanation_sync,
)
from src.schemas import (
    CaseEvaluation,
    CodeCaseRunResult,
    CodeOptimizationResult,
    CodeSingleRunEval,
    GeneratorProfileId,
    MediaAssumption,
    MediaOptimizationResult,
    OptimizationResult,
    VariantLevel,
)
from src.ui.details import render_details
from src.ui.footer import _honesty_line
from src.ui.header import ThemeChoice
from src.ui.i18n import UILang, t
from src.ui.timeline import render_timeline_html


def resolve_media_artifact_path(image_path: str, media_cache_dir: Path) -> Path | None:
    """Resolve an image only when it remains inside the configured media cache."""
    try:
        root = media_cache_dir.resolve(strict=True)
        path = Path(image_path).resolve(strict=True)
        path.relative_to(root)
    except (OSError, ValueError):
        return None
    return path


def _text_case_pairs(
    result: OptimizationResult,
) -> list[tuple[CaseEvaluation, CaseEvaluation]]:
    base_holdout = {c.case_id: c for c in result.holdout_report.baseline_cases}
    best_holdout = {c.case_id: c for c in result.holdout_report.best_cases}
    holdout_pairs = [
        (base_ev, best_holdout[cid]) for cid, base_ev in base_holdout.items() if cid in best_holdout
    ]
    if holdout_pairs:
        return holdout_pairs

    if result.iterations:
        base_train = {c.case_id: c for c in result.iterations[0].case_evaluations}
        best_iter = next(
            (it for it in reversed(result.iterations) if it.kept_prompt),
            result.iterations[-1],
        )
        best_train = {c.case_id: c for c in best_iter.case_evaluations}
        return [
            (base_ev, best_train[cid]) for cid, base_ev in base_train.items() if cid in best_train
        ]
    return []


def pick_adversarial_proof(
    result: OptimizationResult,
) -> tuple[CaseEvaluation, CaseEvaluation] | None:
    """Select the worst-scoring adversarial case comparing baseline vs optimized outputs."""
    adv_pairs = [(b, o) for b, o in _text_case_pairs(result) if b.category == "adversarial"]
    if not adv_pairs:
        return None
    return min(adv_pairs, key=lambda pair: pair[0].total_score)


def _case_passed_all(case: CaseEvaluation) -> bool:
    """Return True only when both deterministic checks and every rubric criterion passed."""
    return not case.deterministic.failed_checks and all(v.passed for v in case.rubric_verdicts)


def _render_case_checks_html(
    case: CaseEvaluation,
    crit_names: dict[str, str],
) -> tuple[str, str]:
    """Render an unambiguous pass/fail pill and failure-first check summary for a single case."""
    det_ok = not case.deterministic.failed_checks
    rub_total = len(case.rubric_verdicts)
    rub_passed = sum(1 for v in case.rubric_verdicts if v.passed)
    all_ok = det_ok and rub_passed == rub_total
    score_txt = f"{case.total_score:.1f}/100"

    if all_ok:
        pill_html = f'<span class="pp-status-pill pp-pill-pass">PASS · {score_txt}</span>'
        json_note = ", valid JSON" if case.deterministic.passed_json else ""
        summary_msg = (
            f"All checks passed ({rub_passed}/{rub_total} rubric{json_note})"
            if rub_total
            else "All deterministic checks passed"
        )
        notes = [f'<div class="pp-sem-pass">{escape(summary_msg)}</div>']
    else:
        pill_html = f'<span class="pp-status-pill pp-pill-fail">FAIL · {score_txt}</span>'
        notes = [
            f'<div class="pp-sem-fail"><strong>Failed verification ({rub_passed}/{rub_total} rubric passed)</strong></div>'
        ]
        for msg in case.deterministic.failed_checks:
            notes.append(f'<div class="pp-sem-fail">{escape(msg)}</div>')
        for v in case.rubric_verdicts:
            if not v.passed:
                crit_label = crit_names.get(v.criterion_id, v.criterion_id)
                notes.append(
                    f'<div class="pp-sem-fail">{escape(crit_label)}: {escape(v.failure_reason or "failed")}</div>'
                )
        if det_ok and rub_passed < rub_total:
            notes.append(
                '<div class="pp-muted">Format checks passed, but rubric criteria failed.</div>'
            )

    non_verb = [
        crit_names.get(v.criterion_id, v.criterion_id)
        for v in case.rubric_verdicts
        if v.evidence_quote and not v.quote_verified
    ]
    if non_verb:
        notes.append(
            f'<div class="pp-muted">Non-verbatim judge quote on: {escape(", ".join(non_verb))}</div>'
        )
    return pill_html, "".join(notes)


def pick_side_by_side_cases(
    result: OptimizationResult,
    *,
    lang: UILang = "en",
) -> list[tuple[str, CaseEvaluation, CaseEvaluation]]:
    """Select representative cases while ensuring any failed optimized case is never hidden."""
    pairs = _text_case_pairs(result)
    selected: list[tuple[str, CaseEvaluation, CaseEvaluation]] = []
    seen_ids: set[str] = set()

    adv_pairs = [(b, o) for b, o in pairs if b.category == "adversarial"]
    if adv_pairs:
        failing_opt_adv = [(b, o) for b, o in adv_pairs if not _case_passed_all(o)]
        pool = failing_opt_adv or adv_pairs
        adv_b, adv_o = min(pool, key=lambda pair: (pair[1].total_score, pair[0].total_score))
        adv_label = (
            "Adversarial · optimized check failed"
            if failing_opt_adv and lang == "en"
            else (
                "حالة معادية · إخفاق المخرج المحسّن"
                if failing_opt_adv
                else (
                    "Adversarial · worst baseline score"
                    if lang == "en"
                    else "حالة معادية · أسوأ نتيجة أساس"
                )
            )
        )
        selected.append((adv_label, adv_b, adv_o))
        seen_ids.add(adv_b.case_id)

    normal_pairs = [(b, o) for b, o in pairs if b.category == "normal"]
    failing_normal = [(b, o) for b, o in normal_pairs if b.total_score < 100.0]
    if failing_normal:
        norm_b, norm_o = min(failing_normal, key=lambda pair: pair[0].total_score)
        norm_label = "Normal · baseline failed" if lang == "en" else "حالة عادية · إخفاق الأساس"
        selected.append((norm_label, norm_b, norm_o))
        seen_ids.add(norm_b.case_id)
    elif normal_pairs:
        norm_b, norm_o = min(normal_pairs, key=lambda pair: pair[0].total_score)
        norm_label = "Normal · baseline passed" if lang == "en" else "حالة عادية · نجاح الأساس"
        selected.append((norm_label, norm_b, norm_o))
        seen_ids.add(norm_b.case_id)

    for b, o in pairs:
        if b.case_id not in seen_ids and not _case_passed_all(o):
            fail_label = (
                "Failed verification · optimized output"
                if lang == "en"
                else "إخفاق التحقق · المخرج المحسّن"
            )
            selected.append((fail_label, b, o))
            seen_ids.add(b.case_id)

    return selected


def pick_code_failing_proof(
    result: CodeOptimizationResult,
) -> tuple[CodeSingleRunEval, CodeSingleRunEval, CodeCaseRunResult, CodeCaseRunResult] | None:
    """Select a baseline failing test case and its optimized counterpart."""
    if result.holdout_report is not None:
        base_runs = result.holdout_report.baseline_eval.runs
        best_runs = result.holdout_report.best_eval.runs
    elif result.iterations:
        base_runs = result.iterations[0].evaluation.runs
        best_iter = next(
            (it for it in reversed(result.iterations) if it.kept_prompt),
            result.iterations[-1],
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


def _render_state_tags(*, cached: bool, stop_reason: str, lang: UILang) -> None:
    tags: list[str] = []
    if cached:
        tags.append(t(lang, "cached_tag"))
    if stop_reason == "circuit_breaker":
        tags.append(t(lang, "partial_tag"))
    if tags:
        spans = " ".join(f'<span class="pp-tag">{escape(tag)}</span>' for tag in tags)
        st.html(f"<div>{spans}</div>")


def _render_verdict_block(
    *,
    label: str,
    before: float,
    after: float,
    status_line: str,
    note_line: str | None = None,
    n_hidden: int | None = None,
    lang: UILang = "en",
) -> None:
    delta = round(after - before, 1)
    delta_cls = "pp-delta-improved" if delta > 0 else "pp-delta-neutral"
    delta_str = f"{delta:+.1f}"
    note_html = f'<p class="pp-status-line" dir="auto">{escape(note_line)}</p>' if note_line else ""
    count_html = (
        f'<span class="pp-verdict-n" dir="ltr">(n={n_hidden})</span>'
        if n_hidden is not None and n_hidden > 0
        else ""
    )
    if lang == "ar":
        line_html = (
            f"<span>من</span>"
            f'<span class="pp-verdict-num" dir="ltr">{before:.1f}</span>'
            f"<span>إلى</span>"
            f'<span class="pp-verdict-num" dir="ltr">{after:.1f}</span>'
            f'<span class="{delta_cls}" dir="ltr">({escape(delta_str)})</span>'
            f"{count_html}"
        )
    else:
        line_html = (
            f'<span class="pp-verdict-num">{before:.1f}</span>'
            f"<span>to</span>"
            f'<span class="pp-verdict-num">{after:.1f}</span>'
            f'<span class="{delta_cls}">({escape(delta_str)})</span>'
            f"{count_html}"
        )
    st.html(
        f'<div class="pp-verdict">'
        f'<div class="pp-verdict-label">{escape(label)}</div>'
        f'<div class="pp-verdict-line">{line_html}</div>'
        f'<p class="pp-status-line" dir="auto">{escape(status_line)}</p>'
        f"{note_html}"
        f"</div>"
    )


def render_prompt_diff(
    before: str,
    after: str,
    lang: UILang,
    *,
    heading: str | None = None,
    show_heading: bool = True,
) -> None:
    """Render an editorial monospace unified diff between two prompt strings."""
    if show_heading:
        st.html(f'<h2 class="pp-section-title">{escape(heading or t(lang, "prompt_diff"))}</h2>')
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
        )
    )
    if not diff_lines:
        msg = (
            "No prompt changes kept; baseline wording retained."
            if lang == "en"
            else "لا توجد فروقات مسجلة بين الصيغتين."
        )
        st.html(f'<p class="pp-muted">{escape(msg)}</p>')
        return

    rendered: list[str] = []
    for line in diff_lines:
        if line.startswith(("+++", "---", "@@")):
            rendered.append(
                f'<div class="pp-diff-line pp-diff-ctx" dir="auto">{escape(line)}</div>'
            )
        elif line.startswith("+"):
            rendered.append(
                f'<div class="pp-diff-line pp-diff-add" dir="auto">{escape(line)}</div>'
            )
        elif line.startswith("-"):
            rendered.append(
                f'<div class="pp-diff-line pp-diff-del" dir="auto">{escape(line)}</div>'
            )
        else:
            rendered.append(
                f'<div class="pp-diff-line pp-diff-ctx" dir="auto">{escape(line)}</div>'
            )

    st.html(f'<div class="pp-diff">{"".join(rendered)}</div>')


def _render_prompt_diff(
    before: str, after: str, lang: UILang, *, show_heading: bool = True
) -> None:
    render_prompt_diff(before, after, lang, show_heading=show_heading)


def _chart_palette(theme: ThemeChoice) -> dict[str, str]:
    if theme == "Dark":
        return {
            "surface": "#131C31",
            "border": "#24304A",
            "fg": "#F6F3EA",
            "muted": "#9CA6B8",
            "accent": "#6EA2FF",
        }
    return {
        "surface": "#F4EFE1",
        "border": "#DDD7C7",
        "fg": "#0F172A",
        "muted": "#525B6B",
        "accent": "#0137AE",
    }


def _render_score_chart(
    labels: Sequence[str],
    candidate_scores: Sequence[float],
    best_scores: Sequence[float],
    *,
    baseline_holdout_score: float | None = None,
    best_holdout_score: float | None = None,
    lang: UILang = "en",
    theme: ThemeChoice = "Light",
    show_heading: bool = True,
) -> None:
    if show_heading:
        st.html(f'<h2 class="pp-section-title">{escape(t(lang, "score_chart"))}</h2>')
    if not labels:
        st.html('<p class="pp-muted">No score iterations recorded.</p>')
        return

    pal = _chart_palette(theme)
    w, h = 680, 252
    pad_l, pad_r, pad_t, pad_b = 62, 42, 50, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    has_holdout = baseline_holdout_score is not None or best_holdout_score is not None
    all_labels = list(labels) + (["Holdout"] if has_holdout else [])
    n = len(all_labels)
    inner_pad_x = 24.0
    x_start = pad_l + inner_pad_x
    x_span = max(1.0, plot_w - 2 * inner_pad_x)

    def _x(idx: int) -> float:
        if n <= 1:
            return pad_l + plot_w / 2.0
        return x_start + (idx / (n - 1)) * x_span

    def _y(score: float) -> float:
        clamped = max(0.0, min(100.0, score))
        return pad_t + plot_h - (clamped / 100.0) * plot_h

    def _label_y(y_pos: float, *, prefer_above: bool = True) -> float:
        if prefer_above:
            return max(pad_t - 10.0, y_pos - 10.0)
        return min(pad_t + plot_h - 4.0, y_pos + 17.0)

    grid_lines: list[str] = [
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" '
        f'fill="{pal["surface"]}" stroke="{pal["border"]}" />',
        f'<text x="{pad_l}" y="22" fill="{pal["muted"]}" font-size="10" '
        f'font-family="sans-serif">Real data only</text>',
        f'<line x1="{w - 236}" y1="18" x2="{w - 216}" y2="18" '
        f'stroke="{pal["accent"]}" stroke-width="2.2" />',
        f'<circle cx="{w - 226}" cy="18" r="3.5" fill="{pal["accent"]}" />',
        f'<text x="{w - 210}" y="22" fill="{pal["fg"]}" font-size="10" '
        f'font-family="sans-serif">Optimized</text>',
        f'<line x1="{w - 134}" y1="18" x2="{w - 114}" y2="18" '
        f'stroke="{pal["muted"]}" stroke-width="1.8" stroke-dasharray="5 3" />',
        f'<circle cx="{w - 124}" cy="18" r="3.5" fill="{pal["muted"]}" />',
        f'<text x="{w - 108}" y="22" fill="{pal["muted"]}" font-size="10" '
        f'font-family="sans-serif">Baseline</text>',
    ]
    for tick in (0, 50, 100):
        yy = _y(float(tick))
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="{pal["border"]}" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'fill="{pal["muted"]}" font-size="11" font-family="monospace">{tick}</text>'
        )

    # Explicit X and Y axis lines + rotated Y-axis label
    axis_y_mid = pad_t + plot_h / 2.0
    grid_lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="{pal["muted"]}" stroke-width="1" />'
    )
    grid_lines.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" '
        f'stroke="{pal["muted"]}" stroke-width="1" />'
    )
    grid_lines.append(
        f'<text x="18" y="{axis_y_mid:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {axis_y_mid:.1f})" '
        f'fill="{pal["muted"]}" font-size="10" font-family="sans-serif">Score (0–100)</text>'
    )

    marks: list[str] = []
    base_train = candidate_scores[0]
    base_y = _y(base_train)
    train_x_end = _x(len(labels) - 1) if len(labels) > 1 else w - pad_r

    # Visible horizontal Baseline reference line across training iterations
    marks.append(
        f'<line x1="{_x(0):.1f}" y1="{base_y:.1f}" x2="{train_x_end:.1f}" y2="{base_y:.1f}" '
        f'stroke="{pal["muted"]}" stroke-width="1.8" stroke-dasharray="5 3" />'
    )

    best_pts = " ".join(f"{_x(i):.1f},{_y(s):.1f}" for i, s in enumerate(best_scores))
    if len(best_scores) > 1:
        marks.append(
            f'<polyline fill="none" stroke="{pal["accent"]}" stroke-width="2.4" points="{best_pts}" />'
        )

    for i, (lbl, b_s) in enumerate(zip(labels, best_scores, strict=True)):
        cx = _x(i)
        by = _y(b_s)
        if i == 0:
            marks.append(
                f'<circle cx="{cx:.1f}" cy="{base_y:.1f}" r="4.6" fill="{pal["muted"]}" '
                f'stroke="{pal["surface"]}" stroke-width="1.5" />'
            )
            lbl_y = _label_y(base_y, prefer_above=base_train > 12.0)
            marks.append(
                f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
                f'fill="{pal["muted"]}" font-size="11" font-family="monospace">{base_train:.0f}</text>'
            )
        else:
            marks.append(
                f'<circle cx="{cx:.1f}" cy="{by:.1f}" r="4.6" fill="{pal["accent"]}" '
                f'stroke="{pal["surface"]}" stroke-width="1.5" />'
            )
            prefer_above = b_s >= base_train or b_s < 12.0
            lbl_y = _label_y(by, prefer_above=prefer_above)
            marks.append(
                f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
                f'fill="{pal["fg"]}" font-size="11" font-family="monospace">{b_s:.0f}</text>'
            )
        marks.append(
            f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" '
            f'fill="{pal["muted"]}" font-size="11" font-family="sans-serif">{escape(lbl)}</text>'
        )

    if has_holdout:
        hx = _x(n - 1)
        if len(labels) >= 1:
            split_x = (_x(len(labels) - 1) + hx) / 2.0
            marks.append(
                f'<line x1="{split_x:.1f}" y1="{pad_t}" x2="{split_x:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="{pal["border"]}" stroke-width="1" stroke-dasharray="3 3" />'
            )

        b_h = baseline_holdout_score
        o_h = best_holdout_score
        if b_h is not None and o_h is not None:
            hy_base = _y(b_h)
            hy_opt = _y(o_h)
            dx_base = -5.0 if abs(hy_base - hy_opt) < 6.0 else 0.0
            dx_opt = 5.0 if abs(hy_base - hy_opt) < 6.0 else 0.0
            marks.append(
                f'<line x1="{hx:.1f}" y1="{hy_base:.1f}" x2="{hx:.1f}" y2="{hy_opt:.1f}" '
                f'stroke="{pal["border"]}" stroke-width="1.5" />'
            )
            marks.append(
                f'<circle cx="{hx + dx_base:.1f}" cy="{hy_base:.1f}" r="4.6" fill="{pal["muted"]}" '
                f'stroke="{pal["surface"]}" stroke-width="1.5" />'
            )
            marks.append(
                f'<circle cx="{hx + dx_opt:.1f}" cy="{hy_opt:.1f}" r="4.6" fill="{pal["accent"]}" '
                f'stroke="{pal["surface"]}" stroke-width="1.5" />'
            )
            opt_above = o_h >= b_h
            base_above = not opt_above
            # Keep closely placed labels separated
            if abs(hy_base - hy_opt) < 18.0:
                if opt_above:
                    opt_ly = max(pad_t - 10.0, min(hy_opt, hy_base) - 10.0)
                    base_ly = min(pad_t + plot_h - 4.0, max(hy_opt, hy_base) + 17.0)
                    if base_ly - max(hy_opt, hy_base) < 10.0:
                        base_ly = max(hy_opt, hy_base) + 4.0
                        marks.append(
                            f'<text x="{hx - 14:.1f}" y="{base_ly:.1f}" text-anchor="end" '
                            f'fill="{pal["muted"]}" font-size="11" font-family="monospace">{b_h:.0f}</text>'
                        )
                    else:
                        marks.append(
                            f'<text x="{hx:.1f}" y="{base_ly:.1f}" text-anchor="middle" '
                            f'fill="{pal["muted"]}" font-size="11" font-family="monospace">{b_h:.0f}</text>'
                        )
                    marks.append(
                        f'<text x="{hx:.1f}" y="{opt_ly:.1f}" text-anchor="middle" '
                        f'fill="{pal["accent"]}" font-size="11" font-family="monospace">{o_h:.0f}</text>'
                    )
                else:
                    base_ly = max(pad_t - 10.0, min(hy_opt, hy_base) - 10.0)
                    opt_ly = min(pad_t + plot_h - 4.0, max(hy_opt, hy_base) + 17.0)
                    marks.append(
                        f'<text x="{hx:.1f}" y="{base_ly:.1f}" text-anchor="middle" '
                        f'fill="{pal["muted"]}" font-size="11" font-family="monospace">{b_h:.0f}</text>'
                    )
                    marks.append(
                        f'<text x="{hx:.1f}" y="{opt_ly:.1f}" text-anchor="middle" '
                        f'fill="{pal["accent"]}" font-size="11" font-family="monospace">{o_h:.0f}</text>'
                    )
            else:
                opt_ly = _label_y(hy_opt, prefer_above=opt_above)
                base_ly = _label_y(hy_base, prefer_above=base_above)
                marks.append(
                    f'<text x="{hx:.1f}" y="{base_ly:.1f}" text-anchor="middle" '
                    f'fill="{pal["muted"]}" font-size="11" font-family="monospace">{b_h:.0f}</text>'
                )
                marks.append(
                    f'<text x="{hx:.1f}" y="{opt_ly:.1f}" text-anchor="middle" '
                    f'fill="{pal["accent"]}" font-size="11" font-family="monospace">{o_h:.0f}</text>'
                )
        else:
            val = o_h if o_h is not None else b_h
            color = pal["accent"] if o_h is not None else pal["muted"]
            assert val is not None
            hy = _y(val)
            marks.append(
                f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="4.6" fill="{color}" '
                f'stroke="{pal["surface"]}" stroke-width="1.5" />'
            )
            marks.append(
                f'<text x="{hx:.1f}" y="{_label_y(hy, prefer_above=True):.1f}" text-anchor="middle" '
                f'fill="{color}" font-size="11" font-family="monospace">{val:.0f}</text>'
            )

        marks.append(
            f'<text x="{hx:.1f}" y="{h - 24}" text-anchor="middle" '
            f'fill="{pal["muted"]}" font-size="11" font-family="sans-serif">Holdout</text>'
        )

    marks.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 7}" text-anchor="middle" '
        f'fill="{pal["muted"]}" font-size="10" font-family="sans-serif">Step</text>'
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
        f"{''.join(grid_lines)}{''.join(marks)}"
        f"</svg>"
    )
    st.image(svg, width="stretch")


def _render_jump_bar(lang: UILang) -> None:
    label = escape(t(lang, "jump_to"))
    links = (
        f'<a href="#pp-sec-prompt">{escape(t(lang, "jump_prompt"))}</a>'
        f'<a href="#pp-sec-proof">{escape(t(lang, "jump_proof"))}</a>'
        f'<a href="#pp-sec-diff">{escape(t(lang, "jump_diff"))}</a>'
        f'<a href="#pp-sec-versions">{escape(t(lang, "jump_versions"))}</a>'
    )
    st.html(
        f'<nav class="pp-jump-bar" aria-label="{label}">'
        f'<span class="pp-jump-lbl">{label}:</span>'
        f"{links}"
        f"</nav>"
    )


def _restore_version_and_rerun(
    *,
    mode: str,
    prompt_text: str,
) -> None:
    st.session_state["pending_prompt_input"] = prompt_text
    if mode == "text":
        st.session_state["pending_mode_selector"] = "Text"
    elif mode == "code":
        st.session_state["pending_mode_selector"] = "Code"
    elif mode == "video":
        st.session_state["pending_mode_selector"] = "Media"
        st.session_state["pending_media_kind_selector"] = "Video"
    else:
        st.session_state["pending_mode_selector"] = "Media"
        st.session_state["pending_media_kind_selector"] = "Image"
    st.session_state["pending_ui_view"] = "Optimize"
    st.session_state.pop("opened_history_run_id", None)
    st.session_state.pop("active_result", None)
    st.session_state["loaded_from_cache"] = False
    st.rerun()


def _result_mode_label(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
) -> str:
    if isinstance(result, MediaOptimizationResult):
        return result.mode
    if isinstance(result, CodeOptimizationResult):
        return "code"
    return "text"


def _render_honesty_card(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    lang: UILang,
) -> None:
    if isinstance(result, MediaOptimizationResult):
        t2 = result.tier2_report
        has_real_t2_images = result.mode == "image" and t2.enabled and t2.generations_succeeded > 0
        if has_real_t2_images:
            body = escape(
                t2.disclosure
                or f"{t2.generations_succeeded} images, judged by a vision model, small sample, results vary."
            )
        else:
            extra_vid = f" {result.video_label}" if result.video_label else ""
            body = f"<strong>{escape(t(lang, 'honesty_unverified'))}</strong>{escape(extra_vid)}"
        extra_block = ""
        if t2.enabled and t2.status in ("blocked", "rate_limited", "failed", "partial"):
            status_title = (
                "Generation blocked by provider safety filters"
                if t2.status == "blocked"
                else f"Tier 2 generation {t2.status}"
            )
            extra_block = (
                f'<div class="pp-blocked-banner" dir="auto">'
                f"<strong>{escape(status_title)}:</strong> "
                f"{escape(t2.error_message or t2.status)}.</div>"
            )
        st.html(
            f'<div class="pp-side-card pp-honesty-card" dir="auto">'
            f'<div class="pp-side-card-title">{escape(t(lang, "honesty_heading"))}</div>'
            f'<div class="pp-prose-limit">{body}</div>'
            f"{extra_block}"
            f"</div>"
        )
        return

    msg = _honesty_line(result, lang=lang)
    st.html(
        f'<div class="pp-side-card pp-honesty-card" dir="auto">'
        f'<div class="pp-side-card-title">{escape(t(lang, "honesty_heading"))}</div>'
        f'<div class="pp-prose-limit">{escape(msg)}</div>'
        f"</div>"
    )


def _render_run_summary_card(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    lang: UILang,
) -> None:
    mode_str = _result_mode_label(result).title()
    if isinstance(result, MediaOptimizationResult):
        mode_str = f"Media ({result.mode.title()})"
    models_parts = [
        f"{role}: {', '.join(mids)}" for role, mids in result.models_used.items() if mids
    ]
    models_txt = "; ".join(models_parts) if models_parts else "—"
    time_txt = f"{result.wall_time_s:.1f}s ({result.stop_reason})"
    st.html(
        f'<div class="pp-side-card">'
        f'<div class="pp-side-card-title">{escape(t(lang, "run_summary_heading"))}</div>'
        f'<div class="pp-summary-grid">'
        f'<div class="pp-summary-cell"><span class="pp-summary-k">{escape(t(lang, "mode_label"))}</span>'
        f'<span class="pp-summary-v">{escape(mode_str)}</span></div>'
        f'<div class="pp-summary-cell"><span class="pp-summary-k">{escape(t(lang, "tokens_label"))}</span>'
        f'<span class="pp-summary-v" dir="ltr">{result.total_tokens:,}</span></div>'
        f'<div class="pp-summary-cell"><span class="pp-summary-k">{escape(t(lang, "time_label"))}</span>'
        f'<span class="pp-summary-v" dir="ltr">{escape(time_txt)}</span></div>'
        f'<div class="pp-summary-cell pp-summary-span2"><span class="pp-summary-k">{escape(t(lang, "models_label"))}</span>'
        f'<span class="pp-summary-v pp-mono-small" dir="ltr">{escape(models_txt)}</span></div>'
        f"</div>"
        f"</div>"
    )


def _render_version_outputs_compare(
    ver_a: HistoryVersion,
    ver_b: HistoryVersion,
    *,
    lang: UILang,
) -> None:
    st.subheader(t(lang, "version_outputs_heading"))
    map_b = {item.get("case_id", str(i)): item for i, item in enumerate(ver_b.outputs_summary)}
    if not ver_a.outputs_summary and not ver_b.outputs_summary:
        msg = (
            "No per-case outputs recorded for these versions."
            if lang == "en"
            else "لا توجد مخرجات مسجلة لهذه الإصدارات."
        )
        st.html(f'<p class="pp-muted">{escape(msg)}</p>')
        return

    blocks: list[str] = []
    for idx, item_a in enumerate(ver_a.outputs_summary):
        cid = str(item_a.get("case_id", str(idx)))
        item_b = map_b.get(cid, {})
        fails_a = ", ".join(str(x) for x in item_a.get("failed_checks", []))
        fails_b = ", ".join(str(x) for x in item_b.get("failed_checks", []))
        score_a = float(item_a.get("total_score", 0.0))
        score_b = float(item_b.get("total_score", 0.0)) if item_b else 0.0
        blocks.append(
            f'<div class="pp-case-block">'
            f'<div class="pp-case-title">{escape(cid)}</div>'
            f'<div class="pp-compare-grid">'
            f'<div class="pp-compare-col">'
            f'<div class="pp-compare-head"><span>{escape(ver_a.version_label)}</span>'
            f"<span>{score_a:.1f}/100</span></div>"
            f'<pre class="pp-mono-box" dir="auto">{escape(str(item_a.get("output_text", "<empty>")))}</pre>'
            + (f'<div class="pp-sem-fail" dir="auto">{escape(fails_a)}</div>' if fails_a else "")
            + "</div>"
            f'<div class="pp-compare-col">'
            f'<div class="pp-compare-head"><span>{escape(ver_b.version_label)}</span>'
            f"<span>{score_b:.1f}/100</span></div>"
            f'<pre class="pp-mono-box" dir="auto">{escape(str(item_b.get("output_text", "<empty>")))}</pre>'
            + (f'<div class="pp-sem-fail" dir="auto">{escape(fails_b)}</div>' if fails_b else "")
            + "</div>"
            "</div>"
            "</div>"
        )
    st.html("".join(blocks))


def _render_versions_and_outputs(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    lang: UILang,
    history_record: HistoryRunRecord | None = None,
) -> None:
    st.html('<div id="pp-sec-versions"></div>')
    versions = (
        history_record.versions
        if history_record is not None and history_record.versions
        else extract_versions(result)
    )
    mode_val = history_record.mode if history_record is not None else _result_mode_label(result)

    ver_a: HistoryVersion | None = versions[0] if versions else None
    ver_b: HistoryVersion | None = versions[-1] if versions else None

    with st.expander(t(lang, "versions_heading"), expanded=False):
        st.html(f'<p class="pp-muted"><strong>{escape(t(lang, "versions_heading"))}</strong></p>')
        if not versions:
            st.caption("No iteration versions stored for this run.")
        else:
            rows_html: list[str] = []
            for ver in versions:
                hold_str = f"{ver.holdout_score:.1f}" if ver.holdout_score is not None else "—"
                status_str = (
                    ("Baseline" if lang == "en" else "أساس")
                    if ver.iteration == 0
                    else (
                        ("KEPT" if lang == "en" else "مقبول")
                        if ver.kept_prompt
                        else ("DISCARDED" if lang == "en" else "مرفوض")
                    )
                )
                rows_html.append(
                    f"<tr>"
                    f"<td><code>{escape(ver.version_label)}</code></td>"
                    f"<td>{escape(status_str)}</td>"
                    f"<td>{ver.train_score:.1f}</td>"
                    f"<td>{hold_str}</td>"
                    f'<td dir="auto">{escape(ver.targeted_failure or "—")}</td>'
                    f"<td>{ver.tokens_used:,}</td>"
                    f"</tr>"
                )
            headers = (
                ["Version", "Status", "Score", "Hidden", "Targeted failure", "Tokens"]
                if lang == "en"
                else ["الإصدار", "الحالة", "النتيجة", "المخفي", "المشكلة المستهدفة", "التوكنز"]
            )
            th = "".join(f"<th>{escape(h)}</th>" for h in headers)
            st.html(
                f'<div class="pp-table-wrap"><table class="pp-table">'
                f"<thead><tr>{th}</tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody>"
                f"</table></div>"
            )

            version_labels = [v.version_label for v in versions]
            by_label = {v.version_label: v for v in versions}

            restore_choice = st.selectbox(
                "Version to restore" if lang == "en" else "الإصدار المراد استعادته",
                options=version_labels,
                index=len(version_labels) - 1,
                key=f"ver_restore_sel_{result.run_id}",
            )
            if st.button(
                t(lang, "restore_version"),
                key=f"ver_restore_btn_{result.run_id}",
                type="secondary",
                use_container_width=True,
            ):
                _restore_version_and_rerun(
                    mode=mode_val,
                    prompt_text=by_label[restore_choice].prompt_text,
                )

            if len(version_labels) >= 2:
                c1, c2 = st.columns([1, 1])
                with c1:
                    ver_a_lbl = st.selectbox(
                        "Compare version A" if lang == "en" else "الإصدار أ",
                        options=version_labels,
                        index=0,
                        key=f"ver_cmp_va_{result.run_id}",
                    )
                with c2:
                    ver_b_lbl = st.selectbox(
                        "Compare version B" if lang == "en" else "الإصدار ب",
                        options=version_labels,
                        index=len(version_labels) - 1,
                        key=f"ver_cmp_vb_{result.run_id}",
                    )
                ver_a = by_label[ver_a_lbl]
                ver_b = by_label[ver_b_lbl]
                render_prompt_diff(
                    ver_a.prompt_text,
                    ver_b.prompt_text,
                    lang,
                    show_heading=False,
                )

    with st.expander(t(lang, "version_outputs_heading"), expanded=False):
        if ver_a is not None and ver_b is not None:
            _render_version_outputs_compare(ver_a, ver_b, lang=lang)
        else:
            st.subheader(t(lang, "version_outputs_heading"))
            st.html('<p class="pp-muted">No outputs recorded.</p>')


def _render_post_proof_expanders(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    before_prompt: str,
    after_prompt: str,
    chart_labels: Sequence[str],
    chart_scores: Sequence[float],
    chart_best_scores: Sequence[float],
    baseline_holdout_score: float | None = None,
    best_holdout_score: float | None = None,
    lang: UILang,
    theme: ThemeChoice,
    config: AppConfig,
    include_details: bool,
) -> None:
    st.html('<div id="pp-sec-diff"></div>')
    with st.expander(t(lang, "prompt_diff"), expanded=False):
        _render_prompt_diff(before_prompt, after_prompt, lang, show_heading=False)

    with st.expander(t(lang, "score_chart"), expanded=False):
        _render_score_chart(
            chart_labels,
            chart_scores,
            chart_best_scores,
            baseline_holdout_score=baseline_holdout_score,
            best_holdout_score=best_holdout_score,
            lang=lang,
            theme=theme,
            show_heading=False,
        )

    if result.trace_events:
        with st.expander(t(lang, "how_it_ran"), expanded=False):
            st.html(
                render_timeline_html(
                    result.trace_events,
                    active_mode=(
                        result.mode
                        if isinstance(result, MediaOptimizationResult)
                        else ("code" if isinstance(result, CodeOptimizationResult) else "text")
                    ),
                    elapsed_s=result.wall_time_s,
                    circuit_breaker_s=config.circuit_breaker_seconds,
                    running=False,
                    models_used=result.models_used,
                    lang=lang,
                )
            )

    if include_details:
        render_details(result, lang=lang)


def _render_text_result(
    result: OptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice,
    config: AppConfig,
    llm: LLMClient | None = None,
    history_record: HistoryRunRecord | None = None,
    include_details: bool = True,
) -> None:
    _render_jump_bar(lang)
    main_col, side_col = st.columns([62, 38], gap="large")

    hr = result.holdout_report
    note: str | None = None
    if hr.overfitting_warning or hr.holdout_gain <= 0.0 < result.train_gain:
        note = (
            f"Overfitting check: training score changed {result.train_gain:+.1f} pts while hidden holdout "
            f"changed {hr.holdout_gain:+.1f} pts. Gains on training cases did not hold proportionally."
        )
    elif result.stop_reason == "circuit_breaker":
        note = f"Run reached time budget after {result.wall_time_s:.1f}s; returning highest-scoring prompt found so far."

    holdout_total = len(hr.best_cases)
    holdout_passed = sum(1 for c in hr.best_cases if _case_passed_all(c))
    if holdout_total and holdout_passed < holdout_total:
        fail_summary = (
            f"Holdout audit: {holdout_passed}/{holdout_total} hidden tests passed all checks; "
            f"{holdout_total - holdout_passed} failed — review Side-by-Side Proof."
        )
        note = f"{fail_summary} {note}" if note else fail_summary

    with main_col:
        st.html('<div class="pp-wide-col-marker"></div>')
        _render_state_tags(
            cached=loaded_from_cache or result.analyzer_cache_hit,
            stop_reason=result.stop_reason,
            lang=lang,
        )
        _render_verdict_block(
            label=t(lang, "verdict_hidden"),
            before=hr.baseline_holdout_score,
            after=hr.best_holdout_score,
            status_line=f"Train: {result.baseline_train_score:.1f} to {result.best_train_score:.1f} · Holdout passed: {holdout_passed}/{holdout_total or len(result.analysis.holdout_cases)} · {result.total_tokens:,} tokens · {result.wall_time_s:.1f}s ({result.stop_reason})",
            note_line=note,
            n_hidden=len(hr.best_cases)
            or len(hr.baseline_cases)
            or len(result.analysis.holdout_cases),
            lang=lang,
        )

        st.html(
            f'<div id="pp-sec-prompt"></div>'
            f'<div class="pp-prompt-orig-wrap">'
            f'<div class="pp-prompt-subhead">{escape(t(lang, "original_prompt_heading"))}</div>'
            f'<pre class="pp-mono-box pp-prompt-orig" dir="auto">{escape(result.raw_prompt)}</pre>'
            f"</div>"
        )
        st.subheader("Final Optimized Prompt")
        st.code(result.best_prompt, language="text")
        c_dl1, c_dl2 = st.columns([1, 1])
        with c_dl1:
            st.download_button(
                "Export Prompt (.txt)",
                data=export_prompt_txt(result),
                file_name=f"prompalex_{result.run_id}.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c_dl2:
            st.download_button(
                "Export Bundle (.json)",
                data=export_bundle_json(result),
                file_name=f"prompalex_bundle_{result.run_id}.json",
                mime="application/json",
                use_container_width=True,
            )

        st.html('<div id="pp-sec-proof"></div>')
        st.subheader("Side-by-Side Proof")
        proof_cases = pick_side_by_side_cases(result, lang=lang)
        if not proof_cases:
            st.html('<p class="pp-muted">No comparison cases available.</p>')
        else:
            crit_names = {c.id: " ".join(c.description.split()) for c in result.analysis.rubric}
            case_specs = {
                c.case_id: c for c in [*result.analysis.holdout_cases, *result.analysis.train_cases]
            }
            blocks: list[str] = []
            for label, base_c, best_c in proof_cases:
                left_pill, left_html_notes = _render_case_checks_html(base_c, crit_names)
                right_pill, right_html_notes = _render_case_checks_html(best_c, crit_names)

                spec = case_specs.get(base_c.case_id)
                expected_line = " ".join(spec.expected_behavior.split()) if spec else ""
                expected_html = (
                    f'<div class="pp-case-expected" dir="auto">Expected: {escape(expected_line)}</div>'
                    if expected_line
                    else ""
                )
                blocks.append(
                    f'<div class="pp-case-block">'
                    f'<div class="pp-case-title" dir="auto">{escape(label)} — '
                    f"Case <code>{escape(base_c.case_id)}</code> ({escape(base_c.split)})</div>"
                    f"{expected_html}"
                    f'<div class="pp-case-input" dir="auto">Input: {escape(base_c.input_text)}</div>'
                    f'<div class="pp-compare-grid">'
                    f'<div class="pp-compare-col">'
                    f'<div class="pp-compare-head"><span>Before (Baseline)</span>{left_pill}</div>'
                    f'<pre class="pp-mono-box" dir="auto">{escape(base_c.output_text or "<empty>")}</pre>'
                    f"{left_html_notes}"
                    f"</div>"
                    f'<div class="pp-compare-col">'
                    f'<div class="pp-compare-head"><span>After (Optimized)</span>{right_pill}</div>'
                    f'<pre class="pp-mono-box" dir="auto">{escape(best_c.output_text or "<empty>")}</pre>'
                    f"{right_html_notes}"
                    f"</div>"
                    f"</div>"
                    f"</div>"
                )
            st.html("".join(blocks))

        _render_post_proof_expanders(
            result,
            before_prompt=result.raw_prompt,
            after_prompt=result.best_prompt,
            chart_labels=[
                "Base" if rec.iteration == 0 else f"Iter {rec.iteration}"
                for rec in result.iterations
            ],
            chart_scores=[rec.train_score for rec in result.iterations],
            chart_best_scores=[rec.best_train_score_so_far for rec in result.iterations],
            baseline_holdout_score=hr.baseline_holdout_score,
            best_holdout_score=hr.best_holdout_score,
            lang=lang,
            theme=theme,
            config=config,
            include_details=include_details,
        )

    with side_col:
        st.html('<div class="pp-side-sticky-marker"></div>')
        _render_honesty_card(result, lang=lang)
        _render_run_summary_card(result, lang=lang)
        _render_versions_and_outputs(result, lang=lang, history_record=history_record)
        _render_explain_and_qa(result, lang=lang, config=config, llm=llm)


def _render_media_result(
    result: MediaOptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice,
    config: AppConfig | None = None,
    target_generator: GeneratorProfileId | None = None,
    llm: LLMClient | None = None,
    history_record: HistoryRunRecord | None = None,
    include_details: bool = True,
) -> None:
    cfg = config or load_config()
    hydrated = hydrate_media_result_view(result, cfg)
    desired_gen = target_generator or hydrated.target_generator
    if desired_gen != hydrated.target_generator:
        hydrated = regenerate_media_from_assumptions(
            hydrated, hydrated.assumptions, cfg, target_generator=desired_gen
        )

    t2 = hydrated.tier2_report
    active_profile = cfg.get_media_profile(hydrated.target_generator)

    _render_jump_bar(lang)
    main_col, side_col = st.columns([62, 38], gap="large")

    # Determine selected variant early so Structured Prompt Output + Checks stay synchronized
    variant_labels: dict[VariantLevel, str] = (
        {"minimal": "موجز", "balanced": "متوازن", "detailed": "مفصل"}
        if lang == "ar"
        else {"minimal": "Minimal", "balanced": "Balanced", "detailed": "Detailed"}
    )
    variant_options: list[VariantLevel] = ["minimal", "balanced", "detailed"]

    with main_col:
        st.html('<div class="pp-wide-col-marker"></div>')
        _render_state_tags(
            cached=loaded_from_cache or hydrated.analyzer_cache_hit,
            stop_reason=hydrated.stop_reason,
            lang=lang,
        )
        _render_verdict_block(
            label=t(lang, "verdict_tier1"),
            before=hydrated.baseline_score,
            after=hydrated.best_score,
            status_line=f"{hydrated.mode.title()} Tier 1 · {active_profile.label} · {hydrated.total_tokens:,} tokens · {hydrated.wall_time_s:.1f}s ({hydrated.stop_reason})",
            note_line=hydrated.video_label if hydrated.mode == "video" else None,
            lang=lang,
        )

        # Prompt variants + Structured Prompt Output immediately under the Verdict
        st.html('<div id="pp-sec-prompt"></div>')
        st.subheader(t(lang, "variants_heading"))
        st.caption(
            f"{active_profile.label}: {active_profile.description} "
            f"{t(lang, 'generator_doc_disclaimer')}"
        )
        chosen_variant = st.segmented_control(
            t(lang, "variants_heading"),
            options=variant_options,
            default=hydrated.selected_variant,
            format_func=lambda lvl: variant_labels.get(lvl, lvl.title()),
            key=f"media_variant_sel_{hydrated.run_id}",
            label_visibility="collapsed",
        )
        active_level: VariantLevel = (
            chosen_variant if chosen_variant in variant_options else hydrated.selected_variant
        )
        st.caption(t(lang, "variants_unranked"))

        active_variant = next(
            (v for v in hydrated.variants if v.level == active_level),
            hydrated.variants[0] if hydrated.variants else None,
        )
        if active_variant is not None:
            main_txt = active_variant.main_prompt
            neg_txt = active_variant.negative_prompt
            settings_obj = active_variant.settings
            checks_list = active_variant.checks
            word_count = active_variant.word_count
        else:
            structured = hydrated.structured_prompt
            main_txt = structured.main_prompt if structured else hydrated.best_prompt
            neg_txt = structured.negative_prompt if structured else ""
            settings_obj = (
                structured.settings if structured else hydrated.structured_prompt.settings  # type: ignore[union-attr]
            )
            checks_list = []
            word_count = len(main_txt.split())

        st.subheader(t(lang, "structured_heading"))
        st.caption(
            f"Main prompt ({variant_labels.get(active_level, active_level)} · {word_count} words)"
        )
        st.code(main_txt, language=None, wrap_lines=True)

        st.caption("Negative prompt")
        st.code(neg_txt or "(none)", language=None, wrap_lines=True)

        settings_lines = [
            f"target_generator: {active_profile.label} ({settings_obj.generator_profile})",
            f"aspect_ratio: {settings_obj.aspect_ratio}",
        ]
        if hydrated.mode == "video" and settings_obj.duration:
            settings_lines.append(f"duration: {settings_obj.duration}")
        if settings_obj.style_tags:
            settings_lines.append(f"style_tags: {', '.join(settings_obj.style_tags)}")
        if settings_obj.parameters_suffix:
            settings_lines.append(f"parameters: {settings_obj.parameters_suffix}")
        st.caption("Settings")
        st.code("\n".join(settings_lines), language=None, wrap_lines=True)
        st.html(
            f'<p class="pp-muted pp-prose-limit" dir="auto">{escape(t(lang, "settings_caveat"))}</p>'
        )

        export_txt = (
            f"MAIN PROMPT ({active_level}):\n{main_txt}\n\n"
            f"NEGATIVE PROMPT:\n{neg_txt or '(none)'}\n\n"
            f"SETTINGS:\n" + "\n".join(settings_lines) + "\n"
        )
        export_result = hydrated.model_copy(update={"selected_variant": active_level})
        c_dl1, c_dl2 = st.columns([1, 1])
        with c_dl1:
            st.download_button(
                "Export Prompt (.txt)",
                data=export_txt,
                file_name=f"prompalex_{hydrated.mode}_{hydrated.run_id}.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c_dl2:
            st.download_button(
                "Export Bundle (.json)",
                data=export_media_bundle_json(export_result, cfg),
                file_name=f"prompalex_{hydrated.mode}_bundle_{hydrated.run_id}.json",
                mime="application/json",
                use_container_width=True,
            )

        # Side-by-Side Proof (always open)
        st.html('<div id="pp-sec-proof"></div>')
        st.subheader("Side-by-Side Proof")
        base_rec = hydrated.iterations[0]
        best_rec = next(
            (rec for rec in reversed(hydrated.iterations) if rec.kept_prompt),
            hydrated.iterations[-1],
        )
        base_det = base_rec.evaluation.deterministic
        best_det = best_rec.evaluation.deterministic
        left_fails = (
            "".join(
                f'<div class="pp-sem-fail">{escape(msg)}</div>' for msg in base_det.failed_checks
            )
            or '<div class="pp-sem-pass">Structural checks passed</div>'
        )
        right_notes = (
            "".join(
                f'<div class="pp-sem-fail">{escape(msg)}</div>' for msg in best_det.failed_checks
            )
            if best_det.failed_checks
            else '<div class="pp-sem-pass">All structural checks passed</div>'
        )
        st.html(
            f'<div class="pp-compare-grid">'
            f'<div class="pp-compare-col">'
            f'<div class="pp-compare-head"><span>Raw idea</span><span>{base_rec.score:.1f}/100</span></div>'
            f'<pre class="pp-mono-box" dir="auto">{escape(hydrated.raw_idea)}</pre>'
            f"{left_fails}"
            f"</div>"
            f'<div class="pp-compare-col">'
            f'<div class="pp-compare-head"><span>Optimized prompt</span><span>{best_rec.score:.1f}/100</span></div>'
            f'<pre class="pp-mono-box" dir="auto">{escape(main_txt)}</pre>'
            f"{right_notes}"
            f"</div>"
            f"</div>"
        )

        # Tier 2 images if generated
        if t2.enabled and t2.images:
            st.subheader("Tier 2 Visual Verification")
            if t2.disclosure:
                st.caption(t2.disclosure)
            raw_imgs = [im for im in t2.images if im.variant == "raw"]
            opt_imgs = [im for im in t2.images if im.variant == "optimized"]
            key_imgs = [im for im in t2.images if im.variant == "keyframe"]

            def _render_vision_evidence(verdicts) -> None:
                notes = []
                for v in verdicts:
                    cls = "pp-sem-pass" if v.passed else "pp-sem-fail"
                    detail = (
                        v.evidence_quote if v.passed else (v.failure_reason or v.evidence_quote)
                    )
                    notes.append(
                        f'<div class="{cls}" dir="auto">{escape(v.criterion_id)}: {escape(detail or ("passed" if v.passed else "failed"))}</div>'
                    )
                if notes:
                    st.html("".join(notes))

            def _render_generated_image(image_path: str, caption: str) -> None:
                resolved_path = resolve_media_artifact_path(image_path, cfg.media_cache_dir)
                if resolved_path is None:
                    st.caption(caption)
                    return
                try:
                    st.image(str(resolved_path), caption=caption)
                except Exception:  # noqa: BLE001 - unreadable/corrupt image artifact fallback
                    st.caption(caption)

            if raw_imgs or opt_imgs:
                left_img, right_img = st.columns(2)
                with left_img:
                    for im in raw_imgs:
                        _render_generated_image(
                            im.image_path,
                            f"Raw Run {im.run_index} — {im.score:.1f}/100",
                        )
                        _render_vision_evidence(im.verdicts)
                with right_img:
                    for im in opt_imgs:
                        _render_generated_image(
                            im.image_path,
                            f"Optimized Run {im.run_index} — {im.score:.1f}/100",
                        )
                        _render_vision_evidence(im.verdicts)
            elif key_imgs:
                im = key_imgs[0]
                _render_generated_image(
                    im.image_path,
                    f"Shot 1 Keyframe — {im.score:.1f}/100",
                )
                _render_vision_evidence(im.verdicts)

        _render_post_proof_expanders(
            hydrated,
            before_prompt=hydrated.raw_idea,
            after_prompt=main_txt,
            chart_labels=[
                "Base" if rec.iteration == 0 else f"Iter {rec.iteration}"
                for rec in hydrated.iterations
            ],
            chart_scores=[rec.score for rec in hydrated.iterations],
            chart_best_scores=[rec.best_score_so_far for rec in hydrated.iterations],
            lang=lang,
            theme=theme,
            config=cfg,
            include_details=include_details,
        )

    with side_col:
        st.html('<div class="pp-side-sticky-marker"></div>')
        _render_honesty_card(hydrated, lang=lang)
        _render_run_summary_card(hydrated, lang=lang)

        # Compact 2-column grid of Assumptions
        st.subheader(t(lang, "assumptions_heading"))
        st.caption(t(lang, "assumptions_hint"))
        edited_items: list[MediaAssumption] = []
        from_req_lbl = t(lang, "from_request")
        added_lbl = t(lang, "added_by_tool")
        assump_cols = st.columns(2, gap="small")
        for idx, item in enumerate(hydrated.assumptions):
            with assump_cols[idx % 2]:
                if item.source == "user":
                    st.html(
                        f'<div class="pp-assump-row" dir="auto">'
                        f'<span class="pp-assump-user-lbl">{escape(from_req_lbl)}:</span> '
                        f"<span>{escape(item.value)}</span></div>"
                    )
                else:
                    st.html(
                        f'<div class="pp-assump-row" dir="auto">'
                        f'<span class="pp-assump-added-lbl">{escape(added_lbl)}:</span> '
                        f"<code>{escape(item.key)}</code></div>"
                    )
                new_val = st.text_input(
                    f"Assumption {item.key}",
                    value=item.value,
                    key=f"media_assump_{hydrated.run_id}_{idx}_{item.key}",
                    label_visibility="collapsed",
                )
                edited_items.append(
                    MediaAssumption(
                        key=item.key,
                        value=new_val.strip() or item.value,
                        source=item.source,
                    )
                )

        if st.button(
            t(lang, "regenerate"),
            key=f"media_regenerate_{hydrated.run_id}",
            type="secondary",
            use_container_width=True,
        ):
            updated_res = regenerate_media_from_assumptions(
                hydrated,
                edited_items,
                cfg,
                target_generator=desired_gen,
            )
            st.session_state["active_result"] = updated_res
            st.rerun()

        if checks_list:
            with st.expander(t(lang, "tier1_checks_heading"), expanded=False):
                st.subheader(t(lang, "tier1_checks_heading"))
                check_rows: list[str] = []
                for chk in checks_list:
                    badge = (
                        '<span class="pp-badge-pass">PASS</span>'
                        if chk.passed
                        else '<span class="pp-badge-fail">FAIL</span>'
                    )
                    check_rows.append(
                        f'<div class="pp-check-row">'
                        f'<div dir="auto">'
                        f'<div class="pp-check-label">{escape(chk.label)}</div>'
                        f'<div class="pp-check-reason">{escape(chk.reason)}</div>'
                        f"</div>"
                        f"{badge}"
                        f"</div>"
                    )
                st.html(f'<div class="pp-check-list">{"".join(check_rows)}</div>')

        _render_versions_and_outputs(hydrated, lang=lang, history_record=history_record)
        _render_explain_and_qa(hydrated, lang=lang, config=cfg, llm=llm)


def _render_code_result(
    result: CodeOptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice,
    config: AppConfig,
    llm: LLMClient | None = None,
    history_record: HistoryRunRecord | None = None,
    include_details: bool = True,
) -> None:
    if result.stop_reason == "tests_not_reliable":
        _render_state_tags(
            cached=loaded_from_cache or result.analyzer_cache_hit,
            stop_reason=result.stop_reason,
            lang=lang,
        )
        st.error(
            f"Stopped: {result.status_message or 'tests not reliable for this task'}. "
            "Fewer than 4 train or 4 holdout generated tests matched the independent Reference Solver; "
            "try clarifying edge cases in the function request."
        )
        return

    _render_jump_bar(lang)
    main_col, side_col = st.columns([62, 38], gap="large")

    hr = result.holdout_report
    note: str | None = None
    if hr is not None and (hr.overfitting_warning or hr.holdout_gain <= 0.0 < result.train_gain):
        note = (
            f"Overfitting check: training score moved {result.train_gain:+.1f} pts while hidden holdout "
            f"moved {hr.holdout_gain:+.1f} pts (< 50% of train gain)."
        )
    elif result.stop_reason == "circuit_breaker":
        note = f"Stopped early at {result.wall_time_s:.1f}s time limit; returning best prompt tested so far."

    with main_col:
        st.html('<div class="pp-wide-col-marker"></div>')
        _render_state_tags(
            cached=loaded_from_cache or result.analyzer_cache_hit,
            stop_reason=result.stop_reason,
            lang=lang,
        )
        if hr is not None:
            _render_verdict_block(
                label=t(lang, "verdict_hidden"),
                before=hr.baseline_holdout_score,
                after=hr.best_holdout_score,
                status_line=(
                    f"Holdout pass rate: {hr.baseline_holdout_pass_rate * 100:.1f}% to "
                    f"{hr.best_holdout_pass_rate * 100:.1f}% (3 runs at temp=0.2) · {result.total_tokens:,} tokens · {result.wall_time_s:.1f}s"
                ),
                note_line=note,
                n_hidden=(
                    len(hr.best_eval.runs[0].case_results)
                    if hr.best_eval.runs
                    else len(result.validation.validated_holdout)
                ),
                lang=lang,
            )
        else:
            _render_verdict_block(
                label=t(lang, "verdict_train_only"),
                before=result.baseline_train_score,
                after=result.best_train_score,
                status_line=f"{result.total_tokens:,} tokens · {result.wall_time_s:.1f}s ({result.stop_reason})",
                note_line=note,
                lang=lang,
            )

        st.html('<div id="pp-sec-prompt"></div>')
        st.subheader("Final Optimized Prompt")
        st.code(result.best_prompt, language="text")
        c_dl1, c_dl2 = st.columns([1, 1])
        with c_dl1:
            st.download_button(
                "Export Prompt (.txt)",
                data=result.best_prompt,
                file_name=f"prompalex_code_{result.run_id}.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c_dl2:
            st.download_button(
                "Export Bundle (.json)",
                data=export_code_bundle_json(result),
                file_name=f"prompalex_code_bundle_{result.run_id}.json",
                mime="application/json",
                use_container_width=True,
            )

        st.html('<div id="pp-sec-proof"></div>')
        st.subheader("Side-by-Side Proof")
        proof = pick_code_failing_proof(result)
        if proof is None:
            st.html('<p class="pp-muted">No execution runs available for comparison.</p>')
        else:
            base_run, best_run, base_case, best_case = proof
            left_note = (
                f'<div class="pp-sem-pass">Passed: {escape(repr(base_case.actual))}</div>'
                if base_case.passed
                else f'<div class="pp-sem-fail">Failed: {escape(base_case.error or repr(base_case.actual))}</div>'
            )
            right_note = (
                f'<div class="pp-sem-pass">Passed: {escape(repr(best_case.actual))}</div>'
                if best_case.passed
                else f'<div class="pp-sem-fail">Failed: {escape(best_case.error or repr(best_case.actual))}</div>'
            )
            st.html(
                f'<div class="pp-case-block">'
                f'<div class="pp-case-title">Test <code>{escape(base_case.case_id)}</code> '
                f"(args: <code>{escape(str(base_case.args))}</code>)</div>"
                f'<div class="pp-case-expected">Expected: return {escape(repr(base_case.expected))}</div>'
                f'<div class="pp-compare-grid">'
                f'<div class="pp-compare-col">'
                f'<div class="pp-compare-head"><span>Before (Run {base_run.run_index})</span>'
                f"<span>{base_run.passed_count}/{base_run.total_count} passed · {base_run.total_score:.1f}/100</span></div>"
                f'<pre class="pp-mono-box">{escape(base_run.extracted_code or "<empty>")}</pre>'
                f"{left_note}"
                f"</div>"
                f'<div class="pp-compare-col">'
                f'<div class="pp-compare-head"><span>After (Run {best_run.run_index})</span>'
                f"<span>{best_run.passed_count}/{best_run.total_count} passed · {best_run.total_score:.1f}/100</span></div>"
                f'<pre class="pp-mono-box">{escape(best_run.extracted_code or "<empty>")}</pre>'
                f"{right_note}"
                f"</div>"
                f"</div>"
                f"</div>"
            )

        _render_post_proof_expanders(
            result,
            before_prompt=result.raw_request,
            after_prompt=result.best_prompt,
            chart_labels=[
                "Base" if rec.iteration == 0 else f"Iter {rec.iteration}"
                for rec in result.iterations
            ],
            chart_scores=[rec.train_score for rec in result.iterations],
            chart_best_scores=[rec.best_train_score_so_far for rec in result.iterations],
            baseline_holdout_score=hr.baseline_holdout_score if hr is not None else None,
            best_holdout_score=hr.best_holdout_score if hr is not None else None,
            lang=lang,
            theme=theme,
            config=config,
            include_details=include_details,
        )

    with side_col:
        st.html('<div class="pp-side-sticky-marker"></div>')
        _render_honesty_card(result, lang=lang)
        _render_run_summary_card(result, lang=lang)
        _render_versions_and_outputs(result, lang=lang, history_record=history_record)
        _render_explain_and_qa(result, lang=lang, config=config, llm=llm)


def _render_explain_and_qa(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    lang: UILang,
    config: AppConfig | None,
    llm: LLMClient | None = None,
) -> None:
    cfg = config or load_config()
    with st.expander(t(lang, "explain_heading"), expanded=False):
        explain_key = f"explain_result_{result.run_id}_{lang}"
        if st.button(
            t(lang, "explain_btn"),
            key=f"btn_explain_{result.run_id}",
            type="secondary",
            use_container_width=True,
        ):
            if llm is None:
                client = MultiProviderLLMClient(cfg)

                async def _explain_and_close() -> RunExplanation:
                    try:
                        return await generate_run_explanation(result, client, cfg, lang=lang)
                    finally:
                        await client.aclose()

                st.session_state[explain_key] = asyncio.run(_explain_and_close())
            else:
                st.session_state[explain_key] = generate_run_explanation_sync(
                    result, llm, cfg, lang=lang
                )

        explanation = st.session_state.get(explain_key)
        if isinstance(explanation, RunExplanation):
            lines_html = "<br/>".join(
                escape(line) for line in explanation.text.splitlines() if line.strip()
            )
            fallback_html = ""
            if explanation.used_fallback:
                notice = FALLBACK_NOTICE_AR if lang == "ar" else FALLBACK_NOTICE_EN
                fallback_html = (
                    f'<p class="pp-muted pp-prose-limit" dir="auto">{escape(notice)}</p>'
                )
            st.html(
                f'<div class="pp-explain-box">'
                f'<div class="pp-explain-body pp-prose-limit" dir="auto">{lines_html}</div>'
                f'<p class="pp-status-line pp-prose-limit" dir="auto">{escape(explanation.label)}</p>'
                f"{fallback_html}"
                f"</div>"
            )

        st.markdown(f"**{t(lang, 'ask_heading')}**")
        q_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
        with q_col:
            question = st.text_input(
                t(lang, "ask_heading"),
                key=f"qa_input_{result.run_id}",
                placeholder=t(lang, "ask_placeholder"),
                label_visibility="collapsed",
            )
        with btn_col:
            ask_clicked = st.button(
                t(lang, "ask_btn"),
                key=f"qa_btn_{result.run_id}",
                type="secondary",
                use_container_width=True,
            )

        qa_key = f"qa_answer_{result.run_id}_{lang}"
        if ask_clicked:
            if llm is None:
                client = MultiProviderLLMClient(cfg)

                async def _answer_and_close() -> RunQAResult:
                    try:
                        return await answer_run_question(result, question, client, cfg, lang=lang)
                    finally:
                        await client.aclose()

                st.session_state[qa_key] = asyncio.run(_answer_and_close())
            else:
                st.session_state[qa_key] = answer_run_question_sync(
                    result, question, llm, cfg, lang=lang
                )

        qa_res = st.session_state.get(qa_key)
        if isinstance(qa_res, RunQAResult):
            ans_html = "<br/>".join(
                escape(line) for line in qa_res.answer.splitlines() if line.strip()
            )
            st.html(
                f'<div class="pp-explain-box">'
                f'<div class="pp-explain-body pp-prose-limit" dir="auto">{ans_html}</div>'
                f'<p class="pp-status-line pp-prose-limit" dir="auto">{escape(qa_res.label)}</p>'
                f"</div>"
            )


def render_result(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice = "Light",
    config: AppConfig | None = None,
    target_generator: GeneratorProfileId | None = None,
    llm: LLMClient | None = None,
    history_record: HistoryRunRecord | None = None,
    include_details: bool = True,
) -> None:
    """Render two-column result-first layout: main proof column (62%) + side inspector (38%)."""
    cfg = config or load_config()
    if isinstance(result, OptimizationResult):
        _render_text_result(
            result,
            loaded_from_cache=loaded_from_cache,
            lang=lang,
            theme=theme,
            config=cfg,
            llm=llm,
            history_record=history_record,
            include_details=include_details,
        )
    elif isinstance(result, MediaOptimizationResult):
        _render_media_result(
            result,
            loaded_from_cache=loaded_from_cache,
            lang=lang,
            theme=theme,
            config=cfg,
            target_generator=target_generator,
            llm=llm,
            history_record=history_record,
            include_details=include_details,
        )
    else:
        _render_code_result(
            result,
            loaded_from_cache=loaded_from_cache,
            lang=lang,
            theme=theme,
            config=cfg,
            llm=llm,
            history_record=history_record,
            include_details=include_details,
        )
