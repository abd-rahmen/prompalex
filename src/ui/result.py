"""Editorial result sections: verdict, final prompt, side-by-side proof, diff, and chart."""

from __future__ import annotations

from collections.abc import Sequence
import difflib
from html import escape
from pathlib import Path

import streamlit as st

from src.export import (
    export_bundle_json,
    export_code_bundle_json,
    export_media_bundle_json,
    export_prompt_txt,
)
from src.schemas import (
    CaseEvaluation,
    CodeCaseRunResult,
    CodeOptimizationResult,
    CodeSingleRunEval,
    MediaOptimizationResult,
    OptimizationResult,
)
from src.ui.header import ThemeChoice
from src.ui.i18n import UILang, t


def pick_adversarial_proof(
    result: OptimizationResult,
) -> tuple[CaseEvaluation, CaseEvaluation] | None:
    """Select an adversarial (or failing) case comparing baseline vs optimized outputs."""
    base_holdout = {c.case_id: c for c in result.holdout_report.baseline_cases}
    best_holdout = {c.case_id: c for c in result.holdout_report.best_cases}

    # Prefer a case where baseline actually failed and optimized improved/differs
    for cid, base_ev in base_holdout.items():
        if (
            base_ev.category == "adversarial"
            and cid in best_holdout
            and base_ev.total_score < 100.0
        ):
            return base_ev, best_holdout[cid]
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
    lang: UILang = "en",
) -> None:
    delta = round(after - before, 1)
    delta_cls = "pp-delta-improved" if delta > 0 else "pp-delta-neutral"
    delta_str = f"{delta:+.1f}"
    note_html = f'<p class="pp-status-line" dir="auto">{escape(note_line)}</p>' if note_line else ""
    if lang == "ar":
        line_html = (
            f"<span>من</span>"
            f'<span class="pp-verdict-num" dir="ltr">{before:.1f}</span>'
            f"<span>إلى</span>"
            f'<span class="pp-verdict-num" dir="ltr">{after:.1f}</span>'
            f'<span class="{delta_cls}" dir="ltr">({escape(delta_str)})</span>'
        )
    else:
        line_html = (
            f'<span class="pp-verdict-num">{before:.1f}</span>'
            f"<span>to</span>"
            f'<span class="pp-verdict-num">{after:.1f}</span>'
            f'<span class="{delta_cls}">({escape(delta_str)})</span>'
        )
    st.html(
        f'<div class="pp-verdict">'
        f'<div class="pp-verdict-label">{escape(label)}</div>'
        f'<div class="pp-verdict-line">{line_html}</div>'
        f'<p class="pp-status-line" dir="auto">{escape(status_line)}</p>'
        f"{note_html}"
        f"</div>"
    )


def _render_prompt_diff(before: str, after: str, lang: UILang) -> None:
    st.html(f'<h2 class="pp-section-title">{escape(t(lang, "prompt_diff"))}</h2>')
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
        st.html('<p class="pp-muted">No prompt changes kept; baseline wording retained.</p>')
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


def _chart_palette(theme: ThemeChoice) -> dict[str, str]:
    if theme == "Dark":
        return {
            "surface": "#131C31",
            "border": "#24304A",
            "fg": "#F6F3EA",
            "muted": "#9CA6B8",
            "accent": "#6EA2FF",
            "pass": "#6FD09C",
        }
    return {
        "surface": "#F4EFE1",
        "border": "#DDD7C7",
        "fg": "#0F172A",
        "muted": "#525B6B",
        "accent": "#0137AE",
        "pass": "#1E5F43",
    }


def _render_score_chart(
    labels: Sequence[str],
    candidate_scores: Sequence[float],
    best_scores: Sequence[float],
    *,
    holdout_score: float | None = None,
    lang: UILang = "en",
    theme: ThemeChoice = "Light",
) -> None:
    st.html(f'<h2 class="pp-section-title">{escape(t(lang, "score_chart"))}</h2>')
    if not labels:
        st.html('<p class="pp-muted">No score iterations recorded.</p>')
        return

    pal = _chart_palette(theme)
    w, h = 680, 240
    pad_l, pad_r, pad_t, pad_b = 54, 34, 46, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    all_labels = list(labels) + (["Holdout"] if holdout_score is not None else [])
    n = len(all_labels)

    def _x(idx: int) -> float:
        if n <= 1:
            return pad_l + plot_w / 2.0
        return pad_l + (idx / (n - 1)) * plot_w

    def _y(score: float) -> float:
        clamped = max(0.0, min(100.0, score))
        return pad_t + plot_h - (clamped / 100.0) * plot_h

    grid_lines: list[str] = [
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" '
        f'fill="{pal["surface"]}" stroke="{pal["border"]}" />',
        f'<text x="16" y="20" fill="{pal["muted"]}" font-size="10" '
        f'font-family="sans-serif">Score (0–100)</text>',
        f'<line x1="{w - 220}" y1="16" x2="{w - 202}" y2="16" '
        f'stroke="{pal["accent"]}" stroke-width="2.2" />',
        f'<text x="484" y="20" fill="{pal["fg"]}" font-size="10" '
        f'font-family="sans-serif">Optimized</text>',
        f'<line x1="{w - 134}" y1="16" x2="{w - 116}" y2="16" '
        f'stroke="{pal["muted"]}" stroke-width="1.6" stroke-dasharray="4 3" />',
        f'<text x="570" y="20" fill="{pal["muted"]}" font-size="10" '
        f'font-family="sans-serif">Baseline / Cand.</text>',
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

    best_pts = " ".join(f"{_x(i):.1f},{_y(s):.1f}" for i, s in enumerate(best_scores))
    cand_pts = " ".join(f"{_x(i):.1f},{_y(s):.1f}" for i, s in enumerate(candidate_scores))

    marks: list[str] = []
    if len(candidate_scores) > 1:
        marks.append(
            f'<polyline fill="none" stroke="{pal["muted"]}" stroke-width="1.5" '
            f'stroke-dasharray="4 3" points="{cand_pts}" />'
        )
    if len(best_scores) > 1:
        marks.append(
            f'<polyline fill="none" stroke="{pal["accent"]}" stroke-width="2.4" points="{best_pts}" />'
        )

    for i, (lbl, c_s, b_s) in enumerate(zip(labels, candidate_scores, best_scores, strict=True)):
        cx = _x(i)
        marks.append(f'<circle cx="{cx:.1f}" cy="{_y(c_s):.1f}" r="3.2" fill="{pal["muted"]}" />')
        marks.append(f'<circle cx="{cx:.1f}" cy="{_y(b_s):.1f}" r="4.5" fill="{pal["accent"]}" />')
        marks.append(
            f'<text x="{cx:.1f}" y="{_y(b_s) - 9:.1f}" text-anchor="middle" '
            f'fill="{pal["fg"]}" font-size="11" font-family="monospace">{b_s:.0f}</text>'
        )
        marks.append(
            f'<text x="{cx:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="{pal["muted"]}" font-size="11" font-family="sans-serif">{escape(lbl)}</text>'
        )

    if holdout_score is not None:
        hx = _x(n - 1)
        hy = _y(holdout_score)
        marks.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="5" fill="{pal["pass"]}" />')
        marks.append(
            f'<text x="{hx:.1f}" y="{hy - 9:.1f}" text-anchor="middle" '
            f'fill="{pal["pass"]}" font-size="11" font-family="monospace">{holdout_score:.0f}</text>'
        )
        marks.append(
            f'<text x="{hx:.1f}" y="{h - 22}" text-anchor="middle" '
            f'fill="{pal["muted"]}" font-size="11" font-family="sans-serif">Holdout</text>'
        )

    marks.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 6}" text-anchor="middle" '
        f'fill="{pal["muted"]}" font-size="10" font-family="sans-serif">Step</text>'
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
        f"{''.join(grid_lines)}{''.join(marks)}"
        f"</svg>"
    )
    st.image(svg, width="stretch")


def _render_text_result(
    result: OptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice,
) -> None:
    _render_state_tags(
        cached=loaded_from_cache or result.analyzer_cache_hit,
        stop_reason=result.stop_reason,
        lang=lang,
    )

    hr = result.holdout_report
    note: str | None = None
    if hr.overfitting_warning or hr.holdout_gain <= 0.0 < result.train_gain:
        note = (
            f"Overfitting check: training score changed {result.train_gain:+.1f} pts while hidden holdout "
            f"changed {hr.holdout_gain:+.1f} pts. Gains on training cases did not hold proportionally."
        )
    elif result.stop_reason == "circuit_breaker":
        note = f"Run reached time budget after {result.wall_time_s:.1f}s; returning highest-scoring prompt found so far."

    _render_verdict_block(
        label=t(lang, "verdict_hidden"),
        before=hr.baseline_holdout_score,
        after=hr.best_holdout_score,
        status_line=f"Train: {result.baseline_train_score:.1f} to {result.best_train_score:.1f} · {result.total_tokens:,} tokens · {result.wall_time_s:.1f}s ({result.stop_reason})",
        note_line=note,
        lang=lang,
    )

    st.subheader("Final Optimized Prompt")
    st.code(result.best_prompt, language="markdown")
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

    st.subheader("Side-by-Side Proof")
    proof = pick_adversarial_proof(result)
    if proof is None:
        st.html('<p class="pp-muted">No failing/adversarial comparison pair available.</p>')
    else:
        base_c, best_c = proof
        left_fails = list(base_c.deterministic.failed_checks)
        for v in base_c.rubric_verdicts:
            if not v.passed:
                left_fails.append(f"{v.criterion_id}: {v.failure_reason or 'failed'}")
        left_html_notes = (
            "".join(f'<div class="pp-sem-fail">{escape(msg)}</div>' for msg in left_fails)
            or '<div class="pp-sem-pass">All checks passed</div>'
        )

        right_notes: list[str] = []
        if best_c.deterministic.failed_checks:
            for msg in best_c.deterministic.failed_checks:
                right_notes.append(f'<div class="pp-sem-fail">{escape(msg)}</div>')
        else:
            right_notes.append('<div class="pp-sem-pass">Deterministic checks passed</div>')
        for v in best_c.rubric_verdicts:
            if not v.passed:
                right_notes.append(
                    f'<div class="pp-sem-fail">{escape(v.criterion_id)}: {escape(v.failure_reason or "failed")}</div>'
                )
        non_verb = [
            v.criterion_id
            for v in best_c.rubric_verdicts
            if v.evidence_quote and not v.quote_verified
        ]
        if non_verb:
            right_notes.append(
                f'<div class="pp-muted">Non-verbatim judge quote on: {escape(", ".join(non_verb))}</div>'
            )

        st.html(
            f'<p class="pp-muted" dir="auto">Case <code>{escape(base_c.case_id)}</code> '
            f"({escape(base_c.split)} / {escape(base_c.category)}): {escape(base_c.input_text)}</p>"
            f'<div class="pp-compare-grid">'
            f'<div class="pp-compare-col">'
            f'<div class="pp-compare-head"><span>Before (Baseline)</span><span>{base_c.total_score:.1f}/100</span></div>'
            f'<pre class="pp-mono-box" dir="auto">{escape(base_c.output_text or "<empty>")}</pre>'
            f"{left_html_notes}"
            f"</div>"
            f'<div class="pp-compare-col">'
            f'<div class="pp-compare-head"><span>After (Optimized)</span><span>{best_c.total_score:.1f}/100</span></div>'
            f'<pre class="pp-mono-box" dir="auto">{escape(best_c.output_text or "<empty>")}</pre>'
            f"{''.join(right_notes)}"
            f"</div>"
            f"</div>"
        )

    _render_prompt_diff(result.raw_prompt, result.best_prompt, lang)
    _render_score_chart(
        ["Base" if rec.iteration == 0 else f"Iter {rec.iteration}" for rec in result.iterations],
        [rec.train_score for rec in result.iterations],
        [rec.best_train_score_so_far for rec in result.iterations],
        holdout_score=hr.best_holdout_score,
        lang=lang,
        theme=theme,
    )


def _render_media_result(
    result: MediaOptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice,
) -> None:
    _render_state_tags(
        cached=loaded_from_cache or result.analyzer_cache_hit,
        stop_reason=result.stop_reason,
        lang=lang,
    )
    t2 = result.tier2_report
    note = result.tier1_label
    if result.mode == "video":
        note = f"{result.tier1_label} {result.video_label}"

    _render_verdict_block(
        label=t(lang, "verdict_tier1"),
        before=result.baseline_score,
        after=result.best_score,
        status_line=f"{result.mode.title()} Tier 1 · {result.total_tokens:,} tokens · {result.wall_time_s:.1f}s ({result.stop_reason})",
        note_line=note,
        lang=lang,
    )

    if t2.enabled and t2.error_message:
        st.warning(f"Tier 2 image check ({t2.status}): {t2.error_message}")

    st.subheader("Final Optimized Prompt")
    st.code(result.best_prompt, language="markdown")
    c_dl1, c_dl2 = st.columns([1, 1])
    with c_dl1:
        st.download_button(
            "Export Prompt (.txt)",
            data=result.best_prompt,
            file_name=f"prompalex_{result.mode}_{result.run_id}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with c_dl2:
        st.download_button(
            "Export Bundle (.json)",
            data=export_media_bundle_json(result),
            file_name=f"prompalex_{result.mode}_bundle_{result.run_id}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("Side-by-Side Proof")
    base_rec = result.iterations[0]
    best_rec = next(
        (rec for rec in reversed(result.iterations) if rec.kept_prompt),
        result.iterations[-1],
    )
    base_det = base_rec.evaluation.deterministic
    best_det = best_rec.evaluation.deterministic
    left_fails = (
        "".join(f'<div class="pp-sem-fail">{escape(msg)}</div>' for msg in base_det.failed_checks)
        or '<div class="pp-sem-pass">Structural checks passed</div>'
    )
    right_notes = (
        "".join(f'<div class="pp-sem-fail">{escape(msg)}</div>' for msg in best_det.failed_checks)
        if best_det.failed_checks
        else '<div class="pp-sem-pass">All structural checks passed</div>'
    )
    st.html(
        f'<div class="pp-compare-grid">'
        f'<div class="pp-compare-col">'
        f'<div class="pp-compare-head"><span>Raw idea</span><span>{base_rec.score:.1f}/100</span></div>'
        f'<pre class="pp-mono-box" dir="auto">{escape(result.raw_idea)}</pre>'
        f"{left_fails}"
        f"</div>"
        f'<div class="pp-compare-col">'
        f'<div class="pp-compare-head"><span>Optimized prompt</span><span>{best_rec.score:.1f}/100</span></div>'
        f'<pre class="pp-mono-box" dir="auto">{escape(result.best_prompt)}</pre>'
        f"{right_notes}"
        f"</div>"
        f"</div>"
    )

    if t2.enabled and t2.images:
        raw_imgs = [im for im in t2.images if im.variant == "raw"]
        opt_imgs = [im for im in t2.images if im.variant == "optimized"]
        key_imgs = [im for im in t2.images if im.variant == "keyframe"]
        if raw_imgs or opt_imgs:
            left_img, right_img = st.columns(2)
            with left_img:
                for im in raw_imgs:
                    if im.image_path and Path(im.image_path).exists():
                        st.image(
                            im.image_path, caption=f"Raw Run {im.run_index} — {im.score:.1f}/100"
                        )
            with right_img:
                for im in opt_imgs:
                    if im.image_path and Path(im.image_path).exists():
                        st.image(
                            im.image_path,
                            caption=f"Optimized Run {im.run_index} — {im.score:.1f}/100",
                        )
        elif key_imgs and key_imgs[0].image_path and Path(key_imgs[0].image_path).exists():
            im = key_imgs[0]
            st.image(im.image_path, caption=f"Shot 1 Keyframe — {im.score:.1f}/100")

    _render_prompt_diff(result.raw_idea, result.best_prompt, lang)
    _render_score_chart(
        ["Base" if rec.iteration == 0 else f"Iter {rec.iteration}" for rec in result.iterations],
        [rec.score for rec in result.iterations],
        [rec.best_score_so_far for rec in result.iterations],
        lang=lang,
        theme=theme,
    )


def _render_code_result(
    result: CodeOptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice,
) -> None:
    _render_state_tags(
        cached=loaded_from_cache or result.analyzer_cache_hit,
        stop_reason=result.stop_reason,
        lang=lang,
    )

    if result.stop_reason == "tests_not_reliable":
        st.error(
            f"Stopped: {result.status_message or 'tests not reliable for this task'}. "
            "Fewer than 4 train or 4 holdout generated tests matched the independent Reference Solver; "
            "try clarifying edge cases in the function request."
        )
        return

    hr = result.holdout_report
    note: str | None = None
    if hr is not None and (hr.overfitting_warning or hr.holdout_gain <= 0.0 < result.train_gain):
        note = (
            f"Overfitting check: training score moved {result.train_gain:+.1f} pts while hidden holdout "
            f"moved {hr.holdout_gain:+.1f} pts (< 50% of train gain)."
        )
    elif result.stop_reason == "circuit_breaker":
        note = f"Stopped early at {result.wall_time_s:.1f}s time limit; returning best prompt tested so far."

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

    st.subheader("Final Optimized Prompt")
    st.code(result.best_prompt, language="markdown")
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
            f'<p class="pp-muted">Test <code>{escape(base_case.case_id)}</code> — '
            f"<code>args={escape(str(base_case.args))}</code> · <code>expected={escape(repr(base_case.expected))}</code></p>"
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
        )

    _render_prompt_diff(result.raw_request, result.best_prompt, lang)
    _render_score_chart(
        ["Base" if rec.iteration == 0 else f"Iter {rec.iteration}" for rec in result.iterations],
        [rec.train_score for rec in result.iterations],
        [rec.best_train_score_so_far for rec in result.iterations],
        holdout_score=hr.best_holdout_score if hr is not None else None,
        lang=lang,
        theme=theme,
    )


def render_result(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult,
    *,
    loaded_from_cache: bool,
    lang: UILang,
    theme: ThemeChoice = "Light",
) -> None:
    """Render editorial result verdict, final prompt, failing-case proof, diff, and chart."""
    if isinstance(result, OptimizationResult):
        _render_text_result(result, loaded_from_cache=loaded_from_cache, lang=lang, theme=theme)
    elif isinstance(result, MediaOptimizationResult):
        _render_media_result(result, loaded_from_cache=loaded_from_cache, lang=lang, theme=theme)
    else:
        _render_code_result(result, loaded_from_cache=loaded_from_cache, lang=lang, theme=theme)
