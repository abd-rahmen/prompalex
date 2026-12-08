"""Editorial footer: verification honesty statement and documentation links."""

from __future__ import annotations

from html import escape

import streamlit as st

from src.schemas import (
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
)
from src.ui.header import logo_img_tags
from src.ui.i18n import UILang


def _honesty_line(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult | None,
    *,
    lang: UILang,
) -> str:
    if isinstance(result, OptimizationResult):
        n_train = len(result.analysis.train_cases)
        n_hold = len(result.analysis.holdout_cases)
        total = n_train + n_hold
        return (
            f"Verified on {total} tests ({n_train} train + {n_hold} hidden holdout cases never used during optimization). Tests are LLM-generated and can be wrong."
            if lang == "en"
            else f"تم التحقق عبر {total} اختبارات ({n_train} تدريب + {n_hold} اختبارات مخفية لم تُستخدم أثناء التحسين). الاختبارات مولدة آلياً وقد تخطئ."
        )
    if isinstance(result, CodeOptimizationResult):
        n_train = len(result.validation.validated_train)
        n_hold = len(result.validation.validated_holdout)
        total = n_train + n_hold
        return (
            f"Verified on {total} tests, {n_hold} hidden. Tests are LLM-generated and can be wrong."
            if lang == "en"
            else f"تم التحقق عبر {total} اختبارات برمجية ({n_hold} مخفية). الاختبارات مولدة آلياً وقد تخطئ."
        )
    if isinstance(result, MediaOptimizationResult):
        n_crit = len(result.analysis.rubric)
        return (
            f"Verified on {n_crit} prompt criteria (+ structural checks), 0 hidden output tests. Criteria are LLM-generated and can be wrong."
            if lang == "en"
            else f"تم فحص نص الأمر وفق {n_crit} معايير وفحوصات بنيوية دون التحقق من جودة المخرجات المرئية."
        )
    return (
        "Evaluations run on train and hidden holdout splits. Tests are LLM-generated and can be wrong."
        if lang == "en"
        else "تُجرى التقييمات على مجموعتي التدريب والاختبار المخفي. الاختبارات مولدة آلياً وقد تخطئ."
    )


def render_footer(
    result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult | None,
    *,
    lang: UILang,
    repo_url: str | None = None,
) -> None:
    """Render minimal footer with test honesty label and optional repository documentation links."""
    honesty = _honesty_line(result, lang=lang)
    cleaned_url = (repo_url or "").strip().rstrip("/")
    links_para = ""
    if cleaned_url.startswith(("https://", "http://")):
        links_html = (
            f'<a href="{escape(cleaned_url)}/blob/main/README.md" target="_blank" rel="noopener noreferrer">README</a>'
            f' · <a href="{escape(cleaned_url)}/blob/main/SECURITY.md" target="_blank" rel="noopener noreferrer">SECURITY</a>'
            f' · <a href="{escape(cleaned_url)}/blob/main/docs/DECISIONS.md" target="_blank" rel="noopener noreferrer">DECISIONS</a>'
        )
        links_para = f'<p dir="auto">{links_html}</p>'

    st.html(
        f'<footer class="pp-footer">'
        f'<div class="pp-footer-brand">{logo_img_tags("pp-footer-logo")}<span>Prompalex</span></div>'
        f'<p dir="auto">{escape(honesty)}</p>'
        f"{links_para}"
        f"</footer>"
    )
