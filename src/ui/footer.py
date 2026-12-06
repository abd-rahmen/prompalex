"""Editorial footer: verification honesty statement, repository references, and AI assistance note."""

from __future__ import annotations

from html import escape
import os
import subprocess

import streamlit as st

from src.config import ROOT_DIR
from src.schemas import (
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
)
from src.ui.header import logo_img_tags
from src.ui.i18n import UILang


def _detect_github_url() -> str | None:
    env_url = os.getenv("PROMPALEX_REPO_URL", "").strip()
    if env_url.startswith(("https://", "http://")):
        return env_url.rstrip("/")
    try:
        out = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        remote = (out.stdout or "").strip()
        if remote.startswith("https://github.com/"):
            return remote.removesuffix(".git").rstrip("/")
        if remote.startswith("git@github.com:"):
            slug = remote.split("git@github.com:", 1)[1].removesuffix(".git").strip("/")
            return f"https://github.com/{slug}"
    except OSError:
        pass
    return None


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
            f"Verified on {total} tests, {n_hold} hidden. Tests are LLM-generated and can be wrong."
            if lang == "en"
            else f"تم التحقق عبر {total} اختبارات ({n_hold} مخفية). الاختبارات مولدة آلياً وقد تخطئ."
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
) -> None:
    """Render minimal footer with test honesty label, repo links (when configured), and AI assistance note."""
    honesty = _honesty_line(result, lang=lang)
    repo_url = _detect_github_url()
    if repo_url:
        links_html = (
            f'<a href="{escape(repo_url)}" target="_blank" rel="noopener noreferrer">GitHub</a>'
            f' · <a href="{escape(repo_url)}/blob/main/README.md" target="_blank" rel="noopener noreferrer">README</a>'
            f' · <a href="{escape(repo_url)}/blob/main/docs/DECISIONS.md" target="_blank" rel="noopener noreferrer">DECISIONS</a>'
        )
    else:
        links_html = (
            "Repository docs: <code>README.md</code> · <code>SECURITY.md</code> · <code>docs/DECISIONS.md</code> "
            "(no GitHub remote configured in local git)"
        )

    ai_note = (
        "AI assistance: Built as a student engineering project with AI coding assistance; see README.md for methodology and limitations."
        if lang == "en"
        else "مساعدة الذكاء الاصطناعي: مشروع هندسي طلابي أُنجز بمساعدة برمجية؛ التفاصيل والقيود في README.md."
    )
    st.html(
        f'<footer class="pp-footer">'
        f'<div class="pp-footer-brand">{logo_img_tags("pp-footer-logo")}<span>Prompalex</span></div>'
        f'<p dir="auto">{escape(honesty)}</p>'
        f'<p dir="auto">{links_html}</p>'
        f'<p dir="auto">{escape(ai_note)}</p>'
        f"</footer>"
    )
