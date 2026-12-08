"""Left sidebar navigation: brand lockup, Optimize/History switcher, language switch, and recent runs."""

from __future__ import annotations

from html import escape

import streamlit as st

from src.config import AppConfig
from src.history import HistoryRunRecord, HistoryStore
from src.presets import load_ui_presets
from src.schemas import RunMode
from src.ui.header import ThemeChoice, load_styles, logo_img_tags, render_markers
from src.ui.i18n import UILang, contains_arabic, t


def _escape_md_inline(text: str) -> str:
    cleaned = " ".join(text.split())
    for ch in ("\\", "*", "_", "`", "[", "]", "~", "|", "<", ">", "#"):
        cleaned = cleaned.replace(ch, f"\\{ch}")
    return cleaned


def _sidebar_score_badge(rec: HistoryRunRecord) -> str:
    before = (
        rec.baseline_holdout_score if rec.baseline_holdout_score is not None else rec.baseline_score
    )
    after = rec.final_holdout_score if rec.final_holdout_score is not None else rec.final_score
    return f"{before:.0f} \u2192 {after:.0f}"


def _active_run_mode_from_state() -> RunMode:
    top_mode = str(st.session_state.get("mode_selector", "Text"))
    if top_mode == "Media":
        media_kind = str(st.session_state.get("media_kind_selector", "Image"))
        return media_kind.lower()  # type: ignore[return-value]
    return top_mode.lower()  # type: ignore[return-value]


def render_sidebar(
    *,
    history_store: HistoryStore,
    config: AppConfig | None = None,
) -> tuple[RunMode, UILang, ThemeChoice, str]:
    """Render left sidebar navigation, language toggle, and last 8 history runs."""
    load_styles()

    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "Light"
    if "lang_selector" not in st.session_state:
        st.session_state["lang_selector"] = "English"
    if "pending_ui_view" in st.session_state:
        st.session_state["nav_selector"] = st.session_state.pop("pending_ui_view")
    if "pending_mode_selector" in st.session_state:
        st.session_state["mode_selector"] = st.session_state.pop("pending_mode_selector")
    if "pending_media_kind_selector" in st.session_state:
        st.session_state["media_kind_selector"] = st.session_state.pop(
            "pending_media_kind_selector"
        )
    if "nav_selector" not in st.session_state:
        st.session_state["nav_selector"] = "Optimize"

    theme_choice: ThemeChoice = st.session_state.get("ui_theme", "Light")
    selected_lang = st.session_state.get("lang_selector", "English")
    lang: UILang = "ar" if selected_lang == "العربية" else "en"

    with st.sidebar:
        st.html(
            f'<div class="pp-sidebar-brand">{logo_img_tags("pp-header-logo")}'
            f'<span class="pp-sidebar-title">Prompalex</span></div>'
        )

        st.html('<div class="pp-sidebar-nav-marker"></div>')
        selected_view = st.segmented_control(
            "View",
            options=["Optimize", "History"],
            format_func=lambda v: (
                t(lang, "nav_optimize") if v == "Optimize" else t(lang, "nav_history")
            ),
            key="nav_selector",
            label_visibility="collapsed",
        )
        if selected_view is None:
            selected_view = "Optimize"
        st.session_state["ui_view"] = selected_view

        st.html('<hr class="pp-sidebar-divider" />')

        selected_lang = st.segmented_control(
            "Language",
            options=["English", "العربية"],
            key="lang_selector",
            label_visibility="collapsed",
        )
        if selected_lang is None:
            selected_lang = "English"
        lang = "ar" if selected_lang == "العربية" else "en"

        st.html('<hr class="pp-sidebar-divider" />')
        st.html(f'<div class="pp-sidebar-section-label">{escape(t(lang, "recent_runs"))}</div>')

        if st.button(
            t(lang, "new_run"),
            key="sb_new_run_btn",
            type="secondary",
            use_container_width=True,
        ):
            active_m = _active_run_mode_from_state()
            presets = load_ui_presets(mode=active_m)
            st.session_state["pending_prompt_input"] = presets[0]["raw_prompt"] if presets else ""
            st.session_state.pop("active_result", None)
            st.session_state.pop("opened_history_run_id", None)
            st.session_state["loaded_from_cache"] = False
            st.session_state["pending_ui_view"] = "Optimize"
            st.rerun()

        st.html('<div class="pp-sb-runs-marker"></div>')
        recent = history_store.list_runs(include_cached_demo=True, limit=8)
        opened_id = st.session_state.get("opened_history_run_id")
        if not recent:
            empty_sb = "No saved runs yet." if lang == "en" else "لا توجد جلسات محفوظة بعد."
            st.caption(empty_sb)
        else:
            for rec in recent:
                is_active = selected_view == "History" and opened_id == rec.run_id
                full_title = " ".join(rec.title.split())
                safe_title = _escape_md_inline(full_title)
                meta_line = f"{rec.mode.title()} · {_sidebar_score_badge(rec)}"
                lbl = f"{safe_title}\n\n{meta_line}"
                if st.button(
                    lbl,
                    key=f"sb_run_{rec.run_id}",
                    help=full_title,
                    type="primary" if is_active else "tertiary",
                    use_container_width=True,
                ):
                    st.session_state["opened_history_run_id"] = rec.run_id
                    st.session_state["pending_ui_view"] = "History"
                    st.rerun()
        st.html('<div class="pp-sb-runs-end"></div>')

        if st.button(
            t(lang, "view_all"),
            key="sb_view_all_history",
            type="tertiary",
            use_container_width=True,
        ):
            st.session_state.pop("opened_history_run_id", None)
            st.session_state["pending_ui_view"] = "History"
            st.rerun()

        if config is not None and config.public_demo_mode:
            st.html('<hr class="pp-sidebar-divider" />')
            exp_label = (
                "Public demo keys (session only)"
                if lang == "en"
                else "مفاتيح العرض العام (للجلسة فقط)"
            )
            with st.expander(exp_label, expanded=False):
                help_copy = (
                    "Cached examples work without keys. Enter your own keys for live runs "
                    "(kept in browser session only; never saved, cached, or logged)."
                    if lang == "en"
                    else "تعمل الأمثلة المحفوظة بلا مفاتيح. أدخل مفاتيحك للتجربة الحية (تُحفظ للجلسة فقط ولا تُسجَّل)."
                )
                st.caption(help_copy)
                st.text_input(
                    "Groq API Key",
                    type="password",
                    key="public_demo_groq_key",
                )
                st.text_input(
                    "Gemini API Key",
                    type="password",
                    key="public_demo_gemini_key",
                )
                used = int(st.session_state.get("public_demo_runs_used", 0) or 0)
                cap = config.public_demo_max_runs_per_session
                cap_copy = (
                    f"Live runs this session: {used} / {cap}"
                    if lang == "en"
                    else f"الجلسات الحية المستخدمة: {used} / {cap}"
                )
                st.caption(cap_copy)

    current_input = str(
        st.session_state.get("pending_prompt_input") or st.session_state.get("prompt_input", "")
    )
    rtl_active = (lang == "ar") or (selected_view != "History" and contains_arabic(current_input))
    render_markers(theme=theme_choice, rtl=rtl_active)

    return _active_run_mode_from_state(), lang, theme_choice, selected_view
