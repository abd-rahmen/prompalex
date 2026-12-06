"""Header component: stylesheet loader, theme/RTL markers, title, language, and mode switcher."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from typing import Literal

import streamlit as st

from src.schemas import RunMode
from src.ui.i18n import UILang, contains_arabic, t

ThemeChoice = Literal["Light", "Dark", "Auto"]

_STYLES_PATH = Path(__file__).with_name("styles.css")
_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=2)
def _load_logo_b64(filename: str) -> str:
    data = (_ASSETS_DIR / filename).read_bytes()
    return base64.b64encode(data).decode("ascii")


def logo_img_tags(css_class: str = "pp-header-logo") -> str:
    """Return dual light/dark logo <img> tags swapped purely by CSS theme rules."""
    light_b64 = _load_logo_b64("logo-mark.png")
    dark_b64 = _load_logo_b64("logo-mark-dark.png")
    return (
        f'<img class="{css_class} pp-logo-light" src="data:image/png;base64,{light_b64}" '
        f'alt="Prompalex logo" />'
        f'<img class="{css_class} pp-logo-dark" src="data:image/png;base64,{dark_b64}" '
        f'alt="Prompalex logo" />'
    )


def load_styles() -> None:
    """Load the single design-system CSS stylesheet into the Streamlit page."""
    css = _STYLES_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def render_markers(*, theme: ThemeChoice, rtl: bool) -> None:
    """Render invisible CSS-hook elements used by :has(...) selectors for theme and RTL."""
    markers: list[str] = []
    if theme == "Dark":
        markers.append('<div id="prompalex-dark-marker" class="pp-marker"></div>')
    elif theme == "Light":
        markers.append('<div id="prompalex-light-marker" class="pp-marker"></div>')
    if rtl:
        markers.append('<div id="prompalex-rtl-marker" class="pp-marker"></div>')
    if markers:
        st.html("".join(markers))


def render_header() -> tuple[RunMode, str, UILang, ThemeChoice]:
    """Render editorial header, language toggle, and quiet segmented mode control.

    Note: preserves `st.radio[0]` (`Text | Media | Code`) and `st.radio[1]`
    (`Image | Video`) so AppTest selectors remain intact.
    """
    load_styles()

    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "Light"
    if "lang_selector" not in st.session_state:
        st.session_state["lang_selector"] = "English"

    theme_choice: ThemeChoice = st.session_state.get("ui_theme", "Light")

    col_title, col_lang = st.columns([4, 2])
    with col_title:
        st.html(
            f'<div class="pp-brand-row">{logo_img_tags("pp-header-logo")}'
            f'<h1 class="pp-title">Prompalex</h1></div>'
        )
    with col_lang:
        selected_lang = st.segmented_control(
            "Language",
            options=["English", "العربية"],
            key="lang_selector",
            label_visibility="collapsed",
        )
        if selected_lang is None:
            selected_lang = "English"
        lang: UILang = "ar" if selected_lang == "العربية" else "en"

    current_input = str(
        st.session_state.get("pending_prompt_input") or st.session_state.get("prompt_input", "")
    )
    rtl_active = (lang == "ar") or contains_arabic(current_input)
    render_markers(theme=theme_choice, rtl=rtl_active)

    st.html(f'<p class="pp-subtitle" dir="auto">{t(lang, "subtitle")}</p>')

    top_mode = st.radio(
        "Mode",
        options=["Text", "Media", "Code"],
        horizontal=True,
        key="mode_selector",
        label_visibility="collapsed",
    )

    if top_mode == "Media":
        media_kind = st.radio(
            "Media Type",
            options=["Image", "Video"],
            horizontal=True,
            key="media_kind_selector",
            label_visibility="collapsed",
        )
        active_mode: RunMode = media_kind.lower()  # type: ignore[assignment]
        mode_display = f"Media ({media_kind})"
    else:
        active_mode = top_mode.lower()  # type: ignore[assignment]
        mode_display = top_mode

    return active_mode, mode_display, lang, theme_choice
