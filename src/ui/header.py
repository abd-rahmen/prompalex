"""Header helpers: stylesheet loader, theme/RTL markers, logo helpers, and minimal top subtitle."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from typing import Literal

import streamlit as st

from src.schemas import RunMode
from src.ui.i18n import UILang, t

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


def render_header(
    *,
    lang: UILang = "en",
    show_subtitle: bool = True,
    title_key: str = "page_title_optimize",
) -> tuple[RunMode, str, UILang, ThemeChoice]:
    """Render editorial serif page heading and plain one-sentence tagline."""
    theme_choice: ThemeChoice = st.session_state.get("ui_theme", "Light")
    st.html(f'<h1 class="pp-page-heading pp-title" dir="auto">{t(lang, title_key)}</h1>')
    if show_subtitle:
        st.html(f'<p class="pp-subtitle pp-prose-limit" dir="auto">{t(lang, "subtitle")}</p>')

    top_mode = str(st.session_state.get("mode_selector", "Text"))
    if top_mode == "Media":
        media_kind = str(st.session_state.get("media_kind_selector", "Image"))
        active_mode: RunMode = media_kind.lower()  # type: ignore[assignment]
        mode_display = f"Media ({media_kind})"
    else:
        active_mode = top_mode.lower()  # type: ignore[assignment]
        mode_display = top_mode

    return active_mode, mode_display, lang, theme_choice
