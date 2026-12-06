"""Modular editorial UI package for Prompalex Streamlit app."""

from src.ui.details import render_details
from src.ui.footer import render_footer
from src.ui.header import load_styles, render_header
from src.ui.input_panel import render_input_panel
from src.ui.result import pick_adversarial_proof, render_result
from src.ui.timeline import format_friendly_error, render_timeline_html

__all__ = [
    "format_friendly_error",
    "load_styles",
    "pick_adversarial_proof",
    "render_details",
    "render_footer",
    "render_header",
    "render_input_panel",
    "render_result",
    "render_timeline_html",
]
