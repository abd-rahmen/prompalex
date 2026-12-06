"""Input panel component: prompt box, understated demo presets, actions, and collapsed settings."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from src.presets import PromptEntry
from src.schemas import RunMode
from src.ui.i18n import UILang, t


@dataclass
class InputActions:
    """User input state and button triggers returned by the input panel."""

    raw_prompt: str
    run_clicked: bool
    load_clicked: bool
    verify_with_generation: bool
    preview_shot1_keyframe: bool
    use_docker: bool
    uploaded_bundle: object | None
    rerun_bundle_clicked: bool


def render_input_panel(
    *,
    active_mode: RunMode,
    presets: list[PromptEntry],
    lang: UILang,
) -> InputActions:
    """Render borderless prompt textarea, 3 preset links, primary/cached buttons, and settings."""
    if st.session_state.get("last_mode") != active_mode:
        st.session_state["last_mode"] = active_mode
        st.session_state["pending_prompt_input"] = presets[0]["raw_prompt"] if presets else ""
        st.session_state["active_result"] = None
        st.session_state["loaded_from_cache"] = False

    if "pending_prompt_input" in st.session_state:
        st.session_state["prompt_input"] = st.session_state.pop("pending_prompt_input")
    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = presets[0]["raw_prompt"] if presets else ""
    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None

    placeholder_key = f"placeholder_{active_mode}"
    raw_prompt = st.text_area(
        "Raw Prompt / Request",
        key="prompt_input",
        height=130,
        label_visibility="collapsed",
        placeholder=t(lang, placeholder_key),
    )

    if presets:
        st.caption(t(lang, "presets_label"))
        preset_cols = st.columns(len(presets))
        for idx, preset in enumerate(presets):
            with preset_cols[idx]:
                if st.button(
                    preset["title"],
                    key=f"preset_btn_{active_mode}_{preset['id']}",
                    type="tertiary",
                    use_container_width=True,
                ):
                    st.session_state["pending_prompt_input"] = preset["raw_prompt"]
                    st.session_state["active_result"] = None
                    st.session_state["loaded_from_cache"] = False
                    st.rerun()

    if active_mode == "video":
        st.info("Video output is not generated or verified.")
    elif active_mode == "code":
        st.caption(
            "Sandbox notice: default subprocess runner is best-effort protection and NOT a security boundary. "
            "Enable Docker (--docker) for untrusted code."
        )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        run_clicked = st.button(
            "Optimize & Verify",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        load_clicked = st.button(
            "Load cached run",
            type="secondary",
            use_container_width=True,
        )

    verify_with_generation = False
    preview_shot1_keyframe = False
    use_docker = False
    uploaded_bundle = None
    rerun_bundle_clicked = False

    with st.expander(t(lang, "settings"), expanded=False):
        st.radio(
            t(lang, "theme_label"),
            options=["Light", "Dark", "Auto"],
            horizontal=True,
            key="ui_theme_radio",
            index=["Light", "Dark", "Auto"].index(st.session_state.get("ui_theme", "Light")),
        )
        selected_theme = st.session_state.get("ui_theme_radio", "Light")
        if selected_theme != st.session_state.get("ui_theme"):
            st.session_state["ui_theme"] = selected_theme
            st.rerun()

        if active_mode == "image":
            verify_with_generation = st.toggle(
                "Verify with real generation",
                value=False,
                key="tier2_toggle",
            )
            st.caption(
                "Tier 2 runs up to 4 image generations (2 raw + 2 optimized, cap 4) "
                "plus 4 Gemini vision-judge calls."
            )
        elif active_mode == "video":
            preview_shot1_keyframe = st.toggle(
                "Preview Shot 1 keyframe (1 still image)",
                value=False,
                key="video_keyframe_toggle",
            )
        elif active_mode == "code":
            use_docker = st.toggle(
                "Use Docker sandbox (--docker)",
                value=False,
                key="code_docker_toggle",
            )
        elif active_mode == "text":
            uploaded_bundle = st.file_uploader(
                "Rerun exported bundle (.json)",
                type=["json"],
                key="bundle_uploader",
            )
            if uploaded_bundle is not None:
                rerun_bundle_clicked = st.button(
                    "Rerun Bundle Evaluation",
                    type="secondary",
                )

    return InputActions(
        raw_prompt=raw_prompt,
        run_clicked=run_clicked,
        load_clicked=load_clicked,
        verify_with_generation=verify_with_generation,
        preview_shot1_keyframe=preview_shot1_keyframe,
        use_docker=use_docker,
        uploaded_bundle=uploaded_bundle,
        rerun_bundle_clicked=rerun_bundle_clicked,
    )
