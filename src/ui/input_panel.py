"""Wide two-column Optimize input panel: 62% prompt editor + 38% controls, presets, and Settings."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

import streamlit as st

from src.code_sandbox import docker_available
from src.config import AppConfig, load_config
from src.history import HistoryRunRecord, HistoryStore, detect_secret_pattern
from src.presets import PromptEntry, load_ui_presets
from src.schemas import GeneratorProfileId, RunMode
from src.ui.i18n import UILang, t


@dataclass
class InputActions:
    """User input state and button triggers returned by the input panel."""

    raw_prompt: str
    active_mode: RunMode
    run_clicked: bool
    load_clicked: bool
    verify_with_generation: bool
    preview_shot1_keyframe: bool
    use_docker: bool
    uploaded_bundle: object | None
    rerun_bundle_clicked: bool
    target_generator: GeneratorProfileId = "generic"


def _resolve_active_mode() -> RunMode:
    top_mode = str(st.session_state.get("mode_selector", "Text"))
    if top_mode == "Media":
        media_kind = str(st.session_state.get("media_kind_selector", "Image"))
        return media_kind.lower()  # type: ignore[return-value]
    return top_mode.lower()  # type: ignore[return-value]


def _latest_preview_meta(rec: HistoryRunRecord, lang: UILang) -> str:
    before = (
        rec.baseline_holdout_score if rec.baseline_holdout_score is not None else rec.baseline_score
    )
    after = rec.final_holdout_score if rec.final_holdout_score is not None else rec.final_score
    kind = (
        "Hidden test"
        if rec.baseline_holdout_score is not None
        else ("Tier 1" if rec.mode in {"image", "video"} else "Train")
    )
    meta = f"{rec.mode.title()} · {kind} · {before:.0f} \u2192 {after:.0f}"
    if rec.is_cached_demo:
        meta += f" · {t(lang, 'cached_demo_badge')}"
    return meta


def render_input_panel(
    *,
    active_mode: RunMode | None = None,
    presets: list[PromptEntry] | None = None,
    lang: UILang,
    config: AppConfig | None = None,
    show_empty_note: bool = False,
    history_store: HistoryStore | None = None,
) -> InputActions:
    """Render mode selector bar, two-column input (62% prompt, 38% controls), and empty state."""
    current_mode = active_mode or _resolve_active_mode()
    current_presets = presets if presets is not None else load_ui_presets(mode=current_mode)
    code_docker_available = docker_available() if current_mode == "code" else False

    if st.session_state.get("last_mode") != current_mode:
        st.session_state["last_mode"] = current_mode
        st.session_state["pending_prompt_input"] = (
            current_presets[0]["raw_prompt"] if current_presets else ""
        )
        st.session_state["active_result"] = None
        st.session_state["loaded_from_cache"] = False

    if "pending_prompt_input" in st.session_state:
        st.session_state["prompt_input"] = st.session_state.pop("pending_prompt_input")
    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = (
            current_presets[0]["raw_prompt"] if current_presets else ""
        )
    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None

    preview_mode = str(st.session_state.get("mode_selector", "Text"))
    if preview_mode == "Media":
        m_col1, m_col2, _ = st.columns([24, 18, 58], gap="small")
    else:
        m_col1, _ = st.columns([32, 68], gap="small")
        m_col2 = None

    with m_col1:
        st.html('<div class="pp-mode-bar-marker"></div>')
        top_mode = st.radio(
            "Mode",
            options=["Text", "Media", "Code"],
            horizontal=True,
            key="mode_selector",
            label_visibility="collapsed",
        )
    if top_mode == "Media":
        if m_col2 is not None:
            with m_col2:
                media_kind = st.radio(
                    "Media Type",
                    options=["Image", "Video"],
                    horizontal=True,
                    key="media_kind_selector",
                    label_visibility="collapsed",
                )
        else:
            media_kind = st.radio(
                "Media Type",
                options=["Image", "Video"],
                horizontal=True,
                key="media_kind_selector",
                label_visibility="collapsed",
            )
        resolved_mode: RunMode = media_kind.lower()  # type: ignore[assignment]
    else:
        resolved_mode = top_mode.lower()  # type: ignore[assignment]

    if resolved_mode != current_mode:
        new_presets = load_ui_presets(mode=resolved_mode)
        st.session_state["last_mode"] = resolved_mode
        st.session_state["pending_prompt_input"] = (
            new_presets[0]["raw_prompt"] if new_presets else ""
        )
        st.session_state["active_result"] = None
        st.session_state["loaded_from_cache"] = False
        st.rerun()

    left_col, right_col = st.columns([62, 38], gap="large")

    with left_col:
        st.html('<div class="pp-wide-col-marker"></div>')
        placeholder_key = f"placeholder_{current_mode}"
        raw_prompt = st.text_area(
            "Raw Prompt / Request",
            key="prompt_input",
            height=220,
            label_visibility="collapsed",
            placeholder=t(lang, placeholder_key),
        )
        secret_hit = detect_secret_pattern(raw_prompt)
        if secret_hit:
            st.warning(
                f"Prompt appears to contain a secret ({secret_hit}). Remove it before running; "
                "secret-like prompts are not sent to providers or saved."
            )

    with right_col:
        st.html('<div class="pp-input-side-marker"></div>')

        if current_presets:
            st.caption(t(lang, "presets_label"))
            preset_cols = st.columns(len(current_presets), gap="small")
            for idx, preset in enumerate(current_presets):
                with preset_cols[idx]:
                    if st.button(
                        preset["title"],
                        key=f"preset_btn_{current_mode}_{preset['id']}",
                        type="tertiary",
                        use_container_width=True,
                    ):
                        st.session_state["pending_prompt_input"] = preset["raw_prompt"]
                        st.session_state["active_result"] = None
                        st.session_state["loaded_from_cache"] = False
                        st.rerun()

        if current_mode in ("image", "video"):
            cfg = config or load_config()
            profile_ids = [p.id for p in cfg.media_generator_profiles]
            default_profile = st.session_state.get("media_target_generator", "generic")
            if default_profile not in profile_ids:
                default_profile = "generic"
            selected_profile: GeneratorProfileId = st.selectbox(
                t(lang, "target_generator"),
                options=profile_ids,
                index=profile_ids.index(default_profile),
                format_func=lambda pid: cfg.get_media_profile(pid).label,
                help=t(lang, "generator_doc_disclaimer"),
                key="media_target_generator",
            )  # type: ignore[assignment]
            active_profile = cfg.get_media_profile(selected_profile)
            st.caption(active_profile.description)
        else:
            selected_profile = "generic"

        if current_mode == "video":
            st.info("Video output is not generated or verified.")
        elif current_mode == "code":
            if code_docker_available:
                st.caption("Code Mode uses an isolated Docker container for untrusted code.")
            else:
                st.error("Code Mode is disabled because Docker is unavailable.")

        btn_col1, btn_col2 = st.columns([1, 1], gap="small")
        with btn_col1:
            run_clicked = st.button(
                "Optimize & Verify",
                type="primary",
                use_container_width=True,
                disabled=current_mode == "code" and not code_docker_available,
            )
        with btn_col2:
            load_clicked = st.button(
                "Load saved example",
                type="secondary",
                use_container_width=True,
            )

        verify_with_generation = False
        preview_shot1_keyframe = False
        use_docker = current_mode == "code" and code_docker_available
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

            if current_mode == "image":
                verify_with_generation = st.toggle(
                    "Verify with real generation",
                    value=False,
                    key="tier2_toggle",
                )
                st.caption(
                    "Tier 2 runs up to 4 image generations (2 raw + 2 optimized, cap 4) "
                    "plus 4 Gemini vision-judge calls."
                )
            elif current_mode == "video":
                preview_shot1_keyframe = st.toggle(
                    "Preview Shot 1 keyframe (1 still image)",
                    value=False,
                    key="video_keyframe_toggle",
                )
            elif current_mode == "text":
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

    if show_empty_note:
        has_prompt = bool(raw_prompt.strip())
        empty_title = t(lang, "ready_title" if has_prompt else "empty_title")
        empty_body = t(lang, "ready_body" if has_prompt else "empty_body")
        steps_html = (
            f'<div class="pp-empty-card">'
            f'<h2 class="pp-empty-title" dir="auto">{escape(empty_title)}</h2>'
            f'<p class="pp-empty-body pp-prose-limit" dir="auto">{escape(empty_body)}</p>'
            f'<div class="pp-steps-heading" dir="auto">{escape(t(lang, "how_steps_title"))}</div>'
            f'<div class="pp-steps-grid">'
            f'<div class="pp-step-card">'
            f'<div class="pp-step-card-title" dir="auto">{escape(t(lang, "how_step_1_title"))}</div>'
            f'<div class="pp-step-card-body" dir="auto">{escape(t(lang, "how_step_1_body"))}</div>'
            f"</div>"
            f'<div class="pp-step-card">'
            f'<div class="pp-step-card-title" dir="auto">{escape(t(lang, "how_step_2_title"))}</div>'
            f'<div class="pp-step-card-body" dir="auto">{escape(t(lang, "how_step_2_body"))}</div>'
            f"</div>"
            f'<div class="pp-step-card">'
            f'<div class="pp-step-card-title" dir="auto">{escape(t(lang, "how_step_3_title"))}</div>'
            f'<div class="pp-step-card-body" dir="auto">{escape(t(lang, "how_step_3_body"))}</div>'
            f"</div>"
            f"</div>"
            f"</div>"
        )
        st.html(steps_html)

        if history_store is not None:
            latest_runs = history_store.list_runs(include_cached_demo=True, limit=1)
            if latest_runs:
                latest = latest_runs[0]
                meta_txt = _latest_preview_meta(latest, lang)
                prev_col, btn_col = st.columns([4, 1], vertical_alignment="center")
                with prev_col:
                    st.html(
                        f'<div class="pp-latest-preview">'
                        f"<div>"
                        f'<div class="pp-side-card-title">{escape(t(lang, "latest_run_heading"))}</div>'
                        f'<div class="pp-latest-title" dir="auto">{escape(latest.title)}</div>'
                        f"</div>"
                        f'<div class="pp-latest-meta" dir="ltr">{escape(meta_txt)}</div>'
                        f"</div>"
                    )
                with btn_col:
                    if st.button(
                        t(lang, "open_latest_run"),
                        key="empty_open_latest_btn",
                        type="secondary",
                        use_container_width=True,
                    ):
                        st.session_state["opened_history_run_id"] = latest.run_id
                        st.session_state["pending_ui_view"] = "History"
                        st.rerun()

    return InputActions(
        raw_prompt=raw_prompt,
        active_mode=resolved_mode,
        run_clicked=run_clicked,
        load_clicked=load_clicked,
        verify_with_generation=verify_with_generation,
        preview_shot1_keyframe=preview_shot1_keyframe,
        use_docker=use_docker,
        uploaded_bundle=uploaded_bundle,
        rerun_bundle_clicked=rerun_bundle_clicked,
        target_generator=selected_profile,
    )
