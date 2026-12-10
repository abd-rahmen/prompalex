"""Prompalex Streamlit UI entrypoint: wide left-sidebar workspace with result-first layout."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, MutableMapping
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any

import streamlit as st

from src.cache import DiskCache, compute_cache_key
from src.code_pipeline import CodePrompalexPipeline
from src.config import MAX_IMPORT_UPLOAD_BYTES, AppConfig, load_config
from src.export import load_export_bundle, rerun_export_bundle
from src.history import (
    HistoryStore,
    SecretDetectedInPromptError,
    detect_secret_pattern,
    get_history_store,
)
from src.llm import MultiProviderLLMClient
from src.media_formatter import regenerate_media_from_assumptions
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.schemas import (
    CodeOptimizationResult,
    GeneratorProfileId,
    MediaOptimizationResult,
    OptimizationResult,
    RunMode,
    TraceEvent,
)
from src.ui.footer import render_footer
from src.ui.header import render_header
from src.ui.history_panel import render_history_panel
from src.ui.i18n import UILang, t
from src.ui.input_panel import InputActions, render_input_panel
from src.ui.result import (
    pick_adversarial_proof as _pick_adversarial_proof,
)
from src.ui.result import (
    render_result,
)
from src.ui.sidebar import render_sidebar
from src.ui.timeline import format_friendly_error, render_timeline_html

logger = logging.getLogger(__name__)

__all__ = [
    "_pick_adversarial_proof",
    "consume_public_demo_run",
    "main",
    "public_demo_runs_remaining",
    "refund_public_demo_run",
    "resolve_runtime_config",
]


def resolve_runtime_config(config: AppConfig, session_state: Mapping[str, Any]) -> AppConfig:
    """Return runtime config enforcing session-only visitor keys in public demo mode."""
    groq_raw = session_state.get("public_demo_groq_key")
    gemini_raw = session_state.get("public_demo_gemini_key")
    return config.resolve_session_keys(
        groq_key=str(groq_raw) if groq_raw is not None else None,
        gemini_key=str(gemini_raw) if gemini_raw is not None else None,
    )


def public_demo_runs_remaining(
    config: AppConfig, session_state: Mapping[str, Any]
) -> tuple[int, int]:
    """Return (used, remaining) live runs for the current public demo session."""
    used = max(0, int(session_state.get("public_demo_runs_used", 0) or 0))
    if not config.public_demo_mode:
        return used, 10_000
    remaining = max(0, config.public_demo_max_runs_per_session - used)
    return used, remaining


def consume_public_demo_run(config: AppConfig, session_state: MutableMapping[str, Any]) -> bool:
    """Reserve one live run slot in session_state when public_demo_mode is active."""
    if not config.public_demo_mode:
        return True
    used, remaining = public_demo_runs_remaining(config, session_state)
    if remaining <= 0:
        return False
    session_state["public_demo_runs_used"] = used + 1
    return True


def refund_public_demo_run(config: AppConfig, session_state: MutableMapping[str, Any]) -> bool:
    """Return one reserved live run slot when a run fails before completing."""
    if not config.public_demo_mode:
        return False
    used, _remaining = public_demo_runs_remaining(config, session_state)
    if used <= 0:
        return False
    session_state["public_demo_runs_used"] = used - 1
    return True


_FAVICON_PATH = Path(__file__).resolve().parent / "src" / "ui" / "assets" / "favicon-32.png"

st.set_page_config(
    page_title="Prompalex",
    page_icon=str(_FAVICON_PATH) if _FAVICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _run_with_live_trace(
    *,
    mode: RunMode,
    raw_input: str,
    config: AppConfig,
    verify_with_generation: bool = False,
    preview_shot1_keyframe: bool = False,
    use_docker: bool = False,
    target_generator: GeneratorProfileId = "generic",
    lang: UILang = "en",
) -> OptimizationResult | MediaOptimizationResult | CodeOptimizationResult:
    """Execute Text, Media, or Code pipeline while streaming a vertical TraceEvent timeline."""
    event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

    def _on_trace(event: TraceEvent) -> None:
        event_queue.put(("event", event))

    def _worker() -> None:
        try:
            llm = MultiProviderLLMClient(config)

            async def _execute() -> Any:
                try:
                    cache_enabled = not config.public_demo_mode
                    if mode == "text":
                        pipeline = PrompalexPipeline(llm, config)
                        return await pipeline.run(
                            raw_input,
                            on_trace=_on_trace,
                            use_analyzer_cache=cache_enabled,
                            save_run_cache=cache_enabled,
                            save_checkpoints=cache_enabled,
                            auto_resume=cache_enabled,
                        )
                    if mode == "code":
                        code_pipeline = CodePrompalexPipeline(llm, config)
                        return await code_pipeline.run(
                            raw_input,
                            use_docker=use_docker,
                            on_trace=_on_trace,
                            use_analyzer_cache=cache_enabled,
                            save_run_cache=cache_enabled,
                            save_checkpoints=cache_enabled,
                            auto_resume=cache_enabled,
                        )
                    media_pipeline = MediaPrompalexPipeline(llm, config)
                    return await media_pipeline.run(
                        raw_input,
                        mode=mode,
                        target_generator=target_generator,
                        verify_with_generation=verify_with_generation,
                        preview_shot1_keyframe=preview_shot1_keyframe,
                        on_trace=_on_trace,
                        use_analyzer_cache=cache_enabled,
                        save_run_cache=cache_enabled,
                        save_checkpoints=cache_enabled,
                        auto_resume=cache_enabled,
                    )
                finally:
                    await llm.aclose()

            res = asyncio.run(_execute())
            event_queue.put(("result", res))
        except Exception as exc:  # noqa: BLE001 - surfaced cleanly without stack trace
            event_queue.put(("error", exc))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    timeline_slot = st.empty()
    events: list[TraceEvent] = []
    start_ts = time.perf_counter()
    final_result: OptimizationResult | MediaOptimizationResult | CodeOptimizationResult | None = (
        None
    )
    worker_error: Exception | None = None

    while thread.is_alive() or not event_queue.empty():
        while True:
            try:
                kind, payload = event_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "event":
                events.append(payload)
            elif kind == "result":
                final_result = payload
            elif kind == "error":
                worker_error = payload

        elapsed_now = time.perf_counter() - start_ts
        timeline_slot.html(
            render_timeline_html(
                events,
                active_mode=mode,
                elapsed_s=elapsed_now,
                circuit_breaker_s=config.circuit_breaker_seconds,
                running=(final_result is None and worker_error is None),
                error_message=str(worker_error) if worker_error else None,
                lang=lang,
            )
        )
        if final_result is not None or worker_error is not None:
            break
        time.sleep(0.1)

    thread.join(timeout=1.0)
    if worker_error is not None:
        raise worker_error
    if final_result is None:
        raise RuntimeError("Pipeline thread exited without returning a result.")

    timeline_slot.empty()
    return final_result


def _handle_load_cached(
    *,
    active_mode: RunMode,
    raw_prompt: str,
    config: AppConfig,
    cache: DiskCache,
    target_generator: GeneratorProfileId = "generic",
) -> None:
    if config.public_demo_mode:
        try:
            curated = cache.load_curated_demo_run(active_mode)
        except (OSError, ValueError):
            logger.exception("Could not load the curated %s example", active_mode)
            st.error(
                f"Could not load the curated {active_mode.title()} example. "
                "The example data may be invalid or unavailable."
            )
            return
        if curated is None:
            st.warning(f"No curated {active_mode.title()} example is available.")
            return
        st.session_state["active_result"] = curated
        st.session_state["loaded_from_cache"] = True
        st.session_state["pending_prompt_input"] = (
            curated.raw_prompt
            if active_mode == "text"
            else curated.raw_request
            if active_mode == "code"
            else curated.raw_idea
        )
        st.rerun()

    cleaned = raw_prompt.strip()
    cache_key = (
        compute_cache_key(
            cleaned,
            config,
            mode=active_mode,
            target_generator=target_generator,
        )
        if cleaned
        else ""
    )

    if active_mode == "text":
        cached: Any = cache.get_run(cache_key) if cache_key else None
        if cached is not None:
            st.session_state["active_result"] = cached
            st.session_state["loaded_from_cache"] = True
            st.rerun()
        available = cache.list_runs()
        if available:
            st.session_state["active_result"] = available[0]
            st.session_state["loaded_from_cache"] = True
            st.session_state["pending_prompt_input"] = available[0].raw_prompt
            st.rerun()
        curated = cache.load_curated_demo_run(active_mode)
        if curated is not None:
            st.session_state["active_result"] = curated
            st.session_state["loaded_from_cache"] = True
            st.rerun()
        st.warning("No cached Text runs or curated examples found.")
    elif active_mode == "code":
        cached = cache.get_code_run(cache_key) if cache_key else None
        if cached is not None:
            st.session_state["active_result"] = cached
            st.session_state["loaded_from_cache"] = True
            st.rerun()
        available_code = cache.list_code_runs()
        if available_code:
            st.session_state["active_result"] = available_code[0]
            st.session_state["loaded_from_cache"] = True
            st.session_state["pending_prompt_input"] = available_code[0].raw_request
            st.rerun()
        curated = cache.load_curated_demo_run(active_mode)
        if curated is not None:
            st.session_state["active_result"] = curated
            st.session_state["loaded_from_cache"] = True
            st.rerun()
        st.warning("No cached Code runs or curated examples found.")
    else:
        cached = cache.get_media_run(cache_key) if cache_key else None
        if cached is None and cleaned and target_generator != "generic":
            generic_key = compute_cache_key(cleaned, config, mode=active_mode)
            base_cached = cache.get_media_run(generic_key)
            if base_cached is not None:
                cached = regenerate_media_from_assumptions(
                    base_cached,
                    base_cached.assumptions,
                    config,
                    target_generator=target_generator,
                )
        if cached is not None:
            st.session_state["active_result"] = cached
            st.session_state["loaded_from_cache"] = True
            st.rerun()
        available_media = cache.list_media_runs(mode=active_mode)
        if available_media:
            loaded_media = available_media[0]
            if target_generator != loaded_media.target_generator:
                loaded_media = regenerate_media_from_assumptions(
                    loaded_media,
                    loaded_media.assumptions,
                    config,
                    target_generator=target_generator,
                )
            st.session_state["active_result"] = loaded_media
            st.session_state["loaded_from_cache"] = True
            st.session_state["pending_prompt_input"] = loaded_media.raw_idea
            st.rerun()
        curated = cache.load_curated_demo_run(active_mode)
        if curated is not None:
            st.session_state["active_result"] = curated
            st.session_state["loaded_from_cache"] = True
            st.rerun()
        st.warning(f"No cached {active_mode.title()} runs or curated examples found.")


def _process_input_actions(
    actions: InputActions,
    *,
    config: AppConfig,
    cache: DiskCache,
    history_store: HistoryStore,
    lang: UILang,
) -> None:
    if actions.load_clicked:
        try:
            _handle_load_cached(
                active_mode=actions.active_mode,
                raw_prompt=actions.raw_prompt,
                config=config,
                cache=cache,
                target_generator=actions.target_generator,
            )
        except Exception as exc:  # noqa: BLE001 - corrupt cache/fixture data must not traceback
            logger.exception("Failed to load a cached run")
            st.error(format_friendly_error(exc, lang))

    if actions.run_clicked:
        missing = config.missing_keys()
        if missing:
            if config.public_demo_mode:
                st.error(
                    f"Public demo disables host keys ({', '.join(missing)} missing in session). "
                    "Enter your own keys under `Public demo keys` in the sidebar (session only, never logged) "
                    "or click `Load saved example`."
                )
            else:
                st.error(
                    f"Missing required API key(s) in `.env`: {', '.join(missing)}. "
                    "Add them to `.env` (see `.env.example`) or click `Load saved example`."
                )
        elif detect_secret_pattern(actions.raw_prompt):
            st.error(
                "Prompt appears to contain a credential-like secret. Remove it before running; "
                "Prompalex will not send or cache secret-looking prompts."
            )
        elif not actions.raw_prompt.strip():
            st.warning("Please enter a prompt before optimizing.")
        elif len(actions.raw_prompt.strip()) > config.max_raw_prompt_chars:
            st.warning(
                f"Prompt is too long ({len(actions.raw_prompt.strip()):,} chars). "
                f"Maximum supported length is {config.max_raw_prompt_chars:,} chars."
            )
        elif not consume_public_demo_run(config, st.session_state):
            st.warning(
                f"Public demo per-session limit reached ({config.public_demo_max_runs_per_session}/"
                f"{config.public_demo_max_runs_per_session} live runs). "
                "Click `Load saved example` anytime or start a new browser session."
            )
        else:
            try:
                result = _run_with_live_trace(
                    mode=actions.active_mode,
                    raw_input=actions.raw_prompt,
                    config=config,
                    verify_with_generation=actions.verify_with_generation,
                    preview_shot1_keyframe=actions.preview_shot1_keyframe,
                    use_docker=actions.use_docker,
                    target_generator=actions.target_generator,
                    lang=lang,
                )
                st.session_state["active_result"] = result
                st.session_state["loaded_from_cache"] = False
                try:
                    saved_rec = history_store.save_result(result, is_cached_demo=False)
                    st.session_state["active_history_run_id"] = saved_rec.run_id
                    st.session_state.pop("history_save_warning", None)
                except SecretDetectedInPromptError as sec_err:
                    st.session_state["history_save_warning"] = str(sec_err)
                except Exception:  # noqa: BLE001 - run succeeded; report save failure as a warning
                    logger.exception("Run completed but saving to History failed")
                    st.session_state["history_save_warning"] = (
                        "Run completed, but saving to History failed. "
                        "The result below is still available."
                        if lang == "en"
                        else "اكتملت الجلسة، لكن حفظها في السجل فشلت. ما زالت النتيجة أدناه متاحة."
                    )
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - friendly message without stack trace
                refund_public_demo_run(config, st.session_state)
                st.error(format_friendly_error(exc, lang))

    if actions.rerun_bundle_clicked and actions.uploaded_bundle is not None:
        missing = config.missing_keys()
        if missing:
            if config.public_demo_mode:
                st.error(
                    f"Public demo disables host keys ({', '.join(missing)} missing in session). "
                    "Enter your own keys in the sidebar first."
                )
            else:
                st.error(f"Missing required API key(s) in `.env`: {', '.join(missing)}.")
        elif not isinstance(getattr(actions.uploaded_bundle, "size", None), int):
            st.error("Could not determine export bundle size; upload it again.")
        elif actions.uploaded_bundle.size > MAX_IMPORT_UPLOAD_BYTES:  # type: ignore[attr-defined]
            st.error(
                f"Export bundle exceeds the {MAX_IMPORT_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
            )
        elif not consume_public_demo_run(config, st.session_state):
            st.warning(
                f"Public demo per-session limit reached ({config.public_demo_max_runs_per_session} live runs)."
            )
        else:
            try:
                raw_bytes = actions.uploaded_bundle.read().decode("utf-8")  # type: ignore[attr-defined]
                bundle = load_export_bundle(raw_bytes)
                if detect_secret_pattern(bundle.raw_prompt):
                    refund_public_demo_run(config, st.session_state)
                    st.error(
                        "Export bundle prompt appears to contain a credential-like secret. "
                        "Remove it before rerunning."
                    )
                    return
                llm = MultiProviderLLMClient(config)

                async def _rerun_and_close() -> Any:
                    try:
                        return await rerun_export_bundle(bundle, llm, config)
                    finally:
                        await llm.aclose()

                rerun_out = asyncio.run(_rerun_and_close())
                report = rerun_out["holdout_report"]
                st.info(
                    f"Bundle rerun complete — Train: {rerun_out['baseline_train_score']:.1f} to "
                    f"{rerun_out['best_train_score']:.1f} · "
                    f"Holdout: {report.baseline_holdout_score:.1f} to {report.best_holdout_score:.1f}"
                )
            except Exception as exc:  # noqa: BLE001
                refund_public_demo_run(config, st.session_state)
                st.error(format_friendly_error(exc, lang))


def _sync_public_demo_secrets() -> None:
    """Populate non-secret deployment flags from Streamlit secrets.toml when present."""
    import os

    candidates = (
        Path.home() / ".streamlit" / "secrets.toml",
        Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
    )
    if not any(p.exists() for p in candidates):
        return
    try:
        for flag_key in (
            "PROMPALEX_PUBLIC_DEMO",
            "PROMPALEX_PUBLIC_DEMO_MAX_RUNS",
            "PROMPALEX_REPO_URL",
        ):
            if flag_key in st.secrets:
                os.environ.setdefault(flag_key, str(st.secrets[flag_key]))
    except Exception:  # noqa: BLE001 - ignore if runtime has no readable secrets store
        pass


def main() -> None:
    """Render wide two-column editorial Prompalex UI with left sidebar and result-first flow."""
    _sync_public_demo_secrets()
    base_config = load_config()
    config = resolve_runtime_config(base_config, st.session_state)
    cache = DiskCache(config)
    history_store = get_history_store(config, st.session_state)

    active_mode, lang, theme_choice, ui_view = render_sidebar(
        history_store=history_store,
        config=config,
    )

    if ui_view == "History":
        render_header(lang=lang, show_subtitle=False, title_key="page_title_history")
        render_history_panel(
            store=history_store,
            config=config,
            lang=lang,
            theme_choice=theme_choice,
        )
        render_footer(None, lang=lang, repo_url=config.repo_url)
        return

    active = st.session_state.get("active_result")
    loaded_from_cache = bool(st.session_state.get("loaded_from_cache", False))
    has_result = isinstance(
        active, (OptimizationResult, MediaOptimizationResult, CodeOptimizationResult)
    )

    if has_result:
        render_result(
            active,
            loaded_from_cache=loaded_from_cache,
            lang=lang,
            theme=theme_choice,
            config=config,
            target_generator=st.session_state.get("media_target_generator"),
            include_details=True,
        )

        save_warning = st.session_state.get("history_save_warning")
        if isinstance(save_warning, str) and save_warning:
            st.warning(save_warning)

        if loaded_from_cache and st.button(
            t(lang, "bookmark_demo_btn"),
            key=f"bookmark_demo_{active.run_id}",
            type="secondary",
        ):
            try:
                history_store.save_result(active, is_cached_demo=True)
                st.info(
                    "Saved to History as a cached demo."
                    if lang == "en"
                    else "تم حفظ المثال في السجل كمثال مخبّأ."
                )
            except SecretDetectedInPromptError as sec_err:
                st.warning(str(sec_err))

        with st.expander(t(lang, "edit_prompt_expander"), expanded=False):
            actions = render_input_panel(
                active_mode=active_mode,
                lang=lang,
                config=config,
                show_empty_note=False,
            )
            _process_input_actions(
                actions,
                config=config,
                cache=cache,
                history_store=history_store,
                lang=lang,
            )
    else:
        render_header(lang=lang, show_subtitle=True, title_key="page_title_optimize")
        actions = render_input_panel(
            active_mode=active_mode,
            lang=lang,
            config=config,
            show_empty_note=True,
            history_store=history_store,
        )
        _process_input_actions(
            actions,
            config=config,
            cache=cache,
            history_store=history_store,
            lang=lang,
        )

    render_footer(
        active if has_result else None,
        lang=lang,
        repo_url=config.repo_url,
    )


if __name__ == "__main__":
    main()
