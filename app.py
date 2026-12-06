"""Prompalex Streamlit UI entrypoint: editorial single-column prompt optimizer."""

from __future__ import annotations

import asyncio
from pathlib import Path
import queue
import threading
import time
from typing import Any

import streamlit as st

from src.cache import DiskCache, compute_cache_key
from src.code_pipeline import CodePrompalexPipeline
from src.config import AppConfig, load_config
from src.export import load_export_bundle, rerun_export_bundle
from src.llm import MultiProviderLLMClient
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.presets import load_ui_presets
from src.schemas import (
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
    RunMode,
    TraceEvent,
)
from src.ui.details import render_details
from src.ui.footer import render_footer
from src.ui.header import render_header
from src.ui.i18n import UILang, t
from src.ui.input_panel import render_input_panel
from src.ui.result import (
    pick_adversarial_proof as _pick_adversarial_proof,
)
from src.ui.result import (
    render_result,
)
from src.ui.timeline import format_friendly_error, render_timeline_html

__all__ = ["_pick_adversarial_proof", "main"]

_FAVICON_PATH = Path(__file__).resolve().parent / "src" / "ui" / "assets" / "favicon-32.png"

st.set_page_config(
    page_title="Prompalex",
    page_icon=str(_FAVICON_PATH) if _FAVICON_PATH.exists() else None,
    layout="centered",
    initial_sidebar_state="collapsed",
)


def _run_with_live_trace(
    *,
    mode: RunMode,
    raw_input: str,
    config: AppConfig,
    verify_with_generation: bool = False,
    preview_shot1_keyframe: bool = False,
    use_docker: bool = False,
    lang: UILang = "en",
) -> OptimizationResult | MediaOptimizationResult | CodeOptimizationResult:
    """Execute Text, Media, or Code pipeline while streaming a vertical TraceEvent timeline."""
    event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

    def _on_trace(event: TraceEvent) -> None:
        event_queue.put(("event", event))

    def _worker() -> None:
        try:
            llm = MultiProviderLLMClient(config)
            if mode == "text":
                pipeline = PrompalexPipeline(llm, config)
                res: Any = asyncio.run(pipeline.run(raw_input, on_trace=_on_trace))
            elif mode == "code":
                code_pipeline = CodePrompalexPipeline(llm, config)
                res = asyncio.run(
                    code_pipeline.run(
                        raw_input,
                        use_docker=use_docker,
                        on_trace=_on_trace,
                    )
                )
            else:
                media_pipeline = MediaPrompalexPipeline(llm, config)
                res = asyncio.run(
                    media_pipeline.run(
                        raw_input,
                        mode=mode,
                        verify_with_generation=verify_with_generation,
                        preview_shot1_keyframe=preview_shot1_keyframe,
                        on_trace=_on_trace,
                    )
                )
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
) -> None:
    cleaned = raw_prompt.strip()
    cache_key = compute_cache_key(cleaned, config, mode=active_mode) if cleaned else ""

    if active_mode == "text":
        cached: Any = cache.get_run(cache_key) if cache_key else None
        if cached is not None:
            st.session_state["active_result"] = cached
            st.session_state["loaded_from_cache"] = True
            return
        available = cache.list_runs()
        if available:
            st.session_state["active_result"] = available[0]
            st.session_state["loaded_from_cache"] = True
            st.session_state["pending_prompt_input"] = available[0].raw_prompt
            st.rerun()
        st.warning("No cached Text runs found in `cache/runs/`.")
    elif active_mode == "code":
        cached = cache.get_code_run(cache_key) if cache_key else None
        if cached is not None:
            st.session_state["active_result"] = cached
            st.session_state["loaded_from_cache"] = True
            return
        available_code = cache.list_code_runs()
        if available_code:
            st.session_state["active_result"] = available_code[0]
            st.session_state["loaded_from_cache"] = True
            st.session_state["pending_prompt_input"] = available_code[0].raw_request
            st.rerun()
        st.warning("No cached Code runs found in `cache/runs/`.")
    else:
        cached = cache.get_media_run(cache_key) if cache_key else None
        if cached is not None:
            st.session_state["active_result"] = cached
            st.session_state["loaded_from_cache"] = True
            return
        available_media = cache.list_media_runs(mode=active_mode)
        if available_media:
            st.session_state["active_result"] = available_media[0]
            st.session_state["loaded_from_cache"] = True
            st.session_state["pending_prompt_input"] = available_media[0].raw_idea
            st.rerun()
        st.warning(f"No cached {active_mode.title()} runs found in `cache/runs/`.")


def main() -> None:
    """Render the single-column editorial Prompalex UI."""
    config = load_config()
    cache = DiskCache(config)

    active_mode, _mode_display, lang, theme_choice = render_header()
    presets = load_ui_presets(mode=active_mode)
    actions = render_input_panel(active_mode=active_mode, presets=presets, lang=lang)

    if actions.load_clicked:
        _handle_load_cached(
            active_mode=active_mode,
            raw_prompt=actions.raw_prompt,
            config=config,
            cache=cache,
        )

    if actions.run_clicked:
        missing = config.missing_keys()
        if missing:
            st.error(
                f"Missing required API key(s) in `.env`: {', '.join(missing)}. "
                "Add them to `.env` (see `.env.example`) or click `Load cached run`."
            )
        elif not actions.raw_prompt.strip():
            st.warning("Please enter a prompt before optimizing.")
        elif len(actions.raw_prompt.strip()) > config.max_raw_prompt_chars:
            st.warning(
                f"Prompt is too long ({len(actions.raw_prompt.strip()):,} chars). "
                f"Maximum supported length is {config.max_raw_prompt_chars:,} chars."
            )
        else:
            try:
                result = _run_with_live_trace(
                    mode=active_mode,
                    raw_input=actions.raw_prompt,
                    config=config,
                    verify_with_generation=actions.verify_with_generation,
                    preview_shot1_keyframe=actions.preview_shot1_keyframe,
                    use_docker=actions.use_docker,
                    lang=lang,
                )
                st.session_state["active_result"] = result
                st.session_state["loaded_from_cache"] = False
            except Exception as exc:  # noqa: BLE001 - friendly message without stack trace
                st.error(format_friendly_error(exc, lang))

    if actions.rerun_bundle_clicked and actions.uploaded_bundle is not None:
        missing = config.missing_keys()
        if missing:
            st.error(f"Missing required API key(s) in `.env`: {', '.join(missing)}.")
        else:
            try:
                raw_bytes = actions.uploaded_bundle.read().decode("utf-8")  # type: ignore[attr-defined]
                bundle = load_export_bundle(raw_bytes)
                llm = MultiProviderLLMClient(config)
                rerun_out = asyncio.run(rerun_export_bundle(bundle, llm, config))
                report = rerun_out["holdout_report"]
                st.info(
                    f"Bundle rerun complete — Train: {rerun_out['baseline_train_score']:.1f} to "
                    f"{rerun_out['best_train_score']:.1f} · "
                    f"Holdout: {report.baseline_holdout_score:.1f} to {report.best_holdout_score:.1f}"
                )
            except Exception as exc:  # noqa: BLE001
                st.error(format_friendly_error(exc, lang))

    active = st.session_state.get("active_result")
    loaded_from_cache = bool(st.session_state.get("loaded_from_cache", False))

    if isinstance(active, (OptimizationResult, MediaOptimizationResult, CodeOptimizationResult)):
        render_result(active, loaded_from_cache=loaded_from_cache, lang=lang, theme=theme_choice)
        render_details(active, lang=lang)
    else:
        st.html(
            f'<div class="pp-empty-note">'
            f"<strong>{t(lang, 'empty_title')}</strong> — {t(lang, 'empty_body')}"
            f"</div>"
        )

    render_footer(
        active
        if isinstance(active, (OptimizationResult, MediaOptimizationResult, CodeOptimizationResult))
        else None,
        lang=lang,
    )


if __name__ == "__main__":
    main()
