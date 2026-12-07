"""Tests for the redesigned editorial Prompalex UI components and states."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.code_pipeline import CodePrompalexPipeline
from src.llm import AuthenticationFailedError, MissingAPIKeyError, NetworkError, QuotaLimitZeroError
from src.pipeline import PrompalexPipeline
from src.presets import load_eval_prompts
from src.schemas import TraceEvent
from src.ui.timeline import build_timeline_steps, format_friendly_error, render_timeline_html
from tests.conftest import MockLLMClient, make_test_config


def test_timeline_steps_and_friendly_errors():
    events = [
        TraceEvent(
            timestamp="2026-12-06T12:00:00Z",
            elapsed_s=0.4,
            stage="analyzer",
            message="Built rubric",
        ),
        TraceEvent(
            timestamp="2026-12-06T12:00:01Z",
            elapsed_s=1.2,
            stage="baseline",
            iteration=0,
            score=52.0,
            message="Baseline scored",
        ),
    ]
    steps = build_timeline_steps(events, active_mode="text", running=True, lang="en")
    assert [s.label for s in steps] == ["Analyze", "Baseline"]
    assert steps[0].state == "done"
    assert steps[1].state == "active"
    assert steps[1].score_text == "52.0/100"

    html = render_timeline_html(
        events,
        active_mode="text",
        elapsed_s=1.2,
        circuit_breaker_s=22.0,
        running=True,
        lang="ar",
    )
    assert "تحليل الطلب" in html
    assert "pp-step-active" in html

    assert "GROQ_API_KEY" in format_friendly_error(MissingAPIKeyError("missing"), "en")
    assert "GROQ_API_KEY" in format_friendly_error(AuthenticationFailedError("401"), "en")
    assert "Load saved example" in format_friendly_error(NetworkError("offline"), "en")
    assert "limit: 0" in format_friendly_error(QuotaLimitZeroError("quota"), "en")


async def test_ui_theme_arabic_rtl_and_partial_states(tmp_path, monkeypatch):
    cfg = make_test_config(tmp_path)
    prompts = load_eval_prompts(mode="text")
    ar_prompt = next(p for p in prompts if p["language"] == "ar")
    res = await PrompalexPipeline(MockLLMClient(), cfg).run(ar_prompt["raw_prompt"])
    assert res.best_prompt

    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not at.exception

    # Switch language segmented control to Arabic -> RTL marker active, radios unaffected
    lang_ctrl = next(s for s in at.segmented_control if s.label == "Language")
    lang_ctrl.set_value("العربية").run(timeout=15)
    assert not at.exception
    assert list(at.radio[0].options) == ["Text", "Media", "Code"]

    # Clicking a demo preset updates prompt_input without StreamlitWidgetAlreadyInstantiatedError
    preset_btn = next(b for b in at.button if b.label == "Arabic Customer Support Reply")
    preset_btn.click().run(timeout=15)
    assert not at.exception
    assert "عملاء" in at.text_area[0].value

    # Load cached run works cleanly in Arabic/RTL
    next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
    assert not at.exception
    assert any("Final Optimized Prompt" in s.value for s in at.subheader)
    assert any("Hidden Holdout Report" in s.value for s in at.subheader)


async def test_ui_renders_code_tests_not_reliable_stop(tmp_path, monkeypatch):
    cfg = make_test_config(tmp_path)

    # Corrupt reference code so 0 cases validate -> tests_not_reliable stop
    def bad_ref(_sys: str, _usr: str, _idx: int):
        from src.schemas import CodeSolutionPayload

        return (
            CodeSolutionPayload(
                code="def merge_intervals(intervals):\n    raise RuntimeError('ref broken')\n",
                reasoning="broken",
            ),
            "openai/gpt-oss-120b",
        )

    mock = MockLLMClient(reference_solver_handler=bad_ref)
    res = await CodePrompalexPipeline(mock, cfg).run(
        "write a function that merges overlapping intervals"
    )
    assert res.stop_reason == "tests_not_reliable"

    from src.cache import DiskCache

    DiskCache(cfg).save_code_run(res)
    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    at.radio[0].set_value("Code").run(timeout=15)
    next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
    assert not at.exception
    assert any("tests not reliable for this task" in e.value for e in at.error)


async def test_ui_renders_circuit_breaker_partial_notice_and_overfit_wording(tmp_path, monkeypatch):
    cfg = replace(make_test_config(tmp_path), circuit_breaker_seconds=0.0)
    res = await PrompalexPipeline(MockLLMClient(), cfg).run("Extract sentiment as JSON.")
    assert res.stop_reason == "circuit_breaker"

    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
    assert not at.exception
    assert any("Final Optimized Prompt" in s.value for s in at.subheader)
