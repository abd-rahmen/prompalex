"""Tests for eval/prompts.json integrity, README injection, and app helpers."""

from eval.benchmark import BENCH_END, BENCH_START, _update_readme_section
from src.pipeline import PrompalexPipeline
from src.presets import load_eval_prompts, load_ui_presets
from tests.conftest import MockLLMClient, make_test_config


def test_eval_prompts_dataset_integrity():
    all_prompts = load_eval_prompts()
    assert len(all_prompts) == 28

    text_prompts = load_eval_prompts(mode="text")
    assert len(text_prompts) == 20
    arabic = [p for p in text_prompts if p["language"] == "ar"]
    assert len(arabic) == 6
    categories = {p["category"] for p in text_prompts}
    assert categories == {"extraction", "classification", "coding", "writing", "summarization"}

    image_prompts = load_eval_prompts(mode="image")
    assert len(image_prompts) == 5
    video_prompts = load_eval_prompts(mode="video")
    assert len(video_prompts) == 3

    assert len(load_ui_presets(mode="text")) == 3
    assert len(load_ui_presets(mode="image")) == 3
    assert len(load_ui_presets(mode="video")) == 3


def test_benchmark_readme_injection(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n\n{BENCH_START}\nplaceholder\n{BENCH_END}\n\n## Footer\n",
        encoding="utf-8",
    )
    _update_readme_section(readme, "| Metric | Value |\n| --- | --- |\n| Score | 95.0 |")
    updated = readme.read_text(encoding="utf-8")
    assert "placeholder" not in updated
    assert "| Score | 95.0 |" in updated
    assert "## Footer" in updated


async def test_app_helpers_and_import(tmp_path):
    import app

    cfg = make_test_config(tmp_path)
    res = await PrompalexPipeline(MockLLMClient(), cfg).run("Summarize feedback.")
    proof = app._pick_adversarial_proof(res)
    assert proof is not None
    base_case, best_case = proof
    assert base_case.category == "adversarial"
    assert base_case.case_id == best_case.case_id


async def test_streamlit_apptest_loads_cached_run_and_renders_dashboard(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    cfg = make_test_config(tmp_path)
    presets = load_ui_presets()
    await PrompalexPipeline(MockLLMClient(), cfg).run(presets[0]["raw_prompt"])

    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    # Click "Load cached run" button
    load_btns = [b for b in at.button if b.label == "Load saved example"]
    assert len(load_btns) == 1
    load_btns[0].click().run(timeout=15)
    assert not at.exception
    assert any("Final Optimized Prompt" in s.value for s in at.subheader)
    assert any("Hidden Holdout Report" in s.value for s in at.subheader)


async def test_load_cached_run_works_with_network_disabled(tmp_path, monkeypatch):
    """Check 10: Confirm 'Load cached run' works with socket network connections disabled."""
    from pathlib import Path
    import socket

    from streamlit.testing.v1 import AppTest

    cfg = make_test_config(tmp_path)
    presets = load_ui_presets()
    await PrompalexPipeline(MockLLMClient(), cfg).run(presets[0]["raw_prompt"])

    def _deny_network(*args, **kwargs):
        raise OSError("Network disabled for offline verification")

    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    load_btn = next(b for b in at.button if b.label == "Load saved example")
    load_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Final Optimized Prompt" in s.value for s in at.subheader)


def test_sync_readme_renders_code_tables_and_pending_text_placeholder(tmp_path):
    """eval.sync_readme emits pending Text placeholder when benchmark_text.md is absent."""
    from eval.sync_readme import SUMMARY_END, SUMMARY_START, sync_readme
    from src.config import ROOT_DIR

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    for name in ("benchmark_code.md", "benchmark_code_hard.md", "benchmark.md"):
        src = ROOT_DIR / "results" / name
        if src.exists():
            (res_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    readme = tmp_path / "README.md"
    readme.write_text(f"# Test\n\n{SUMMARY_START}\nold\n{SUMMARY_END}\n", encoding="utf-8")
    sync_readme(readme_path=readme, results_dir=res_dir)
    out = readme.read_text(encoding="utf-8")
    assert "Pending quota reset" in out
    assert "Code Standard (8 tasks, 3 runs)" in out
    assert "Code Hard (8 tasks, 3 runs)" in out
    assert "expr_evaluator" in out
