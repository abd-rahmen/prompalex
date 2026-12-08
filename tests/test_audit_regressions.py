from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import sqlite3

import pytest

from src.cache import DiskCache, _atomic_write_text, compute_cache_key
from src.code_pipeline import CodePrompalexPipeline
from src.config import MAX_IMPORT_UPLOAD_BYTES, AppConfig, load_config
from src.history import SecretDetectedInPromptError, SQLiteHistoryStore
from src.media_pipeline import MediaPrompalexPipeline
from src.pipeline import PrompalexPipeline
from src.run_explainer import build_run_grounding_payload
from src.schemas import OptimizationResult
from src.ui.result import resolve_media_artifact_path
from tests.conftest import MockLLMClient, make_test_config


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        (
            "CODE_BENCHMARK_CIRCUIT_BREAKER_SECONDS",
            "not-a-number",
            "CODE_BENCHMARK_CIRCUIT_BREAKER_SECONDS",
        ),
        ("CODE_BENCHMARK_CIRCUIT_BREAKER_SECONDS", "nan", "finite non-negative"),
        ("PROMPALEX_PUBLIC_DEMO_MAX_RUNS", "0", "positive integer"),
        ("PROMPALEX_PUBLIC_DEMO_MAX_RUNS", "invalid", "positive integer"),
    ],
)
def test_invalid_numeric_environment_values_fail_clearly(
    tmp_path, monkeypatch, name: str, value: str, message: str
):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        load_config(env_path=tmp_path / "missing.env")


def test_cache_key_tracks_mode_relevant_generation_settings(tmp_path):
    config = make_test_config(tmp_path)
    prompt = "same prompt"

    assert compute_cache_key(prompt, config, mode="text") != compute_cache_key(
        prompt,
        replace(config, executor_temperature=0.4),
        mode="text",
    )
    assert compute_cache_key(prompt, config, mode="text") != compute_cache_key(
        prompt,
        replace(config, executor_max_tokens=config.executor_max_tokens + 1),
        mode="text",
    )
    assert compute_cache_key(prompt, config, mode="text") == compute_cache_key(
        prompt,
        replace(config, image_model="unrelated-image-model"),
        mode="text",
    )


def test_cache_ids_reject_path_components_and_corrupt_entries_are_logged(tmp_path, caplog):
    cache = DiskCache(make_test_config(tmp_path))

    with pytest.raises(ValueError, match="unsupported path characters"):
        cache.get_run("..\\outside")

    cache.run_dir.mkdir(parents=True)
    corrupt_entry = cache.run_dir / "safe-id.json"
    corrupt_entry.write_text("{invalid json", encoding="utf-8")
    assert cache.get_run("safe-id") is None
    assert "Ignoring unreadable cache entry" in caplog.text


def test_secret_like_prompt_is_rejected_before_pipeline_call(tmp_path, monkeypatch):
    import app
    from src.ui.input_panel import InputActions

    errors = []
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(
        app,
        "_run_with_live_trace",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("pipeline must not run")),
    )
    actions = InputActions(
        raw_prompt="Use " + "gsk_" + "123456789012345678 in this task",
        active_mode="text",
        run_clicked=True,
        load_clicked=False,
        verify_with_generation=False,
        preview_shot1_keyframe=False,
        use_docker=False,
        uploaded_bundle=None,
        rerun_bundle_clicked=False,
    )
    config: AppConfig = make_test_config(tmp_path)

    app._process_input_actions(
        actions,
        config=config,
        cache=DiskCache(config),
        history_store=None,
        lang="en",
    )

    assert len(errors) == 1
    assert "credential-like secret" in errors[0]


async def test_all_pipelines_reject_secret_input_before_calls_or_cache_writes(tmp_path):
    config = make_test_config(tmp_path)
    llm = MockLLMClient()
    secret_prompt = "Use " + "gsk_" + "123456789012345678"
    text = PrompalexPipeline(llm, config)
    image = MediaPrompalexPipeline(llm, config)
    code = CodePrompalexPipeline(llm, config)

    with pytest.raises(SecretDetectedInPromptError):
        await text.run(secret_prompt)
    with pytest.raises(SecretDetectedInPromptError):
        await image.run(secret_prompt, mode="image")
    with pytest.raises(SecretDetectedInPromptError):
        await code.run(secret_prompt)

    assert llm.calls == []
    assert not config.analysis_cache_dir.exists()
    assert not config.checkpoint_cache_dir.exists()
    assert not config.run_cache_dir.exists()


def test_oversized_bundle_is_rejected_before_reading(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import app
    from src.ui.input_panel import InputActions

    errors = []
    monkeypatch.setattr(app.st, "error", errors.append)
    uploaded = SimpleNamespace(
        size=MAX_IMPORT_UPLOAD_BYTES + 1,
        read=lambda: (_ for _ in ()).throw(AssertionError("upload must not be read")),
    )
    actions = InputActions(
        raw_prompt="",
        active_mode="text",
        run_clicked=False,
        load_clicked=False,
        verify_with_generation=False,
        preview_shot1_keyframe=False,
        use_docker=False,
        uploaded_bundle=uploaded,
        rerun_bundle_clicked=True,
    )
    config = make_test_config(tmp_path)

    app._process_input_actions(
        actions,
        config=config,
        cache=DiskCache(config),
        history_store=None,
        lang="en",
    )

    assert len(errors) == 1
    assert "upload limit" in errors[0]


def test_sqlite_history_connections_are_closed_after_operations(tmp_path, monkeypatch):
    store = SQLiteHistoryStore(tmp_path / "history")
    connections = []
    connect = store._connect

    def tracking_connect():
        conn = connect()
        connections.append(conn)
        return conn

    monkeypatch.setattr(store, "_connect", tracking_connect)
    store.list_runs(limit=1)

    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")


def test_curated_demo_fixture_is_valid_and_separate_from_writable_cache(tmp_path):
    config = make_test_config(tmp_path)
    results = {
        mode: DiskCache.load_curated_demo_run(mode) for mode in ("text", "image", "video", "code")
    }

    assert isinstance(results["text"], OptimizationResult)
    assert all(result is not None for result in results.values())
    assert results["text"].run_id == "curated-public-demo-text"
    image_payload = build_run_grounding_payload(results["image"])
    assert image_payload["assumptions"][0]["key"] == "lighting"
    assert not config.analysis_cache_dir.exists()
    assert not config.checkpoint_cache_dir.exists()
    assert not config.run_cache_dir.exists()


def test_concurrent_cache_writes_use_unique_atomic_temporary_files(tmp_path):
    target = tmp_path / "cache" / "entry.json"
    values = range(16)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(lambda value: _atomic_write_text(target, json.dumps({"value": value})), values)
        )

    assert json.loads(target.read_text(encoding="utf-8"))["value"] in values
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []


def test_media_artifact_path_must_resolve_inside_media_cache(tmp_path):
    media_dir = tmp_path / "cache" / "media"
    media_dir.mkdir(parents=True)
    allowed = media_dir / "generated.png"
    allowed.write_bytes(b"image")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"image")

    assert resolve_media_artifact_path(str(allowed), media_dir) == allowed.resolve()
    assert resolve_media_artifact_path(str(outside), media_dir) is None
    assert resolve_media_artifact_path(str(media_dir / ".." / "outside.png"), media_dir) is None

    link = media_dir / "outside-link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        return
    assert resolve_media_artifact_path(str(link), media_dir) is None
