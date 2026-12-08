"""Disk caching for Analyzer outputs, iteration checkpoints, and completed runs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from typing import Any, TypeVar

from pydantic import BaseModel

from src.config import AppConfig
from src.schemas import (
    AnalysisResult,
    CodeAnalysisResult,
    CodeOptimizationResult,
    CodeRunCheckpoint,
    GeneratorProfileId,
    MediaAnalysisResult,
    MediaMode,
    MediaOptimizationResult,
    MediaRunCheckpoint,
    OptimizationResult,
    RunCheckpoint,
    RunMode,
)

logger = logging.getLogger(__name__)
CacheModel = TypeVar("CacheModel", bound=BaseModel)


def _cache_path(directory: Path, cache_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", cache_id):
        raise ValueError("Cache ID contains unsupported path characters")
    return directory / f"{cache_id}.json"


def _load_cached_model(path: Path, model_type: type[CacheModel]) -> CacheModel | None:
    if not path.exists():
        return None
    try:
        return model_type.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable cache entry %s: %s", path, exc)
        return None


def compute_cache_key(
    raw_prompt: str,
    config: AppConfig,
    mode: RunMode = "text",
    *,
    target_generator: GeneratorProfileId = "generic",
) -> str:
    """Hash prompt, mode-relevant models/settings, and config version for cache identity."""
    model_roles = {
        "text": ("executor", "architect", "analyzer", "judge"),
        "image": ("analyzer", "architect", "judge", "image"),
        "video": ("analyzer", "architect", "judge", "image"),
        "code": ("executor", "architect", "analyzer", "judge"),
    }[mode]
    all_models = config.model_signature()
    temperatures = {
        "analyzer": config.analyzer_temperature,
        "architect": config.architect_temperature,
        "judge": config.judge_temperature,
    }
    if mode == "code":
        temperatures["executor"] = config.code_executor_temperature
        token_limit = config.code_executor_max_tokens
    else:
        temperatures["executor"] = config.executor_temperature
        token_limit = config.executor_max_tokens
    payload: dict[str, Any] = {
        "mode": mode,
        "raw_prompt": raw_prompt.strip(),
        "models": {role: all_models[role] for role in model_roles},
        "temperatures": temperatures,
        "executor_max_tokens": token_limit,
        "config_version": config.config_version,
    }
    if mode in ("image", "video") and target_generator != "generic":
        payload["target_generator"] = target_generator
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_file.write(content)
            tmp_path = Path(temp_file.name)
        if tmp_path is None:
            raise RuntimeError("Temporary cache file was not created")
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


class DiskCache:
    """Manages analysis cache, iteration checkpoints, and completed run snapshots."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.analysis_dir = config.analysis_cache_dir
        self.checkpoint_dir = config.checkpoint_cache_dir
        self.run_dir = config.run_cache_dir

    @staticmethod
    def load_curated_demo_run(
        mode: RunMode,
    ) -> OptimizationResult | MediaOptimizationResult | CodeOptimizationResult | None:
        """Load a checked-in, read-only demo fixture without consulting writable caches."""
        fixture_path = (
            Path(__file__).resolve().parent.parent
            / "eval"
            / "fixtures"
            / f"public_demo_{mode}.json"
        )
        if not fixture_path.is_file():
            return None
        model_type = {
            "text": OptimizationResult,
            "image": MediaOptimizationResult,
            "video": MediaOptimizationResult,
            "code": CodeOptimizationResult,
        }[mode]
        result = model_type.model_validate_json(fixture_path.read_text(encoding="utf-8"))
        if isinstance(result, MediaOptimizationResult) and result.mode != mode:
            raise ValueError(f"Curated {mode} fixture contains a {result.mode} result")
        return result

    # --- Text Mode ---
    def get_analysis(self, cache_key: str) -> AnalysisResult | None:
        """Load cached Text Analyzer output if present and valid."""
        return _load_cached_model(_cache_path(self.analysis_dir, cache_key), AnalysisResult)

    def save_analysis(self, cache_key: str, analysis: AnalysisResult) -> Path:
        """Persist Text Analyzer output atomically by cache key."""
        path = _cache_path(self.analysis_dir, cache_key)
        _atomic_write_text(path, analysis.model_dump_json(indent=2))
        return path

    def get_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """Load a Text Mode run checkpoint by run ID."""
        return _load_cached_model(_cache_path(self.checkpoint_dir, run_id), RunCheckpoint)

    def find_incomplete_checkpoint(self, cache_key: str) -> RunCheckpoint | None:
        """Return the most progressed incomplete Text Mode checkpoint for cache_key."""
        if not self.checkpoint_dir.exists():
            return None
        candidates: list[RunCheckpoint] = []
        for path in self.checkpoint_dir.glob("*.json"):
            cp = _load_cached_model(path, RunCheckpoint)
            if cp is not None and cp.cache_key == cache_key and not cp.completed:
                candidates.append(cp)
        if not candidates:
            return None
        candidates.sort(key=lambda item: (len(item.iterations), item.updated_at), reverse=True)
        return candidates[0]

    def save_checkpoint(self, checkpoint: RunCheckpoint) -> Path:
        """Save Text Mode iteration checkpoint atomically."""
        path = _cache_path(self.checkpoint_dir, checkpoint.run_id)
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2))
        return path

    def get_run(self, cache_key: str) -> OptimizationResult | None:
        """Load a completed Text Mode run matching cache_key."""
        return _load_cached_model(_cache_path(self.run_dir, cache_key), OptimizationResult)

    def save_run(self, result: OptimizationResult) -> Path:
        """Persist a completed Text Mode run atomically."""
        path = _cache_path(self.run_dir, result.cache_key)
        _atomic_write_text(path, result.model_dump_json(indent=2))
        return path

    def list_runs(self) -> list[OptimizationResult]:
        """List cached Text Mode runs sorted newest first."""
        if not self.run_dir.exists():
            return []
        runs: list[OptimizationResult] = []
        for path in sorted(
            self.run_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            result = _load_cached_model(path, OptimizationResult)
            if result is not None:
                runs.append(result)
        return runs

    # --- Media Mode (Image & Video) ---
    def get_media_analysis(self, cache_key: str) -> MediaAnalysisResult | None:
        """Load cached Media Analyzer output by cache key."""
        return _load_cached_model(_cache_path(self.analysis_dir, cache_key), MediaAnalysisResult)

    def save_media_analysis(self, cache_key: str, analysis: MediaAnalysisResult) -> Path:
        """Persist Media Analyzer output atomically."""
        path = _cache_path(self.analysis_dir, cache_key)
        _atomic_write_text(path, analysis.model_dump_json(indent=2))
        return path

    def get_media_checkpoint(self, run_id: str) -> MediaRunCheckpoint | None:
        """Load a Media Mode checkpoint by run ID."""
        return _load_cached_model(_cache_path(self.checkpoint_dir, run_id), MediaRunCheckpoint)

    def find_incomplete_media_checkpoint(self, cache_key: str) -> MediaRunCheckpoint | None:
        """Return the latest incomplete Media Mode checkpoint matching cache_key."""
        if not self.checkpoint_dir.exists():
            return None
        candidates: list[MediaRunCheckpoint] = []
        for path in self.checkpoint_dir.glob("*.json"):
            cp = _load_cached_model(path, MediaRunCheckpoint)
            if cp is not None and cp.cache_key == cache_key and not cp.completed:
                candidates.append(cp)
        if not candidates:
            return None
        candidates.sort(key=lambda item: (len(item.iterations), item.updated_at), reverse=True)
        return candidates[0]

    def save_media_checkpoint(self, checkpoint: MediaRunCheckpoint) -> Path:
        """Save Media Mode iteration checkpoint atomically."""
        path = _cache_path(self.checkpoint_dir, checkpoint.run_id)
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2))
        return path

    def get_media_run(self, cache_key: str) -> MediaOptimizationResult | None:
        """Load a completed Media Mode run by cache key."""
        return _load_cached_model(_cache_path(self.run_dir, cache_key), MediaOptimizationResult)

    def save_media_run(self, result: MediaOptimizationResult) -> Path:
        """Persist a completed Media Mode run atomically."""
        path = _cache_path(self.run_dir, result.cache_key)
        _atomic_write_text(path, result.model_dump_json(indent=2))
        return path

    def list_media_runs(self, mode: MediaMode | None = None) -> list[MediaOptimizationResult]:
        """List cached Media Mode runs optionally filtered by image or video."""
        if not self.run_dir.exists():
            return []
        runs: list[MediaOptimizationResult] = []
        for path in sorted(
            self.run_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            item = _load_cached_model(path, MediaOptimizationResult)
            if item is not None and (mode is None or item.mode == mode):
                runs.append(item)
        return runs

    # --- Code Mode ---
    def get_code_analysis(self, cache_key: str) -> CodeAnalysisResult | None:
        """Load cached Code Analyzer spec and generated test cases."""
        return _load_cached_model(_cache_path(self.analysis_dir, cache_key), CodeAnalysisResult)

    def save_code_analysis(self, cache_key: str, analysis: CodeAnalysisResult) -> Path:
        """Persist Code Analyzer output atomically."""
        path = _cache_path(self.analysis_dir, cache_key)
        _atomic_write_text(path, analysis.model_dump_json(indent=2))
        return path

    def get_code_checkpoint(self, run_id: str) -> CodeRunCheckpoint | None:
        """Load a Code Mode checkpoint by run ID."""
        return _load_cached_model(_cache_path(self.checkpoint_dir, run_id), CodeRunCheckpoint)

    def find_incomplete_code_checkpoint(self, cache_key: str) -> CodeRunCheckpoint | None:
        """Return the latest incomplete Code Mode checkpoint matching cache_key."""
        if not self.checkpoint_dir.exists():
            return None
        candidates: list[CodeRunCheckpoint] = []
        for path in self.checkpoint_dir.glob("*.json"):
            cp = _load_cached_model(path, CodeRunCheckpoint)
            if cp is not None and cp.cache_key == cache_key and not cp.completed:
                candidates.append(cp)
        if not candidates:
            return None
        candidates.sort(key=lambda item: (len(item.iterations), item.updated_at), reverse=True)
        return candidates[0]

    def save_code_checkpoint(self, checkpoint: CodeRunCheckpoint) -> Path:
        """Save Code Mode iteration checkpoint atomically."""
        path = _cache_path(self.checkpoint_dir, checkpoint.run_id)
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2))
        return path

    def get_code_run(self, cache_key: str) -> CodeOptimizationResult | None:
        """Load a completed Code Mode run by cache key."""
        return _load_cached_model(_cache_path(self.run_dir, cache_key), CodeOptimizationResult)

    def save_code_run(self, result: CodeOptimizationResult) -> Path:
        """Persist a completed Code Mode run atomically."""
        path = _cache_path(self.run_dir, result.cache_key)
        _atomic_write_text(path, result.model_dump_json(indent=2))
        return path

    def list_code_runs(self) -> list[CodeOptimizationResult]:
        """List cached Code Mode runs sorted newest first."""
        if not self.run_dir.exists():
            return []
        runs: list[CodeOptimizationResult] = []
        for path in sorted(
            self.run_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            result = _load_cached_model(path, CodeOptimizationResult)
            if result is not None:
                runs.append(result)
        return runs
