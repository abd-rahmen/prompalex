"""Disk caching for Analyzer outputs, iteration checkpoints, and completed runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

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


def compute_cache_key(
    raw_prompt: str,
    config: AppConfig,
    mode: RunMode = "text",
    *,
    target_generator: GeneratorProfileId = "generic",
) -> str:
    """Compute sha256(mode + raw_prompt + models + generator(when non-generic) + config_version)."""
    payload: dict[str, Any] = {
        "mode": mode,
        "raw_prompt": raw_prompt.strip(),
        "models": config.model_signature(),
        "config_version": config.config_version,
    }
    if mode in ("image", "video") and target_generator != "generic":
        payload["target_generator"] = target_generator
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


class DiskCache:
    """Manages analysis cache, iteration checkpoints, and completed run snapshots."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.analysis_dir = config.analysis_cache_dir
        self.checkpoint_dir = config.checkpoint_cache_dir
        self.run_dir = config.run_cache_dir

    # --- Text Mode ---
    def get_analysis(self, cache_key: str) -> AnalysisResult | None:
        """Load cached Text Analyzer output if present and valid."""
        path = self.analysis_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            return AnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_analysis(self, cache_key: str, analysis: AnalysisResult) -> Path:
        """Persist Text Analyzer output atomically by cache key."""
        path = self.analysis_dir / f"{cache_key}.json"
        _atomic_write_text(path, analysis.model_dump_json(indent=2))
        return path

    def get_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """Load a Text Mode run checkpoint by run ID."""
        path = self.checkpoint_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return RunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def find_incomplete_checkpoint(self, cache_key: str) -> RunCheckpoint | None:
        """Return the most progressed incomplete Text Mode checkpoint for cache_key."""
        if not self.checkpoint_dir.exists():
            return None
        candidates: list[RunCheckpoint] = []
        for path in self.checkpoint_dir.glob("*.json"):
            try:
                cp = RunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
                if cp.cache_key == cache_key and not cp.completed:
                    candidates.append(cp)
            except (OSError, ValueError):
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda item: (len(item.iterations), item.updated_at), reverse=True)
        return candidates[0]

    def save_checkpoint(self, checkpoint: RunCheckpoint) -> Path:
        """Save Text Mode iteration checkpoint atomically."""
        path = self.checkpoint_dir / f"{checkpoint.run_id}.json"
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2))
        return path

    def get_run(self, cache_key: str) -> OptimizationResult | None:
        """Load a completed Text Mode run matching cache_key."""
        path = self.run_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            return OptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_run(self, result: OptimizationResult) -> Path:
        """Persist a completed Text Mode run atomically."""
        path = self.run_dir / f"{result.cache_key}.json"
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
            try:
                runs.append(
                    OptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                continue
        return runs

    # --- Media Mode (Image & Video) ---
    def get_media_analysis(self, cache_key: str) -> MediaAnalysisResult | None:
        """Load cached Media Analyzer output by cache key."""
        path = self.analysis_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            return MediaAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_media_analysis(self, cache_key: str, analysis: MediaAnalysisResult) -> Path:
        """Persist Media Analyzer output atomically."""
        path = self.analysis_dir / f"{cache_key}.json"
        _atomic_write_text(path, analysis.model_dump_json(indent=2))
        return path

    def get_media_checkpoint(self, run_id: str) -> MediaRunCheckpoint | None:
        """Load a Media Mode checkpoint by run ID."""
        path = self.checkpoint_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return MediaRunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def find_incomplete_media_checkpoint(self, cache_key: str) -> MediaRunCheckpoint | None:
        """Return the latest incomplete Media Mode checkpoint matching cache_key."""
        if not self.checkpoint_dir.exists():
            return None
        candidates: list[MediaRunCheckpoint] = []
        for path in self.checkpoint_dir.glob("*.json"):
            try:
                cp = MediaRunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
                if cp.cache_key == cache_key and not cp.completed:
                    candidates.append(cp)
            except (OSError, ValueError):
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda item: (len(item.iterations), item.updated_at), reverse=True)
        return candidates[0]

    def save_media_checkpoint(self, checkpoint: MediaRunCheckpoint) -> Path:
        """Save Media Mode iteration checkpoint atomically."""
        path = self.checkpoint_dir / f"{checkpoint.run_id}.json"
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2))
        return path

    def get_media_run(self, cache_key: str) -> MediaOptimizationResult | None:
        """Load a completed Media Mode run by cache key."""
        path = self.run_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            return MediaOptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_media_run(self, result: MediaOptimizationResult) -> Path:
        """Persist a completed Media Mode run atomically."""
        path = self.run_dir / f"{result.cache_key}.json"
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
            try:
                item = MediaOptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))
                if mode is None or item.mode == mode:
                    runs.append(item)
            except (OSError, ValueError):
                continue
        return runs

    # --- Code Mode ---
    def get_code_analysis(self, cache_key: str) -> CodeAnalysisResult | None:
        """Load cached Code Analyzer spec and generated test cases."""
        path = self.analysis_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            return CodeAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_code_analysis(self, cache_key: str, analysis: CodeAnalysisResult) -> Path:
        """Persist Code Analyzer output atomically."""
        path = self.analysis_dir / f"{cache_key}.json"
        _atomic_write_text(path, analysis.model_dump_json(indent=2))
        return path

    def get_code_checkpoint(self, run_id: str) -> CodeRunCheckpoint | None:
        """Load a Code Mode checkpoint by run ID."""
        path = self.checkpoint_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return CodeRunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def find_incomplete_code_checkpoint(self, cache_key: str) -> CodeRunCheckpoint | None:
        """Return the latest incomplete Code Mode checkpoint matching cache_key."""
        if not self.checkpoint_dir.exists():
            return None
        candidates: list[CodeRunCheckpoint] = []
        for path in self.checkpoint_dir.glob("*.json"):
            try:
                cp = CodeRunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
                if cp.cache_key == cache_key and not cp.completed:
                    candidates.append(cp)
            except (OSError, ValueError):
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda item: (len(item.iterations), item.updated_at), reverse=True)
        return candidates[0]

    def save_code_checkpoint(self, checkpoint: CodeRunCheckpoint) -> Path:
        """Save Code Mode iteration checkpoint atomically."""
        path = self.checkpoint_dir / f"{checkpoint.run_id}.json"
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2))
        return path

    def get_code_run(self, cache_key: str) -> CodeOptimizationResult | None:
        """Load a completed Code Mode run by cache key."""
        path = self.run_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            return CodeOptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_code_run(self, result: CodeOptimizationResult) -> Path:
        """Persist a completed Code Mode run atomically."""
        path = self.run_dir / f"{result.cache_key}.json"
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
            try:
                runs.append(
                    CodeOptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                continue
        return runs
