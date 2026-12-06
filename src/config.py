"""Central configuration for Prompalex."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelDefaults:
    """Default model identifiers used when `.env` does not override a role."""

    executor: str = "llama-3.1-8b-instant"
    architect: str = "llama-3.3-70b-versatile"
    analyzer: str = "gemini-2.5-flash"
    judge: str = "gemini-2.5-flash"
    image: str = "gemini-3.1-flash-lite-image"


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration loaded from environment variables."""

    config_version: str = "1.0.0"

    # API Keys (never logged or printed)
    groq_api_key: str | None = None
    gemini_api_key: str | None = None

    # Model IDs
    executor_model: str = ModelDefaults.executor
    architect_model: str = ModelDefaults.architect
    analyzer_model: str = ModelDefaults.analyzer
    judge_model: str = ModelDefaults.judge
    image_model: str = ModelDefaults.image

    # Fallback models if primary IDs are unavailable
    executor_fallback_models: tuple[str, ...] = (
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "allam-2-7b",
    )
    architect_fallback_models: tuple[str, ...] = (
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    )
    gemini_fallback_models: tuple[str, ...] = (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
    )
    image_fallback_models: tuple[str, ...] = (
        "gemini-3.1-flash-image",
        "gemini-2.5-flash-image",
        "gemini-3-pro-image",
    )

    # Optimization loop constants
    max_iterations: int = 3
    target_train_score: float = 90.0
    plateau_patience: int = 2
    circuit_breaker_seconds: float = 22.0

    # Overfitting rule: train_gain >= 10 and holdout_gain < 0.5 * train_gain
    overfitting_min_train_gain: float = 10.0
    overfitting_holdout_ratio: float = 0.5

    # Scoring weights (sum = 100.0)
    deterministic_weight: float = 40.0
    rubric_weight: float = 60.0

    # Analyzer enforcement constraints
    required_rubric_count: int = 5
    required_train_count: int = 3
    required_train_normal: int = 1
    required_train_adversarial: int = 2
    required_holdout_count: int = 3
    required_holdout_normal: int = 1
    required_holdout_adversarial: int = 2
    min_case_input_chars: int = 10
    max_case_input_chars: int = 2000
    max_raw_prompt_chars: int = 12000

    # LLM client concurrency, timeouts, retries
    default_max_concurrency: int = 6
    min_concurrency: int = 1
    llm_call_timeout_seconds: float = 15.0
    llm_max_retries: int = 8
    llm_backoff_base_seconds: float = 0.5
    llm_backoff_max_seconds: float = 16.0
    executor_max_tokens: int = 240

    # Temperatures
    executor_temperature: float = 0.0
    judge_temperature: float = 0.0
    analyzer_temperature: float = 0.1
    architect_temperature: float = 0.2

    # Media mode constraints & Tier 2 hard cap
    media_min_words: int = 20
    media_image_max_words: int = 180
    media_video_min_words: int = 35
    media_video_max_words: int = 320
    media_video_min_shots: int = 3
    media_video_max_shots: int = 5
    tier2_runs_per_prompt: int = 2
    tier2_max_generations: int = 4

    # Code mode constraints, weights & sandbox limits
    code_required_train_count: int = 6
    code_required_holdout_count: int = 6
    code_min_validated_train: int = 4
    code_min_validated_holdout: int = 4
    code_runs_per_prompt: int = 3
    code_executor_temperature: float = 0.2
    code_executor_max_tokens: int = 950
    code_benchmark_circuit_breaker_seconds: float = 900.0
    code_target_train_score: float = 95.0
    code_tests_weight: float = 70.0
    code_hard_weight: float = 20.0
    code_efficiency_weight: float = 10.0
    code_sandbox_timeout_seconds: float = 5.0
    code_sandbox_max_output_bytes: int = 32_768
    code_docker_image: str = "python:3.12-slim"

    # Directories
    root_dir: Path = field(default=ROOT_DIR)
    cache_dir: Path = field(default=ROOT_DIR / "cache")
    results_dir: Path = field(default=ROOT_DIR / "results")

    @property
    def analysis_cache_dir(self) -> Path:
        """Directory storing cached Analyzer results."""
        return self.cache_dir / "analysis"

    @property
    def checkpoint_cache_dir(self) -> Path:
        """Directory storing per-iteration JSON checkpoints."""
        return self.cache_dir / "checkpoints"

    @property
    def run_cache_dir(self) -> Path:
        """Directory storing completed run results."""
        return self.cache_dir / "runs"

    @property
    def media_cache_dir(self) -> Path:
        """Directory storing Tier 2 generated media artifacts."""
        return self.cache_dir / "media"

    def model_signature(self) -> dict[str, str]:
        """Return configured model IDs keyed by role for cache hashing."""
        return {
            "executor": self.executor_model,
            "architect": self.architect_model,
            "analyzer": self.analyzer_model,
            "judge": self.judge_model,
            "image": self.image_model,
        }

    def missing_keys(self) -> list[str]:
        """List required API environment variables missing from config."""
        missing: list[str] = []
        if not self.groq_api_key:
            missing.append("GROQ_API_KEY")
        if not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        return missing


def load_config(env_path: Path | None = None, override_env: bool = False) -> AppConfig:
    """Load configuration from `.env` and environment variables."""
    target_env = env_path or (ROOT_DIR / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=override_env)

    def _clean_env(name: str, default: str | None = None) -> str | None:
        val = os.getenv(name)
        if val is None:
            return default
        stripped = val.strip()
        return stripped if stripped else default

    cache_override = _clean_env("PROMPALEX_CACHE_DIR")
    bench_cb_raw = _clean_env("CODE_BENCHMARK_CIRCUIT_BREAKER_SECONDS")
    bench_cb = float(bench_cb_raw) if bench_cb_raw else 900.0
    return AppConfig(
        groq_api_key=_clean_env("GROQ_API_KEY"),
        gemini_api_key=_clean_env("GEMINI_API_KEY") or _clean_env("GOOGLE_API_KEY"),
        executor_model=_clean_env("EXECUTOR_MODEL", ModelDefaults.executor)
        or ModelDefaults.executor,
        architect_model=_clean_env("ARCHITECT_MODEL", ModelDefaults.architect)
        or ModelDefaults.architect,
        analyzer_model=_clean_env("ANALYZER_MODEL", ModelDefaults.analyzer)
        or ModelDefaults.analyzer,
        judge_model=_clean_env("JUDGE_MODEL", ModelDefaults.judge) or ModelDefaults.judge,
        image_model=_clean_env("IMAGE_MODEL", ModelDefaults.image) or ModelDefaults.image,
        code_benchmark_circuit_breaker_seconds=bench_cb,
        cache_dir=Path(cache_override) if cache_override else ROOT_DIR / "cache",
    )
