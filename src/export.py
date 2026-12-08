"""Export helpers for final prompt (.txt) and reproducible bundle (.json)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from src.config import AppConfig
from src.executor import PromptExecutor
from src.judge import HybridJudge
from src.llm import LLMClient
from src.schemas import (
    CodeExportBundle,
    CodeOptimizationResult,
    ExportBundle,
    HoldoutReport,
    MediaExportBundle,
    MediaOptimizationResult,
    OptimizationResult,
)


def export_prompt_txt(result: OptimizationResult) -> str:
    """Return the final optimized prompt as plain text."""
    return result.best_prompt


def build_export_bundle(result: OptimizationResult) -> ExportBundle:
    """Package rubric, tests, prompts, and scores into a portable bundle."""
    return ExportBundle(
        exported_at=datetime.now(UTC).isoformat(),
        raw_prompt=result.raw_prompt,
        best_prompt=result.best_prompt,
        analysis=result.analysis,
        baseline_train_score=result.baseline_train_score,
        best_train_score=result.best_train_score,
        baseline_holdout_score=result.holdout_report.baseline_holdout_score,
        best_holdout_score=result.holdout_report.best_holdout_score,
        overfitting_warning=result.holdout_report.overfitting_warning,
        independence_degraded=result.independence_degraded,
        models_used=result.models_used,
        stop_reason=result.stop_reason,
    )


def export_bundle_json(result: OptimizationResult) -> str:
    """Serialize an ExportBundle to formatted JSON."""
    return build_export_bundle(result).model_dump_json(indent=2)


def load_export_bundle(raw_json: str) -> ExportBundle:
    """Parse and validate an exported JSON bundle."""
    return ExportBundle.model_validate_json(raw_json)


def build_media_export_bundle(
    result: MediaOptimizationResult, config: AppConfig
) -> MediaExportBundle:
    """Package media rubric, spec, structured prompt, variants, checks, and scores."""
    from src.media_formatter import hydrate_media_result_view

    hydrated = hydrate_media_result_view(result, config)
    balanced_checks = next(
        (v.checks for v in hydrated.variants if v.level == hydrated.selected_variant),
        hydrated.variants[0].checks if hydrated.variants else [],
    )
    return MediaExportBundle(
        exported_at=datetime.now(UTC).isoformat(),
        mode=hydrated.mode,
        target_generator=hydrated.target_generator,
        raw_idea=hydrated.raw_idea,
        best_prompt=hydrated.best_prompt,
        analysis=hydrated.analysis,
        assumptions=hydrated.assumptions,
        structured_prompt=hydrated.structured_prompt,
        variants=hydrated.variants,
        deterministic_checks=balanced_checks,
        baseline_score=hydrated.baseline_score,
        best_score=hydrated.best_score,
        tier1_label=hydrated.tier1_label,
        video_label=hydrated.video_label,
        tier2_report=hydrated.tier2_report,
        independence_degraded=hydrated.independence_degraded,
        models_used=hydrated.models_used,
        stop_reason=hydrated.stop_reason,
    )


def export_media_bundle_json(result: MediaOptimizationResult, config: AppConfig) -> str:
    """Serialize a MediaExportBundle to formatted JSON."""
    return build_media_export_bundle(result, config).model_dump_json(indent=2)


def build_code_export_bundle(result: CodeOptimizationResult) -> CodeExportBundle:
    """Package spec, validated train/holdout tests, prompts, and scores into JSON."""
    return CodeExportBundle(
        exported_at=datetime.now(UTC).isoformat(),
        raw_request=result.raw_request,
        best_prompt=result.best_prompt,
        spec=result.analysis.spec,
        validated_train=result.validation.validated_train,
        validated_holdout=result.validation.validated_holdout,
        baseline_train_score=result.baseline_train_score,
        best_train_score=result.best_train_score,
        baseline_holdout_score=(
            result.holdout_report.baseline_holdout_score if result.holdout_report else None
        ),
        best_holdout_score=(
            result.holdout_report.best_holdout_score if result.holdout_report else None
        ),
        overfitting_warning=(
            result.holdout_report.overfitting_warning if result.holdout_report else False
        ),
        verification_label=result.verification_label,
        independence_degraded=result.independence_degraded,
        models_used=result.models_used,
        stop_reason=result.stop_reason,
    )


def export_code_bundle_json(result: CodeOptimizationResult) -> str:
    """Serialize a CodeExportBundle to formatted JSON."""
    return build_code_export_bundle(result).model_dump_json(indent=2)


async def rerun_export_bundle(
    bundle: ExportBundle,
    llm: LLMClient,
    config: AppConfig,
) -> dict[str, float | HoldoutReport]:
    """Re-evaluate an exported bundle's raw and best prompts on new models."""
    executor = PromptExecutor(llm, config)
    judge = HybridJudge(llm, config)
    all_cases = [*bundle.analysis.train_cases, *bundle.analysis.holdout_cases]

    base_execs, best_execs = await asyncio.gather(
        executor.execute_batch(bundle.raw_prompt, all_cases),
        executor.execute_batch(bundle.best_prompt, all_cases),
    )
    base_res, best_res = await asyncio.gather(
        judge.evaluate_batch(bundle.analysis, base_execs),
        judge.evaluate_batch(bundle.analysis, best_execs),
    )

    def _avg(cases, evals):
        vals = [evals[c.case_id].total_score for c in cases if c.case_id in evals]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    base_train = _avg(bundle.analysis.train_cases, base_res.evaluations)
    best_train = _avg(bundle.analysis.train_cases, best_res.evaluations)
    base_holdout = _avg(bundle.analysis.holdout_cases, base_res.evaluations)
    best_holdout = _avg(bundle.analysis.holdout_cases, best_res.evaluations)
    train_gain = round(best_train - base_train, 2)
    holdout_gain = round(best_holdout - base_holdout, 2)

    report = HoldoutReport(
        baseline_holdout_score=base_holdout,
        best_holdout_score=best_holdout,
        holdout_gain=holdout_gain,
        train_gain=train_gain,
        overfitting_warning=(
            train_gain >= config.overfitting_min_train_gain
            and holdout_gain < config.overfitting_holdout_ratio * train_gain
        ),
        baseline_cases=[
            base_res.evaluations[c.case_id]
            for c in bundle.analysis.holdout_cases
            if c.case_id in base_res.evaluations
        ],
        best_cases=[
            best_res.evaluations[c.case_id]
            for c in bundle.analysis.holdout_cases
            if c.case_id in best_res.evaluations
        ],
    )
    return {
        "baseline_train_score": base_train,
        "best_train_score": best_train,
        "holdout_report": report,
    }
