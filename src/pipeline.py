"""Core optimization loop, ratchet, circuit breaker, holdout verification, and checkpointing."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
import time
import uuid

from src.agents import AnalyzerAgent, ArchitectAgent
from src.cache import DiskCache, compute_cache_key
from src.config import AppConfig
from src.executor import PromptExecutor
from src.history import reject_secret_prompt
from src.judge import HybridJudge, JudgeBatchResult
from src.llm import LLMClient
from src.schemas import (
    AnalysisResult,
    CaseEvaluation,
    HoldoutReport,
    IterationRecord,
    OptimizationResult,
    RunCheckpoint,
    TestCase,
    TraceEvent,
)

TraceCallback = Callable[[TraceEvent], Awaitable[None] | None]


def _mean_score(cases: list[TestCase], evaluations: dict[str, CaseEvaluation]) -> float:
    scores = [evaluations[c.case_id].total_score for c in cases if c.case_id in evaluations]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 2)


def _record_model(models_used: dict[str, list[str]], role: str, model_id: str) -> None:
    if not model_id or model_id == "skipped":
        return
    bucket = models_used.setdefault(role, [])
    if model_id not in bucket:
        bucket.append(model_id)


def _trace_eval_telemetry(
    evals: list[CaseEvaluation],
    judge_model: str,
    judge_tokens: int,
    judge_latency_ms: float,
) -> dict[str, object]:
    exec_models = list(dict.fromkeys(ev.executor_model for ev in evals if ev.executor_model))
    return {
        "executor_model": ", ".join(exec_models),
        "executor_tokens": sum(ev.usage.total_tokens for ev in evals),
        "executor_latency_ms": round(sum(ev.executor_latency_ms for ev in evals), 2),
        "judge_model": judge_model,
        "judge_tokens": judge_tokens,
        "judge_latency_ms": round(judge_latency_ms, 2),
    }


def compute_overfitting_warning(train_gain: float, holdout_gain: float, config: AppConfig) -> bool:
    """Apply overfitting rule: train_gain >= 10 and holdout_gain < 0.5 * train_gain."""
    return (
        train_gain >= config.overfitting_min_train_gain
        and holdout_gain < config.overfitting_holdout_ratio * train_gain
    )


def compute_independence_degraded(models_used: dict[str, list[str]]) -> bool:
    """True when the prompt writer (architect) and judge used the same model."""
    architect_models = {m.strip().lower() for m in models_used.get("architect", []) if m.strip()}
    judge_models = {m.strip().lower() for m in models_used.get("judge", []) if m.strip()}
    if not architect_models or not judge_models:
        return False
    return bool(architect_models & judge_models)


class PrompalexPipeline:
    """Orchestrates test-driven prompt optimization with holdout verification."""

    def __init__(
        self,
        llm: LLMClient,
        config: AppConfig,
        cache: DiskCache | None = None,
    ) -> None:
        self.llm = llm
        self.config = config
        self.cache = cache or DiskCache(config)
        self.analyzer = AnalyzerAgent(llm, config)
        self.executor = PromptExecutor(llm, config)
        self.judge = HybridJudge(llm, config)
        self.architect = ArchitectAgent(llm, config)

    async def _emit(
        self,
        events: list[TraceEvent],
        callback: TraceCallback | None,
        *,
        start_time: float,
        stage: str,
        message: str,
        iteration: int | None = None,
        score: float | None = None,
        model_used: str | None = None,
        tokens: int = 0,
        latency_ms: float | None = None,
        data: dict[str, object] | None = None,
    ) -> None:
        event = TraceEvent(
            timestamp=datetime.now(UTC).isoformat(),
            elapsed_s=round(time.perf_counter() - start_time, 3),
            stage=stage,
            iteration=iteration,
            message=message,
            score=score,
            model_used=model_used,
            tokens=tokens,
            latency_ms=latency_ms,
            data=data or {},
        )
        events.append(event)
        if callback is not None:
            maybe_coro = callback(event)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

    async def _evaluate_prompt_on_cases(
        self,
        prompt_text: str,
        analysis: AnalysisResult,
        cases: list[TestCase],
    ) -> tuple[dict[str, CaseEvaluation], JudgeBatchResult]:
        executions = await self.executor.execute_batch(prompt_text, cases)
        judge_result = await self.judge.evaluate_batch(analysis, executions)
        return judge_result.evaluations, judge_result

    async def run(
        self,
        raw_prompt: str,
        *,
        on_trace: TraceCallback | None = None,
        use_analyzer_cache: bool = True,
        save_run_cache: bool = True,
        save_checkpoints: bool = True,
        resume_run_id: str | None = None,
        auto_resume: bool = True,
        circuit_breaker_seconds: float | None = None,
    ) -> OptimizationResult:
        """Run Analyzer, baseline, train-ratchet iterations, and single holdout verification."""
        reject_secret_prompt(raw_prompt)
        pipeline_start = time.perf_counter()
        active_circuit_breaker = (
            self.config.circuit_breaker_seconds
            if circuit_breaker_seconds is None
            else circuit_breaker_seconds
        )
        cleaned_prompt = raw_prompt.strip()
        if not cleaned_prompt:
            raise ValueError("raw_prompt cannot be empty")
        if len(cleaned_prompt) > self.config.max_raw_prompt_chars:
            raise ValueError(
                f"Prompt is too long ({len(cleaned_prompt):,} chars). "
                f"Maximum supported length is {self.config.max_raw_prompt_chars:,} chars."
            )

        cache_key = compute_cache_key(cleaned_prompt, self.config)
        trace_events: list[TraceEvent] = []
        models_used: dict[str, list[str]] = {}
        analyzer_cache_hit = False
        resumed_from_checkpoint = False

        checkpoint: RunCheckpoint | None = None
        if resume_run_id:
            checkpoint = self.cache.get_checkpoint(resume_run_id)
        elif auto_resume:
            checkpoint = self.cache.find_incomplete_checkpoint(cache_key)

        if checkpoint is not None and not checkpoint.completed and checkpoint.iterations:
            resumed_from_checkpoint = True
            run_id = checkpoint.run_id
            analysis = checkpoint.analysis
            iterations = list(checkpoint.iterations)
            trace_events = list(checkpoint.trace_events)
            best_prompt = checkpoint.best_prompt
            best_train_score = checkpoint.best_train_score
            baseline_train_score = checkpoint.baseline_train_score
            no_gain_streak = checkpoint.no_gain_streak
            for role, mids in checkpoint.models_used.items():
                for mid in mids:
                    _record_model(models_used, role, mid)
            # Reconstruct best_evaluations from the iteration that achieved best_prompt
            best_evals: dict[str, CaseEvaluation] = {}
            for rec in iterations:
                if rec.kept_prompt:
                    best_evals = {ev.case_id: ev for ev in rec.case_evaluations}
            if not best_evals and iterations:
                best_evals = {ev.case_id: ev for ev in iterations[0].case_evaluations}

            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="checkpoint",
                iteration=len(iterations) - 1,
                message=f"Resumed run {run_id} from checkpoint after iteration {len(iterations) - 1}",
                score=best_train_score,
            )
        else:
            run_id = uuid.uuid4().hex[:12]

            # Step 1: Analyzer (cached by sha256(raw_prompt + models + config_version))
            cached_analysis = self.cache.get_analysis(cache_key) if use_analyzer_cache else None
            if cached_analysis is not None:
                analysis = cached_analysis
                analyzer_cache_hit = True
                _record_model(models_used, "analyzer", analysis.model_used)
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="analyze",
                    message="Loaded Analyzer rubric and test splits from cache",
                    model_used=analysis.model_used,
                )
            else:
                analysis = await self.analyzer.analyze(cleaned_prompt)
                if use_analyzer_cache:
                    self.cache.save_analysis(cache_key, analysis)
                _record_model(models_used, "analyzer", analysis.model_used)
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="analyze",
                    message=(
                        f"Generated 5 rubric criteria, 3 train & 3 holdout cases "
                        f"({analysis.task_type})"
                    ),
                    model_used=analysis.model_used,
                    tokens=analysis.usage.total_tokens,
                    latency_ms=analysis.latency_ms,
                )

            # Iteration 0: Baseline on TRAIN cases
            baseline_evals, baseline_judge = await self._evaluate_prompt_on_cases(
                cleaned_prompt, analysis, analysis.train_cases
            )
            for ev in baseline_evals.values():
                _record_model(models_used, "executor", ev.executor_model)
            _record_model(models_used, "judge", baseline_judge.judge_model)

            baseline_train_score = _mean_score(analysis.train_cases, baseline_evals)
            baseline_tokens = (
                sum(ev.usage.total_tokens for ev in baseline_evals.values())
                + baseline_judge.judge_usage.total_tokens
            )
            baseline_step_latency = round(
                sum(ev.executor_latency_ms for ev in baseline_evals.values())
                + baseline_judge.judge_latency_ms,
                2,
            )
            baseline_record = IterationRecord(
                iteration=0,
                prompt_text=cleaned_prompt,
                train_score=baseline_train_score,
                best_train_score_so_far=baseline_train_score,
                is_new_best=True,
                kept_prompt=True,
                case_evaluations=[
                    baseline_evals[c.case_id]
                    for c in analysis.train_cases
                    if c.case_id in baseline_evals
                ],
                changes_made=["Baseline raw prompt"],
                targeted_failure="Initial baseline",
                tokens_used=baseline_tokens,
                score_gain_per_1k_tokens=0.0,
                elapsed_s=round(time.perf_counter() - pipeline_start, 3),
                step_latency_ms=baseline_step_latency,
                models_used={
                    "executor": ", ".join(models_used.get("executor", [])),
                    "judge": baseline_judge.judge_model,
                },
            )
            iterations = [baseline_record]
            best_prompt = cleaned_prompt
            best_train_score = baseline_train_score
            best_evals = baseline_evals
            no_gain_streak = 0

            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="baseline",
                iteration=0,
                message=f"Iteration 0 baseline train score: {baseline_train_score:.1f}/100",
                score=baseline_train_score,
                model_used=baseline_judge.judge_model,
                tokens=baseline_tokens,
                latency_ms=baseline_judge.judge_latency_ms,
                data=_trace_eval_telemetry(
                    list(baseline_evals.values()),
                    baseline_judge.judge_model,
                    baseline_judge.judge_usage.total_tokens,
                    baseline_judge.judge_latency_ms,
                ),
            )

            if save_checkpoints:
                self.cache.save_checkpoint(
                    RunCheckpoint(
                        run_id=run_id,
                        cache_key=cache_key,
                        raw_prompt=cleaned_prompt,
                        analysis=analysis,
                        baseline_train_score=baseline_train_score,
                        best_prompt=best_prompt,
                        best_train_score=best_train_score,
                        no_gain_streak=no_gain_streak,
                        iterations=iterations,
                        models_used=models_used,
                        trace_events=trace_events,
                        completed=False,
                        updated_at=datetime.now(UTC).isoformat(),
                    )
                )

        # Optimization loop (iterations 1..max_iterations)
        stop_reason = "max_iterations"
        start_iter = len(iterations)

        for iteration in range(start_iter, self.config.max_iterations + 1):
            elapsed = time.perf_counter() - pipeline_start
            if best_train_score >= self.config.target_train_score:
                stop_reason = "target_reached"
                break
            if no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"
                break
            if elapsed >= active_circuit_breaker:
                stop_reason = "circuit_breaker"
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="ratchet",
                    iteration=iteration,
                    message=(
                        f"Circuit breaker triggered at {elapsed:.2f}s "
                        f"(limit {active_circuit_breaker:.0f}s); returning best so far"
                    ),
                    score=best_train_score,
                )
                break

            # Architect generates rewrite strictly from best_prompt + best_evals (TRAIN only)
            mutation = await self.architect.propose_mutation(
                current_best_prompt=best_prompt,
                analysis=analysis,
                train_evaluations=best_evals,
            )
            _record_model(models_used, "architect", mutation.model_used)
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="architect",
                iteration=iteration,
                message=f"Iteration {iteration}: Architect targeted '{mutation.targeted_failure}'",
                model_used=mutation.model_used,
                tokens=mutation.usage.total_tokens,
                latency_ms=mutation.latency_ms,
            )

            # Check circuit breaker before executing candidate batch
            elapsed = time.perf_counter() - pipeline_start
            if elapsed >= active_circuit_breaker:
                stop_reason = "circuit_breaker"
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="ratchet",
                    iteration=iteration,
                    message=(
                        f"Circuit breaker triggered at {elapsed:.2f}s before execution "
                        f"(limit {active_circuit_breaker:.0f}s); returning best so far"
                    ),
                    score=best_train_score,
                )
                break

            # Execute candidate across all train cases in parallel + Judge barrier
            cand_evals, cand_judge = await self._evaluate_prompt_on_cases(
                mutation.refined_prompt, analysis, analysis.train_cases
            )
            for ev in cand_evals.values():
                _record_model(models_used, "executor", ev.executor_model)
            _record_model(models_used, "judge", cand_judge.judge_model)

            cand_score = _mean_score(analysis.train_cases, cand_evals)
            iter_tokens = (
                mutation.usage.total_tokens
                + sum(ev.usage.total_tokens for ev in cand_evals.values())
                + cand_judge.judge_usage.total_tokens
            )
            prev_best = best_train_score
            gain = cand_score - prev_best
            gain_per_1k = round((gain / iter_tokens) * 1000.0, 3) if iter_tokens > 0 else 0.0

            if cand_score > best_train_score:
                best_prompt = mutation.refined_prompt
                best_train_score = cand_score
                best_evals = cand_evals
                no_gain_streak = 0
                is_new_best = True
                kept_prompt = True
                verdict_msg = (
                    f"Iteration {iteration} KEPT: {cand_score:.1f}/100 "
                    f"(+{gain:.1f}, {gain_per_1k:+.2f} pts/1k tok)"
                )
            else:
                no_gain_streak += 1
                is_new_best = False
                kept_prompt = False
                verdict_msg = (
                    f"Iteration {iteration} DISCARDED: {cand_score:.1f}/100 "
                    f"(<= best {prev_best:.1f}; streak {no_gain_streak}/{self.config.plateau_patience})"
                )

            rec = IterationRecord(
                iteration=iteration,
                prompt_text=mutation.refined_prompt,
                train_score=cand_score,
                best_train_score_so_far=best_train_score,
                is_new_best=is_new_best,
                kept_prompt=kept_prompt,
                case_evaluations=[
                    cand_evals[c.case_id] for c in analysis.train_cases if c.case_id in cand_evals
                ],
                changes_made=mutation.changes_made,
                targeted_failure=mutation.targeted_failure,
                tokens_used=iter_tokens,
                score_gain_per_1k_tokens=gain_per_1k,
                elapsed_s=round(time.perf_counter() - pipeline_start, 3),
                step_latency_ms=round(
                    mutation.latency_ms
                    + sum(ev.executor_latency_ms for ev in cand_evals.values())
                    + cand_judge.judge_latency_ms,
                    2,
                ),
                models_used={
                    "architect": mutation.model_used,
                    "executor": ", ".join(models_used.get("executor", [])),
                    "judge": cand_judge.judge_model,
                },
            )
            iterations.append(rec)

            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="ratchet",
                iteration=iteration,
                message=verdict_msg,
                score=cand_score,
                model_used=cand_judge.judge_model,
                tokens=iter_tokens,
                latency_ms=cand_judge.judge_latency_ms,
                data=_trace_eval_telemetry(
                    list(cand_evals.values()),
                    cand_judge.judge_model,
                    cand_judge.judge_usage.total_tokens,
                    cand_judge.judge_latency_ms,
                ),
            )

            if save_checkpoints:
                self.cache.save_checkpoint(
                    RunCheckpoint(
                        run_id=run_id,
                        cache_key=cache_key,
                        raw_prompt=cleaned_prompt,
                        analysis=analysis,
                        baseline_train_score=baseline_train_score,
                        best_prompt=best_prompt,
                        best_train_score=best_train_score,
                        no_gain_streak=no_gain_streak,
                        iterations=iterations,
                        models_used=models_used,
                        trace_events=trace_events,
                        completed=False,
                        updated_at=datetime.now(UTC).isoformat(),
                    )
                )
        else:
            # Post-loop check in case final iteration crossed target or plateau
            if best_train_score >= self.config.target_train_score:
                stop_reason = "target_reached"
            elif no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"

        # Check target/plateau after early loop break
        if stop_reason == "max_iterations":
            if best_train_score >= self.config.target_train_score:
                stop_reason = "target_reached"
            elif no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"

        # Post-loop: Evaluate baseline and best on HOLDOUT cases ONCE
        if best_prompt == cleaned_prompt:
            holdout_base_evals, holdout_base_judge = await self._evaluate_prompt_on_cases(
                cleaned_prompt, analysis, analysis.holdout_cases
            )
            holdout_best_evals, holdout_best_judge = holdout_base_evals, holdout_base_judge
            holdout_tokens = (
                sum(ev.usage.total_tokens for ev in holdout_base_evals.values())
                + holdout_base_judge.judge_usage.total_tokens
            )
        else:
            holdout_base_evals, holdout_base_judge = await self._evaluate_prompt_on_cases(
                cleaned_prompt, analysis, analysis.holdout_cases
            )
            holdout_best_evals, holdout_best_judge = await self._evaluate_prompt_on_cases(
                best_prompt, analysis, analysis.holdout_cases
            )
            holdout_tokens = (
                sum(ev.usage.total_tokens for ev in holdout_base_evals.values())
                + holdout_base_judge.judge_usage.total_tokens
                + sum(ev.usage.total_tokens for ev in holdout_best_evals.values())
                + holdout_best_judge.judge_usage.total_tokens
            )

        for ev in [*holdout_base_evals.values(), *holdout_best_evals.values()]:
            _record_model(models_used, "executor", ev.executor_model)
        _record_model(models_used, "judge", holdout_base_judge.judge_model)
        _record_model(models_used, "judge", holdout_best_judge.judge_model)

        baseline_holdout_score = _mean_score(analysis.holdout_cases, holdout_base_evals)
        best_holdout_score = _mean_score(analysis.holdout_cases, holdout_best_evals)
        train_gain = round(best_train_score - baseline_train_score, 2)
        holdout_gain = round(best_holdout_score - baseline_holdout_score, 2)
        overfitting_warning = compute_overfitting_warning(train_gain, holdout_gain, self.config)
        independence_degraded = compute_independence_degraded(models_used)

        holdout_report = HoldoutReport(
            baseline_holdout_score=baseline_holdout_score,
            best_holdout_score=best_holdout_score,
            holdout_gain=holdout_gain,
            train_gain=train_gain,
            overfitting_warning=overfitting_warning,
            baseline_cases=[
                holdout_base_evals[c.case_id]
                for c in analysis.holdout_cases
                if c.case_id in holdout_base_evals
            ],
            best_cases=[
                holdout_best_evals[c.case_id]
                for c in analysis.holdout_cases
                if c.case_id in holdout_best_evals
            ],
        )

        holdout_eval_list = (
            list(holdout_base_evals.values())
            if best_prompt == cleaned_prompt
            else [*holdout_base_evals.values(), *holdout_best_evals.values()]
        )
        holdout_judge_tokens = (
            holdout_base_judge.judge_usage.total_tokens
            if best_prompt == cleaned_prompt
            else (
                holdout_base_judge.judge_usage.total_tokens
                + holdout_best_judge.judge_usage.total_tokens
            )
        )
        holdout_judge_latency = (
            holdout_base_judge.judge_latency_ms
            if best_prompt == cleaned_prompt
            else (holdout_base_judge.judge_latency_ms + holdout_best_judge.judge_latency_ms)
        )

        await self._emit(
            trace_events,
            on_trace,
            start_time=pipeline_start,
            stage="holdout",
            message=(
                f"Holdout verified: baseline {baseline_holdout_score:.1f} -> "
                f"best {best_holdout_score:.1f} ({holdout_gain:+.1f})"
            ),
            score=best_holdout_score,
            model_used=holdout_best_judge.judge_model,
            tokens=holdout_tokens,
            latency_ms=round(
                sum(ev.executor_latency_ms for ev in holdout_eval_list) + holdout_judge_latency,
                2,
            ),
            data=_trace_eval_telemetry(
                holdout_eval_list,
                holdout_best_judge.judge_model,
                holdout_judge_tokens,
                holdout_judge_latency,
            ),
        )

        # Aggregate tokens and latencies across all steps
        analyzer_tokens = 0 if analyzer_cache_hit else analysis.usage.total_tokens
        analyzer_latency = 0.0 if analyzer_cache_hit else analysis.latency_ms
        total_tokens = analyzer_tokens + sum(rec.tokens_used for rec in iterations) + holdout_tokens
        holdout_latency_ms = (
            holdout_base_judge.judge_latency_ms
            if best_prompt == cleaned_prompt
            else (holdout_base_judge.judge_latency_ms + holdout_best_judge.judge_latency_ms)
        )
        total_latency_ms = round(
            analyzer_latency
            + sum(rec.step_latency_ms for rec in iterations)
            + holdout_latency_ms
            + sum(
                ev.executor_latency_ms
                for ev in [*holdout_base_evals.values(), *holdout_best_evals.values()]
            ),
            2,
        )
        wall_time_s = round(time.perf_counter() - pipeline_start, 3)

        checkpoint_path = (
            self.cache.save_checkpoint(
                RunCheckpoint(
                    run_id=run_id,
                    cache_key=cache_key,
                    raw_prompt=cleaned_prompt,
                    analysis=analysis,
                    baseline_train_score=baseline_train_score,
                    best_prompt=best_prompt,
                    best_train_score=best_train_score,
                    no_gain_streak=no_gain_streak,
                    iterations=iterations,
                    models_used=models_used,
                    trace_events=trace_events,
                    completed=True,
                    updated_at=datetime.now(UTC).isoformat(),
                )
            )
            if save_checkpoints
            else None
        )

        await self._emit(
            trace_events,
            on_trace,
            start_time=pipeline_start,
            stage="complete",
            message=(
                f"Done ({stop_reason}). Train: {baseline_train_score:.1f} -> {best_train_score:.1f}; "
                f"Holdout: {baseline_holdout_score:.1f} -> {best_holdout_score:.1f}"
            ),
            score=best_holdout_score,
        )

        result = OptimizationResult(
            run_id=run_id,
            cache_key=cache_key,
            raw_prompt=cleaned_prompt,
            best_prompt=best_prompt,
            baseline_train_score=baseline_train_score,
            best_train_score=best_train_score,
            train_gain=train_gain,
            analysis=analysis,
            iterations=iterations,
            holdout_report=holdout_report,
            stop_reason=stop_reason,
            independence_degraded=independence_degraded,
            models_used=models_used,
            total_tokens=total_tokens,
            total_latency_ms=total_latency_ms,
            wall_time_s=wall_time_s,
            analyzer_cache_hit=analyzer_cache_hit,
            resumed_from_checkpoint=resumed_from_checkpoint,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else "",
            trace_events=trace_events,
        )

        if save_run_cache:
            self.cache.save_run(result)

        return result
