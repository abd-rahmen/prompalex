"""Code Mode pipeline: analyze -> reference validate -> 3-run sandbox ratchet -> holdout."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import time
import uuid

from src.cache import DiskCache, compute_cache_key
from src.code_agents import (
    CodeAnalyzerAgent,
    CodeArchitectAgent,
    CodeExecutor,
    ReferenceSolverAgent,
)
from src.code_sandbox import SandboxUnavailableError, docker_available
from src.config import AppConfig
from src.history import reject_secret_prompt
from src.llm import LLMClient
from src.pipeline import (
    TraceCallback,
    compute_independence_degraded,
    compute_overfitting_warning,
)
from src.schemas import (
    CodeAnalysisResult,
    CodeHoldoutReport,
    CodeIterationRecord,
    CodeOptimizationResult,
    CodeRunCheckpoint,
    TraceEvent,
)


def _record_model(models_used: dict[str, list[str]], role: str, model_id: str) -> None:
    if not model_id or model_id == "skipped":
        return
    bucket = models_used.setdefault(role, [])
    if model_id not in bucket:
        bucket.append(model_id)


class CodePrompalexPipeline:
    """Orchestrates test-driven Python code prompt optimization inside a sandbox."""

    def __init__(
        self,
        llm: LLMClient,
        config: AppConfig,
        cache: DiskCache | None = None,
    ) -> None:
        self.llm = llm
        self.config = config
        self.cache = cache or DiskCache(config)
        self.analyzer = CodeAnalyzerAgent(llm, config)
        self.ref_solver = ReferenceSolverAgent(llm, config)
        self.executor = CodeExecutor(llm, config)
        self.architect = CodeArchitectAgent(llm, config)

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

    async def run(
        self,
        raw_request: str,
        *,
        use_docker: bool = False,
        on_trace: TraceCallback | None = None,
        use_analyzer_cache: bool = True,
        save_run_cache: bool = True,
        save_checkpoints: bool = True,
        resume_run_id: str | None = None,
        auto_resume: bool = True,
        preset_analysis: CodeAnalysisResult | None = None,
        preset_reference_code: str | None = None,
        circuit_breaker_seconds: float | None = None,
    ) -> CodeOptimizationResult:
        """Run Code Mode validation, train-score ratchet loop, and final holdout check."""
        reject_secret_prompt(raw_request)
        if not use_docker or not docker_available():
            raise SandboxUnavailableError(
                "Code Mode requires the Docker CLI and daemon to run untrusted code."
            )
        pipeline_start = time.perf_counter()
        effective_breaker = (
            float(circuit_breaker_seconds)
            if circuit_breaker_seconds is not None
            else self.config.circuit_breaker_seconds
        )
        cleaned_req = raw_request.strip()
        if not cleaned_req:
            raise ValueError("raw_request cannot be empty")
        if len(cleaned_req) > self.config.max_raw_prompt_chars:
            raise ValueError(
                f"Prompt is too long ({len(cleaned_req):,} chars). "
                f"Maximum supported length is {self.config.max_raw_prompt_chars:,} chars."
            )

        cache_key = compute_cache_key(cleaned_req, self.config, mode="code")
        trace_events: list[TraceEvent] = []
        models_used: dict[str, list[str]] = {}
        analyzer_cache_hit = False
        resumed_from_checkpoint = False

        checkpoint: CodeRunCheckpoint | None = None
        if preset_analysis is None:
            if resume_run_id:
                checkpoint = self.cache.get_code_checkpoint(resume_run_id)
            elif auto_resume:
                checkpoint = self.cache.find_incomplete_code_checkpoint(cache_key)

        if checkpoint is not None and not checkpoint.completed and checkpoint.iterations:
            resumed_from_checkpoint = True
            run_id = checkpoint.run_id
            analysis = checkpoint.analysis
            validation = checkpoint.validation
            iterations = list(checkpoint.iterations)
            trace_events = list(checkpoint.trace_events)
            best_prompt = checkpoint.best_prompt
            best_train_score = checkpoint.best_train_score
            baseline_train_score = checkpoint.baseline_train_score
            no_gain_streak = checkpoint.no_gain_streak
            for role, mids in checkpoint.models_used.items():
                for mid in mids:
                    _record_model(models_used, role, mid)
            best_eval = next(
                (rec.evaluation for rec in reversed(iterations) if rec.kept_prompt),
                iterations[0].evaluation,
            )
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="checkpoint",
                iteration=len(iterations) - 1,
                message=f"Resumed Code run {run_id} from checkpoint",
                score=best_train_score,
            )
        else:
            run_id = uuid.uuid4().hex[:12]

            # Step 1: Code Analyzer
            if preset_analysis is not None:
                analysis = preset_analysis
                _record_model(models_used, "analyzer", analysis.model_used or "hand_written")
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="analyze",
                    message=(
                        f"Loaded hand-written spec '{analysis.spec.function_name}' "
                        f"({len(analysis.train_cases)} train / {len(analysis.holdout_cases)} holdout)"
                    ),
                )
            else:
                cached = self.cache.get_code_analysis(cache_key) if use_analyzer_cache else None
                if cached is not None:
                    analysis = cached
                    analyzer_cache_hit = True
                    _record_model(models_used, "analyzer", analysis.model_used)
                    await self._emit(
                        trace_events,
                        on_trace,
                        start_time=pipeline_start,
                        stage="analyze",
                        message=f"Loaded Code spec & 12 test cases from cache ({analysis.spec.function_name})",
                        model_used=analysis.model_used,
                    )
                else:
                    analysis = await self.analyzer.analyze(cleaned_req)
                    if use_analyzer_cache:
                        self.cache.save_code_analysis(cache_key, analysis)
                    _record_model(models_used, "analyzer", analysis.model_used)
                    await self._emit(
                        trace_events,
                        on_trace,
                        start_time=pipeline_start,
                        stage="analyze",
                        message=(
                            f"Generated spec '{analysis.spec.function_name}' with "
                            f"{len(analysis.train_cases)} train and {len(analysis.holdout_cases)} holdout cases"
                        ),
                        model_used=analysis.model_used,
                        tokens=analysis.usage.total_tokens,
                        latency_ms=analysis.latency_ms,
                    )

            # Step 2: Independent Reference Solver validates all test cases in sandbox
            validation = await self.ref_solver.validate_tests(
                analysis,
                use_docker=use_docker,
                preset_reference_code=preset_reference_code,
            )
            _record_model(models_used, "reference_solver", validation.reference_model)
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="validate",
                message=(
                    f"Validated tests: {len(validation.validated_train)}/{validation.total_generated_train} train, "
                    f"{len(validation.validated_holdout)}/{validation.total_generated_holdout} holdout survived "
                    f"(discarded {validation.discarded_train_count + validation.discarded_holdout_count})"
                ),
                model_used=validation.reference_model,
                tokens=validation.usage.total_tokens,
                latency_ms=validation.latency_ms,
            )

            if not validation.reliable:
                total_valid = len(validation.validated_train) + len(validation.validated_holdout)
                label = (
                    f"Verified by running {total_valid} tests, {len(validation.validated_holdout)} of them hidden. "
                    "Tests were generated by an LLM and checked against a reference solution; they can still be wrong."
                )
                wall_time_s = round(time.perf_counter() - pipeline_start, 3)
                analyzer_tokens = 0 if analyzer_cache_hit else analysis.usage.total_tokens
                return CodeOptimizationResult(
                    run_id=run_id,
                    cache_key=cache_key,
                    raw_request=cleaned_req,
                    best_prompt=cleaned_req,
                    baseline_train_score=0.0,
                    best_train_score=0.0,
                    baseline_train_pass_rate=0.0,
                    best_train_pass_rate=0.0,
                    train_gain=0.0,
                    analysis=analysis,
                    validation=validation,
                    iterations=[],
                    holdout_report=None,
                    stop_reason="tests_not_reliable",
                    status_message=validation.message or "tests not reliable for this task",
                    verification_label=label,
                    used_docker=use_docker,
                    independence_degraded=False,
                    models_used=models_used,
                    total_tokens=analyzer_tokens + validation.usage.total_tokens,
                    total_latency_ms=round(
                        (0.0 if analyzer_cache_hit else analysis.latency_ms)
                        + validation.latency_ms,
                        2,
                    ),
                    wall_time_s=wall_time_s,
                    analyzer_cache_hit=analyzer_cache_hit,
                    trace_events=trace_events,
                )

            # Step 3: Iteration 0 Baseline on validated TRAIN cases (3 runs at temp=0.2)
            base_eval = await self.executor.evaluate_prompt(
                prompt_text=cleaned_req,
                spec=analysis.spec,
                cases=validation.validated_train,
                use_docker=use_docker,
            )
            for run in base_eval.runs:
                _record_model(models_used, "executor", run.executor_model)

            baseline_train_score = base_eval.mean_score
            best_prompt = cleaned_req
            best_train_score = baseline_train_score
            best_eval = base_eval
            no_gain_streak = 0

            base_rec = CodeIterationRecord(
                iteration=0,
                prompt_text=cleaned_req,
                train_score=baseline_train_score,
                best_train_score_so_far=baseline_train_score,
                mean_pass_rate=base_eval.mean_pass_rate,
                pass_rate_min=base_eval.pass_rate_min,
                pass_rate_max=base_eval.pass_rate_max,
                is_new_best=True,
                kept_prompt=True,
                evaluation=base_eval,
                changes_made=["Baseline coding request"],
                targeted_failure="Initial baseline",
                tokens_used=base_eval.total_tokens,
                score_gain_per_1k_tokens=0.0,
                elapsed_s=round(time.perf_counter() - pipeline_start, 3),
                step_latency_ms=base_eval.total_latency_ms,
                models_used={"executor": ", ".join(models_used.get("executor", []))},
            )
            iterations = [base_rec]

            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="baseline",
                iteration=0,
                message=(
                    f"Iteration 0 baseline train: {baseline_train_score:.1f}/100 "
                    f"(pass {base_eval.mean_pass_rate * 100:.1f}%, "
                    f"spread {base_eval.pass_rate_min * 100:.0f}-{base_eval.pass_rate_max * 100:.0f}%)"
                ),
                score=baseline_train_score,
                model_used=", ".join(models_used.get("executor", [])),
                tokens=base_eval.total_tokens,
                latency_ms=base_eval.total_latency_ms,
                data={
                    "executor_model": ", ".join(models_used.get("executor", [])),
                    "executor_tokens": base_eval.total_tokens,
                    "executor_latency_ms": round(base_eval.total_latency_ms, 2),
                },
            )

            if save_checkpoints:
                self.cache.save_code_checkpoint(
                    CodeRunCheckpoint(
                        run_id=run_id,
                        cache_key=cache_key,
                        raw_request=cleaned_req,
                        analysis=analysis,
                        validation=validation,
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
        target_score = self.config.code_target_train_score

        for iteration in range(start_iter, self.config.max_iterations + 1):
            elapsed = time.perf_counter() - pipeline_start
            if best_train_score >= target_score:
                stop_reason = "target_reached"
                break
            if no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"
                break
            if elapsed >= effective_breaker:
                stop_reason = "circuit_breaker"
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="ratchet",
                    iteration=iteration,
                    message=(
                        f"Circuit breaker triggered at {elapsed:.2f}s "
                        f"(limit {effective_breaker:.0f}s); returning best so far"
                    ),
                    score=best_train_score,
                )
                break

            mutation = await self.architect.propose_mutation(
                current_best_prompt=best_prompt,
                spec=analysis.spec,
                train_evaluation=best_eval,
            )
            _record_model(models_used, "architect", mutation.model_used)
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="architect",
                iteration=iteration,
                message=f"Iteration {iteration}: Code Architect targeted '{mutation.targeted_failure}'",
                model_used=mutation.model_used,
                tokens=mutation.usage.total_tokens,
                latency_ms=mutation.latency_ms,
            )

            elapsed = time.perf_counter() - pipeline_start
            if elapsed >= effective_breaker:
                stop_reason = "circuit_breaker"
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="ratchet",
                    iteration=iteration,
                    message=(
                        f"Circuit breaker triggered at {elapsed:.2f}s "
                        f"(limit {effective_breaker:.0f}s) before execution"
                    ),
                    score=best_train_score,
                )
                break

            cand_eval = await self.executor.evaluate_prompt(
                prompt_text=mutation.refined_prompt,
                spec=analysis.spec,
                cases=validation.validated_train,
                use_docker=use_docker,
            )
            for run in cand_eval.runs:
                _record_model(models_used, "executor", run.executor_model)

            cand_score = cand_eval.mean_score
            iter_tokens = mutation.usage.total_tokens + cand_eval.total_tokens
            prev_best = best_train_score
            gain = cand_score - prev_best
            gain_per_1k = round((gain / iter_tokens) * 1000.0, 3) if iter_tokens > 0 else 0.0

            if cand_score > best_train_score:
                best_prompt = mutation.refined_prompt
                best_train_score = cand_score
                best_eval = cand_eval
                no_gain_streak = 0
                is_new_best = True
                kept_prompt = True
                msg = (
                    f"Iteration {iteration} KEPT: {cand_score:.1f}/100 "
                    f"(pass {cand_eval.mean_pass_rate * 100:.1f}%, +{gain:.1f})"
                )
            else:
                no_gain_streak += 1
                is_new_best = False
                kept_prompt = False
                msg = (
                    f"Iteration {iteration} DISCARDED: {cand_score:.1f}/100 "
                    f"(<= best {prev_best:.1f}; streak {no_gain_streak}/{self.config.plateau_patience})"
                )

            rec = CodeIterationRecord(
                iteration=iteration,
                prompt_text=mutation.refined_prompt,
                train_score=cand_score,
                best_train_score_so_far=best_train_score,
                mean_pass_rate=cand_eval.mean_pass_rate,
                pass_rate_min=cand_eval.pass_rate_min,
                pass_rate_max=cand_eval.pass_rate_max,
                is_new_best=is_new_best,
                kept_prompt=kept_prompt,
                evaluation=cand_eval,
                changes_made=mutation.changes_made,
                targeted_failure=mutation.targeted_failure,
                tokens_used=iter_tokens,
                score_gain_per_1k_tokens=gain_per_1k,
                elapsed_s=round(time.perf_counter() - pipeline_start, 3),
                step_latency_ms=round(mutation.latency_ms + cand_eval.total_latency_ms, 2),
                models_used={
                    "architect": mutation.model_used,
                    "executor": ", ".join(models_used.get("executor", [])),
                },
            )
            iterations.append(rec)

            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="ratchet",
                iteration=iteration,
                message=msg,
                score=cand_score,
                model_used=", ".join(models_used.get("executor", [])),
                tokens=iter_tokens,
                latency_ms=cand_eval.total_latency_ms,
                data={
                    "executor_model": ", ".join(models_used.get("executor", [])),
                    "executor_tokens": cand_eval.total_tokens,
                    "executor_latency_ms": round(cand_eval.total_latency_ms, 2),
                },
            )

            if save_checkpoints:
                self.cache.save_code_checkpoint(
                    CodeRunCheckpoint(
                        run_id=run_id,
                        cache_key=cache_key,
                        raw_request=cleaned_req,
                        analysis=analysis,
                        validation=validation,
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
            if best_train_score >= target_score:
                stop_reason = "target_reached"
            elif no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"

        if stop_reason == "max_iterations":
            if best_train_score >= target_score:
                stop_reason = "target_reached"
            elif no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"

        # Final HOLDOUT evaluation ONCE on baseline vs best (3 runs each at temp=0.2)
        holdout_base_eval = await self.executor.evaluate_prompt(
            prompt_text=cleaned_req,
            spec=analysis.spec,
            cases=validation.validated_holdout,
            use_docker=use_docker,
        )
        if best_prompt == cleaned_req:
            holdout_best_eval = holdout_base_eval
            holdout_tokens = holdout_base_eval.total_tokens
            holdout_latency = holdout_base_eval.total_latency_ms
        else:
            holdout_best_eval = await self.executor.evaluate_prompt(
                prompt_text=best_prompt,
                spec=analysis.spec,
                cases=validation.validated_holdout,
                use_docker=use_docker,
            )
            holdout_tokens = holdout_base_eval.total_tokens + holdout_best_eval.total_tokens
            holdout_latency = (
                holdout_base_eval.total_latency_ms + holdout_best_eval.total_latency_ms
            )

        for run in [*holdout_base_eval.runs, *holdout_best_eval.runs]:
            _record_model(models_used, "executor", run.executor_model)

        train_gain = round(best_train_score - baseline_train_score, 2)
        holdout_gain = round(holdout_best_eval.mean_score - holdout_base_eval.mean_score, 2)
        overfitting_warning = compute_overfitting_warning(train_gain, holdout_gain, self.config)
        holdout_report = CodeHoldoutReport(
            baseline_holdout_score=holdout_base_eval.mean_score,
            best_holdout_score=holdout_best_eval.mean_score,
            baseline_holdout_pass_rate=holdout_base_eval.mean_pass_rate,
            best_holdout_pass_rate=holdout_best_eval.mean_pass_rate,
            baseline_pass_spread=(
                holdout_base_eval.pass_rate_min,
                holdout_base_eval.pass_rate_max,
            ),
            best_pass_spread=(
                holdout_best_eval.pass_rate_min,
                holdout_best_eval.pass_rate_max,
            ),
            holdout_gain=holdout_gain,
            train_gain=train_gain,
            overfitting_warning=overfitting_warning,
            baseline_eval=holdout_base_eval,
            best_eval=holdout_best_eval,
        )

        await self._emit(
            trace_events,
            on_trace,
            start_time=pipeline_start,
            stage="holdout",
            message=(
                f"Holdout verified (3 runs): baseline {holdout_base_eval.mean_score:.1f} -> "
                f"best {holdout_best_eval.mean_score:.1f} ({holdout_gain:+.1f})"
            ),
            score=holdout_best_eval.mean_score,
            model_used=", ".join(models_used.get("executor", [])),
            tokens=holdout_tokens,
            latency_ms=holdout_latency,
            data={
                "executor_model": ", ".join(models_used.get("executor", [])),
                "executor_tokens": holdout_tokens,
                "executor_latency_ms": round(holdout_latency, 2),
            },
        )

        analyzer_tokens = (
            0
            if (analyzer_cache_hit or preset_analysis is not None)
            else analysis.usage.total_tokens
        )
        analyzer_latency = (
            0.0 if (analyzer_cache_hit or preset_analysis is not None) else analysis.latency_ms
        )
        total_tokens = (
            analyzer_tokens
            + validation.usage.total_tokens
            + sum(rec.tokens_used for rec in iterations)
            + holdout_tokens
        )
        total_latency_ms = round(
            analyzer_latency
            + validation.latency_ms
            + sum(rec.step_latency_ms for rec in iterations)
            + holdout_latency,
            2,
        )
        wall_time_s = round(time.perf_counter() - pipeline_start, 3)

        checkpoint_path = (
            self.cache.save_code_checkpoint(
                CodeRunCheckpoint(
                    run_id=run_id,
                    cache_key=cache_key,
                    raw_request=cleaned_req,
                    analysis=analysis,
                    validation=validation,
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

        total_valid = len(validation.validated_train) + len(validation.validated_holdout)
        verification_label = (
            f"Verified by running {total_valid} tests, {len(validation.validated_holdout)} of them hidden. "
            "Tests were generated by an LLM and checked against a reference solution; they can still be wrong."
        )

        await self._emit(
            trace_events,
            on_trace,
            start_time=pipeline_start,
            stage="complete",
            message=(
                f"Done ({stop_reason}). Train: {baseline_train_score:.1f} -> {best_train_score:.1f}; "
                f"Holdout: {holdout_report.baseline_holdout_score:.1f} -> {holdout_report.best_holdout_score:.1f}"
            ),
            score=holdout_report.best_holdout_score,
        )

        result = CodeOptimizationResult(
            run_id=run_id,
            cache_key=cache_key,
            raw_request=cleaned_req,
            best_prompt=best_prompt,
            baseline_train_score=baseline_train_score,
            best_train_score=best_train_score,
            baseline_train_pass_rate=iterations[0].mean_pass_rate,
            best_train_pass_rate=best_eval.mean_pass_rate,
            train_gain=train_gain,
            analysis=analysis,
            validation=validation,
            iterations=iterations,
            holdout_report=holdout_report,
            stop_reason=stop_reason,
            verification_label=verification_label,
            used_docker=use_docker,
            independence_degraded=compute_independence_degraded(models_used),
            models_used=models_used,
            total_tokens=total_tokens,
            total_latency_ms=total_latency_ms,
            wall_time_s=wall_time_s,
            analyzer_cache_hit=analyzer_cache_hit,
            resumed_from_checkpoint=resumed_from_checkpoint,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else "",
            trace_events=trace_events,
        )

        if save_run_cache and preset_analysis is None:
            self.cache.save_code_run(result)

        return result
