"""Media Mode pipeline: Tier 1 prompt ratchet + optional bounded Tier 2 image verification."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import time
import uuid

from src.cache import DiskCache, compute_cache_key
from src.config import AppConfig
from src.llm import (
    AuthenticationFailedError,
    ImageGenerationBlockedError,
    LLMClient,
    LLMClientError,
    NetworkError,
    QuotaLimitZeroError,
)
from src.media_agents import (
    MediaAnalyzerAgent,
    MediaArchitectAgent,
    MediaPromptJudge,
    MediaVisionJudge,
)
from src.pipeline import TraceCallback, compute_independence_degraded
from src.schemas import (
    GeneratedImageEval,
    MediaAnalysisResult,
    MediaIterationRecord,
    MediaMode,
    MediaOptimizationResult,
    MediaRunCheckpoint,
    Tier2VerificationReport,
    TraceEvent,
)


def _record_model(models_used: dict[str, list[str]], role: str, model_id: str) -> None:
    if not model_id or model_id == "skipped":
        return
    bucket = models_used.setdefault(role, [])
    if model_id not in bucket:
        bucket.append(model_id)


def _ext_for_mime(mime_type: str) -> str:
    lower = mime_type.lower()
    if "jpeg" in lower or "jpg" in lower:
        return ".jpg"
    if "webp" in lower:
        return ".webp"
    return ".png"


class MediaPrompalexPipeline:
    """Optimizes image/video prompts in Tier 1 and optionally runs bounded Tier 2 generation."""

    def __init__(
        self,
        llm: LLMClient,
        config: AppConfig,
        cache: DiskCache | None = None,
    ) -> None:
        self.llm = llm
        self.config = config
        self.cache = cache or DiskCache(config)
        self.analyzer = MediaAnalyzerAgent(llm, config)
        self.architect = MediaArchitectAgent(llm, config)
        self.prompt_judge = MediaPromptJudge(llm, config)
        self.vision_judge = MediaVisionJudge(llm, config)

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
        )
        events.append(event)
        if callback is not None:
            maybe_coro = callback(event)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

    def _save_image_bytes(self, run_id: str, name: str, image_bytes: bytes, mime_type: str) -> str:
        out_dir = self.config.media_cache_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}{_ext_for_mime(mime_type)}"
        path.write_bytes(image_bytes)
        return str(path)

    async def _run_tier2_image_verification(
        self,
        *,
        run_id: str,
        raw_idea: str,
        best_prompt: str,
        analysis: MediaAnalysisResult,
        trace_events: list[TraceEvent],
        on_trace: TraceCallback | None,
        pipeline_start: float,
        models_used: dict[str, list[str]],
    ) -> Tier2VerificationReport:
        hard_cap = min(self.config.tier2_max_generations, 4)
        runs_each = min(self.config.tier2_runs_per_prompt, hard_cap // 2)
        plan: list[tuple[str, int, str]] = []
        for idx in range(1, runs_each + 1):
            plan.append(("raw", idx, raw_idea))
        for idx in range(1, runs_each + 1):
            plan.append(("optimized", idx, best_prompt))

        attempted = 0
        images: list[GeneratedImageEval] = []
        raw_scores: list[float] = []
        opt_scores: list[float] = []
        status = "completed"
        error_message = ""

        for variant, run_idx, prompt_used in plan:
            if attempted >= hard_cap:
                break
            attempted += 1
            try:
                gen_resp = await self.llm.generate_image(
                    model=self.config.image_model,
                    prompt=prompt_used,
                    aspect_ratio=analysis.aspect_ratio,
                )
                _record_model(models_used, "image", gen_resp.model_used)
                img_path = self._save_image_bytes(
                    run_id, f"{variant}_run{run_idx}", gen_resp.image_bytes, gen_resp.mime_type
                )
                (
                    verdicts,
                    score,
                    v_model,
                    v_latency,
                    v_usage,
                ) = await self.vision_judge.evaluate_image(
                    image_bytes=gen_resp.image_bytes,
                    mime_type=gen_resp.mime_type,
                    analysis=analysis,
                )
                _record_model(models_used, "judge", v_model)

                eval_item = GeneratedImageEval(
                    variant=variant,  # type: ignore[arg-type]
                    run_index=run_idx,
                    prompt_used=prompt_used,
                    image_path=img_path,
                    mime_type=gen_resp.mime_type,
                    image_model=gen_resp.model_used,
                    vision_judge_model=v_model,
                    verdicts=verdicts,
                    score=score,
                    generation_latency_ms=gen_resp.latency_ms,
                    judge_latency_ms=v_latency,
                    usage=gen_resp.usage + v_usage,
                )
                images.append(eval_item)
                if variant == "raw":
                    raw_scores.append(score)
                else:
                    opt_scores.append(score)

                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="tier2",
                    message=f"Tier 2 {variant} run {run_idx}/{runs_each}: vision score {score:.1f}/100",
                    score=score,
                    model_used=gen_resp.model_used,
                    tokens=eval_item.usage.total_tokens,
                    latency_ms=round(gen_resp.latency_ms + v_latency, 2),
                )
            except ImageGenerationBlockedError as exc:
                status = "partial" if images else "blocked"
                error_message = str(exc)
                break
            except QuotaLimitZeroError as exc:
                status = "partial" if images else "rate_limited"
                error_message = str(exc)
                break
            except (NetworkError, AuthenticationFailedError, LLMClientError) as exc:
                msg_lower = str(exc).lower()
                if "429" in msg_lower or "rate" in msg_lower or "quota" in msg_lower:
                    status = "partial" if images else "rate_limited"
                else:
                    status = "partial" if images else "failed"
                error_message = str(exc)
                break

        raw_mean = round(sum(raw_scores) / len(raw_scores), 2) if raw_scores else None
        opt_mean = round(sum(opt_scores) / len(opt_scores), 2) if opt_scores else None
        vision_model = images[0].vision_judge_model if images else self.config.judge_model
        image_model_used = images[0].image_model if images else self.config.image_model
        disclosure = (
            f"Measured on {len(images)} image(s) ({len(raw_scores)} raw, "
            f"{len(opt_scores)} optimized), judged by a vision model ({vision_model}). "
            "Image output varies between runs."
            if images
            else "No images generated; Tier 2 visual verification unavailable."
        )

        if error_message:
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="tier2",
                message=f"Tier 2 stopped ({status}): {error_message}",
                model_used=image_model_used,
            )

        return Tier2VerificationReport(
            enabled=True,
            status=status,  # type: ignore[arg-type]
            generations_attempted=attempted,
            generations_succeeded=len(images),
            max_generations_cap=hard_cap,
            image_model=image_model_used,
            vision_judge_model=vision_model,
            raw_scores=raw_scores,
            optimized_scores=opt_scores,
            raw_mean_score=raw_mean,
            optimized_mean_score=opt_mean,
            images=images,
            error_message=error_message,
            disclosure=disclosure,
        )

    async def _run_video_keyframe_preview(
        self,
        *,
        run_id: str,
        analysis: MediaAnalysisResult,
        best_prompt: str,
        trace_events: list[TraceEvent],
        on_trace: TraceCallback | None,
        pipeline_start: float,
        models_used: dict[str, list[str]],
    ) -> Tier2VerificationReport:
        shot1 = analysis.shot_list[0].description if analysis.shot_list else best_prompt
        keyframe_prompt = (
            f"Still keyframe preview of Shot 1: {shot1}. "
            f"Style: {analysis.style}. Lighting: {analysis.lighting}. "
            f"Camera: {analysis.camera_shot}. Aspect ratio: {analysis.aspect_ratio}."
        )
        try:
            gen_resp = await self.llm.generate_image(
                model=self.config.image_model,
                prompt=keyframe_prompt,
                aspect_ratio=analysis.aspect_ratio,
            )
            _record_model(models_used, "image", gen_resp.model_used)
            img_path = self._save_image_bytes(
                run_id, "keyframe_shot1", gen_resp.image_bytes, gen_resp.mime_type
            )
            verdicts, score, v_model, v_latency, v_usage = await self.vision_judge.evaluate_image(
                image_bytes=gen_resp.image_bytes,
                mime_type=gen_resp.mime_type,
                analysis=analysis,
            )
            _record_model(models_used, "judge", v_model)
            item = GeneratedImageEval(
                variant="keyframe",
                run_index=1,
                prompt_used=keyframe_prompt,
                image_path=img_path,
                mime_type=gen_resp.mime_type,
                image_model=gen_resp.model_used,
                vision_judge_model=v_model,
                verdicts=verdicts,
                score=score,
                generation_latency_ms=gen_resp.latency_ms,
                judge_latency_ms=v_latency,
                usage=gen_resp.usage + v_usage,
            )
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="tier2",
                message=f"Generated Shot 1 still keyframe preview (vision check {score:.1f}/100)",
                score=score,
                model_used=gen_resp.model_used,
                tokens=item.usage.total_tokens,
            )
            return Tier2VerificationReport(
                enabled=True,
                status="completed",
                generations_attempted=1,
                generations_succeeded=1,
                max_generations_cap=1,
                image_model=gen_resp.model_used,
                vision_judge_model=v_model,
                images=[item],
                disclosure="Still keyframe preview of Shot 1 only; video output is not generated or verified.",
            )
        except (
            ImageGenerationBlockedError,
            QuotaLimitZeroError,
            NetworkError,
            AuthenticationFailedError,
            LLMClientError,
        ) as exc:
            status = (
                "blocked"
                if isinstance(exc, ImageGenerationBlockedError)
                else "rate_limited"
                if isinstance(exc, QuotaLimitZeroError) or "429" in str(exc)
                else "failed"
            )
            return Tier2VerificationReport(
                enabled=True,
                status=status,  # type: ignore[arg-type]
                generations_attempted=1,
                generations_succeeded=0,
                max_generations_cap=1,
                image_model=self.config.image_model,
                vision_judge_model=self.config.judge_model,
                error_message=str(exc),
                disclosure="Shot 1 keyframe preview unavailable; video output is not generated or verified.",
            )

    async def run(
        self,
        raw_idea: str,
        *,
        mode: MediaMode,
        verify_with_generation: bool = False,
        preview_shot1_keyframe: bool = False,
        on_trace: TraceCallback | None = None,
        use_analyzer_cache: bool = True,
        save_run_cache: bool = True,
        resume_run_id: str | None = None,
        auto_resume: bool = True,
    ) -> MediaOptimizationResult:
        """Run Tier 1 prompt optimization and optional Tier 2 image/keyframe verification."""
        pipeline_start = time.perf_counter()
        cleaned_idea = raw_idea.strip()
        if not cleaned_idea:
            raise ValueError("raw_idea cannot be empty")
        if len(cleaned_idea) > self.config.max_raw_prompt_chars:
            raise ValueError(
                f"Prompt is too long ({len(cleaned_idea):,} chars). "
                f"Maximum supported length is {self.config.max_raw_prompt_chars:,} chars."
            )

        cache_key = compute_cache_key(cleaned_idea, self.config, mode=mode)
        trace_events: list[TraceEvent] = []
        models_used: dict[str, list[str]] = {}
        analyzer_cache_hit = False
        resumed_from_checkpoint = False

        checkpoint: MediaRunCheckpoint | None = None
        if resume_run_id:
            checkpoint = self.cache.get_media_checkpoint(resume_run_id)
        elif auto_resume:
            checkpoint = self.cache.find_incomplete_media_checkpoint(cache_key)

        if checkpoint is not None and not checkpoint.completed and checkpoint.iterations:
            resumed_from_checkpoint = True
            run_id = checkpoint.run_id
            analysis = checkpoint.analysis
            iterations = list(checkpoint.iterations)
            trace_events = list(checkpoint.trace_events)
            best_prompt = checkpoint.best_prompt
            best_score = checkpoint.best_score
            baseline_score = checkpoint.baseline_score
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
                message=f"Resumed {mode} run {run_id} from checkpoint",
                score=best_score,
            )
        else:
            run_id = uuid.uuid4().hex[:12]
            cached_analysis = (
                self.cache.get_media_analysis(cache_key) if use_analyzer_cache else None
            )
            if cached_analysis is not None:
                analysis = cached_analysis
                analyzer_cache_hit = True
                _record_model(models_used, "analyzer", analysis.model_used)
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="analyze",
                    message=f"Loaded {mode} analysis & rubric from cache",
                    model_used=analysis.model_used,
                )
            else:
                analysis = await self.analyzer.analyze(cleaned_idea, mode)
                if use_analyzer_cache:
                    self.cache.save_media_analysis(cache_key, analysis)
                _record_model(models_used, "analyzer", analysis.model_used)
                await self._emit(
                    trace_events,
                    on_trace,
                    start_time=pipeline_start,
                    stage="analyze",
                    message=f"Extracted {mode} spec & 5 rubric criteria",
                    model_used=analysis.model_used,
                    tokens=analysis.usage.total_tokens,
                    latency_ms=analysis.latency_ms,
                )

            # Iteration 0: Baseline Tier 1 score on raw idea
            base_eval = await self.prompt_judge.evaluate(cleaned_idea, analysis)
            _record_model(models_used, "judge", base_eval.judge_model)
            baseline_score = base_eval.total_score
            best_prompt = cleaned_idea
            best_score = baseline_score
            best_eval = base_eval
            no_gain_streak = 0

            base_record = MediaIterationRecord(
                iteration=0,
                prompt_text=cleaned_idea,
                score=baseline_score,
                best_score_so_far=baseline_score,
                is_new_best=True,
                kept_prompt=True,
                evaluation=base_eval,
                changes_made=["Baseline raw idea"],
                targeted_failure="Initial baseline",
                tokens_used=base_eval.usage.total_tokens,
                score_gain_per_1k_tokens=0.0,
                elapsed_s=round(time.perf_counter() - pipeline_start, 3),
                step_latency_ms=base_eval.judge_latency_ms,
                models_used={"judge": base_eval.judge_model},
            )
            iterations = [base_record]
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="baseline",
                iteration=0,
                message=f"Iteration 0 baseline Tier 1 score: {baseline_score:.1f}/100",
                score=baseline_score,
                model_used=base_eval.judge_model,
                tokens=base_eval.usage.total_tokens,
                latency_ms=base_eval.judge_latency_ms,
            )
            self.cache.save_media_checkpoint(
                MediaRunCheckpoint(
                    run_id=run_id,
                    mode=mode,
                    cache_key=cache_key,
                    raw_idea=cleaned_idea,
                    analysis=analysis,
                    baseline_score=baseline_score,
                    best_prompt=best_prompt,
                    best_score=best_score,
                    no_gain_streak=no_gain_streak,
                    iterations=iterations,
                    models_used=models_used,
                    trace_events=trace_events,
                    completed=False,
                    updated_at=datetime.now(UTC).isoformat(),
                )
            )

        stop_reason = "max_iterations"
        start_iter = len(iterations)
        for iteration in range(start_iter, self.config.max_iterations + 1):
            elapsed = time.perf_counter() - pipeline_start
            if best_score >= self.config.target_train_score:
                stop_reason = "target_reached"
                break
            if no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"
                break
            if elapsed >= self.config.circuit_breaker_seconds:
                stop_reason = "circuit_breaker"
                break

            mutation = await self.architect.propose_mutation(
                current_best_prompt=best_prompt,
                analysis=analysis,
                evaluation=best_eval,
            )
            _record_model(models_used, "architect", mutation.model_used)
            await self._emit(
                trace_events,
                on_trace,
                start_time=pipeline_start,
                stage="architect",
                iteration=iteration,
                message=f"Iteration {iteration}: Media Architect targeted '{mutation.targeted_failure}'",
                model_used=mutation.model_used,
                tokens=mutation.usage.total_tokens,
                latency_ms=mutation.latency_ms,
            )

            cand_eval = await self.prompt_judge.evaluate(mutation.refined_prompt, analysis)
            _record_model(models_used, "judge", cand_eval.judge_model)
            cand_score = cand_eval.total_score
            iter_tokens = mutation.usage.total_tokens + cand_eval.usage.total_tokens
            prev_best = best_score
            gain = cand_score - prev_best
            gain_per_1k = round((gain / iter_tokens) * 1000.0, 3) if iter_tokens > 0 else 0.0

            if cand_score > best_score:
                best_prompt = mutation.refined_prompt
                best_score = cand_score
                best_eval = cand_eval
                no_gain_streak = 0
                is_new_best = True
                kept_prompt = True
                msg = f"Iteration {iteration} KEPT: {cand_score:.1f}/100 (+{gain:.1f})"
            else:
                no_gain_streak += 1
                is_new_best = False
                kept_prompt = False
                msg = (
                    f"Iteration {iteration} DISCARDED: {cand_score:.1f}/100 "
                    f"(<= best {prev_best:.1f}; streak {no_gain_streak}/{self.config.plateau_patience})"
                )

            rec = MediaIterationRecord(
                iteration=iteration,
                prompt_text=mutation.refined_prompt,
                score=cand_score,
                best_score_so_far=best_score,
                is_new_best=is_new_best,
                kept_prompt=kept_prompt,
                evaluation=cand_eval,
                changes_made=mutation.changes_made,
                targeted_failure=mutation.targeted_failure,
                tokens_used=iter_tokens,
                score_gain_per_1k_tokens=gain_per_1k,
                elapsed_s=round(time.perf_counter() - pipeline_start, 3),
                step_latency_ms=round(mutation.latency_ms + cand_eval.judge_latency_ms, 2),
                models_used={
                    "architect": mutation.model_used,
                    "judge": cand_eval.judge_model,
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
                model_used=cand_eval.judge_model,
                tokens=iter_tokens,
                latency_ms=cand_eval.judge_latency_ms,
            )

            self.cache.save_media_checkpoint(
                MediaRunCheckpoint(
                    run_id=run_id,
                    mode=mode,
                    cache_key=cache_key,
                    raw_idea=cleaned_idea,
                    analysis=analysis,
                    baseline_score=baseline_score,
                    best_prompt=best_prompt,
                    best_score=best_score,
                    no_gain_streak=no_gain_streak,
                    iterations=iterations,
                    models_used=models_used,
                    trace_events=trace_events,
                    completed=False,
                    updated_at=datetime.now(UTC).isoformat(),
                )
            )
        else:
            if best_score >= self.config.target_train_score:
                stop_reason = "target_reached"
            elif no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"

        if stop_reason == "max_iterations":
            if best_score >= self.config.target_train_score:
                stop_reason = "target_reached"
            elif no_gain_streak >= self.config.plateau_patience:
                stop_reason = "plateau"

        # Optional Tier 2: Image mode verification (max 4 gens) OR Video shot-1 keyframe preview (max 1 gen)
        if mode == "image" and verify_with_generation:
            tier2_report = await self._run_tier2_image_verification(
                run_id=run_id,
                raw_idea=cleaned_idea,
                best_prompt=best_prompt,
                analysis=analysis,
                trace_events=trace_events,
                on_trace=on_trace,
                pipeline_start=pipeline_start,
                models_used=models_used,
            )
        elif mode == "video" and preview_shot1_keyframe:
            tier2_report = await self._run_video_keyframe_preview(
                run_id=run_id,
                analysis=analysis,
                best_prompt=best_prompt,
                trace_events=trace_events,
                on_trace=on_trace,
                pipeline_start=pipeline_start,
                models_used=models_used,
            )
        else:
            tier2_report = Tier2VerificationReport(
                enabled=False,
                status="not_run",
                max_generations_cap=1
                if mode == "video"
                else min(self.config.tier2_max_generations, 4),
            )

        tier2_tokens = sum(img.usage.total_tokens for img in tier2_report.images)
        tier2_latency = sum(
            img.generation_latency_ms + img.judge_latency_ms for img in tier2_report.images
        )
        analyzer_tokens = 0 if analyzer_cache_hit else analysis.usage.total_tokens
        analyzer_latency = 0.0 if analyzer_cache_hit else analysis.latency_ms
        total_tokens = analyzer_tokens + sum(rec.tokens_used for rec in iterations) + tier2_tokens
        total_latency_ms = round(
            analyzer_latency + sum(rec.step_latency_ms for rec in iterations) + tier2_latency,
            2,
        )
        wall_time_s = round(time.perf_counter() - pipeline_start, 3)

        checkpoint_path = self.cache.save_media_checkpoint(
            MediaRunCheckpoint(
                run_id=run_id,
                mode=mode,
                cache_key=cache_key,
                raw_idea=cleaned_idea,
                analysis=analysis,
                baseline_score=baseline_score,
                best_prompt=best_prompt,
                best_score=best_score,
                no_gain_streak=no_gain_streak,
                iterations=iterations,
                models_used=models_used,
                trace_events=trace_events,
                completed=True,
                updated_at=datetime.now(UTC).isoformat(),
            )
        )

        video_label = "Video output is not generated or verified." if mode == "video" else ""

        await self._emit(
            trace_events,
            on_trace,
            start_time=pipeline_start,
            stage="complete",
            message=f"Done ({stop_reason}). Tier 1 prompt score: {baseline_score:.1f} -> {best_score:.1f}",
            score=best_score,
        )

        result = MediaOptimizationResult(
            run_id=run_id,
            mode=mode,
            cache_key=cache_key,
            raw_idea=cleaned_idea,
            best_prompt=best_prompt,
            baseline_score=baseline_score,
            best_score=best_score,
            score_gain=round(best_score - baseline_score, 2),
            analysis=analysis,
            iterations=iterations,
            tier2_report=tier2_report,
            tier1_label="Prompt quality verified. Output quality NOT verified.",
            video_label=video_label,
            stop_reason=stop_reason,
            independence_degraded=compute_independence_degraded(models_used),
            models_used=models_used,
            total_tokens=total_tokens,
            total_latency_ms=total_latency_ms,
            wall_time_s=wall_time_s,
            analyzer_cache_hit=analyzer_cache_hit,
            resumed_from_checkpoint=resumed_from_checkpoint,
            checkpoint_path=str(checkpoint_path),
            trace_events=trace_events,
        )

        if save_run_cache:
            self.cache.save_media_run(result)

        return result
