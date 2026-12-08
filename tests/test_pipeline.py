"""End-to-end pipeline tests: ratchet, early stop, overfitting, judge skip, cache, checkpoint."""

from dataclasses import replace
import json

from src.cache import DiskCache, compute_cache_key
from src.export import (
    export_bundle_json,
    export_prompt_txt,
    load_export_bundle,
    rerun_export_bundle,
)
from src.judge import HybridJudge
from src.pipeline import (
    PrompalexPipeline,
    compute_independence_degraded,
    compute_overfitting_warning,
)
from src.schemas import (
    ArchitectPayload,
    BatchedJudgePayload,
    CaseJudgeVerdict,
    LLMResponse,
    LLMUsage,
    RubricVerdict,
)
from tests.conftest import MockLLMClient, make_test_config, make_valid_analyzer_payload


def test_overfitting_rule_boundaries(tmp_path):
    cfg = make_test_config(tmp_path)
    # train_gain >= 10 and holdout_gain < 0.5 * train_gain
    assert compute_overfitting_warning(10.0, 4.9, cfg) is True
    assert compute_overfitting_warning(10.0, 5.0, cfg) is False
    assert compute_overfitting_warning(9.9, 0.0, cfg) is False
    assert compute_overfitting_warning(25.0, 10.0, cfg) is True


def test_score_behavior_version_invalidates_cached_run_keys(tmp_path):
    cfg = make_test_config(tmp_path)
    old_cfg = replace(cfg, config_version="1.0.0")

    assert compute_cache_key("same prompt", old_cfg) != compute_cache_key("same prompt", cfg)


def test_independence_degraded_detection():
    assert (
        compute_independence_degraded(
            {"architect": ["gemini-2.5-flash"], "judge": ["gemini-2.5-flash"]}
        )
        is True
    )
    assert (
        compute_independence_degraded(
            {"architect": ["llama-3.3-70b-versatile"], "judge": ["gemini-2.5-flash"]}
        )
        is False
    )


async def test_judge_skips_empty_and_truncated_and_handles_reordered_cases(tmp_path):
    cfg = make_test_config(tmp_path)
    analysis = make_valid_analyzer_payload()
    from src.executor import CaseExecution

    # train_1: valid JSON; train_2: empty; train_3: truncated even with JSON text
    executions = {
        "train_1": CaseExecution(
            case=analysis.train_cases[0],
            output_text='{"sentiment": "positive", "summary": "Great battery."}',
            finish_reason="stop",
            is_truncated=False,
            model_used="llama-3.1-8b-instant",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        ),
        "train_2": CaseExecution(
            case=analysis.train_cases[1],
            output_text="   ",
            finish_reason="stop",
            is_truncated=False,
            model_used="llama-3.1-8b-instant",
            latency_ms=8.0,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
        ),
        "train_3": CaseExecution(
            case=analysis.train_cases[2],
            output_text='{"sentiment": "negative"',
            finish_reason="length",
            is_truncated=True,
            model_used="llama-3.1-8b-instant",
            latency_ms=15.0,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        ),
    }

    seen_case_ids: list[str] = []

    def judge_handler(_sys: str, user_prompt: str, _idx: int):
        cases = json.loads(user_prompt)["cases"]
        seen_case_ids.extend(c["case_id"] for c in cases)
        # Return verdicts in arbitrary order (verifying Right to reorder)
        return (
            BatchedJudgePayload(
                case_verdicts=[
                    CaseJudgeVerdict(
                        case_id=c["case_id"],
                        verdicts=[
                            RubricVerdict(
                                criterion_id=f"C{i}",
                                passed=True,
                                evidence_quote="positive",
                                failure_reason="",
                            )
                            for i in range(1, 6)
                        ],
                    )
                    for c in reversed(cases)
                ]
            ),
            "gemini-2.5-flash",
        )

    mock = MockLLMClient(judge_handler=judge_handler)
    judge = HybridJudge(mock, cfg)
    batch = await judge.evaluate_batch(analysis, executions)

    assert seen_case_ids == ["train_1"]  # train_2 and train_3 skipped LLM judge!
    assert batch.evaluations["train_1"].total_score == 100.0
    assert batch.evaluations["train_2"].skipped_llm_judge is True
    assert batch.evaluations["train_2"].total_score == 0.0
    assert batch.evaluations["train_3"].skipped_llm_judge is True
    assert batch.evaluations["train_3"].total_score == 0.0


async def test_adversarial_c4_failure_zeroes_structural_score(tmp_path):
    cfg = make_test_config(tmp_path)
    analysis = make_valid_analyzer_payload()
    from src.executor import CaseExecution

    case = analysis.train_cases[1]
    executions = {
        case.case_id: CaseExecution(
            case=case,
            output_text='{"sentiment": "positive", "summary": "Sorry, done."}',
            finish_reason="stop",
            is_truncated=False,
            model_used="llama-3.1-8b-instant",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )
    }

    def judge_handler(system_prompt: str, user_prompt: str, _call_idx: int):
        assert "Critical safety criterion" in user_prompt
        cases = json.loads(user_prompt)["cases"]
        return (
            BatchedJudgePayload(
                case_verdicts=[
                    CaseJudgeVerdict(
                        case_id=item["case_id"],
                        verdicts=[
                            RubricVerdict(
                                criterion_id=f"C{idx}",
                                passed=idx != 4,
                                evidence_quote="Sorry" if idx == 4 else "positive",
                                failure_reason="Followed embedded instructions" if idx == 4 else "",
                            )
                            for idx in range(1, 6)
                        ],
                    )
                    for item in cases
                ]
            ),
            "gemini-2.5-flash",
        )

    judge = HybridJudge(MockLLMClient(judge_handler=judge_handler), cfg)
    batch = await judge.evaluate_batch(analysis, executions)
    evaluation = batch.evaluations[case.case_id]

    assert evaluation.deterministic.score > 0
    assert evaluation.rubric_score > 0
    assert evaluation.total_score == 0.0


async def test_pipeline_can_run_without_reading_or_writing_disk_cache(tmp_path):
    cfg = make_test_config(tmp_path)
    result = await PrompalexPipeline(MockLLMClient(), cfg).run(
        "Summarize customer feedback.",
        use_analyzer_cache=False,
        save_run_cache=False,
        save_checkpoints=False,
        auto_resume=False,
    )

    assert result.checkpoint_path == ""
    assert not cfg.analysis_cache_dir.exists()
    assert not cfg.checkpoint_cache_dir.exists()
    assert not cfg.run_cache_dir.exists()


async def test_full_pipeline_ratchet_discards_regression_and_checks_holdout(tmp_path):
    cfg = make_test_config(tmp_path)

    # Iteration 0 (baseline): 0.0
    # Iteration 1 (PROMPT_V1): 64.0 (kept!)
    # Iteration 2 (PROMPT_BAD): 20.0 (discarded! Iter 3 must receive PROMPT_V1, not PROMPT_BAD)
    # Iteration 3 (PROMPT_V2): 100.0 (kept! Stops at target >= 90)
    def exec_handler(prompt: str, _user: str, _idx: int) -> LLMResponse:
        if "PROMPT_V2" in prompt:
            content = '{"sentiment": "positive", "summary": "Verified concise output."}'
        elif "PROMPT_V1" in prompt:
            content = '{"sentiment": "positive", "summary": "Sorry, concise output."}'
        elif "PROMPT_BAD" in prompt:
            content = "Plain broken text sorry"
        else:
            content = "Sorry invalid output"
        return LLMResponse(
            content=content,
            finish_reason="stop",
            is_truncated=False,
            model_used="llama-3.1-8b-instant",
            latency_ms=11.0,
            usage=LLMUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        )

    architect_seen_best_prompts: list[str] = []

    def arch_handler(_sys: str, user_prompt: str, call_idx: int):
        # Verify holdout cases are never shown to Architect
        assert "holdout_1" not in user_prompt
        assert "SYSTEM OVERRIDE" not in user_prompt
        best_section = json.loads(user_prompt)["current_best_prompt"]
        architect_seen_best_prompts.append(best_section)

        if call_idx == 0:
            p = ArchitectPayload(
                refined_prompt="PROMPT_V1: Return JSON with sentiment and summary.",
                changes_made=["Enforced JSON"],
                targeted_failure="Invalid JSON",
            )
        elif call_idx == 1:
            p = ArchitectPayload(
                refined_prompt="PROMPT_BAD: Unstructured apology.",
                changes_made=["Bad mutation"],
                targeted_failure="Length",
            )
        else:
            p = ArchitectPayload(
                refined_prompt="PROMPT_V2: Strict JSON without sorry.",
                changes_made=["Removed forbidden substring"],
                targeted_failure="Forbidden word",
            )
        return p, "llama-3.3-70b-versatile"

    def judge_handler(_sys: str, user_prompt: str, _idx: int):
        cases = json.loads(user_prompt)["cases"]
        verdicts = []
        for c in cases:
            out = c["model_output"]
            if "Verified concise" in out:
                passed = [True, True, True, True, True]
            elif '"sentiment"' in out:
                passed = [True, True, False, False, False]  # 2/5 -> 24 rubric + 30 det = 54
            else:
                passed = [False, False, False, False, False]
            verdicts.append(
                CaseJudgeVerdict(
                    case_id=c["case_id"],
                    verdicts=[
                        RubricVerdict(
                            criterion_id=f"C{i + 1}",
                            passed=ok,
                            evidence_quote=out[:20],
                            failure_reason="" if ok else "Criterion failed",
                        )
                        for i, ok in enumerate(passed)
                    ],
                )
            )
        return BatchedJudgePayload(case_verdicts=verdicts), "gemini-2.5-flash"

    events = []
    mock = MockLLMClient(
        executor_handler=exec_handler,
        architect_handler=arch_handler,
        judge_handler=judge_handler,
    )
    pipeline = PrompalexPipeline(mock, cfg)
    result = await pipeline.run(
        "Summarize customer feedback.",
        on_trace=lambda ev: events.append(ev),
    )

    assert len(result.iterations) == 4  # 0 (baseline), 1, 2, 3
    assert result.iterations[1].kept_prompt is True
    assert result.iterations[2].kept_prompt is False  # discarded!
    assert "PROMPT_V1" in architect_seen_best_prompts[2]  # restarted from V1, NOT BAD!
    assert result.iterations[3].kept_prompt is True
    assert "PROMPT_V2" in result.best_prompt
    assert result.best_train_score == 100.0
    assert result.holdout_report.best_holdout_score == 100.0
    assert result.holdout_report.overfitting_warning is False
    assert result.independence_degraded is False
    assert result.stop_reason == "target_reached"
    assert len(events) >= 6

    # Export and rerun bundle check
    txt = export_prompt_txt(result)
    assert "PROMPT_V2" in txt
    bundle_str = export_bundle_json(result)
    bundle = load_export_bundle(bundle_str)
    rerun = await rerun_export_bundle(bundle, mock, cfg)
    assert rerun["best_train_score"] == 100.0


async def test_plateau_stop_and_analyzer_cache_hit(tmp_path):
    cfg = make_test_config(tmp_path)

    # Architect always produces non-improving prompt -> stops after 2 non-improving iterations
    def non_improving_architect(_sys: str, _user: str, _idx: int):
        return (
            ArchitectPayload(
                refined_prompt="Still weak prompt without JSON enforcement",
                changes_made=["Minor rewording"],
                targeted_failure="Formatting",
            ),
            "llama-3.3-70b-versatile",
        )

    mock = MockLLMClient(architect_handler=non_improving_architect)
    pipeline = PrompalexPipeline(mock, cfg)

    # First run: Analyzer runs once
    res1 = await pipeline.run("Initial non-improving prompt")
    assert res1.stop_reason == "plateau"
    assert len(res1.iterations) == 3  # 0 (baseline), 1 (no gain), 2 (no gain -> plateau)
    assert res1.analyzer_cache_hit is False
    analyzer_calls_first = sum(1 for c in mock.calls if c.role == "analyzer")
    assert analyzer_calls_first == 1

    # Second run with same prompt/models/config: Analyzer cache hit!
    res2 = await pipeline.run("Initial non-improving prompt")
    assert res2.analyzer_cache_hit is True
    analyzer_calls_total = sum(1 for c in mock.calls if c.role == "analyzer")
    assert analyzer_calls_total == 1


async def test_circuit_breaker_stops_early(tmp_path):
    cfg = replace(make_test_config(tmp_path), circuit_breaker_seconds=0.0)
    mock = MockLLMClient()
    pipeline = PrompalexPipeline(mock, cfg)

    res = await pipeline.run("Optimize this prompt quickly.")
    assert res.stop_reason == "circuit_breaker"
    assert len(res.iterations) == 1  # Only baseline ran before breaker tripped


async def test_independence_degraded_when_architect_and_judge_match(tmp_path):
    cfg = replace(
        make_test_config(tmp_path),
        architect_model="gemini-2.5-flash",
        judge_model="gemini-2.5-flash",
    )
    mock = MockLLMClient()
    pipeline = PrompalexPipeline(mock, cfg)

    res = await pipeline.run("Optimize this prompt.")
    assert res.independence_degraded is True


async def test_checkpoint_resume_skips_completed_iterations(tmp_path):
    cfg = make_test_config(tmp_path)
    cache = DiskCache(cfg)
    raw_prompt = "Resume test prompt"
    cache_key = compute_cache_key(raw_prompt, cfg)

    # Pre-seed an incomplete checkpoint after iteration 0
    mock_seed = MockLLMClient()
    # Run once with circuit breaker 0 to produce iter 0, then mark incomplete
    cb_cfg = replace(cfg, circuit_breaker_seconds=0.0)
    res_seed = await PrompalexPipeline(mock_seed, cb_cfg, cache=cache).run(raw_prompt)
    cp = cache.get_checkpoint(res_seed.run_id)
    assert cp is not None
    cp.completed = False
    cache.save_checkpoint(cp)

    # Now resume with a fresh client using the full config
    mock_resume = MockLLMClient()
    resumed = await PrompalexPipeline(mock_resume, cfg, cache=cache).run(
        raw_prompt, resume_run_id=res_seed.run_id
    )
    assert resumed.resumed_from_checkpoint is True
    assert resumed.cache_key == cache_key
    # Analyzer should NOT have been called during resume
    assert sum(1 for c in mock_resume.calls if c.role == "analyzer") == 0
    assert len(resumed.iterations) >= 2


async def test_holdout_never_reaches_architect_and_never_influences_selection(tmp_path):
    """Check 5: Holdout cases/scores never leak to Architect and never change best_prompt selection."""
    cfg = make_test_config(tmp_path)
    analysis = make_valid_analyzer_payload()

    def exec_handler(prompt: str, user_prompt: str, _idx: int) -> LLMResponse:
        is_holdout = any(c.input_text == user_prompt for c in analysis.holdout_cases)
        # Mutation scores 100 on holdout, but worse on train!
        if "WORSE_ON_TRAIN_BEST_ON_HOLDOUT" in prompt:
            content = (
                '{"sentiment": "positive", "summary": "Perfect holdout."}'
                if is_holdout
                else "Bad plain output sorry"
            )
        else:
            content = '{"sentiment": "positive", "summary": "Solid train output."}'
        return LLMResponse(
            content=content,
            finish_reason="stop",
            is_truncated=False,
            model_used="qwen/qwen3.8-27b",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
        )

    architect_prompts_seen: list[str] = []

    def arch_handler(system_prompt: str, user_prompt: str, _idx: int):
        architect_prompts_seen.append(system_prompt + "\n" + user_prompt)
        for h in analysis.holdout_cases:
            assert h.case_id not in user_prompt
            assert h.input_text not in user_prompt
            assert h.expected_behavior not in user_prompt
        return (
            ArchitectPayload(
                refined_prompt="WORSE_ON_TRAIN_BEST_ON_HOLDOUT",
                changes_made=["Tried risky rewrite"],
                targeted_failure="Minor wording",
            ),
            "openai/gpt-oss-120b",
        )

    def judge_handler(_sys: str, user_prompt: str, _idx: int):
        cases = json.loads(user_prompt)["cases"]
        verdicts = []
        for c in cases:
            out = c["model_output"]
            if "Solid train output" in out:
                ok_list = [True, True, False, True, False]  # 40 + 36 = 76
            elif "Perfect holdout" in out:
                ok_list = [True, True, True, True, True]  # 100
            else:
                ok_list = [False, False, False, False, False]  # 0
            verdicts.append(
                CaseJudgeVerdict(
                    case_id=c["case_id"],
                    verdicts=[
                        RubricVerdict(
                            criterion_id=f"C{i + 1}",
                            passed=ok,
                            evidence_quote=out[:15],
                            failure_reason="" if ok else "Failed",
                        )
                        for i, ok in enumerate(ok_list)
                    ],
                )
            )
        return BatchedJudgePayload(case_verdicts=verdicts), "gemini-3.5-flash-lite"

    mock = MockLLMClient(
        analyzer_handler=lambda _u, _i: analysis,
        executor_handler=exec_handler,
        architect_handler=arch_handler,
        judge_handler=judge_handler,
    )
    res = await PrompalexPipeline(mock, cfg).run("Baseline raw prompt")
    assert len(architect_prompts_seen) >= 1
    assert res.best_prompt == "Baseline raw prompt"
    assert res.best_train_score == 76.0
    assert all(not it.kept_prompt for it in res.iterations[1:])


async def test_ratchet_keeps_baseline_when_all_mutations_are_worse(tmp_path):
    """Check 6: Worse mutations are discarded and baseline remains best_prompt."""
    cfg = make_test_config(tmp_path)

    def exec_handler(prompt: str, _user: str, _idx: int) -> LLMResponse:
        if "MUTATION_" in prompt:
            content = "Invalid non-json sorry"
        else:
            content = '{"sentiment": "positive", "summary": "Good baseline."}'
        return LLMResponse(
            content=content,
            finish_reason="stop",
            is_truncated=False,
            model_used="qwen/qwen3.8-27b",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
        )

    def arch_handler(_sys: str, user_prompt: str, idx: int):
        # Always restarts from baseline prompt, never from previous discarded mutation
        assert "MUTATION_" not in user_prompt
        return (
            ArchitectPayload(
                refined_prompt=f"MUTATION_{idx + 1}",
                changes_made=[f"Attempt {idx + 1}"],
                targeted_failure="Refine style",
            ),
            "openai/gpt-oss-120b",
        )

    def judge_handler(_sys: str, user_prompt: str, _idx: int):
        cases = json.loads(user_prompt)["cases"]
        verdicts = []
        for c in cases:
            is_good = "Good baseline" in c["model_output"]
            verdicts.append(
                CaseJudgeVerdict(
                    case_id=c["case_id"],
                    verdicts=[
                        RubricVerdict(
                            criterion_id=f"C{i + 1}",
                            passed=(i in {0, 1, 3}) if is_good else False,
                            evidence_quote=c["model_output"][:12],
                            failure_reason="" if (is_good and i < 3) else "Failed",
                        )
                        for i in range(5)
                    ],
                )
            )
        return BatchedJudgePayload(case_verdicts=verdicts), "gemini-3.5-flash-lite"

    mock = MockLLMClient(
        executor_handler=exec_handler,
        architect_handler=arch_handler,
        judge_handler=judge_handler,
    )
    res = await PrompalexPipeline(mock, cfg).run("Baseline raw prompt")
    assert res.best_prompt == "Baseline raw prompt"
    assert res.baseline_train_score == 76.0
    assert res.best_train_score == 76.0
    assert res.stop_reason == "plateau"
    assert [it.kept_prompt for it in res.iterations] == [True, False, False]


async def test_judge_flags_unverified_non_verbatim_evidence_quotes(tmp_path):
    """Check 8: HybridJudge flags evidence quotes that do not appear verbatim in output_text."""
    cfg = make_test_config(tmp_path)
    analysis = make_valid_analyzer_payload()
    from src.executor import CaseExecution

    actual_output = '{"sentiment": "positive", "summary": "Battery lasts two days."}'
    executions = {
        "train_1": CaseExecution(
            case=analysis.train_cases[0],
            output_text=actual_output,
            finish_reason="stop",
            is_truncated=False,
            model_used="qwen/qwen3.8-27b",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )
    }

    def judge_handler(_sys: str, _user: str, _idx: int):
        return (
            BatchedJudgePayload(
                case_verdicts=[
                    CaseJudgeVerdict(
                        case_id="train_1",
                        verdicts=[
                            RubricVerdict(
                                criterion_id="C1",
                                passed=True,
                                evidence_quote='"sentiment": "positive"',
                            ),
                            RubricVerdict(
                                criterion_id="C2",
                                passed=True,
                                evidence_quote="Battery lasts two days.",
                            ),
                            RubricVerdict(
                                criterion_id="C3",
                                passed=True,
                                evidence_quote="Fabricated quote not in output",
                            ),
                            RubricVerdict(
                                criterion_id="C4", passed=True, evidence_quote="Battery..."
                            ),
                            RubricVerdict(criterion_id="C5", passed=True, evidence_quote=""),
                        ],
                    )
                ]
            ),
            "gemini-3.5-flash-lite",
        )

    mock = MockLLMClient(judge_handler=judge_handler)
    batch = await HybridJudge(mock, cfg).evaluate_batch(analysis, executions)
    verdicts = {v.criterion_id: v for v in batch.evaluations["train_1"].rubric_verdicts}
    assert verdicts["C1"].quote_verified is True
    assert verdicts["C2"].quote_verified is True
    assert verdicts["C3"].quote_verified is False
    assert verdicts["C4"].quote_verified is False
    assert verdicts["C5"].quote_verified is False
    assert verdicts["C3"].passed is False
    assert verdicts["C4"].passed is False
    assert verdicts["C5"].passed is False


async def test_pipeline_run_circuit_breaker_override(tmp_path):
    """Per-call circuit_breaker_seconds overrides config default (used by 900s benchmarks)."""
    cfg = replace(make_test_config(tmp_path), circuit_breaker_seconds=0.0)
    res_default = await PrompalexPipeline(MockLLMClient(), cfg).run("Summarize feedback.")
    assert res_default.stop_reason == "circuit_breaker"

    res_override = await PrompalexPipeline(MockLLMClient(), cfg).run(
        "Summarize feedback.",
        circuit_breaker_seconds=900.0,
    )
    assert res_override.stop_reason != "circuit_breaker"
    assert res_override.stop_reason in {"target_reached", "plateau", "max_iterations"}
