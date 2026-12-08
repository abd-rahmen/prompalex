"""Pydantic v2 schemas for Prompalex."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LLMUsage(BaseModel):
    """Token accounting for one or more LLM calls."""

    model_config = ConfigDict(extra="ignore")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def __add__(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class LLMResponse(BaseModel):
    """Normalized LLM response returned by any provider client."""

    model_config = ConfigDict(extra="ignore")

    content: str = ""
    parsed: dict[str, Any] | None = None
    finish_reason: str = "stop"
    is_truncated: bool = False
    model_used: str
    latency_ms: float = Field(default=0.0, ge=0.0)
    usage: LLMUsage = Field(default_factory=LLMUsage)


class DeterministicConstraints(BaseModel):
    """Machine-checkable constraints inferred from the raw prompt."""

    model_config = ConfigDict(extra="ignore")

    require_json: bool = False
    required_keys: list[str] = Field(default_factory=list)
    max_words: int | None = Field(default=None, ge=1)
    forbidden_substrings: list[str] = Field(default_factory=list)

    @field_validator("required_keys", "forbidden_substrings", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(item) for item in value if str(item).strip()]


class RubricCriterion(BaseModel):
    """Single binary pass/fail rubric criterion."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    description: str = Field(min_length=3)


class TestCase(BaseModel):
    """Single generated test case for either train or holdout evaluation."""

    __test__ = False
    model_config = ConfigDict(extra="ignore")

    case_id: str = Field(min_length=1)
    split: Literal["train", "holdout"]
    category: Literal["normal", "adversarial"]
    input_text: str = Field(min_length=1)
    expected_behavior: str = Field(min_length=1)


class AnalyzerPayload(BaseModel):
    """Structured output returned directly by the Analyzer LLM."""

    model_config = ConfigDict(extra="ignore")

    task_type: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    deterministic_constraints: DeterministicConstraints = Field(
        default_factory=DeterministicConstraints
    )
    rubric: list[RubricCriterion] = Field(default_factory=list)
    train_cases: list[TestCase] = Field(default_factory=list)
    holdout_cases: list[TestCase] = Field(default_factory=list)


class AnalysisResult(AnalyzerPayload):
    """Validated Analyzer output augmented with execution metadata."""

    model_used: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)


class DeterministicCheckResult(BaseModel):
    """Result of deterministic Python validation checks (0 to 40 points)."""

    model_config = ConfigDict(extra="ignore")

    passed_json: bool = True
    passed_keys: bool = True
    passed_length: bool = True
    passed_forbidden: bool = True
    word_count: int = Field(default=0, ge=0)
    missing_keys: list[str] = Field(default_factory=list)
    matched_forbidden: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=40.0)


class RubricVerdict(BaseModel):
    """Binary verdict for a single criterion on a single case."""

    model_config = ConfigDict(extra="ignore")

    criterion_id: str
    evidence_quote: str = ""
    failure_reason: str = ""
    quote_verified: bool = True
    passed: bool


class CaseJudgeVerdict(BaseModel):
    """Batched judge verdict for one test case."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    verdicts: list[RubricVerdict] = Field(default_factory=list)


class BatchedJudgePayload(BaseModel):
    """Structured output for one batched Hybrid Judge call."""

    model_config = ConfigDict(extra="ignore")

    case_verdicts: list[CaseJudgeVerdict] = Field(default_factory=list)


class CaseEvaluation(BaseModel):
    """Full evaluation result for one prompt on one test case."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    split: Literal["train", "holdout"]
    category: Literal["normal", "adversarial"]
    input_text: str
    output_text: str = ""
    finish_reason: str = "stop"
    is_empty_or_truncated: bool = False
    skipped_llm_judge: bool = False
    deterministic: DeterministicCheckResult
    rubric_verdicts: list[RubricVerdict] = Field(default_factory=list)
    rubric_score: float = Field(default=0.0, ge=0.0, le=60.0)
    total_score: float = Field(default=0.0, ge=0.0, le=100.0)
    executor_latency_ms: float = Field(default=0.0, ge=0.0)
    executor_model: str = ""
    judge_model: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)


class ArchitectPayload(BaseModel):
    """Structured output returned by the Architect LLM."""

    model_config = ConfigDict(extra="ignore")

    refined_prompt: str = Field(min_length=1)
    changes_made: list[str] = Field(default_factory=list)
    targeted_failure: str = Field(min_length=1)

    @field_validator("changes_made", mode="before")
    @classmethod
    def _coerce_changes(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            lines = [line.strip("- ").strip() for line in value.splitlines() if line.strip()]
            return lines or [value.strip()]
        return [str(v).strip() for v in value if str(v).strip()]


class ArchitectMutation(ArchitectPayload):
    """Architect mutation augmented with telemetry."""

    model_used: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    usage: LLMUsage = Field(default_factory=LLMUsage)


class IterationRecord(BaseModel):
    """Record of one optimization iteration (0 = baseline)."""

    model_config = ConfigDict(extra="ignore")

    iteration: int = Field(ge=0)
    prompt_text: str
    train_score: float = Field(ge=0.0, le=100.0)
    best_train_score_so_far: float = Field(ge=0.0, le=100.0)
    is_new_best: bool = False
    kept_prompt: bool = False
    case_evaluations: list[CaseEvaluation] = Field(default_factory=list)
    changes_made: list[str] = Field(default_factory=list)
    targeted_failure: str = ""
    tokens_used: int = Field(default=0, ge=0)
    score_gain_per_1k_tokens: float = 0.0
    elapsed_s: float = Field(default=0.0, ge=0.0)
    step_latency_ms: float = Field(default=0.0, ge=0.0)
    models_used: dict[str, str] = Field(default_factory=dict)


class HoldoutReport(BaseModel):
    """Final post-loop holdout comparison between baseline and best prompt."""

    model_config = ConfigDict(extra="ignore")

    baseline_holdout_score: float = Field(ge=0.0, le=100.0)
    best_holdout_score: float = Field(ge=0.0, le=100.0)
    holdout_gain: float
    train_gain: float
    overfitting_warning: bool = False
    baseline_cases: list[CaseEvaluation] = Field(default_factory=list)
    best_cases: list[CaseEvaluation] = Field(default_factory=list)


class TraceEvent(BaseModel):
    """Streaming telemetry event emitted during pipeline execution."""

    model_config = ConfigDict(extra="ignore")

    timestamp: str
    elapsed_s: float = Field(ge=0.0)
    stage: str
    iteration: int | None = None
    message: str
    score: float | None = None
    model_used: str | None = None
    tokens: int = Field(default=0, ge=0)
    latency_ms: float | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class OptimizationResult(BaseModel):
    """Top-level result produced by PrompalexPipeline."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    cache_key: str
    raw_prompt: str
    best_prompt: str
    baseline_train_score: float = Field(ge=0.0, le=100.0)
    best_train_score: float = Field(ge=0.0, le=100.0)
    train_gain: float
    analysis: AnalysisResult
    iterations: list[IterationRecord] = Field(default_factory=list)
    holdout_report: HoldoutReport
    stop_reason: str
    independence_degraded: bool = False
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    total_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    wall_time_s: float = Field(default=0.0, ge=0.0)
    analyzer_cache_hit: bool = False
    resumed_from_checkpoint: bool = False
    checkpoint_path: str = ""
    trace_events: list[TraceEvent] = Field(default_factory=list)


class ExportBundle(BaseModel):
    """Portable export bundle enabling rerun on alternative models."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = "1.0.0"
    exported_at: str
    raw_prompt: str
    best_prompt: str
    analysis: AnalysisResult
    baseline_train_score: float
    best_train_score: float
    baseline_holdout_score: float
    best_holdout_score: float
    overfitting_warning: bool
    independence_degraded: bool
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    stop_reason: str


class RunCheckpoint(BaseModel):
    """Disk checkpoint persisted after each optimization iteration."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    cache_key: str
    raw_prompt: str
    analysis: AnalysisResult
    baseline_train_score: float = 0.0
    best_prompt: str
    best_train_score: float = 0.0
    no_gain_streak: int = 0
    iterations: list[IterationRecord] = Field(default_factory=list)
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    trace_events: list[TraceEvent] = Field(default_factory=list)
    completed: bool = False
    updated_at: str = ""


MediaMode = Literal["image", "video"]
RunMode = Literal["text", "image", "video", "code"]
GeneratorProfileId = Literal[
    "generic",
    "midjourney",
    "dalle",
    "stable_diffusion",
    "veo_runway",
]
AssumptionSource = Literal["user", "added"]
VariantLevel = Literal["minimal", "balanced", "detailed"]


class MediaAssumption(BaseModel):
    """Single prompt parameter tagged by whether the user stated it or Prompalex inferred it."""

    model_config = ConfigDict(extra="ignore")

    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    source: AssumptionSource


class MediaCheckResult(BaseModel):
    """Deterministic Tier 1 check outcome with explicit human-readable reason."""

    model_config = ConfigDict(extra="ignore")

    check_id: str
    label: str
    passed: bool
    reason: str


class MediaSettings(BaseModel):
    """Technical and style settings separated from main_prompt."""

    model_config = ConfigDict(extra="ignore")

    aspect_ratio: str = "16:9"
    duration: str | None = None
    style_tags: list[str] = Field(default_factory=list)
    generator_profile: GeneratorProfileId = "generic"
    parameters_suffix: str = ""


class MediaStructuredPrompt(BaseModel):
    """Structured final Media prompt split into main_prompt, negative_prompt, settings, assumptions."""

    model_config = ConfigDict(extra="ignore")

    main_prompt: str
    negative_prompt: str = ""
    settings: MediaSettings = Field(default_factory=MediaSettings)
    assumptions: list[MediaAssumption] = Field(default_factory=list)


class MediaPromptVariant(BaseModel):
    """One formatted Media prompt variant verified against Tier 1 deterministic checks."""

    model_config = ConfigDict(extra="ignore")

    level: VariantLevel
    label: str
    main_prompt: str
    negative_prompt: str = ""
    settings: MediaSettings = Field(default_factory=MediaSettings)
    checks: list[MediaCheckResult] = Field(default_factory=list)
    all_checks_passed: bool = True
    word_count: int = 0


class VideoShot(BaseModel):
    """Single shot inside a video prompt shot list."""

    model_config = ConfigDict(extra="ignore")

    shot_number: int = Field(ge=1)
    duration: str = Field(min_length=1)
    description: str = Field(min_length=1)
    camera_movement: str = Field(min_length=1)


class MediaAnalysisPayload(BaseModel):
    """Structured output returned by MediaAnalyzerAgent."""

    model_config = ConfigDict(extra="ignore")

    subject: str = Field(min_length=1)
    action: str = Field(min_length=1)
    setting: str = Field(min_length=1)
    style: str = Field(min_length=1)
    lighting: str = Field(min_length=1)
    camera_shot: str = Field(min_length=1)
    mood: str = Field(min_length=1)
    aspect_ratio: str = Field(min_length=1)
    duration: str | None = None
    camera_movement: str | None = None
    shot_list: list[VideoShot] = Field(default_factory=list)
    forbidden_words: list[str] = Field(default_factory=list)
    assumptions: list[MediaAssumption] = Field(default_factory=list)
    rubric: list[RubricCriterion] = Field(default_factory=list)

    @field_validator("forbidden_words", mode="before")
    @classmethod
    def _coerce_forbidden(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(item).strip() for item in value if str(item).strip()]


class MediaAnalysisResult(MediaAnalysisPayload):
    """Validated Media Analyzer output with mode and telemetry."""

    mode: MediaMode
    model_used: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)


class MediaDeterministicResult(BaseModel):
    """Deterministic Python checks on the media prompt itself (0 to 40 points)."""

    model_config = ConfigDict(extra="ignore")

    passed_required_elements: bool = True
    passed_no_contradictions: bool = True
    passed_length: bool = True
    passed_specs: bool = True
    passed_forbidden: bool = True
    passed_negative_separation: bool = True
    word_count: int = Field(default=0, ge=0)
    missing_elements: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    matched_forbidden: list[str] = Field(default_factory=list)
    repeated_negative_terms: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    check_results: list[MediaCheckResult] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=40.0)


class MediaPromptJudgePayload(BaseModel):
    """Structured rubric verdicts from Gemini judging a media prompt."""

    model_config = ConfigDict(extra="ignore")

    verdicts: list[RubricVerdict] = Field(default_factory=list)


class MediaPromptEvaluation(BaseModel):
    """Tier 1 hybrid score for a single media prompt."""

    model_config = ConfigDict(extra="ignore")

    prompt_text: str
    deterministic: MediaDeterministicResult
    rubric_verdicts: list[RubricVerdict] = Field(default_factory=list)
    rubric_score: float = Field(default=0.0, ge=0.0, le=60.0)
    total_score: float = Field(default=0.0, ge=0.0, le=100.0)
    judge_model: str = ""
    judge_latency_ms: float = Field(default=0.0, ge=0.0)
    usage: LLMUsage = Field(default_factory=LLMUsage)


class MediaIterationRecord(BaseModel):
    """Record of one Tier 1 optimization iteration for media mode."""

    model_config = ConfigDict(extra="ignore")

    iteration: int = Field(ge=0)
    prompt_text: str
    score: float = Field(ge=0.0, le=100.0)
    best_score_so_far: float = Field(ge=0.0, le=100.0)
    is_new_best: bool = False
    kept_prompt: bool = False
    evaluation: MediaPromptEvaluation
    changes_made: list[str] = Field(default_factory=list)
    targeted_failure: str = ""
    tokens_used: int = Field(default=0, ge=0)
    score_gain_per_1k_tokens: float = 0.0
    elapsed_s: float = Field(default=0.0, ge=0.0)
    step_latency_ms: float = Field(default=0.0, ge=0.0)
    models_used: dict[str, str] = Field(default_factory=dict)


class VisionJudgePayload(BaseModel):
    """Structured output returned by Gemini Vision Judge on a generated image."""

    model_config = ConfigDict(extra="ignore")

    verdicts: list[RubricVerdict] = Field(default_factory=list)


class GeneratedImageEval(BaseModel):
    """One generated image and its 5-criterion vision-judge evaluation."""

    model_config = ConfigDict(extra="ignore")

    variant: Literal["raw", "optimized", "keyframe"]
    run_index: int = Field(ge=1)
    prompt_used: str
    image_path: str = ""
    mime_type: str = "image/png"
    image_model: str = ""
    vision_judge_model: str = ""
    verdicts: list[RubricVerdict] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=100.0)
    generation_latency_ms: float = Field(default=0.0, ge=0.0)
    judge_latency_ms: float = Field(default=0.0, ge=0.0)
    usage: LLMUsage = Field(default_factory=LLMUsage)


class Tier2VerificationReport(BaseModel):
    """Optional Tier 2 real image generation & vision-judge verification report."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    status: Literal["not_run", "completed", "partial", "blocked", "rate_limited", "failed"] = (
        "not_run"
    )
    generations_attempted: int = Field(default=0, ge=0)
    generations_succeeded: int = Field(default=0, ge=0)
    max_generations_cap: int = Field(default=4, ge=1)
    image_model: str = ""
    vision_judge_model: str = ""
    raw_scores: list[float] = Field(default_factory=list)
    optimized_scores: list[float] = Field(default_factory=list)
    raw_mean_score: float | None = None
    optimized_mean_score: float | None = None
    images: list[GeneratedImageEval] = Field(default_factory=list)
    error_message: str = ""
    disclosure: str = ""


class MediaOptimizationResult(BaseModel):
    """Top-level result produced by MediaPrompalexPipeline."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    mode: MediaMode
    cache_key: str
    raw_idea: str
    best_prompt: str
    target_generator: GeneratorProfileId = "generic"
    assumptions: list[MediaAssumption] = Field(default_factory=list)
    structured_prompt: MediaStructuredPrompt | None = None
    variants: list[MediaPromptVariant] = Field(default_factory=list)
    selected_variant: VariantLevel = "balanced"
    baseline_score: float = Field(ge=0.0, le=100.0)
    best_score: float = Field(ge=0.0, le=100.0)
    score_gain: float
    analysis: MediaAnalysisResult
    iterations: list[MediaIterationRecord] = Field(default_factory=list)
    tier2_report: Tier2VerificationReport = Field(default_factory=Tier2VerificationReport)
    tier1_label: str = "Prompt quality verified. Output quality NOT verified."
    video_label: str = ""
    stop_reason: str
    independence_degraded: bool = False
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    total_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    wall_time_s: float = Field(default=0.0, ge=0.0)
    analyzer_cache_hit: bool = False
    resumed_from_checkpoint: bool = False
    checkpoint_path: str = ""
    trace_events: list[TraceEvent] = Field(default_factory=list)


class MediaRunCheckpoint(BaseModel):
    """Disk checkpoint persisted after each media optimization iteration."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    mode: MediaMode
    cache_key: str
    target_generator: GeneratorProfileId = "generic"
    raw_idea: str
    analysis: MediaAnalysisResult
    baseline_score: float = 0.0
    best_prompt: str
    best_score: float = 0.0
    no_gain_streak: int = 0
    iterations: list[MediaIterationRecord] = Field(default_factory=list)
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    trace_events: list[TraceEvent] = Field(default_factory=list)
    completed: bool = False
    updated_at: str = ""


class MediaExportBundle(BaseModel):
    """Portable JSON export bundle for image/video prompt optimization."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = "1.0.0"
    exported_at: str
    mode: MediaMode
    target_generator: GeneratorProfileId = "generic"
    raw_idea: str
    best_prompt: str
    analysis: MediaAnalysisResult
    assumptions: list[MediaAssumption] = Field(default_factory=list)
    structured_prompt: MediaStructuredPrompt | None = None
    variants: list[MediaPromptVariant] = Field(default_factory=list)
    deterministic_checks: list[MediaCheckResult] = Field(default_factory=list)
    baseline_score: float
    best_score: float
    tier1_label: str
    video_label: str = ""
    tier2_report: Tier2VerificationReport
    independence_degraded: bool
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    stop_reason: str


CodeCaseKind = Literal["normal", "edge", "adversarial"]


class CodeTestCaseWire(BaseModel):
    """JSON-stringified test case returned by Gemini structured Analyzer output."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    args_json: str = Field(min_length=2)
    expected_json: str = Field(min_length=1)
    split: Literal["train", "holdout"]
    kind: CodeCaseKind


class CodeAnalyzerWirePayload(BaseModel):
    """Structured output returned directly by CodeAnalyzerAgent."""

    model_config = ConfigDict(extra="ignore")

    function_name: str = Field(min_length=1)
    signature: str = Field(min_length=1)
    behavior_summary: str = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)
    cases: list[CodeTestCaseWire] = Field(default_factory=list)


class CodeTestCase(BaseModel):
    """Validated data-only test case for Code Mode."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    args: list[Any]
    expected: Any
    split: Literal["train", "holdout"]
    kind: CodeCaseKind


class CodeSpec(BaseModel):
    """Parsed Python function specification."""

    model_config = ConfigDict(extra="ignore")

    function_name: str = Field(min_length=1)
    signature: str = Field(min_length=1)
    behavior_summary: str = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)


class CodeAnalysisResult(BaseModel):
    """Validated Code Analyzer output with train/holdout splits and telemetry."""

    model_config = ConfigDict(extra="ignore")

    spec: CodeSpec
    train_cases: list[CodeTestCase] = Field(default_factory=list)
    holdout_cases: list[CodeTestCase] = Field(default_factory=list)
    model_used: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)


class CodeSolutionPayload(BaseModel):
    """Structured Python code payload returned by ReferenceSolverAgent."""

    model_config = ConfigDict(extra="ignore")

    code: str = Field(min_length=1)


class DiscardedCodeTest(BaseModel):
    """Test case discarded when Reference Solver disagrees or crashes."""

    model_config = ConfigDict(extra="ignore")

    id: str
    split: Literal["train", "holdout"]
    args: list[Any]
    expected: Any
    actual: Any = None
    error: str = ""


class CodeValidationReport(BaseModel):
    """Result of validating generated tests against the independent Reference Solver."""

    model_config = ConfigDict(extra="ignore")

    reference_code: str
    reference_model: str
    total_generated_train: int = 0
    total_generated_holdout: int = 0
    validated_train: list[CodeTestCase] = Field(default_factory=list)
    validated_holdout: list[CodeTestCase] = Field(default_factory=list)
    discarded_cases: list[DiscardedCodeTest] = Field(default_factory=list)
    discarded_train_count: int = 0
    discarded_holdout_count: int = 0
    reliable: bool = False
    message: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)


class CodeCaseRunResult(BaseModel):
    """Outcome of running one Python function call against one test case in the sandbox."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    args: list[Any] = Field(default_factory=list)
    expected: Any = None
    actual: Any = None
    passed: bool = False
    error: str = ""
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class CodeHardChecks(BaseModel):
    """AST & static structural checks (0 to 20 points)."""

    model_config = ConfigDict(extra="ignore")

    compiles: bool = False
    correct_signature: bool = False
    no_forbidden_imports_or_calls: bool = False
    no_top_level_side_effects: bool = False
    single_code_block: bool = True
    violations: list[str] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=20.0)


class CodeSingleRunEval(BaseModel):
    """Evaluation of one generated Python solution (out of 3 runs at temp=0.2)."""

    model_config = ConfigDict(extra="ignore")

    run_index: int = Field(ge=1)
    raw_output: str = ""
    extracted_code: str = ""
    hard_checks: CodeHardChecks
    case_results: list[CodeCaseRunResult] = Field(default_factory=list)
    passed_count: int = Field(default=0, ge=0)
    total_count: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    tests_score: float = Field(default=0.0, ge=0.0, le=70.0)
    efficiency_score: float = Field(default=0.0, ge=0.0, le=10.0)
    timed_out: bool = False
    total_score: float = Field(default=0.0, ge=0.0, le=100.0)
    sandbox_error: str = ""
    executor_model: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    usage: LLMUsage = Field(default_factory=LLMUsage)


class CodePromptEvaluation(BaseModel):
    """Aggregated 3-run evaluation for one candidate prompt."""

    model_config = ConfigDict(extra="ignore")

    prompt_text: str
    runs: list[CodeSingleRunEval] = Field(default_factory=list)
    mean_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    pass_rate_min: float = Field(default=0.0, ge=0.0, le=1.0)
    pass_rate_max: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_score: float = Field(default=0.0, ge=0.0, le=100.0)
    total_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)


class CodeIterationRecord(BaseModel):
    """One iteration in Code Mode optimization (0 = baseline)."""

    model_config = ConfigDict(extra="ignore")

    iteration: int = Field(ge=0)
    prompt_text: str
    train_score: float = Field(ge=0.0, le=100.0)
    best_train_score_so_far: float = Field(ge=0.0, le=100.0)
    mean_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    pass_rate_min: float = Field(default=0.0, ge=0.0, le=1.0)
    pass_rate_max: float = Field(default=0.0, ge=0.0, le=1.0)
    is_new_best: bool = False
    kept_prompt: bool = False
    evaluation: CodePromptEvaluation
    changes_made: list[str] = Field(default_factory=list)
    targeted_failure: str = ""
    tokens_used: int = Field(default=0, ge=0)
    score_gain_per_1k_tokens: float = 0.0
    elapsed_s: float = Field(default=0.0, ge=0.0)
    step_latency_ms: float = Field(default=0.0, ge=0.0)
    models_used: dict[str, str] = Field(default_factory=dict)


class CodeHoldoutReport(BaseModel):
    """Post-loop hidden holdout comparison between baseline and best code prompts."""

    model_config = ConfigDict(extra="ignore")

    baseline_holdout_score: float = Field(ge=0.0, le=100.0)
    best_holdout_score: float = Field(ge=0.0, le=100.0)
    baseline_holdout_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    best_holdout_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    baseline_pass_spread: tuple[float, float] = (0.0, 0.0)
    best_pass_spread: tuple[float, float] = (0.0, 0.0)
    holdout_gain: float = 0.0
    train_gain: float = 0.0
    overfitting_warning: bool = False
    baseline_eval: CodePromptEvaluation
    best_eval: CodePromptEvaluation


class CodeOptimizationResult(BaseModel):
    """Top-level result produced by CodePrompalexPipeline."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    cache_key: str
    raw_request: str
    best_prompt: str
    baseline_train_score: float = Field(ge=0.0, le=100.0)
    best_train_score: float = Field(ge=0.0, le=100.0)
    baseline_train_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    best_train_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    train_gain: float = 0.0
    analysis: CodeAnalysisResult
    validation: CodeValidationReport
    iterations: list[CodeIterationRecord] = Field(default_factory=list)
    holdout_report: CodeHoldoutReport | None = None
    stop_reason: str
    status_message: str = ""
    verification_label: str = ""
    sandbox_warning: str = (
        "Subprocess sandbox is best-effort protection and NOT a security boundary. "
        "Use Docker (--docker) for untrusted code."
    )
    used_docker: bool = False
    independence_degraded: bool = False
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    total_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    wall_time_s: float = Field(default=0.0, ge=0.0)
    analyzer_cache_hit: bool = False
    resumed_from_checkpoint: bool = False
    checkpoint_path: str = ""
    trace_events: list[TraceEvent] = Field(default_factory=list)


class CodeRunCheckpoint(BaseModel):
    """Disk checkpoint persisted after each Code Mode iteration."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    cache_key: str
    raw_request: str
    analysis: CodeAnalysisResult
    validation: CodeValidationReport
    baseline_train_score: float = 0.0
    best_prompt: str
    best_train_score: float = 0.0
    no_gain_streak: int = 0
    iterations: list[CodeIterationRecord] = Field(default_factory=list)
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    trace_events: list[TraceEvent] = Field(default_factory=list)
    completed: bool = False
    updated_at: str = ""


class CodeExportBundle(BaseModel):
    """Portable JSON export bundle for Code Mode (spec, validated tests, prompts, scores)."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = "1.0.0"
    exported_at: str
    raw_request: str
    best_prompt: str
    spec: CodeSpec
    validated_train: list[CodeTestCase]
    validated_holdout: list[CodeTestCase]
    baseline_train_score: float
    best_train_score: float
    baseline_holdout_score: float | None = None
    best_holdout_score: float | None = None
    overfitting_warning: bool = False
    verification_label: str = ""
    independence_degraded: bool = False
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    stop_reason: str
