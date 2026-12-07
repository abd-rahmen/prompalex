"""Live vertical progress timeline and plain-language error formatting."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

from src.llm import (
    AuthenticationFailedError,
    ImageGenerationBlockedError,
    MissingAPIKeyError,
    ModelUnavailableError,
    NetworkError,
    QuotaLimitZeroError,
    StructuredOutputError,
)
from src.schemas import (
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
    RunMode,
    TraceEvent,
)
from src.ui.i18n import UILang, t

AnyResult = OptimizationResult | CodeOptimizationResult | MediaOptimizationResult


@dataclass
class RoleActivityRow:
    """Factual status and resource readout for one pipeline role."""

    role_key: str  # "analyzer" | "executor" | "judge" | "architect"
    role_label: str
    state: str  # "pending" | "active" | "done" | "error" | "unused"
    model_text: str
    latency_text: str
    tokens_text: str
    description: str


def _fmt_ms(ms: float | None, *, saw_activity: bool = False) -> str:
    if ms is None:
        return "—"
    if ms <= 0 and not saw_activity:
        return "—"
    return f"{round(ms)}ms"


def _fmt_tok(tokens: int | None, *, saw_activity: bool = False) -> str:
    if tokens is None:
        return "—"
    if tokens <= 0 and not saw_activity:
        return "—"
    return f"{tokens} tok"


def _is_media_mode(mode: RunMode) -> bool:
    return mode in {"media", "image", "video"}


def _infer_active_role(
    events: list[TraceEvent],
    *,
    active_mode: RunMode,
    running: bool,
    error_message: str | None,
) -> str | None:
    is_media = _is_media_mode(active_mode)
    if error_message is not None:
        if not events:
            return "analyzer"
        last_stage = events[-1].stage
        if last_stage in {"analyze", "analyzer", "validate"}:
            return "analyzer"
        if last_stage == "architect":
            return "architect"
        if active_mode == "code" and last_stage in {"baseline", "ratchet", "holdout"}:
            return "executor"
        if last_stage in {"baseline", "baseline_tier1", "ratchet", "holdout", "tier2"}:
            return "judge"
        return "analyzer"

    if not running:
        return None
    if not events:
        return "analyzer"
    last_stage = events[-1].stage
    if last_stage == "complete":
        return None
    if last_stage in {"analyze", "analyzer", "validate"}:
        return "judge" if is_media else "executor"
    if last_stage in {"baseline", "baseline_tier1", "checkpoint"}:
        return "architect"
    if last_stage == "architect":
        return "judge" if is_media else "executor"
    if last_stage == "ratchet":
        return "architect"
    if last_stage in {"holdout", "tier2"}:
        return None
    return "analyzer"


def extract_role_rows_from_trace(
    events: list[TraceEvent],
    *,
    active_mode: RunMode,
    running: bool,
    error_message: str | None = None,
    models_used: dict[str, list[str]] | None = None,
    lang: UILang = "en",
) -> list[RoleActivityRow]:
    """Build factual per-role telemetry rows strictly from observed TraceEvents."""
    models_map = models_used or {}
    active_role = _infer_active_role(
        events,
        active_mode=active_mode,
        running=running,
        error_message=error_message,
    )

    def _state(role_key: str, *, seen: bool, unused: bool = False) -> str:
        if error_message is not None and active_role == role_key:
            return "error"
        if seen:
            return "done"
        if unused:
            return "unused"
        if running and active_role == role_key:
            return "active"
        if running:
            return "pending"
        return "unused"

    # 1. Analyzer (+ validate test-check step in Code mode)
    analyzer_events = [ev for ev in events if ev.stage in {"analyze", "analyzer", "validate"}]
    analyze_only = [ev for ev in analyzer_events if ev.stage in {"analyze", "analyzer"}]
    an_seen = bool(analyzer_events)
    an_model = next(
        (ev.model_used for ev in reversed(analyze_only) if ev.model_used),
        "",
    ) or ", ".join(models_map.get("analyzer", []))
    an_lat_vals = [ev.latency_ms for ev in analyzer_events if ev.latency_ms is not None]
    an_lat = sum(an_lat_vals) if an_lat_vals else None
    an_tok = sum(ev.tokens for ev in analyzer_events) if an_seen else None
    an_desc = (
        analyzer_events[-1].message
        if analyzer_events
        else (
            ("Building rubric and test cases" if lang == "en" else "بناء المعايير وحالات الاختبار")
            if running
            else ("No analyzer trace recorded" if lang == "en" else "لا يوجد سجل للمحلل")
        )
    )

    is_media = _is_media_mode(active_mode)
    # 2. Executor
    exec_events: list[TraceEvent] = []
    exec_models: list[str] = []
    exec_tokens = 0
    has_exec_tokens = False
    exec_latency = 0.0
    has_exec_latency = False
    for ev in events:
        data = ev.data or {}
        if data.get("executor_model") or data.get("executor_tokens") is not None:
            exec_events.append(ev)
            if data.get("executor_model"):
                exec_models.append(str(data["executor_model"]))
            if data.get("executor_tokens") is not None:
                exec_tokens += int(data["executor_tokens"])
                has_exec_tokens = True
            if data.get("executor_latency_ms") is not None:
                exec_latency += float(data["executor_latency_ms"])
                has_exec_latency = True
        elif active_mode == "code" and ev.stage in {"baseline", "ratchet", "holdout"}:
            exec_events.append(ev)
            if ev.model_used:
                exec_models.append(ev.model_used)
            if ev.stage in {"baseline", "holdout"}:
                exec_tokens += ev.tokens
                has_exec_tokens = True
            if ev.latency_ms is not None:
                exec_latency += ev.latency_ms
                has_exec_latency = True
        elif is_media and ev.stage == "tier2":
            exec_events.append(ev)
            if ev.model_used:
                exec_models.append(ev.model_used)
            if ev.latency_ms is not None:
                exec_latency += ev.latency_ms
                has_exec_latency = True
        elif active_mode == "text" and ev.stage in {"baseline", "ratchet", "holdout"}:
            exec_events.append(ev)

    recorded_exec_models = models_map.get("executor", [])
    ex_seen = bool(exec_events) or (not is_media and bool(recorded_exec_models))
    if is_media and not ex_seen:
        ex_unused = True
        ex_model = ", ".join(models_map.get("image", [])) or (
            "N/A (Tier 1)" if lang == "en" else "غير مستخدم (التقييم السريع)"
        )
        ex_desc = (
            "Not used in Media Tier 1 (scored directly by Prompt Judge)"
            if lang == "en"
            else "غير مستخدم في التقييم السريع (يقيم المقيّم النص مباشرة)"
        )
    else:
        ex_unused = False
        ex_model = exec_models[-1] if exec_models else ", ".join(recorded_exec_models)
        if exec_events:
            ex_desc = exec_events[-1].message
        elif recorded_exec_models:
            ex_desc = (
                "Evaluated candidate prompts across test cases"
                if lang == "en"
                else "تم تنفيذ حالات الاختبار"
            )
        else:
            ex_desc = (
                ("Waiting to run prompt cases" if lang == "en" else "بانتظار تنفيذ حالات الاختبار")
                if running
                else ("Not run" if lang == "en" else "لم يعمل")
            )

    # 3. Judge
    if active_mode == "code":
        validate_events = [ev for ev in events if ev.stage in {"validate", "ref_validate"}]
        code_eval_events = [ev for ev in events if ev.stage in {"baseline", "ratchet", "holdout"}]
        jg_seen = bool(code_eval_events)
        ref_models = models_map.get("reference_solver", [])
        jg_model = (
            f"Sandbox pytest ({ref_models[0]})"
            if ref_models
            else ("Sandbox pytest" if lang == "en" else "اختبارات بايثون المعزولة")
        )
        jg_lat: float | None = None
        jg_tok: int | None = None
        if code_eval_events:
            jg_desc = code_eval_events[-1].message
        elif validate_events:
            jg_desc = validate_events[-1].message
        else:
            jg_desc = (
                "Deterministic unit tests (no LLM judge)"
                if lang == "en"
                else "اختبارات برمجية حتمية (دون مقيّم لغوي)"
            )
        jg_unused = not running and not jg_seen
    else:
        judge_events = [
            ev
            for ev in events
            if ev.stage in {"baseline", "baseline_tier1", "ratchet", "holdout", "tier2"}
        ]
        jg_seen = bool(judge_events)
        jg_models: list[str] = []
        jg_tokens = 0
        has_jg_tokens = False
        jg_latency = 0.0
        has_jg_latency = False
        for ev in judge_events:
            data = ev.data or {}
            if data.get("judge_model"):
                jg_models.append(str(data["judge_model"]))
            elif ev.stage != "tier2" and ev.model_used:
                jg_models.append(ev.model_used)
            if data.get("judge_tokens") is not None:
                jg_tokens += int(data["judge_tokens"])
                has_jg_tokens = True
            elif is_media and ev.stage in {"baseline", "baseline_tier1"}:
                jg_tokens += ev.tokens
                has_jg_tokens = True
            if data.get("judge_latency_ms") is not None:
                jg_latency += float(data["judge_latency_ms"])
                has_jg_latency = True
            elif (
                ev.stage != "tier2"
                and ev.latency_ms is not None
                and not data.get("executor_tokens")
            ):
                jg_latency += ev.latency_ms
                has_jg_latency = True
        jg_model = jg_models[-1] if jg_models else ", ".join(models_map.get("judge", []))
        jg_lat = jg_latency if has_jg_latency else None
        jg_tok = jg_tokens if has_jg_tokens else None
        jg_desc = (
            judge_events[-1].message
            if judge_events
            else (
                ("Waiting to score outputs" if lang == "en" else "بانتظار تقييم المخرجات")
                if running
                else ("Not run" if lang == "en" else "لم يعمل")
            )
        )
        jg_unused = False

    # 4. Architect
    arch_events = [ev for ev in events if ev.stage == "architect"]
    ar_seen = bool(arch_events)
    ar_model = next(
        (ev.model_used for ev in reversed(arch_events) if ev.model_used),
        "",
    ) or ", ".join(models_map.get("architect", []))
    ar_lat_vals = [ev.latency_ms for ev in arch_events if ev.latency_ms is not None]
    ar_lat = sum(ar_lat_vals) if ar_lat_vals else None
    ar_tok = sum(ev.tokens for ev in arch_events) if ar_seen else None
    ar_desc = (
        arch_events[-1].message
        if arch_events
        else (
            ("Waiting for baseline results" if lang == "en" else "بانتظار نتائج القياس المبدئي")
            if running
            else (
                "Not invoked (baseline kept or stopped early)"
                if lang == "en"
                else "لم يُستدعَ (تم الإبقاء على الأصل أو توقف مبكراً)"
            )
        )
    )

    labels = (
        {
            "analyzer": "Analyzer",
            "executor": "Executor",
            "judge": "Judge",
            "architect": "Architect",
        }
        if lang == "en"
        else {
            "analyzer": "المحلل",
            "executor": "المنفذ",
            "judge": "المقيّم",
            "architect": "المصمم",
        }
    )

    return [
        RoleActivityRow(
            role_key="analyzer",
            role_label=labels["analyzer"],
            state=_state("analyzer", seen=an_seen),
            model_text=an_model or "—",
            latency_text=_fmt_ms(an_lat, saw_activity=an_seen),
            tokens_text=_fmt_tok(an_tok, saw_activity=an_seen),
            description=an_desc,
        ),
        RoleActivityRow(
            role_key="executor",
            role_label=labels["executor"],
            state=_state("executor", seen=ex_seen, unused=ex_unused),
            model_text=ex_model or "—",
            latency_text=_fmt_ms(exec_latency if has_exec_latency else None, saw_activity=ex_seen),
            tokens_text=_fmt_tok(exec_tokens if has_exec_tokens else None, saw_activity=ex_seen),
            description=ex_desc,
        ),
        RoleActivityRow(
            role_key="judge",
            role_label=labels["judge"],
            state=_state("judge", seen=jg_seen, unused=jg_unused),
            model_text=jg_model or "—",
            latency_text=_fmt_ms(jg_lat, saw_activity=jg_seen),
            tokens_text=_fmt_tok(jg_tok, saw_activity=jg_seen),
            description=jg_desc,
        ),
        RoleActivityRow(
            role_key="architect",
            role_label=labels["architect"],
            state=_state("architect", seen=ar_seen, unused=not running and not ar_seen),
            model_text=ar_model or "—",
            latency_text=_fmt_ms(ar_lat, saw_activity=ar_seen),
            tokens_text=_fmt_tok(ar_tok, saw_activity=ar_seen),
            description=ar_desc,
        ),
    ]


def extract_role_rows_from_result(
    result: AnyResult,
    *,
    lang: UILang = "en",
) -> list[RoleActivityRow]:
    """Extract per-role summary rows from any completed OptimizationResult variant."""
    if isinstance(result, MediaOptimizationResult):
        mode: RunMode = "media"
    elif isinstance(result, CodeOptimizationResult):
        mode = "code"
    else:
        mode = "text"
    return extract_role_rows_from_trace(
        result.trace_events,
        active_mode=mode,
        running=False,
        error_message=None,
        models_used=result.models_used,
        lang=lang,
    )


def render_role_rows_html(
    rows: list[RoleActivityRow],
    *,
    heading: str | None = None,
    lang: UILang = "en",
) -> str:
    """Render compact 4-role HTML block using observed trace/result telemetry only."""
    title = heading or ("4-Agent Role Activity" if lang == "en" else "نشاط الأدوار الأربعة")
    row_blocks: list[str] = []
    for row in rows:
        meta_parts = [
            p for p in (row.model_text, row.latency_text, row.tokens_text) if p and p != "—"
        ]
        meta_line = " · ".join(escape(p) for p in meta_parts) if meta_parts else "—"
        row_blocks.append(
            f'<div class="pp-role-row pp-role-{escape(row.state)}">'
            f'<div class="pp-role-main">'
            f'<span class="pp-role-name">{escape(row.role_label)}</span>'
            f'<span class="pp-role-desc" dir="auto">{escape(row.description)}</span>'
            f"</div>"
            f'<div class="pp-role-meta" dir="auto">{meta_line}</div>'
            f"</div>"
        )
    return (
        f'<div class="pp-roles-panel">'
        f'<div class="pp-roles-title">{escape(title)}</div>'
        f'<div class="pp-roles-list">{"".join(row_blocks)}</div>'
        f"</div>"
    )


@dataclass
class TimelineStep:
    """Single step displayed inside the vertical progress timeline."""

    label: str
    detail: str
    elapsed_text: str
    score_text: str
    state: str  # "pending" | "active" | "done" | "error"


def _step_label(stage: str, iteration: int | None, lang: UILang) -> str:
    if stage in {"analyzer", "analyze"}:
        return "Analyze" if lang == "en" else "تحليل الطلب"
    if stage in {"ref_validate", "validate"}:
        return "Validate tests" if lang == "en" else "فحص الاختبارات"
    if stage == "checkpoint":
        return "Resumed checkpoint" if lang == "en" else "استئناف من نقطة حفظ"
    if stage in {"baseline", "baseline_tier1"}:
        return "Baseline" if lang == "en" else "القياس المبدئي"
    if stage in {"architect", "ratchet"} and iteration is not None:
        return f"Iteration {iteration}" if lang == "en" else f"المحاولة {iteration}"
    if stage == "holdout":
        return "Hidden holdout" if lang == "en" else "الاختبار المخفي"
    if stage == "tier2":
        return "Tier 2 visual check" if lang == "en" else "فحص الصور"
    return stage.replace("_", " ").title()


def build_timeline_steps(
    events: list[TraceEvent],
    *,
    active_mode: RunMode,
    running: bool,
    error_message: str | None = None,
    lang: UILang = "en",
) -> list[TimelineStep]:
    """Build ordered vertical timeline steps directly from observed TraceEvents."""
    steps_by_key: dict[str, TimelineStep] = {}
    order: list[str] = []

    for ev in events:
        if ev.stage == "complete":
            continue
        if ev.stage in {"architect", "ratchet"} and ev.iteration is not None:
            key = f"iter_{ev.iteration}"
        else:
            key = ev.stage

        label = _step_label(ev.stage, ev.iteration, lang)
        score_text = f"{ev.score:.1f}/100" if ev.score is not None else ""
        elapsed_text = f"{ev.elapsed_s:.1f}s"

        if key not in steps_by_key:
            order.append(key)
        steps_by_key[key] = TimelineStep(
            label=label,
            detail=ev.message,
            elapsed_text=elapsed_text,
            score_text=score_text,
            state="done",
        )

    if not order:
        initial_label = _step_label("analyzer", None, lang)
        steps_by_key["analyzer"] = TimelineStep(
            label=initial_label,
            detail=(
                "Building rubric and test cases"
                if lang == "en"
                else "بناء معايير التقييم وحالات الاختبار"
            ),
            elapsed_text="0.0s",
            score_text="",
            state="error" if error_message else ("active" if running else "done"),
        )
        order.append("analyzer")
    elif running and error_message is None:
        last_key = order[-1]
        steps_by_key[last_key].state = "active"
    elif error_message is not None:
        last_key = order[-1]
        steps_by_key[last_key].state = "error"

    if error_message is None and running and active_mode == "text" and "analyzer" in steps_by_key:
        if order[-1] == "analyzer" and steps_by_key["analyzer"].score_text == "":
            steps_by_key["analyzer"].state = "active"

    return [steps_by_key[k] for k in order]


def render_timeline_html(
    events: list[TraceEvent],
    *,
    active_mode: RunMode,
    elapsed_s: float,
    circuit_breaker_s: float,
    running: bool,
    error_message: str | None = None,
    models_used: dict[str, list[str]] | None = None,
    lang: UILang = "en",
) -> str:
    """Render an editorial vertical HTML timeline without infinite spinners."""
    steps = build_timeline_steps(
        events,
        active_mode=active_mode,
        running=running,
        error_message=error_message,
        lang=lang,
    )
    items_html: list[str] = []
    for step in steps:
        meta_parts = [p for p in (step.score_text, step.elapsed_text) if p]
        meta_html = " · ".join(escape(p) for p in meta_parts)
        items_html.append(
            f'<div class="pp-step pp-step-{escape(step.state)}">'
            f"<div>"
            f'<div class="pp-step-title">{escape(step.label)}</div>'
            f'<div class="pp-step-detail">{escape(step.detail)}</div>'
            f"</div>"
            f'<div class="pp-step-meta">{meta_html}</div>'
            f"</div>"
        )

    roles_rows = extract_role_rows_from_trace(
        events,
        active_mode=active_mode,
        running=running,
        error_message=error_message,
        models_used=models_used,
        lang=lang,
    )
    roles_html = render_role_rows_html(roles_rows, lang=lang)

    header_label = escape(t(lang, "timeline_heading"))
    timer_text = f"{elapsed_s:.1f}s / {circuit_breaker_s:.0f}s" if running else f"{elapsed_s:.1f}s"
    return (
        f'<div class="pp-timeline-head">'
        f"<span>{header_label}</span>"
        f'<span class="pp-step-meta">{escape(timer_text)}</span>'
        f"</div>"
        f'<div class="pp-timeline">{"".join(items_html)}</div>'
        f"{roles_html}"
    )


def format_friendly_error(exc: Exception, lang: UILang = "en") -> str:
    """Return a plain-language error with next step and never a stack trace."""
    if isinstance(exc, MissingAPIKeyError):
        return (
            "API key missing. Add GROQ_API_KEY and GEMINI_API_KEY to `.env`, or click `Load saved example`."
            if lang == "en"
            else "مفتاح API مفقود. أضف GROQ_API_KEY و GEMINI_API_KEY إلى `.env` أو استخدم تحميل مثال محفوظ."
        )
    if isinstance(exc, AuthenticationFailedError):
        return (
            "API authentication failed. Verify GROQ_API_KEY and GEMINI_API_KEY in `.env` and try again."
            if lang == "en"
            else "فشل التحقق من مفتاح API. راجع GROQ_API_KEY و GEMINI_API_KEY في `.env` وحاول مجدداً."
        )
    if isinstance(exc, NetworkError):
        return (
            "Network unavailable. Reconnect to run a new optimization, or click `Load saved example` to inspect stored results offline."
            if lang == "en"
            else "لا يوجد اتصال بالشبكة. اتصل بالإنترنت لتشغيل تحسين جديد، أو اضغط `Load saved example` للمعاينة دون اتصال."
        )
    if isinstance(exc, QuotaLimitZeroError):
        return (
            "Daily model quota is exhausted (limit: 0 on this API tier). Wait for quota reset or disable Tier 2 generation."
            if lang == "en"
            else "انتهت الحصة اليومية للنموذج (limit: 0). انتظر إعادة التعيين أو أوقف توليد الصور."
        )
    if isinstance(exc, ModelUnavailableError):
        return (
            "Configured model is unavailable right now. Check model IDs in `.env` or try again shortly."
            if lang == "en"
            else "النموذج المحدد غير متاح حالياً. تحقق من معرفات النماذج في `.env` أو حاول لاحقاً."
        )
    if isinstance(exc, StructuredOutputError):
        return (
            "Model returned malformed structured output after retry. Retry the run or simplify the request."
            if lang == "en"
            else "أعاد النموذج مخرجات غير صالحة بعد إعادة المحاولة. أعد التشغيل أو بسّط الطلب."
        )
    if isinstance(exc, ImageGenerationBlockedError):
        return (
            "Image generation was blocked by provider safety filters. Rephrase the visual idea and try again."
            if lang == "en"
            else "تم حظر توليد الصورة بواسطة فلاتر الأمان. أعد صياغة الفكرة وحاول مجدداً."
        )
    msg = str(exc).splitlines()[0].strip() if str(exc).strip() else type(exc).__name__
    return (
        f"Optimization failed: {msg}. Check your input and `.env` keys, or click `Load saved example`."
        if lang == "en"
        else f"تعذر إكمال التحسين: {msg}. تحقق من المدخلات أو اضغط `Load saved example`."
    )
