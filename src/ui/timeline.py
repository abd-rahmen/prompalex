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
from src.schemas import RunMode, TraceEvent
from src.ui.i18n import UILang, t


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

    header_label = escape(t(lang, "timeline_heading"))
    timer_text = f"{elapsed_s:.1f}s / {circuit_breaker_s:.0f}s" if running else f"{elapsed_s:.1f}s"
    return (
        f'<div class="pp-timeline-head">'
        f"<span>{header_label}</span>"
        f'<span class="pp-step-meta">{escape(timer_text)}</span>'
        f"</div>"
        f'<div class="pp-timeline">{"".join(items_html)}</div>'
    )


def format_friendly_error(exc: Exception, lang: UILang = "en") -> str:
    """Return a plain-language error with next step and never a stack trace."""
    if isinstance(exc, MissingAPIKeyError):
        return (
            "API key missing. Add GROQ_API_KEY and GEMINI_API_KEY to `.env`, or click `Load cached run`."
            if lang == "en"
            else "مفتاح API مفقود. أضف GROQ_API_KEY و GEMINI_API_KEY إلى `.env` أو استخدم تحميل جلسة محفوظة."
        )
    if isinstance(exc, AuthenticationFailedError):
        return (
            "API authentication failed. Verify GROQ_API_KEY and GEMINI_API_KEY in `.env` and try again."
            if lang == "en"
            else "فشل التحقق من مفتاح API. راجع GROQ_API_KEY و GEMINI_API_KEY في `.env` وحاول مجدداً."
        )
    if isinstance(exc, NetworkError):
        return (
            "Network unavailable. Reconnect to run a new optimization, or click `Load cached run` to inspect stored results offline."
            if lang == "en"
            else "لا يوجد اتصال بالشبكة. اتصل بالإنترنت لتشغيل تحسين جديد، أو اضغط `Load cached run` للمعاينة دون اتصال."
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
        f"Optimization failed: {msg}. Check your input and `.env` keys, or click `Load cached run`."
        if lang == "en"
        else f"تعذر إكمال التحسين: {msg}. تحقق من المدخلات أو اضغط `Load cached run`."
    )
