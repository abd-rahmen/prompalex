"""Editorial UI copy (English and Arabic) and RTL detection helpers."""

from __future__ import annotations

import re
from typing import Literal

UILang = Literal["en", "ar"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

STRINGS: dict[str, dict[UILang, str]] = {
    "subtitle": {
        "en": "Rewrites prompts from observed training failures and verifies gains on hidden holdout cases.",
        "ar": "يعيد صياغة الأوامر انطلاقاً من إخفاقات التدريب المرصودة ويتحقق من التحسن على اختبارات مخفية.",
    },
    "placeholder_text": {
        "en": "Paste a prompt to evaluate and improve — e.g. extract invoice fields as strict JSON.",
        "ar": "الصق أمراً لتقييمه وتحسينه — مثل استخراج حقول الفاتورة بصيغة JSON صارمة.",
    },
    "placeholder_image": {
        "en": "Describe an image idea — e.g. a quiet reading room in late afternoon light.",
        "ar": "صف فكرة صورة — مثل غرفة قراءة هادئة في ضوء آخر النهار.",
    },
    "placeholder_video": {
        "en": "Describe a short scene — e.g. espresso pouring slowly into a warm ceramic cup.",
        "ar": "صف مشهداً قصيراً — مثل صب القهوة ببطء في فنجان خزفي دافئ.",
    },
    "placeholder_code": {
        "en": "Describe a Python function — e.g. write merge_intervals that merges overlapping ranges.",
        "ar": "صف دالة بايثون — مثل كتابة دالة تدمج الفترات المتداخلة.",
    },
    "presets_label": {
        "en": "Demo presets",
        "ar": "أمثلة تجريبية",
    },
    "settings": {
        "en": "Settings",
        "ar": "الإعدادات",
    },
    "theme_label": {
        "en": "Appearance",
        "ar": "المظهر",
    },
    "empty_title": {
        "en": "Ready to evaluate",
        "ar": "جاهز للتقييم",
    },
    "empty_body": {
        "en": "Paste a prompt above or select one of the three presets, then run Optimize & Verify or Load cached run to inspect a stored session offline.",
        "ar": "الصق أمراً أعلاه أو اختر أحد الأمثلة الثلاثة، ثم اضغط تحسين أو تحميل جلسة محفوظة لمعاينة النتائج دون اتصال.",
    },
    "verdict_hidden": {
        "en": "Hidden-test score",
        "ar": "النتيجة على الاختبارات المخفية",
    },
    "verdict_tier1": {
        "en": "Prompt quality score (prompt only)",
        "ar": "جودة صياغة الأمر (النص فقط)",
    },
    "verdict_train_only": {
        "en": "Training-set score (holdout did not run)",
        "ar": "نتيجة مجموعة التدريب (لم تُجرَ الاختبارات المخفية)",
    },
    "cached_tag": {
        "en": "Cached run",
        "ar": "جلسة محفوظة",
    },
    "partial_tag": {
        "en": "Stopped early",
        "ar": "توقف مبكر",
    },
    "prompt_diff": {
        "en": "Prompt diff",
        "ar": "الفروقات في الأمر",
    },
    "score_chart": {
        "en": "Score progression",
        "ar": "تطور النتيجة",
    },
    "details": {
        "en": "Details",
        "ar": "التفاصيل",
    },
    "timeline_heading": {
        "en": "Run timeline",
        "ar": "سير التنفيذ",
    },
}


def contains_arabic(text: str) -> bool:
    """Return True if text includes Arabic script characters."""
    return bool(_ARABIC_RE.search(text or ""))


def t(lang: UILang, key: str) -> str:
    """Lookup localized UI string with English fallback."""
    entry = STRINGS.get(key)
    if entry is None:
        return key
    return entry.get(lang, entry["en"])
