"""Editorial UI copy (English and Arabic) and RTL detection helpers."""

from __future__ import annotations

import re
from typing import Literal

UILang = Literal["en", "ar"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

STRINGS: dict[str, dict[UILang, str]] = {
    "page_title_optimize": {
        "en": "Optimize a prompt",
        "ar": "حسّن أمرك",
    },
    "page_title_history": {
        "en": "Prompt History",
        "ar": "سجل الأوامر",
    },
    "subtitle": {
        "en": "Paste a prompt. Prompalex tests it, rewrites it, and shows whether the new version really scores higher on cases it never saw.",
        "ar": "ألصق أمراً. يختبره Prompalex، ويعيد صياغته، ثم يبيّن إن كان الإصدار الجديد يحقق نتيجة أعلى على حالات لم يرها من قبل.",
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
        "en": "Nothing tested yet",
        "ar": "لم يُختبر أمر بعد",
    },
    "empty_body": {
        "en": "Paste your prompt above, pick a demo preset, or load a saved example to inspect a full run offline.",
        "ar": "ألصق أمرك أعلاه أو اختر مثالاً تجريبياً أو حمّل مثالاً محفوظاً لمعاينة جلسة كاملة دون اتصال.",
    },
    "ready_title": {
        "en": "Prompt ready to optimize",
        "ar": "الأمر جاهز للتحسين",
    },
    "ready_body": {
        "en": "Click Optimize & Verify to test your prompt against failing cases, rewrite it, and verify the gain on unseen holdout cases.",
        "ar": "اضغط تحسين وتحقق لاختبار الأمر على حالات الإخفاق، وإعادة صياغته، والتحقق من التحسن على حالات مخفية.",
    },
    "how_steps_title": {
        "en": "What happens after Optimize & Verify",
        "ar": "ماذا يحدث بعد الضغط على تحسين وتحقق",
    },
    "how_step_1_title": {
        "en": "1. Find weak spots",
        "ar": "١. كشف نقاط الضعف",
    },
    "how_step_1_body": {
        "en": "Generates targeted test cases, scores your current prompt, and lists exact criteria it misses.",
        "ar": "ينشئ حالات اختبار موجهة، ويقيّم أمرك الحالي، ويحدد المعايير التي يخفق فيها.",
    },
    "how_step_2_title": {
        "en": "2. Rewrite from evidence",
        "ar": "٢. إعادة الصياغة بالدليل",
    },
    "how_step_2_body": {
        "en": "Refines the prompt to fix observed failures and stops if scores regress or hit the target.",
        "ar": "ينقّح الأمر لمعالجة الإخفاقات المرصودة ويتوقف إذا تراجعت النتيجة أو بلغ الهدف.",
    },
    "how_step_3_title": {
        "en": "3. Verify on unseen cases",
        "ar": "٣. التحقق على حالات مخفية",
    },
    "how_step_3_body": {
        "en": "Tests baseline vs final prompt on a hidden holdout set it never saw during rewriting.",
        "ar": "يختبر الأمر الأساسي مقابل النهائي على مجموعة اختبار مخفية لم تُستخدم أثناء التحسين.",
    },
    "latest_run_heading": {
        "en": "Latest saved run",
        "ar": "أحدث جلسة محفوظة",
    },
    "open_latest_run": {
        "en": "Open latest run",
        "ar": "فتح أحدث جلسة",
    },
    "load_saved_example": {
        "en": "Load saved example",
        "ar": "تحميل مثال محفوظ",
    },
    "no_change_badge": {
        "en": "no change",
        "ar": "دون تغيير",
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
    "target_generator": {
        "en": "Target generator",
        "ar": "المنصة المستهدفة",
    },
    "generator_doc_disclaimer": {
        "en": "Formatting conventions can change and were not verified against each generator's current documentation.",
        "ar": "قواعد التنسيق قابلة للتغيير ولم يتم التحقق منها مقابل التوثيق الحالي لكل منصة.",
    },
    "assumptions_heading": {
        "en": "Assumptions",
        "ar": "الافتراضات",
    },
    "assumptions_hint": {
        "en": "Shows details from your request separately from defaults added by Prompalex. Edit any value and click Regenerate.",
        "ar": "يعرض ما ورد في طلبك بشكل منفصل عن التفاصيل التي أضافها Prompalex. عدّل أي قيمة ثم اضغط إعادة التوليد.",
    },
    "from_request": {
        "en": "From your request",
        "ar": "من طلبك",
    },
    "added_by_tool": {
        "en": "Added by Prompalex",
        "ar": "أضافه Prompalex",
    },
    "regenerate": {
        "en": "Regenerate",
        "ar": "إعادة التوليد",
    },
    "variants_heading": {
        "en": "Prompt variants",
        "ar": "صيغ الأمر",
    },
    "variants_unranked": {
        "en": "Minimal, Balanced, and Detailed all pass the same Tier 1 checks and are not ranked by output quality unless Tier 2 measured images.",
        "ar": "تجتاز الصيغ الثلاث نفس الفحوصات المبدئية دون ترتيب لجودة المخرجات ما لم يقس المستوى الثاني صوراً فعلية.",
    },
    "structured_heading": {
        "en": "Structured Prompt Output",
        "ar": "المخرجات المهيكلة",
    },
    "settings_caveat": {
        "en": "Some generators ignore negative prompts or aspect ratio written in the text; use the generator's own settings when available.",
        "ar": "تتجاهل بعض المنصات أوامر الاستبعاد أو نسبة الأبعاد داخل النص؛ استخدم إعدادات المنصة نفسها عند توفرها.",
    },
    "tier1_checks_heading": {
        "en": "Tier 1 Prompt Checks",
        "ar": "فحوصات الأمر المبدئية",
    },
    "honesty_unverified": {
        "en": "Prompt quality checked. Output quality NOT verified",
        "ar": "تم فحص جودة الأمر. جودة المخرجات غير متحقق منها",
    },
    "nav_optimize": {
        "en": "Optimize",
        "ar": "تحسين",
    },
    "nav_history": {
        "en": "History",
        "ar": "السجل",
    },
    "agent_report": {
        "en": "Agent report",
        "ar": "تقرير الوكلاء",
    },
    "role_activity_heading": {
        "en": "4-Agent Role Activity",
        "ar": "نشاط الأدوار الأربعة",
    },
    "explain_heading": {
        "en": "Explain this result",
        "ar": "شرح هذه النتيجة",
    },
    "explain_btn": {
        "en": "Explain this result",
        "ar": "اشرح هذه النتيجة",
    },
    "ask_heading": {
        "en": "Ask about this run",
        "ar": "اسأل عن هذه الجلسة",
    },
    "ask_placeholder": {
        "en": "Ask about scores, failing criteria, changes, models, or stop reason...",
        "ar": "اسأل عن النتائج أو أسباب الإخفاق أو التغييرات أو النماذج...",
    },
    "ask_btn": {
        "en": "Ask",
        "ar": "اسأل",
    },
    "history_heading": {
        "en": "Prompt History",
        "ar": "سجل الأوامر",
    },
    "history_search": {
        "en": "Search runs",
        "ar": "ابحث في السجل",
    },
    "history_search_placeholder": {
        "en": "Search by title, prompt text, mode, or model...",
        "ar": "ابحث بالعنوان أو نص الأمر أو الوضع أو النموذج...",
    },
    "history_empty": {
        "en": "No saved runs yet. Real optimization runs appear here automatically.",
        "ar": "لا توجد جلسات محفوظة بعد. ستظهر الجلسات الفعلية هنا تلقائياً.",
    },
    "cached_demo_badge": {
        "en": "Cached demo",
        "ar": "مثال مخبّأ",
    },
    "bookmark_demo_btn": {
        "en": "Bookmark demo to History",
        "ar": "حفظ المثال في السجل",
    },
    "versions_heading": {
        "en": "Versions",
        "ar": "الإصدارات",
    },
    "compare_runs_heading": {
        "en": "Compare two runs",
        "ar": "مقارنة جلستين",
    },
    "delete_all": {
        "en": "Delete all history",
        "ar": "حذف كل السجل",
    },
    "restore_version": {
        "en": "Restore as starting prompt",
        "ar": "استعادة كنقطة بداية",
    },
    "new_run": {
        "en": "New run",
        "ar": "تشغيل جديد",
    },
    "view_all": {
        "en": "View all",
        "ar": "عرض الكل",
    },
    "recent_runs": {
        "en": "Recent runs",
        "ar": "أحدث الجلسات",
    },
    "jump_to": {
        "en": "Jump to",
        "ar": "الانتقال إلى",
    },
    "jump_prompt": {
        "en": "Prompt",
        "ar": "الأمر",
    },
    "jump_proof": {
        "en": "Proof",
        "ar": "المقارنة",
    },
    "jump_diff": {
        "en": "Diff",
        "ar": "الفروقات",
    },
    "jump_versions": {
        "en": "Versions",
        "ar": "الإصدارات",
    },
    "how_it_ran": {
        "en": "How it ran",
        "ar": "كيف تم التنفيذ",
    },
    "version_outputs_heading": {
        "en": "Version outputs side by side",
        "ar": "مقارنة مخرجات الإصدارين",
    },
    "edit_prompt_expander": {
        "en": "Edit prompt & run settings",
        "ar": "تعديل الأمر وإعدادات التشغيل",
    },
    "honesty_heading": {
        "en": "Verification notice",
        "ar": "ملاحظة التحقق",
    },
    "run_summary_heading": {
        "en": "Run summary",
        "ar": "ملخص الجلسة",
    },
    "mode_label": {
        "en": "Mode",
        "ar": "الوضع",
    },
    "models_label": {
        "en": "Models",
        "ar": "النماذج",
    },
    "tokens_label": {
        "en": "Tokens",
        "ar": "التوكنز",
    },
    "time_label": {
        "en": "Time",
        "ar": "الوقت",
    },
    "original_prompt_heading": {
        "en": "Original Prompt (Baseline)",
        "ar": "الأمر الأصلي (الأساس)",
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
