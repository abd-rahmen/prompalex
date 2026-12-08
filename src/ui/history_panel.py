"""Prompt History view: search, open past runs, inspect/compare/restore versions, compare runs, and export/import."""

from __future__ import annotations

from html import escape
import logging

import streamlit as st

from src.config import MAX_IMPORT_UPLOAD_BYTES, AppConfig
from src.history import (
    HISTORY_PRIVACY_NOTE_AR,
    HISTORY_PRIVACY_NOTE_EN,
    SESSION_ONLY_NOTE_AR,
    SESSION_ONLY_NOTE_EN,
    HistoryRunRecord,
    HistoryStore,
    SecretDetectedInPromptError,
    deserialize_result_from_record,
)
from src.llm import LLMClient
from src.schemas import RunMode
from src.ui.header import ThemeChoice
from src.ui.i18n import UILang, t
from src.ui.result import render_prompt_diff, render_result

logger = logging.getLogger(__name__)


def _format_timestamp(ts: str) -> str:
    cleaned = ts.strip()
    if len(cleaned) >= 16 and "T" in cleaned:
        return cleaned[:16].replace("T", " ") + " UTC"
    return cleaned


def _score_summary_html(rec: HistoryRunRecord, lang: UILang) -> str:
    if rec.baseline_holdout_score is not None and rec.final_holdout_score is not None:
        delta = rec.final_holdout_score - rec.baseline_holdout_score
        label = "Hidden test" if lang == "en" else "اختبار مخفي"
        nums = f"{rec.baseline_holdout_score:.1f} -> {rec.final_holdout_score:.1f} ({delta:+.1f})"
        return f'{escape(label)}: <span dir="ltr">{escape(nums)}</span>'
    delta = rec.final_score - rec.baseline_score
    label = "Tier 1" if rec.mode in {"image", "video"} else ("Train" if lang == "en" else "التدريب")
    nums = f"{rec.baseline_score:.1f} -> {rec.final_score:.1f} ({delta:+.1f})"
    return f'{escape(label)}: <span dir="ltr">{escape(nums)}</span>'


def _render_compare_two_runs(
    runs: list[HistoryRunRecord],
    *,
    lang: UILang,
) -> None:
    st.html(f'<h2 class="pp-section-title">{escape(t(lang, "compare_runs_heading"))}</h2>')
    by_id = {r.run_id: r for r in runs}
    options = [r.run_id for r in runs]
    if st.session_state.get("hist_cmp_run_a") not in by_id:
        st.session_state["hist_cmp_run_a"] = options[0]
    if st.session_state.get("hist_cmp_run_b") not in by_id or (
        len(options) >= 2
        and st.session_state.get("hist_cmp_run_b") == st.session_state.get("hist_cmp_run_a")
        and st.session_state.pop("hist_cmp_reset_needed", False)
    ):
        st.session_state["hist_cmp_run_b"] = options[1] if len(options) >= 2 else options[0]
    lbl_map = {r.run_id: f"{r.title} · {r.mode} ({_format_timestamp(r.timestamp)})" for r in runs}
    col1, col2 = st.columns([1, 1])
    with col1:
        id_a = st.selectbox(
            "Run A" if lang == "en" else "الجلسة أ",
            options=options,
            format_func=lambda rid: lbl_map.get(rid, rid),
            key="hist_cmp_run_a",
        )
    with col2:
        id_b = st.selectbox(
            "Run B" if lang == "en" else "الجلسة ب",
            options=options,
            format_func=lambda rid: lbl_map.get(rid, rid),
            key="hist_cmp_run_b",
        )
    run_a = by_id[id_a]
    run_b = by_id[id_b]

    def _models_text(rec: HistoryRunRecord) -> str:
        parts = [f"{role}: {', '.join(mids)}" for role, mids in rec.models_used.items() if mids]
        return "\n".join(parts) if parts else "—"

    st.html(
        f'<div class="pp-compare-grid">'
        f'<div class="pp-compare-col">'
        f'<div class="pp-compare-head"><span dir="auto">{escape(run_a.title)}</span>'
        f"<span>{escape(run_a.mode)}</span></div>"
        f'<p class="pp-muted" dir="auto">{_score_summary_html(run_a, lang)} · '
        f'<span dir="ltr">{run_a.total_tokens:,} tok · {run_a.wall_time_s:.1f}s ({escape(run_a.stop_reason)})</span></p>'
        f'<pre class="pp-mono-box" dir="auto">{escape(run_a.final_prompt)}</pre>'
        f'<pre class="pp-mono-box">{escape(_models_text(run_a))}</pre>'
        f"</div>"
        f'<div class="pp-compare-col">'
        f'<div class="pp-compare-head"><span dir="auto">{escape(run_b.title)}</span>'
        f"<span>{escape(run_b.mode)}</span></div>"
        f'<p class="pp-muted" dir="auto">{_score_summary_html(run_b, lang)} · '
        f'<span dir="ltr">{run_b.total_tokens:,} tok · {run_b.wall_time_s:.1f}s ({escape(run_b.stop_reason)})</span></p>'
        f'<pre class="pp-mono-box" dir="auto">{escape(run_b.final_prompt)}</pre>'
        f'<pre class="pp-mono-box">{escape(_models_text(run_b))}</pre>'
        f"</div>"
        f"</div>"
    )
    render_prompt_diff(
        run_a.final_prompt,
        run_b.final_prompt,
        lang,
        heading="Final prompt diff (Run A vs Run B)" if lang == "en" else "مقارنة الصياغة النهائية",
    )


def _render_opened_run(
    rec: HistoryRunRecord,
    *,
    store: HistoryStore,
    config: AppConfig,
    lang: UILang,
    theme_choice: ThemeChoice,
    llm: LLMClient | None = None,
) -> None:
    top_l, top_m, top_r = st.columns([2, 1, 1])
    with top_l:
        if st.button(
            "Back to History list" if lang == "en" else "العودة لقائمة السجل",
            key=f"hist_back_{rec.run_id}",
            type="secondary",
        ):
            st.session_state.pop("opened_history_run_id", None)
            st.rerun()
    with top_m:
        st.download_button(
            "Export (.json)" if lang == "en" else "تصدير (.json)",
            data=lambda run_id=rec.run_id: store.export_run_json(run_id),
            file_name=f"prompalex_run_{rec.run_id}.json",
            mime="application/json",
            key=f"hist_open_dl_{rec.run_id}",
            use_container_width=True,
        )
    with top_r:
        if st.button(
            "Delete run" if lang == "en" else "حذف الجلسة",
            key=f"hist_open_del_{rec.run_id}",
            type="secondary",
            use_container_width=True,
        ):
            store.delete_run(rec.run_id)
            st.session_state["hist_cmp_reset_needed"] = True
            st.session_state["history_notice"] = (
                f"Deleted run '{rec.title}'." if lang == "en" else f"تم حذف الجلسة '{rec.title}'."
            )
            st.session_state.pop("opened_history_run_id", None)
            st.rerun()

    badge = (
        f'<span class="pp-history-badge pp-history-badge-demo">{escape(t(lang, "cached_demo_badge"))}</span>'
        if rec.is_cached_demo
        else ""
    )
    st.html(
        f'<div class="pp-history-row">'
        f'<div class="pp-history-head">'
        f'<span class="pp-history-title" dir="auto">{badge}'
        f'<span class="pp-history-badge">{escape(rec.mode.upper())}</span>'
        f"{escape(rec.title)}</span>"
        f'<span class="pp-history-meta" dir="ltr">{escape(_format_timestamp(rec.timestamp))}</span>'
        f"</div>"
        f"</div>"
    )

    try:
        typed_result = deserialize_result_from_record(rec)
    except Exception:  # noqa: BLE001
        logger.exception("Could not reconstruct saved history run %s", rec.run_id)
        st.error("Could not open this saved run. The history record may be invalid or incomplete.")
        return

    render_result(
        typed_result,
        loaded_from_cache=rec.is_cached_demo,
        lang=lang,
        theme=theme_choice,
        config=config,
        llm=llm,
        history_record=rec,
        include_details=True,
    )


def render_history_panel(
    *,
    store: HistoryStore,
    config: AppConfig,
    lang: UILang,
    theme_choice: ThemeChoice,
    llm: LLMClient | None = None,
) -> None:
    """Render the full Prompt History management view."""
    privacy_note = HISTORY_PRIVACY_NOTE_AR if lang == "ar" else HISTORY_PRIVACY_NOTE_EN
    st.caption(privacy_note)
    if store.is_session_only:
        st.info(SESSION_ONLY_NOTE_AR if lang == "ar" else SESSION_ONLY_NOTE_EN)

    opened_id = st.session_state.get("opened_history_run_id")
    if isinstance(opened_id, str) and opened_id:
        opened_rec = store.get_run(opened_id)
        if opened_rec is not None:
            _render_opened_run(
                opened_rec,
                store=store,
                config=config,
                lang=lang,
                theme_choice=theme_choice,
                llm=llm,
            )
            return
        st.session_state.pop("opened_history_run_id", None)

    st.html('<hr class="pp-divider" style="margin: 12px 0 16px 0;" />')

    notice = st.session_state.pop("history_notice", None)
    if isinstance(notice, str) and notice:
        st.info(notice)

    s_col, m_col = st.columns([3, 1], vertical_alignment="bottom")
    with s_col:
        query = st.text_input(
            t(lang, "history_search"),
            key="history_search_query",
            placeholder=t(lang, "history_search_placeholder"),
        )
    with m_col:
        mode_choice = st.selectbox(
            "Mode filter" if lang == "en" else "تصفية النوع",
            options=["All", "Text", "Image", "Video", "Code"],
            key="history_mode_filter",
        )
    mode_filter: RunMode | None = (
        None if mode_choice == "All" else mode_choice.lower()  # type: ignore[assignment]
    )

    runs = store.list_runs(query=query, mode=mode_filter, include_cached_demo=True, limit=200)
    all_runs = store.list_runs(include_cached_demo=True, limit=200)

    # Top History utilities: Export all, Import JSON, Delete all (inline confirmation)
    b1, b2, b3 = st.columns([1, 1, 1])
    with b1:
        st.download_button(
            "Export all (.json)" if lang == "en" else "تصدير الكل (.json)",
            data=store.export_all_json,
            file_name="prompalex_history_all.json",
            mime="application/json",
            disabled=not bool(all_runs),
            key="hist_export_all_btn",
            use_container_width=True,
        )
    with b2:
        if st.button(
            "Import (.json)" if lang == "en" else "استيراد (.json)",
            key="hist_toggle_import_btn",
            type="secondary",
            use_container_width=True,
        ):
            st.session_state["show_history_import"] = not bool(
                st.session_state.get("show_history_import", False)
            )
    with b3:
        if st.button(
            t(lang, "delete_all"),
            key="hist_delete_all_trigger",
            type="secondary",
            disabled=not bool(all_runs),
            use_container_width=True,
        ):
            st.session_state["confirm_delete_all_history"] = True

    if st.session_state.get("confirm_delete_all_history", False):
        st.warning(
            "Confirm: this permanently removes all saved runs from local history."
            if lang == "en"
            else "تأكيد: سيؤدي هذا إلى حذف جميع الجلسات المحفوظة نهائياً."
        )
        dc1, dc2 = st.columns([1, 1])
        with dc1:
            if st.button(
                "Confirm delete all" if lang == "en" else "تأكيد حذف الكل",
                key="hist_delete_all_confirm",
                type="primary",
                use_container_width=True,
            ):
                count = store.delete_all()
                st.session_state["confirm_delete_all_history"] = False
                st.session_state["history_notice"] = (
                    f"Deleted {count} saved run(s) from history."
                    if lang == "en"
                    else f"تم حذف جميع الجلسات المحفوظة ({count})."
                )
                st.session_state.pop("opened_history_run_id", None)
                st.rerun()
        with dc2:
            if st.button(
                "Cancel" if lang == "en" else "إلغاء",
                key="hist_delete_all_cancel",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state["confirm_delete_all_history"] = False
                st.rerun()

    if st.session_state.get("show_history_import", False):
        uploaded_hist = st.file_uploader(
            "Upload exported history .json" if lang == "en" else "ارفع ملف سجل .json",
            type=["json"],
            key="hist_import_uploader",
        )
        if uploaded_hist is not None and st.button(
            "Import uploaded history" if lang == "en" else "استيراد الملف المرفوع",
            key="hist_import_confirm_btn",
            type="secondary",
        ):
            if uploaded_hist.size > MAX_IMPORT_UPLOAD_BYTES:
                st.error(
                    f"History export exceeds the {MAX_IMPORT_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
                )
            else:
                try:
                    raw_json = uploaded_hist.read().decode("utf-8")
                    imported = store.import_json(raw_json)
                    st.session_state["show_history_import"] = False
                    st.success(f"Imported {len(imported)} run(s) into history.")
                    st.rerun()
                except SecretDetectedInPromptError as sec_err:
                    st.warning(str(sec_err))
                except Exception:  # noqa: BLE001
                    logger.exception("Could not import history JSON")
                    st.error(
                        "Could not import history JSON. Check that the file is a valid export."
                    )

    if not runs:
        empty_msg = (
            t(lang, "history_empty")
            if not query.strip()
            else (
                "No runs matched your search filter."
                if lang == "en"
                else "لم تطابق أي جلسة عبارة البحث."
            )
        )
        st.html(f'<div class="pp-empty-note" dir="auto">{escape(empty_msg)}</div>')
        return

    for rec in runs:
        badge = (
            f'<span class="pp-history-badge pp-history-badge-demo">{escape(t(lang, "cached_demo_badge"))}</span>'
            if rec.is_cached_demo
            else ""
        )
        st.html(
            f'<div class="pp-history-row">'
            f'<div class="pp-history-head">'
            f'<span class="pp-history-title" dir="auto">{badge}'
            f'<span class="pp-history-badge">{escape(rec.mode.upper())}</span>'
            f"{escape(rec.title)}</span>"
            f'<span class="pp-history-meta" dir="ltr">{escape(_format_timestamp(rec.timestamp))}</span>'
            f"</div>"
            f'<p class="pp-muted" dir="auto">{_score_summary_html(rec, lang)} · '
            f'<span dir="ltr">{len(rec.versions)}v · {rec.total_tokens:,} tok</span></p>'
            f"</div>"
        )
        a1, a2, a3, a4 = st.columns([1, 1, 1, 1])
        with a1:
            if st.button(
                "Open" if lang == "en" else "فتح",
                key=f"hist_open_{rec.run_id}",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state["opened_history_run_id"] = rec.run_id
                st.rerun()
        with a2:
            if st.button(
                "Rename" if lang == "en" else "إعادة تسمية",
                key=f"hist_rename_toggle_{rec.run_id}",
                type="secondary",
                use_container_width=True,
            ):
                active_edit = st.session_state.get("renaming_run_id")
                st.session_state["renaming_run_id"] = (
                    None if active_edit == rec.run_id else rec.run_id
                )
        with a3:
            st.download_button(
                "Export" if lang == "en" else "تصدير",
                data=lambda run_id=rec.run_id: store.export_run_json(run_id),
                file_name=f"prompalex_run_{rec.run_id}.json",
                mime="application/json",
                key=f"hist_dl_{rec.run_id}",
                use_container_width=True,
            )
        with a4:
            if st.button(
                "Delete" if lang == "en" else "حذف",
                key=f"hist_del_{rec.run_id}",
                type="secondary",
                use_container_width=True,
            ):
                store.delete_run(rec.run_id)
                st.session_state["hist_cmp_reset_needed"] = True
                st.session_state["history_notice"] = (
                    f"Deleted run '{rec.title}'."
                    if lang == "en"
                    else f"تم حذف الجلسة '{rec.title}'."
                )
                st.rerun()

        if st.session_state.get("renaming_run_id") == rec.run_id:
            rn1, rn2 = st.columns([3, 1], vertical_alignment="bottom")
            with rn1:
                new_title = st.text_input(
                    "Title" if lang == "en" else "العنوان",
                    value=rec.title,
                    key=f"hist_rename_input_{rec.run_id}",
                )
            with rn2:
                if st.button(
                    "Save title" if lang == "en" else "حفظ العنوان",
                    key=f"hist_rename_save_{rec.run_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    try:
                        store.rename_run(rec.run_id, new_title)
                    except SecretDetectedInPromptError as sec_err:
                        st.warning(str(sec_err))
                    else:
                        st.session_state["renaming_run_id"] = None
                        st.rerun()

    if len(all_runs) >= 2:
        _render_compare_two_runs(all_runs, lang=lang)
