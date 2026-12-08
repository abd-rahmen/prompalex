"""Local SQLite and session-only Prompt History storage with secret-pattern refusal."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from datetime import UTC, datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Protocol
import uuid

from pydantic import BaseModel, ConfigDict, Field

from src.config import AppConfig
from src.schemas import (
    CodeOptimizationResult,
    MediaOptimizationResult,
    OptimizationResult,
    RunMode,
)

AnyOptimizationResult = OptimizationResult | MediaOptimizationResult | CodeOptimizationResult

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Google API key pattern (AIza...)", re.compile(r"AIza[0-9A-Za-z_-]{4,}")),
    ("Groq API key pattern (gsk_...)", re.compile(r"gsk_[0-9A-Za-z_-]{4,}")),
    ("API key pattern (sk-...)", re.compile(r"(?:^|[\s\"'=:(\[,])(sk-[0-9A-Za-z_-]{6,})")),
    ("AWS access key pattern (AKIA...)", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "GitHub token pattern (ghp_... or github_pat_...)",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    (
        "API key assignment pattern",
        re.compile(
            r"""api_key\s*=\s*['"]?(?!test-|your_|dummy|placeholder)[0-9A-Za-z_-]{8,}['"]?""",
            re.IGNORECASE,
        ),
    ),
)

HISTORY_PRIVACY_NOTE_EN = (
    "Runs are stored only on this machine. Prompts may contain sensitive text, "
    "so avoid pasting secrets. You can delete everything at any time."
)
HISTORY_PRIVACY_NOTE_AR = (
    "تُحفظ الجلسات على هذا الجهاز فقط. قد تحتوي الأوامر على نصوص حساسة، "
    "لذا تجنب لصق أي مفاتيح أو أسرار. يمكنك حذف كل السجل في أي وقت."
)
SESSION_ONLY_NOTE_EN = "Public demo mode: history lives in your browser session only and disappears when the session ends."
SESSION_ONLY_NOTE_AR = "وضع العرض العام: يُحفظ السجل في جلستك الحالية فقط ويختفي عند إغلاق الجلسة."


class SecretDetectedInPromptError(ValueError):
    """Raised when a prompt looks like it contains an API key pattern and saving is refused."""


def detect_secret_pattern(text: str) -> str | None:
    """Return a description if text matches an API key prefix/literal, else None."""
    if not text:
        return None
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return label
    return None


def reject_secret_prompt(text: str) -> None:
    """Prevent credential-like prompts from being sent to a provider or persisted."""
    matched = detect_secret_pattern(text)
    if matched:
        raise SecretDetectedInPromptError(
            f"Refused to process prompt: matched {matched}. Remove credentials first."
        )


def default_title_from_prompt(raw_prompt: str, max_words: int = 8, max_chars: int = 64) -> str:
    """Build a short editable title from the first words of raw_prompt."""
    words = raw_prompt.strip().split()
    if not words:
        return "Untitled run"
    snippet = " ".join(words[:max_words])
    if len(words) > max_words:
        snippet += "..."
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3].rstrip() + "..."
    return snippet


def _strip_secret_fields(obj: Any) -> Any:
    """Recursively ensure no credential keys ever appear inside serialized history payloads."""
    if isinstance(obj, dict):
        return {
            k: _strip_secret_fields(v)
            for k, v in obj.items()
            if k.lower() not in {"groq_api_key", "gemini_api_key", "google_api_key", "api_key"}
        }
    if isinstance(obj, list):
        return [_strip_secret_fields(item) for item in obj]
    return obj


def _iter_string_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_string_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_string_values(item)


class HistoryVersion(BaseModel):
    """Single prompt version (v0, v1, ...) inside a stored optimization run."""

    model_config = ConfigDict(extra="ignore")

    version_label: str
    iteration: int
    prompt_text: str
    train_score: float
    holdout_score: float | None = None
    kept_prompt: bool
    targeted_failure: str = ""
    changes_made: list[str] = Field(default_factory=list)
    tokens_used: int = 0
    step_latency_ms: float = 0.0
    models_used: dict[str, str] = Field(default_factory=dict)
    outputs_summary: list[dict[str, Any]] = Field(default_factory=list)


class HistoryRunRecord(BaseModel):
    """Complete stored optimization history entry."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    timestamp: str
    mode: RunMode
    title: str
    is_cached_demo: bool = False
    raw_prompt: str
    final_prompt: str
    baseline_score: float
    final_score: float
    baseline_holdout_score: float | None = None
    final_holdout_score: float | None = None
    stop_reason: str
    models_used: dict[str, list[str]] = Field(default_factory=dict)
    total_tokens: int = 0
    wall_time_s: float = 0.0
    versions: list[HistoryVersion] = Field(default_factory=list)
    result_payload: dict[str, Any] = Field(default_factory=dict)


class HistoryExportBundle(BaseModel):
    """Portable JSON export envelope supporting single-run or multi-run history exchange."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = "1.0.0"
    exported_at: str
    runs: list[HistoryRunRecord] = Field(default_factory=list)


def extract_versions(result: AnyOptimizationResult) -> list[HistoryVersion]:
    """Build ordered v0..vN HistoryVersion records directly from any OptimizationResult variant."""
    return _extract_versions_and_scores(result)[7]


def _extract_versions_and_scores(
    result: AnyOptimizationResult,
) -> tuple[
    RunMode,
    str,
    str,
    float,
    float,
    float | None,
    float | None,
    list[HistoryVersion],
]:
    if isinstance(result, OptimizationResult):
        mode: RunMode = "text"
        raw_prompt = result.raw_prompt
        final_prompt = result.best_prompt
        base_hold: float | None = result.holdout_report.baseline_holdout_score
        best_hold: float | None = result.holdout_report.best_holdout_score
        base_score = base_hold
        final_score = best_hold
        best_kept_iter = next(
            (it.iteration for it in reversed(result.iterations) if it.kept_prompt),
            0,
        )
        versions: list[HistoryVersion] = []
        for rec in result.iterations:
            hold_val: float | None = None
            if rec.iteration == 0:
                hold_val = base_hold
            elif rec.iteration == best_kept_iter:
                hold_val = best_hold
            outputs_summary = [
                {
                    "case_id": ev.case_id,
                    "split": ev.split,
                    "category": ev.category,
                    "input_text": ev.input_text,
                    "output_text": ev.output_text,
                    "total_score": ev.total_score,
                    "failed_checks": list(ev.deterministic.failed_checks),
                }
                for ev in rec.case_evaluations
            ]
            versions.append(
                HistoryVersion(
                    version_label=f"v{rec.iteration}",
                    iteration=rec.iteration,
                    prompt_text=rec.prompt_text,
                    train_score=rec.train_score,
                    holdout_score=hold_val,
                    kept_prompt=rec.kept_prompt,
                    targeted_failure=rec.targeted_failure,
                    changes_made=list(rec.changes_made),
                    tokens_used=rec.tokens_used,
                    step_latency_ms=rec.step_latency_ms,
                    models_used=dict(rec.models_used),
                    outputs_summary=outputs_summary,
                )
            )
        return (
            mode,
            raw_prompt,
            final_prompt,
            base_score,
            final_score,
            base_hold,
            best_hold,
            versions,
        )

    if isinstance(result, MediaOptimizationResult):
        mode = result.mode
        raw_prompt = result.raw_idea
        final_prompt = (
            result.structured_prompt.main_prompt
            if result.structured_prompt is not None
            else result.best_prompt
        )
        base_score = result.baseline_score
        final_score = result.best_score
        versions = []
        for rec in result.iterations:
            det = rec.evaluation.deterministic
            versions.append(
                HistoryVersion(
                    version_label=f"v{rec.iteration}",
                    iteration=rec.iteration,
                    prompt_text=rec.prompt_text,
                    train_score=rec.score,
                    holdout_score=None,
                    kept_prompt=rec.kept_prompt,
                    targeted_failure=rec.targeted_failure,
                    changes_made=list(rec.changes_made),
                    tokens_used=rec.tokens_used,
                    step_latency_ms=rec.step_latency_ms,
                    models_used=dict(rec.models_used),
                    outputs_summary=[
                        {
                            "case_id": "prompt_tier1",
                            "split": "tier1",
                            "category": mode,
                            "input_text": raw_prompt,
                            "output_text": rec.prompt_text,
                            "total_score": rec.score,
                            "failed_checks": list(det.failed_checks),
                        }
                    ],
                )
            )
        return mode, raw_prompt, final_prompt, base_score, final_score, None, None, versions

    # CodeOptimizationResult
    mode = "code"
    raw_prompt = result.raw_request
    final_prompt = result.best_prompt
    hr = result.holdout_report
    base_hold = hr.baseline_holdout_score if hr is not None else None
    best_hold = hr.best_holdout_score if hr is not None else None
    base_score = base_hold if base_hold is not None else result.baseline_train_score
    final_score = best_hold if best_hold is not None else result.best_train_score
    best_kept_iter = next(
        (it.iteration for it in reversed(result.iterations) if it.kept_prompt),
        0,
    )
    versions = []
    for rec in result.iterations:
        hold_val = None
        if rec.iteration == 0:
            hold_val = base_hold
        elif rec.iteration == best_kept_iter:
            hold_val = best_hold
        outputs_summary = [
            {
                "case_id": f"run_{r.run_index}",
                "split": "train",
                "category": "code",
                "input_text": result.analysis.spec.signature,
                "output_text": r.extracted_code,
                "total_score": r.total_score,
                "failed_checks": [
                    f"{cr.case_id}: {cr.error or 'wrong result'}"
                    for cr in r.case_results
                    if not cr.passed
                ],
            }
            for r in rec.evaluation.runs
        ]
        versions.append(
            HistoryVersion(
                version_label=f"v{rec.iteration}",
                iteration=rec.iteration,
                prompt_text=rec.prompt_text,
                train_score=rec.train_score,
                holdout_score=hold_val,
                kept_prompt=rec.kept_prompt,
                targeted_failure=rec.targeted_failure,
                changes_made=list(rec.changes_made),
                tokens_used=rec.tokens_used,
                step_latency_ms=rec.step_latency_ms,
                models_used=dict(rec.models_used),
                outputs_summary=outputs_summary,
            )
        )
    return mode, raw_prompt, final_prompt, base_score, final_score, base_hold, best_hold, versions


def build_history_record(
    result: AnyOptimizationResult,
    *,
    title: str | None = None,
    is_cached_demo: bool = False,
    timestamp: str | None = None,
) -> HistoryRunRecord:
    """Convert any optimization result to a validated HistoryRunRecord after secret checks."""
    mode, raw_p, final_p, b_score, f_score, b_hold, f_hold, versions = _extract_versions_and_scores(
        result
    )
    texts_to_scan = [raw_p, final_p, *(v.prompt_text for v in versions)]
    for txt in texts_to_scan:
        matched = detect_secret_pattern(txt)
        if matched:
            raise SecretDetectedInPromptError(
                f"Refused to save run to history: prompt matched {matched}. Remove credentials first."
            )

    clean_payload = _strip_secret_fields(result.model_dump(mode="json"))
    for txt in _iter_string_values(clean_payload):
        matched = detect_secret_pattern(txt)
        if matched:
            raise SecretDetectedInPromptError(
                f"Refused to save run to history: result content matched {matched}."
            )
    # Re-ensure run_id stays distinct if saved multiple times for different runs
    return HistoryRunRecord(
        run_id=result.run_id,
        timestamp=timestamp or datetime.now(UTC).isoformat(),
        mode=mode,
        title=(title.strip() if title and title.strip() else default_title_from_prompt(raw_p)),
        is_cached_demo=is_cached_demo,
        raw_prompt=raw_p,
        final_prompt=final_p,
        baseline_score=b_score,
        final_score=f_score,
        baseline_holdout_score=b_hold,
        final_holdout_score=f_hold,
        stop_reason=result.stop_reason,
        models_used=dict(result.models_used),
        total_tokens=result.total_tokens,
        wall_time_s=result.wall_time_s,
        versions=versions,
        result_payload=clean_payload,
    )


def deserialize_result_from_record(record: HistoryRunRecord) -> AnyOptimizationResult:
    """Reconstruct the full typed OptimizationResult/Media/Code model from stored JSON."""
    payload = record.result_payload
    if record.mode == "text":
        return OptimizationResult.model_validate(payload)
    if record.mode in ("image", "video"):
        return MediaOptimizationResult.model_validate(payload)
    return CodeOptimizationResult.model_validate(payload)


def _validate_record_secrets(record: HistoryRunRecord) -> None:
    for txt in _iter_string_values(record.model_dump(mode="json")):
        matched = detect_secret_pattern(txt)
        if matched:
            raise SecretDetectedInPromptError(
                f"Refused to store/import history entry '{record.run_id}': matched {matched}."
            )


class HistoryStore(Protocol):
    """Common interface implemented by SQLiteHistoryStore and SessionHistoryStore."""

    is_session_only: bool

    def save_result(
        self,
        result: AnyOptimizationResult,
        *,
        title: str | None = None,
        is_cached_demo: bool = False,
    ) -> HistoryRunRecord: ...

    def list_runs(
        self,
        *,
        query: str = "",
        mode: RunMode | None = None,
        include_cached_demo: bool = True,
        limit: int | None = None,
    ) -> list[HistoryRunRecord]: ...

    def get_run(self, run_id: str) -> HistoryRunRecord | None: ...

    def rename_run(self, run_id: str, new_title: str) -> bool: ...

    def delete_run(self, run_id: str) -> bool: ...

    def delete_all(self) -> int: ...

    def export_run_json(self, run_id: str) -> str: ...

    def export_all_json(self) -> str: ...

    def import_json(self, raw_json: str) -> list[HistoryRunRecord]: ...


def _matches_filter(
    rec: HistoryRunRecord,
    *,
    query: str,
    mode: RunMode | None,
    include_cached_demo: bool,
) -> bool:
    if not include_cached_demo and rec.is_cached_demo:
        return False
    if mode is not None and rec.mode != mode:
        return False
    q = query.strip().lower()
    if not q:
        return True
    haystack = " ".join(
        [
            rec.title,
            rec.mode,
            rec.raw_prompt,
            rec.final_prompt,
            rec.stop_reason,
            *(m for mods in rec.models_used.values() for m in mods),
        ]
    ).lower()
    return q in haystack


def _parse_import_records(raw_json: str) -> list[HistoryRunRecord]:
    data = json.loads(raw_json)
    records: list[HistoryRunRecord] = []
    if isinstance(data, dict) and isinstance(data.get("runs"), list):
        bundle = HistoryExportBundle.model_validate(data)
        records = list(bundle.runs)
    elif isinstance(data, dict) and "run_id" in data and "result_payload" in data:
        records = [HistoryRunRecord.model_validate(data)]
    elif isinstance(data, list):
        records = [HistoryRunRecord.model_validate(item) for item in data]
    else:
        raise ValueError("Unrecognized history JSON format.")

    for rec in records:
        _validate_record_secrets(rec)
    return records


class SQLiteHistoryStore:
    """Persistent local SQLite storage under git-ignored history/."""

    is_session_only = False

    def __init__(self, history_dir: Path, db_filename: str = "prompalex_history.db") -> None:
        self.history_dir = history_dir
        self.db_path = history_dir / db_filename
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    title TEXT NOT NULL,
                    is_cached_demo INTEGER NOT NULL DEFAULT 0,
                    raw_prompt TEXT NOT NULL,
                    final_prompt TEXT NOT NULL,
                    baseline_score REAL NOT NULL,
                    final_score REAL NOT NULL,
                    baseline_holdout_score REAL,
                    final_holdout_score REAL,
                    stop_reason TEXT NOT NULL,
                    models_json TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    wall_time_s REAL NOT NULL,
                    versions_json TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _upsert_record(self, rec: HistoryRunRecord) -> None:
        _validate_record_secrets(rec)
        versions_json = json.dumps(
            [v.model_dump(mode="json") for v in rec.versions],
            ensure_ascii=False,
        )
        models_json = json.dumps(rec.models_used, ensure_ascii=False)
        result_json = json.dumps(_strip_secret_fields(rec.result_payload), ensure_ascii=False)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, timestamp, mode, title, is_cached_demo,
                    raw_prompt, final_prompt, baseline_score, final_score,
                    baseline_holdout_score, final_holdout_score, stop_reason,
                    models_json, total_tokens, wall_time_s, versions_json, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    timestamp=excluded.timestamp,
                    mode=excluded.mode,
                    title=excluded.title,
                    is_cached_demo=excluded.is_cached_demo,
                    raw_prompt=excluded.raw_prompt,
                    final_prompt=excluded.final_prompt,
                    baseline_score=excluded.baseline_score,
                    final_score=excluded.final_score,
                    baseline_holdout_score=excluded.baseline_holdout_score,
                    final_holdout_score=excluded.final_holdout_score,
                    stop_reason=excluded.stop_reason,
                    models_json=excluded.models_json,
                    total_tokens=excluded.total_tokens,
                    wall_time_s=excluded.wall_time_s,
                    versions_json=excluded.versions_json,
                    result_json=excluded.result_json
                """,
                (
                    rec.run_id,
                    rec.timestamp,
                    rec.mode,
                    rec.title,
                    1 if rec.is_cached_demo else 0,
                    rec.raw_prompt,
                    rec.final_prompt,
                    rec.baseline_score,
                    rec.final_score,
                    rec.baseline_holdout_score,
                    rec.final_holdout_score,
                    rec.stop_reason,
                    models_json,
                    rec.total_tokens,
                    rec.wall_time_s,
                    versions_json,
                    result_json,
                ),
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> HistoryRunRecord:
        return HistoryRunRecord(
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            mode=row["mode"],
            title=row["title"],
            is_cached_demo=bool(row["is_cached_demo"]),
            raw_prompt=row["raw_prompt"],
            final_prompt=row["final_prompt"],
            baseline_score=float(row["baseline_score"]),
            final_score=float(row["final_score"]),
            baseline_holdout_score=(
                None
                if row["baseline_holdout_score"] is None
                else float(row["baseline_holdout_score"])
            ),
            final_holdout_score=(
                None if row["final_holdout_score"] is None else float(row["final_holdout_score"])
            ),
            stop_reason=row["stop_reason"],
            models_used=json.loads(row["models_json"]),
            total_tokens=int(row["total_tokens"]),
            wall_time_s=float(row["wall_time_s"]),
            versions=[HistoryVersion.model_validate(v) for v in json.loads(row["versions_json"])],
            result_payload=json.loads(row["result_json"]),
        )

    def save_result(
        self,
        result: AnyOptimizationResult,
        *,
        title: str | None = None,
        is_cached_demo: bool = False,
    ) -> HistoryRunRecord:
        rec = build_history_record(result, title=title, is_cached_demo=is_cached_demo)
        # Ensure repeat cached-demo saves use distinct IDs rather than overwriting real runs
        if self.get_run(rec.run_id) is not None:
            rec = rec.model_copy(update={"run_id": f"{rec.run_id}_{uuid.uuid4().hex[:6]}"})
        self._upsert_record(rec)
        return rec

    def list_runs(
        self,
        *,
        query: str = "",
        mode: RunMode | None = None,
        include_cached_demo: bool = True,
        limit: int | None = None,
    ) -> list[HistoryRunRecord]:
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        clauses: list[str] = []
        params: list[Any] = []
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if not include_cached_demo:
            clauses.append("is_cached_demo = 0")
        if query.strip():
            clauses.append(
                "instr(lower(title || ' ' || mode || ' ' || raw_prompt || ' ' || "
                "final_prompt || ' ' || stop_reason || ' ' || models_json), lower(?)) > 0"
            )
            params.append(query.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(limit)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM runs {where_sql} ORDER BY timestamp DESC{limit_sql}",
                params,
            ).fetchall()
        records = [self._row_to_record(row) for row in rows]
        return records

    def get_run(self, run_id: str) -> HistoryRunRecord | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def rename_run(self, run_id: str, new_title: str) -> bool:
        cleaned = new_title.strip()
        if not cleaned:
            return False
        matched = detect_secret_pattern(cleaned)
        if matched:
            raise SecretDetectedInPromptError(f"Refused title change: matched {matched}.")
        with self._connection() as conn:
            cur = conn.execute("UPDATE runs SET title = ? WHERE run_id = ?", (cleaned, run_id))
            conn.commit()
            return cur.rowcount > 0

    def delete_run(self, run_id: str) -> bool:
        with self._connection() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.commit()
            return cur.rowcount > 0

    def delete_all(self) -> int:
        with self._connection() as conn:
            cur = conn.execute("DELETE FROM runs")
            conn.commit()
            return cur.rowcount

    def export_run_json(self, run_id: str) -> str:
        rec = self.get_run(run_id)
        if rec is None:
            raise KeyError(f"History run not found: {run_id}")
        bundle = HistoryExportBundle(
            exported_at=datetime.now(UTC).isoformat(),
            runs=[rec],
        )
        return bundle.model_dump_json(indent=2)

    def export_all_json(self) -> str:
        runs = self.list_runs()
        bundle = HistoryExportBundle(
            exported_at=datetime.now(UTC).isoformat(),
            runs=runs,
        )
        return bundle.model_dump_json(indent=2)

    def import_json(self, raw_json: str) -> list[HistoryRunRecord]:
        records = _parse_import_records(raw_json)
        imported: list[HistoryRunRecord] = []
        for rec in records:
            self._upsert_record(rec)
            imported.append(rec)
        return imported


class SessionHistoryStore:
    """In-memory session-only History store for public deployed demo mode."""

    is_session_only = True

    def __init__(self, backing_state: MutableMapping[str, Any] | None = None) -> None:
        self._state: MutableMapping[str, Any] = backing_state if backing_state is not None else {}
        if "session_history_runs" not in self._state:
            self._state["session_history_runs"] = []

    def _records(self) -> list[HistoryRunRecord]:
        raw_list = self._state.get("session_history_runs", [])
        return [
            item if isinstance(item, HistoryRunRecord) else HistoryRunRecord.model_validate(item)
            for item in raw_list
        ]

    def _write_records(self, records: list[HistoryRunRecord]) -> None:
        self._state["session_history_runs"] = [r.model_dump(mode="json") for r in records]

    def save_result(
        self,
        result: AnyOptimizationResult,
        *,
        title: str | None = None,
        is_cached_demo: bool = False,
    ) -> HistoryRunRecord:
        rec = build_history_record(result, title=title, is_cached_demo=is_cached_demo)
        records = self._records()
        existing_ids = {r.run_id for r in records}
        if rec.run_id in existing_ids:
            rec = rec.model_copy(update={"run_id": f"{rec.run_id}_{uuid.uuid4().hex[:6]}"})
        records.insert(0, rec)
        self._write_records(records)
        return rec

    def list_runs(
        self,
        *,
        query: str = "",
        mode: RunMode | None = None,
        include_cached_demo: bool = True,
        limit: int | None = None,
    ) -> list[HistoryRunRecord]:
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        records = sorted(self._records(), key=lambda r: r.timestamp, reverse=True)
        filtered = [
            r
            for r in records
            if _matches_filter(r, query=query, mode=mode, include_cached_demo=include_cached_demo)
        ]
        return filtered if limit is None else filtered[:limit]

    def get_run(self, run_id: str) -> HistoryRunRecord | None:
        return next((r for r in self._records() if r.run_id == run_id), None)

    def rename_run(self, run_id: str, new_title: str) -> bool:
        cleaned = new_title.strip()
        if not cleaned:
            return False
        matched = detect_secret_pattern(cleaned)
        if matched:
            raise SecretDetectedInPromptError(f"Refused title change: matched {matched}.")
        records = self._records()
        updated = False
        for idx, rec in enumerate(records):
            if rec.run_id == run_id:
                records[idx] = rec.model_copy(update={"title": cleaned})
                updated = True
                break
        if updated:
            self._write_records(records)
        return updated

    def delete_run(self, run_id: str) -> bool:
        records = self._records()
        kept = [r for r in records if r.run_id != run_id]
        if len(kept) == len(records):
            return False
        self._write_records(kept)
        return True

    def delete_all(self) -> int:
        records = self._records()
        count = len(records)
        self._write_records([])
        return count

    def export_run_json(self, run_id: str) -> str:
        rec = self.get_run(run_id)
        if rec is None:
            raise KeyError(f"History run not found: {run_id}")
        bundle = HistoryExportBundle(
            exported_at=datetime.now(UTC).isoformat(),
            runs=[rec],
        )
        return bundle.model_dump_json(indent=2)

    def export_all_json(self) -> str:
        bundle = HistoryExportBundle(
            exported_at=datetime.now(UTC).isoformat(),
            runs=self.list_runs(),
        )
        return bundle.model_dump_json(indent=2)

    def import_json(self, raw_json: str) -> list[HistoryRunRecord]:
        incoming = _parse_import_records(raw_json)
        records = self._records()
        by_id = {r.run_id: r for r in records}
        for rec in incoming:
            by_id[rec.run_id] = rec
        merged = sorted(by_id.values(), key=lambda r: r.timestamp, reverse=True)
        self._write_records(merged)
        return incoming


def get_history_store(
    config: AppConfig,
    session_state: MutableMapping[str, Any] | None = None,
) -> SQLiteHistoryStore | SessionHistoryStore:
    """Return session-only store in public demo mode or local SQLite store otherwise."""
    if config.public_demo_mode:
        return SessionHistoryStore(session_state)
    return SQLiteHistoryStore(config.history_dir)
