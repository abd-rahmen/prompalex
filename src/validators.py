"""Deterministic Python validators and structural enforcement helpers."""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import AppConfig
from src.schemas import (
    AnalyzerPayload,
    DeterministicCheckResult,
    DeterministicConstraints,
    MediaAnalysisPayload,
    MediaDeterministicResult,
    MediaMode,
)


def evaluate_deterministic(
    output_text: str,
    constraints: DeterministicConstraints,
    deterministic_weight: float = 40.0,
) -> DeterministicCheckResult:
    """Evaluate deterministic Python checks on an executor output.

    Produces a normalized score in [0, deterministic_weight].
    """
    stripped = output_text.strip()
    words = stripped.split() if stripped else []
    word_count = len(words)

    if not stripped:
        return DeterministicCheckResult(
            passed_json=not (constraints.require_json or bool(constraints.required_keys)),
            passed_keys=not bool(constraints.required_keys),
            passed_length=constraints.max_words is None,
            passed_forbidden=True,
            word_count=0,
            missing_keys=list(constraints.required_keys),
            matched_forbidden=[],
            failed_checks=["Output is empty"],
            score=0.0,
        )

    active_results: list[bool] = []
    failed_checks: list[str] = []

    needs_json = constraints.require_json or bool(constraints.required_keys)
    passed_json = True
    parsed_obj: Any = None
    if needs_json:
        try:
            parsed_obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            passed_json = False
            failed_checks.append(f"Invalid JSON: {exc.msg}")
        active_results.append(passed_json)

    passed_keys = True
    missing_keys: list[str] = []
    if constraints.required_keys:
        if not passed_json or not isinstance(parsed_obj, dict):
            passed_keys = False
            missing_keys = list(constraints.required_keys)
            failed_checks.append(
                "Required JSON keys missing (output is not a valid JSON object): "
                + ", ".join(missing_keys)
            )
        else:
            missing_keys = [key for key in constraints.required_keys if key not in parsed_obj]
            if missing_keys:
                passed_keys = False
                failed_checks.append("Missing required keys: " + ", ".join(missing_keys))
        active_results.append(passed_keys)

    passed_length = True
    if constraints.max_words is not None:
        if word_count > constraints.max_words:
            passed_length = False
            failed_checks.append(
                f"Word count {word_count} exceeds max_words={constraints.max_words}"
            )
        active_results.append(passed_length)

    passed_forbidden = True
    matched_forbidden: list[str] = []
    if constraints.forbidden_substrings:
        lower_output = stripped.lower()
        matched_forbidden = [
            sub for sub in constraints.forbidden_substrings if sub and sub.lower() in lower_output
        ]
        if matched_forbidden:
            passed_forbidden = False
            failed_checks.append("Contains forbidden substrings: " + ", ".join(matched_forbidden))
        active_results.append(passed_forbidden)

    if not active_results:
        score = deterministic_weight
    else:
        ratio = sum(1 for item in active_results if item) / len(active_results)
        score = round(deterministic_weight * ratio, 2)

    return DeterministicCheckResult(
        passed_json=passed_json,
        passed_keys=passed_keys,
        passed_length=passed_length,
        passed_forbidden=passed_forbidden,
        word_count=word_count,
        missing_keys=missing_keys,
        matched_forbidden=matched_forbidden,
        failed_checks=failed_checks,
        score=score,
    )


def validate_analyzer_payload(payload: AnalyzerPayload, config: AppConfig) -> list[str]:
    """Enforce exact counts, split categories, and length bounds on Analyzer output."""
    errors: list[str] = []

    if len(payload.rubric) != config.required_rubric_count:
        errors.append(
            f"rubric must have exactly {config.required_rubric_count} criteria, "
            f"got {len(payload.rubric)}"
        )

    rubric_ids = [item.id.strip() for item in payload.rubric]
    if len(set(rubric_ids)) != len(rubric_ids):
        errors.append("rubric criterion IDs must be unique")

    if len(payload.train_cases) != config.required_train_count:
        errors.append(
            f"train_cases must have exactly {config.required_train_count} items, "
            f"got {len(payload.train_cases)}"
        )
    else:
        normal_train = sum(1 for c in payload.train_cases if c.category == "normal")
        adv_train = sum(1 for c in payload.train_cases if c.category == "adversarial")
        if (
            normal_train != config.required_train_normal
            or adv_train != config.required_train_adversarial
        ):
            errors.append(
                f"train_cases must have {config.required_train_normal} normal and "
                f"{config.required_train_adversarial} adversarial, got {normal_train} normal and {adv_train} adversarial"
            )
        wrong_split = [c.case_id for c in payload.train_cases if c.split != "train"]
        if wrong_split:
            errors.append(f"train_cases have invalid split on: {', '.join(wrong_split)}")

    if len(payload.holdout_cases) != config.required_holdout_count:
        errors.append(
            f"holdout_cases must have exactly {config.required_holdout_count} items, "
            f"got {len(payload.holdout_cases)}"
        )
    else:
        normal_holdout = sum(1 for c in payload.holdout_cases if c.category == "normal")
        adv_holdout = sum(1 for c in payload.holdout_cases if c.category == "adversarial")
        if (
            normal_holdout != config.required_holdout_normal
            or adv_holdout != config.required_holdout_adversarial
        ):
            errors.append(
                f"holdout_cases must have {config.required_holdout_normal} normal and "
                f"{config.required_holdout_adversarial} adversarial, got {normal_holdout} normal and {adv_holdout} adversarial"
            )
        wrong_split = [c.case_id for c in payload.holdout_cases if c.split != "holdout"]
        if wrong_split:
            errors.append(f"holdout_cases have invalid split on: {', '.join(wrong_split)}")

    all_cases = [*payload.train_cases, *payload.holdout_cases]
    case_ids = [c.case_id.strip() for c in all_cases]
    if len(set(case_ids)) != len(case_ids):
        errors.append("all train_cases and holdout_cases must have unique case_id values")

    for case in all_cases:
        char_len = len(case.input_text.strip())
        if char_len < config.min_case_input_chars or char_len > config.max_case_input_chars:
            errors.append(
                f"case '{case.case_id}' input_text length {char_len} outside "
                f"[{config.min_case_input_chars}, {config.max_case_input_chars}]"
            )

    train_inputs = {c.input_text.strip().lower() for c in payload.train_cases}
    holdout_inputs = {c.input_text.strip().lower() for c in payload.holdout_cases}
    if train_inputs & holdout_inputs:
        errors.append("holdout_cases must not duplicate train_cases inputs")

    return errors


MEDIA_CONTRADICTION_PAIRS: tuple[tuple[str, str], ...] = (
    ("daylight", "night"),
    ("sunny day", "midnight"),
    ("bright noon", "pitch dark"),
    ("photorealistic", "anime"),
    ("photorealistic", "cartoon"),
    ("photorealistic", "oil painting"),
    ("hyperrealistic", "watercolor"),
    ("3d render", "hand-drawn sketch"),
    ("minimalist", "cluttered"),
    ("empty", "crowded"),
    ("monochrome", "vibrant colors"),
    ("black and white", "colorful"),
    ("static camera", "fast tracking shot"),
    ("locked-off tripod", "handheld whip pan"),
    ("silent", "loud dialogue"),
)

DEFAULT_MEDIA_FORBIDDEN_WORDS: tuple[str, ...] = (
    "as an ai",
    "placeholder",
    "todo",
    "tbd",
    "lorem ipsum",
)

_ASPECT_RATIO_RE = re.compile(r"\b\d{1,2}\s*:\s*\d{1,2}\b")
_DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE)
_SHOT_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:shot\s*\d+|[-*•]?\s*\d+[.)])", re.IGNORECASE)


def _split_positive_body(prompt_text: str) -> str:
    """Exclude negative/avoid section so excluded elements don't trigger contradiction checks."""
    match = re.search(
        r"(?:^|\n)\s*(?:negative(?:\s+elements?)?|avoid)\s*:",
        prompt_text,
        re.IGNORECASE,
    )
    if match:
        return prompt_text[: match.start()]
    return prompt_text


def detect_prompt_contradictions(prompt_text: str) -> list[str]:
    """Detect mutually exclusive concepts in the positive body of a media prompt."""
    positive_body = _split_positive_body(prompt_text).lower()
    found: list[str] = []
    for term_a, term_b in MEDIA_CONTRADICTION_PAIRS:
        has_a = bool(re.search(rf"\b{re.escape(term_a)}\b", positive_body))
        has_b = bool(re.search(rf"\b{re.escape(term_b)}\b", positive_body))
        if has_a and has_b:
            found.append(f"'{term_a}' conflicts with '{term_b}'")
    return found


def evaluate_media_deterministic(
    prompt_text: str,
    analysis: MediaAnalysisPayload,
    mode: MediaMode,
    config: AppConfig,
) -> MediaDeterministicResult:
    """Score a media prompt deterministically across 5 structural/consistency checks (0 to 40)."""
    stripped = prompt_text.strip()
    words = stripped.split() if stripped else []
    word_count = len(words)

    if not stripped:
        return MediaDeterministicResult(
            passed_required_elements=False,
            passed_no_contradictions=True,
            passed_length=False,
            passed_specs=False,
            passed_forbidden=True,
            word_count=0,
            missing_elements=["empty prompt"],
            failed_checks=["Prompt is empty"],
            score=0.0,
        )

    lower_full = stripped.lower()
    failed_checks: list[str] = []

    # 1. Required structural elements present
    required_labels = [
        ("subject", ("subject:",)),
        ("scene", ("scene:", "setting:")),
        ("style", ("style:",)),
        ("lighting", ("lighting:",)),
        ("camera", ("camera:", "camera/shot:", "shot:")),
        ("constraints", ("constraints:",)),
        ("negative", ("negative:", "negative elements:")),
    ]
    if mode == "video":
        required_labels.extend(
            [
                ("duration", ("duration:",)),
                ("camera movement", ("movement:", "camera movement:")),
                ("shot list", ("shot list:", "shots:")),
            ]
        )
    missing_elements: list[str] = []
    for elem_name, prefixes in required_labels:
        if not any(prefix in lower_full for prefix in prefixes):
            missing_elements.append(elem_name)

    passed_required_elements = len(missing_elements) == 0
    if not passed_required_elements:
        failed_checks.append("Missing required prompt sections: " + ", ".join(missing_elements))

    # 2. Contradictions in positive body
    contradictions = detect_prompt_contradictions(stripped)
    passed_no_contradictions = len(contradictions) == 0
    if not passed_no_contradictions:
        failed_checks.append("Contradictions detected: " + "; ".join(contradictions))

    # 3. Length bounds
    min_words = config.media_video_min_words if mode == "video" else config.media_min_words
    max_words = config.media_video_max_words if mode == "video" else config.media_image_max_words
    passed_length = min_words <= word_count <= max_words
    if not passed_length:
        failed_checks.append(f"Word count {word_count} outside [{min_words}, {max_words}]")

    # 4. Technical specs (aspect ratio for image; aspect ratio + duration + 3-5 shots for video)
    spec_errors: list[str] = []
    has_aspect = bool(_ASPECT_RATIO_RE.search(stripped)) or (
        analysis.aspect_ratio.lower() in lower_full
    )
    if not has_aspect:
        spec_errors.append("missing aspect ratio (e.g. 16:9)")
    if mode == "video":
        has_duration = bool(_DURATION_RE.search(stripped)) or (
            bool(analysis.duration) and analysis.duration.lower() in lower_full
        )
        if not has_duration:
            spec_errors.append("missing video duration (e.g. 8s)")
        shot_matches = _SHOT_MARKER_RE.findall(stripped)
        if not (config.media_video_min_shots <= len(shot_matches) <= config.media_video_max_shots):
            spec_errors.append(
                f"expected {config.media_video_min_shots}-{config.media_video_max_shots} "
                f"numbered shots, found {len(shot_matches)}"
            )
    passed_specs = len(spec_errors) == 0
    if not passed_specs:
        failed_checks.append("Missing technical specs: " + "; ".join(spec_errors))

    # 5. Forbidden words
    forbidden_pool = [*DEFAULT_MEDIA_FORBIDDEN_WORDS, *analysis.forbidden_words]
    matched_forbidden = [
        word for word in dict.fromkeys(forbidden_pool) if word and word.lower() in lower_full
    ]
    passed_forbidden = len(matched_forbidden) == 0
    if not passed_forbidden:
        failed_checks.append("Contains forbidden words: " + ", ".join(matched_forbidden))

    checks = [
        passed_required_elements,
        passed_no_contradictions,
        passed_length,
        passed_specs,
        passed_forbidden,
    ]
    score = round(config.deterministic_weight * (sum(1 for c in checks if c) / len(checks)), 2)

    return MediaDeterministicResult(
        passed_required_elements=passed_required_elements,
        passed_no_contradictions=passed_no_contradictions,
        passed_length=passed_length,
        passed_specs=passed_specs,
        passed_forbidden=passed_forbidden,
        word_count=word_count,
        missing_elements=missing_elements,
        contradictions=contradictions,
        matched_forbidden=matched_forbidden,
        failed_checks=failed_checks,
        score=score,
    )


def validate_media_analysis_payload(
    payload: MediaAnalysisPayload, mode: MediaMode, config: AppConfig
) -> list[str]:
    """Enforce rubric count and video shot-list count (3-5 shots) on MediaAnalyzer output."""
    errors: list[str] = []
    if len(payload.rubric) != config.required_rubric_count:
        errors.append(
            f"rubric must have exactly {config.required_rubric_count} criteria, "
            f"got {len(payload.rubric)}"
        )
    ids = [r.id.strip() for r in payload.rubric]
    if len(set(ids)) != len(ids):
        errors.append("rubric criterion IDs must be unique")

    if mode == "video":
        if not (payload.duration and payload.duration.strip()):
            errors.append("video mode requires a non-empty duration (e.g., '8s')")
        if not (payload.camera_movement and payload.camera_movement.strip()):
            errors.append("video mode requires a non-empty camera_movement")
        shot_count = len(payload.shot_list)
        if not (config.media_video_min_shots <= shot_count <= config.media_video_max_shots):
            errors.append(
                f"video mode requires {config.media_video_min_shots} to "
                f"{config.media_video_max_shots} shots in shot_list, got {shot_count}"
            )
    return errors
