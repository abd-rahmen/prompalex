"""Media formatting helpers: assumption grounding, target generator formatting, and 3-variant builder."""

from __future__ import annotations

import re

from src.config import AppConfig
from src.schemas import (
    GeneratorProfileId,
    MediaAnalysisPayload,
    MediaAnalysisResult,
    MediaAssumption,
    MediaMode,
    MediaOptimizationResult,
    MediaPromptVariant,
    MediaSettings,
    MediaStructuredPrompt,
    Tier2VerificationReport,
    VariantLevel,
)
from src.validators import evaluate_media_structured_checks

_STOPWORDS = {
    "a",
    "an",
    "the",
    "in",
    "on",
    "at",
    "by",
    "for",
    "to",
    "of",
    "with",
    "and",
    "or",
    "into",
    "from",
    "shot",
    "style",
    "في",
    "من",
    "على",
    "إلى",
    "عن",
    "مع",
    "و",
}

_CORE_SPEC_KEYS = (
    "subject",
    "action",
    "setting",
    "style",
    "lighting",
    "camera_shot",
    "mood",
    "aspect_ratio",
)
_VIDEO_SPEC_KEYS = ("duration", "camera_movement")


def _extract_meaningful_tokens(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in re.findall(r"[^\W_]{2,}", text, flags=re.UNICODE)
        if tok.lower() not in _STOPWORDS
    ]


def _is_grounded_in_raw(raw_idea: str, value: str) -> bool:
    """Return True only when every meaningful content token in value already appeared in raw_idea."""
    raw_lower = raw_idea.lower()
    val_clean = value.strip()
    if not val_clean:
        return False
    if val_clean.lower() in raw_lower:
        return True
    val_tokens = _extract_meaningful_tokens(val_clean)
    if not val_tokens:
        return False
    raw_tokens = set(_extract_meaningful_tokens(raw_idea))
    return all(tok in raw_tokens or tok in raw_lower for tok in val_tokens)


def reconcile_media_assumptions(
    raw_idea: str,
    analysis: MediaAnalysisPayload,
    mode: MediaMode,
) -> list[MediaAssumption]:
    """Ensure every item is tagged accurately as user-requested vs added by Prompalex.

    An item claiming source='user' without textual grounding in raw_idea is
    strictly reclassified as source='added' so enriched details are never shown
    as user-specified.
    """
    reconciled: list[MediaAssumption] = []
    seen_keys: set[str] = set()

    for item in analysis.assumptions:
        key_clean = item.key.strip()
        val_clean = item.value.strip()
        if not key_clean or not val_clean:
            continue
        source = item.source
        if source == "user" and not _is_grounded_in_raw(raw_idea, val_clean):
            source = "added"
        lower_k = key_clean.lower()
        if lower_k in seen_keys:
            continue
        seen_keys.add(lower_k)
        reconciled.append(MediaAssumption(key=key_clean, value=val_clean, source=source))

    # Guarantee user request summary is explicitly surfaced when no user item remained
    has_user_item = any(item.source == "user" for item in reconciled)
    if not has_user_item:
        req_tokens = _extract_meaningful_tokens(raw_idea)
        req_summary = ", ".join(dict.fromkeys(req_tokens)) if req_tokens else raw_idea.strip()
        if req_summary:
            reconciled.insert(
                0,
                MediaAssumption(key="request", value=req_summary, source="user"),
            )

    keys_to_check = list(_CORE_SPEC_KEYS)
    if mode == "video":
        keys_to_check.extend(_VIDEO_SPEC_KEYS)

    for field_name in keys_to_check:
        if field_name in seen_keys:
            continue
        raw_val = getattr(analysis, field_name, None)
        if not raw_val or not str(raw_val).strip():
            continue
        val_str = str(raw_val).strip()
        # Only mark as user if grounded in raw_idea AND not redundant with added enrichments
        if _is_grounded_in_raw(raw_idea, val_str):
            if field_name == "aspect_ratio" or not has_user_item:
                reconciled.append(MediaAssumption(key=field_name, value=val_str, source="user"))
                seen_keys.add(field_name)
        else:
            reconciled.append(MediaAssumption(key=field_name, value=val_str, source="added"))
            seen_keys.add(field_name)

    return reconciled


def apply_assumptions_to_analysis(
    analysis: MediaAnalysisResult,
    edited_assumptions: list[MediaAssumption],
) -> MediaAnalysisResult:
    """Return a copy of analysis updated with user-edited assumption values."""
    updates: dict[str, object] = {}
    core_set = set(_CORE_SPEC_KEYS) | set(_VIDEO_SPEC_KEYS)
    for item in edited_assumptions:
        clean_val = item.value.strip()
        if not clean_val:
            continue
        key_norm = item.key.strip().lower().replace(" ", "_")
        if key_norm in core_set:
            if key_norm in ("duration", "camera_movement") and analysis.mode != "video":
                continue
            updates[key_norm] = clean_val
    updates["assumptions"] = list(edited_assumptions)
    return analysis.model_copy(update=updates)


def _extract_negative_terms(
    best_prompt: str,
    analysis: MediaAnalysisPayload,
    positive_text_hint: str = "",
) -> str:
    """Gather excluded phrases into a clean comma-separated negative_prompt without 'no ' clutter."""
    terms: list[str] = []
    seen_lower: set[str] = set()
    pos_lower = positive_text_hint.lower()

    def _add(raw_token: str) -> None:
        cleaned = re.sub(
            r"^(?:no|avoid|without|exclude)\s+",
            "",
            raw_token.strip().rstrip("."),
            flags=re.IGNORECASE,
        ).strip()
        if not cleaned:
            return
        low = cleaned.lower()
        if low in seen_lower or len(low) < 2:
            return
        # Never put a positive subject/setting word into negative prompt
        if pos_lower and re.search(rf"\b{re.escape(low)}\b", pos_lower):
            return
        seen_lower.add(low)
        terms.append(cleaned)

    neg_match = re.search(
        r"(?:^|\n)\s*(?:negative(?:\s+(?:elements?|prompt))?|avoid)\s*:\s*(.+)",
        best_prompt,
        re.IGNORECASE | re.DOTALL,
    )
    if neg_match:
        for part in re.split(r"[,;\n]+", neg_match.group(1)):
            _add(part)

    # Pull any "no <thing>" clauses out of Constraints line
    const_match = re.search(r"(?:^|\n)\s*constraints\s*:\s*(.+)", best_prompt, re.IGNORECASE)
    if const_match:
        for m in re.finditer(r"\bno\s+([a-z0-9\-\s]{2,28})(?:[,;.]|$)", const_match.group(1), re.I):
            _add(m.group(1))

    for word in analysis.forbidden_words:
        _add(word)

    if not terms:
        for default_neg in ("blurry", "watermark", "text overlays"):
            _add(default_neg)
    return ", ".join(terms)


def _strip_negative_clauses(text: str) -> str:
    """Strip inline 'no X / without X' exclusions so negative directives stay out of main_prompt."""
    cleaned = re.sub(
        r",?\s*\bno\s+(?:people|person|humans?|text(?:\s+overlays?)?|watermarks?|logos?|words?|blur(?:ry)?|artifacts?|distortion|cartoon(?:\s+style)?|low\s+detail)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,.")


def _extra_assumption_modifiers(
    assumptions: list[MediaAssumption],
    known_positive_text: str,
    raw_idea: str = "",
) -> list[str]:
    """Collect edited or custom assumptions not already reflected in core prompt fields."""
    skip_keys = set(_CORE_SPEC_KEYS) | set(_VIDEO_SPEC_KEYS) | {"forbidden"}
    lower_pos = known_positive_text.lower()
    pos_tokens = set(_extract_meaningful_tokens(known_positive_text))
    raw_req_tokens = _extract_meaningful_tokens(raw_idea)
    default_req_summary = (
        ", ".join(dict.fromkeys(raw_req_tokens)) if raw_req_tokens else raw_idea.strip()
    )
    extras: list[str] = []
    for item in assumptions:
        k_norm = item.key.strip().lower().replace(" ", "_")
        val = item.value.strip()
        if not val or k_norm in skip_keys:
            continue
        if k_norm == "request" and default_req_summary and val == default_req_summary:
            continue
        if val.lower() in lower_pos:
            continue
        val_tokens = _extract_meaningful_tokens(val)
        if val_tokens and all(tok in pos_tokens for tok in val_tokens):
            continue
        extras.append(val)
    return extras


def _clean_shot_list_lines(
    analysis: MediaAnalysisPayload,
    *,
    level: VariantLevel,
    duration_override: str | None = None,
) -> list[str]:
    shots = list(analysis.shot_list)
    if not shots:
        dur = duration_override or analysis.duration or "8s"
        move = analysis.camera_movement or "slow dolly-in"
        shots_raw = [
            (
                "3s",
                f"{analysis.camera_shot} establishing {analysis.subject} in {analysis.setting}",
                move,
            ),
            (
                "3s",
                f"{analysis.subject} {analysis.action} under {analysis.lighting}",
                "smooth tracking shot",
            ),
            ("2s", f"Closer framing highlighting {analysis.mood} mood ({dur} total)", "subtle pan"),
        ]
        lines = []
        for idx, (s_dur, desc, cam_m) in enumerate(shots_raw, start=1):
            body = _strip_negative_clauses(desc)
            if level == "minimal":
                lines.append(f"Shot {idx} ({s_dur}, {cam_m}): {body}.")
            elif level == "balanced":
                lines.append(f"Shot {idx} ({s_dur}, {cam_m}): {body}, {analysis.style}.")
            else:
                lines.append(
                    f"Shot {idx} ({s_dur}, {cam_m}): {body}, rendered in {analysis.style} with {analysis.lighting}."
                )
        return lines

    lines = []
    for shot in shots[:5]:
        desc = _strip_negative_clauses(shot.description)
        if level == "minimal":
            lines.append(
                f"Shot {shot.shot_number} ({shot.duration}, {shot.camera_movement}): {desc}"
            )
        elif level == "balanced":
            lines.append(
                f"Shot {shot.shot_number} ({shot.duration}, camera: {shot.camera_movement}): {desc}"
            )
        else:
            lines.append(
                f"Shot {shot.shot_number} ({shot.duration}, camera: {shot.camera_movement}): "
                f"{desc} Lighting follows {analysis.lighting} in {analysis.style}."
            )
    return lines


def _format_variant_text(
    *,
    level: VariantLevel,
    analysis: MediaAnalysisPayload,
    assumptions: list[MediaAssumption],
    mode: MediaMode,
    profile_id: GeneratorProfileId,
    negative_prompt: str,
    raw_idea: str = "",
) -> tuple[str, MediaSettings]:
    subject = _strip_negative_clauses(analysis.subject)
    action = _strip_negative_clauses(analysis.action)
    setting = _strip_negative_clauses(analysis.setting)
    style = _strip_negative_clauses(analysis.style)
    lighting = _strip_negative_clauses(analysis.lighting)
    camera = _strip_negative_clauses(analysis.camera_shot)
    mood = _strip_negative_clauses(analysis.mood)
    aspect_ratio = analysis.aspect_ratio.strip() or "16:9"
    duration = (analysis.duration or "8s").strip() if mode == "video" else None
    camera_move = _strip_negative_clauses(analysis.camera_movement or "slow dolly-in")

    base_combined = f"{subject} {action} {setting} {style} {lighting} {camera} {mood}"
    extras = _extra_assumption_modifiers(assumptions, base_combined, raw_idea=raw_idea)
    subject_full = f"{subject} ({', '.join(extras)})" if extras else subject

    style_tags = [t for t in dict.fromkeys([style, mood, lighting]) if t]
    suffix = (
        f"--ar {aspect_ratio}" if profile_id == "midjourney" else f"Aspect ratio: {aspect_ratio}"
    )
    if mode == "video" and duration:
        suffix = f"{suffix} · Duration: {duration}"

    settings = MediaSettings(
        aspect_ratio=aspect_ratio,
        duration=duration,
        style_tags=style_tags,
        generator_profile=profile_id,
        parameters_suffix=suffix,
    )

    if profile_id == "midjourney":
        if mode == "video":
            shot_lines = "\n".join(
                _clean_shot_list_lines(analysis, level=level, duration_override=duration)
            )
            core = (
                f"{subject_full} {action}, {setting}, {style}, {lighting}, {camera}, {camera_move}"
            )
            if level == "detailed":
                core = f"{core}, {mood}, crisp visual coherence"
            main = f"{core} --ar {aspect_ratio}\n{shot_lines}"
        elif level == "minimal":
            main = f"{subject_full} {action}, {setting}, {style}, {lighting}, {camera} --ar {aspect_ratio}"
        elif level == "balanced":
            main = (
                f"{subject_full} {action}, {setting}, {style}, {lighting}, "
                f"{camera}, {mood} --ar {aspect_ratio}"
            )
        else:
            main = (
                f"{subject_full} {action}, {setting} with crisp fine detail, {style}, "
                f"{lighting} casting nuanced highlights, {camera}, {mood}, balanced composition --ar {aspect_ratio}"
            )
        return _strip_negative_clauses(main), settings

    if profile_id == "dalle":
        if mode == "video":
            shot_lines = "\n".join(
                _clean_shot_list_lines(analysis, level=level, duration_override=duration)
            )
            intro = (
                f"Create a visual sequence of {subject_full} {action} inside {setting}. "
                f"The look uses {style} illuminated by {lighting}, framed via {camera} with {camera_move}."
            )
            if level == "detailed":
                intro += (
                    f" Maintain a cohesive {mood} atmosphere and smooth continuity across shots."
                )
            main = f"{intro}\n{shot_lines}"
        elif level == "minimal":
            main = (
                f"{subject_full} {action} in {setting}. "
                f"Rendered in {style} with {lighting} and a {camera} composition."
            )
        elif level == "balanced":
            main = (
                f"Depict {subject_full} {action} set in {setting}. "
                f"The visual style is {style}, illuminated by {lighting} to evoke a {mood} atmosphere. "
                f"Frame the scene using a {camera} perspective with crisp surface clarity."
            )
        else:
            main = (
                f"Create an evocative scene showing {subject_full} {action} within {setting}. "
                f"Follow a {style} aesthetic with rich natural textures and clean spatial depth. "
                f"Illuminate the scene with {lighting}, establishing a {mood} mood across the frame. "
                f"Compose from a {camera} angle with sharp focal hierarchy and balanced visual weight."
            )
        return _strip_negative_clauses(main), settings

    if profile_id == "stable_diffusion":
        if mode == "video":
            shot_lines = "\n".join(
                _clean_shot_list_lines(analysis, level=level, duration_override=duration)
            )
            tags = f"({subject_full}:1.2), {action}, {setting}, ({style}:1.1), {lighting}, {camera}, {camera_move}"
            main = f"{tags}\n{shot_lines}"
        elif level == "minimal":
            main = f"({subject_full}:1.2), {action}, {setting}, ({style}:1.1), {lighting}, {camera}"
        elif level == "balanced":
            main = (
                f"({subject_full}:1.2), {action}, {setting}, ({style}:1.1), "
                f"{lighting}, {camera}, {mood}, detailed texture, sharp focus"
            )
        else:
            main = (
                f"({subject_full}:1.25), {action}, {setting}, rich environment detail, "
                f"({style}:1.15), ({lighting}:1.1), volumetric atmosphere, {camera}, {mood}, fine surface detail"
            )
        return _strip_negative_clauses(main), settings

    if profile_id == "veo_runway" or mode == "video":
        shot_lines = "\n".join(
            _clean_shot_list_lines(analysis, level=level, duration_override=duration)
        )
        if mode == "video":
            header = (
                f"Subject: {subject_full} {action}.\n"
                f"Scene: {setting}.\n"
                f"Style: {style} ({mood}).\n"
                f"Lighting: {lighting}.\n"
                f"Camera: {camera}.\n"
                f"Movement: {camera_move}.\n"
                f"Shot List:\n{shot_lines}"
            )
            if level == "minimal":
                header = (
                    f"{subject_full} {action} in {setting}; {style}, {lighting}, {camera}, {camera_move}.\n"
                    f"Shot List:\n{shot_lines}"
                )
            elif level == "detailed":
                header = (
                    f"Subject: {subject_full} {action}.\n"
                    f"Scene: {setting} with continuous spatial depth.\n"
                    f"Style: {style} conveying a {mood} tone.\n"
                    f"Lighting: {lighting} with natural light falloff.\n"
                    f"Camera: {camera}.\n"
                    f"Movement: {camera_move}.\n"
                    f"Shot List:\n{shot_lines}"
                )
        else:
            # veo_runway requested in Image context -> concise motion-ready visual cue without video duration
            header = (
                f"Subject: {subject_full} {action}.\n"
                f"Scene: {setting}.\n"
                f"Style: {style} ({mood}).\n"
                f"Lighting: {lighting}.\n"
                f"Camera: {camera} with gentle motion framing."
            )
        return _strip_negative_clauses(header), settings

    # Generic image profile
    if level == "minimal":
        main = (
            f"Subject: {subject_full} {action}.\n"
            f"Scene: {setting}.\n"
            f"Style: {style}.\n"
            f"Lighting: {lighting}.\n"
            f"Camera: {camera}."
        )
    elif level == "balanced":
        main = (
            f"Subject: {subject_full} {action}.\n"
            f"Scene: {setting}.\n"
            f"Style: {style}, conveying a {mood} mood.\n"
            f"Lighting: {lighting}.\n"
            f"Camera: {camera}, clean focal balance."
        )
    else:
        main = (
            f"Subject: {subject_full} {action} with expressive visual presence.\n"
            f"Scene: {setting}, rich environmental depth and crisp surface textures.\n"
            f"Style: {style}, evocative {mood} atmosphere.\n"
            f"Lighting: {lighting} sculpting clean highlights and soft shadow transitions.\n"
            f"Camera: {camera}, deliberate composition and depth of field."
        )
    return _strip_negative_clauses(main), settings


def build_media_variants_and_structured(
    *,
    raw_idea: str,
    best_prompt: str,
    analysis: MediaAnalysisPayload,
    mode: MediaMode,
    config: AppConfig,
    target_generator: GeneratorProfileId = "generic",
    assumptions: list[MediaAssumption] | None = None,
) -> tuple[MediaStructuredPrompt, list[MediaPromptVariant]]:
    """Build structured Media output + 3 verified variants (Minimal, Balanced, Detailed)."""
    clean_assumptions = (
        list(assumptions)
        if assumptions is not None
        else reconcile_media_assumptions(raw_idea, analysis, mode)
    )
    pos_hint = f"{analysis.subject} {analysis.action} {analysis.setting} {analysis.style} {analysis.lighting} {analysis.camera_shot}"
    negative_prompt = _extract_negative_terms(best_prompt, analysis, positive_text_hint=pos_hint)

    variant_defs: tuple[tuple[VariantLevel, str], ...] = (
        ("minimal", "Minimal"),
        ("balanced", "Balanced"),
        ("detailed", "Detailed"),
    )
    variants: list[MediaPromptVariant] = []
    balanced_main = ""
    balanced_settings = MediaSettings(
        aspect_ratio=analysis.aspect_ratio or "16:9",
        duration=analysis.duration if mode == "video" else None,
        generator_profile=target_generator,
    )

    for level, label in variant_defs:
        main_txt, settings_obj = _format_variant_text(
            level=level,
            analysis=analysis,
            assumptions=clean_assumptions,
            mode=mode,
            profile_id=target_generator,
            negative_prompt=negative_prompt,
            raw_idea=raw_idea,
        )
        checks, det = evaluate_media_structured_checks(
            main_prompt=main_txt,
            negative_prompt=negative_prompt,
            settings=settings_obj,
            analysis=analysis,
            mode=mode,
            config=config,
            target_generator=target_generator,
        )
        variants.append(
            MediaPromptVariant(
                level=level,
                label=label,
                main_prompt=main_txt,
                negative_prompt=negative_prompt,
                settings=settings_obj,
                checks=checks,
                all_checks_passed=all(c.passed for c in checks),
                word_count=det.word_count,
            )
        )
        if level == "balanced":
            balanced_main = main_txt
            balanced_settings = settings_obj

    structured = MediaStructuredPrompt(
        main_prompt=balanced_main,
        negative_prompt=negative_prompt,
        settings=balanced_settings,
        assumptions=clean_assumptions,
    )
    return structured, variants


def regenerate_media_from_assumptions(
    result: MediaOptimizationResult,
    edited_assumptions: list[MediaAssumption],
    config: AppConfig,
    *,
    target_generator: GeneratorProfileId | None = None,
) -> MediaOptimizationResult:
    """Rebuild structured prompt, variants, and deterministic checks from edited assumptions."""
    active_gen = target_generator or result.target_generator
    base_assumptions = (
        list(edited_assumptions)
        if edited_assumptions
        else reconcile_media_assumptions(result.raw_idea, result.analysis, result.mode)
    )
    updated_analysis = apply_assumptions_to_analysis(result.analysis, base_assumptions)
    structured, variants = build_media_variants_and_structured(
        raw_idea=result.raw_idea,
        best_prompt=result.best_prompt,
        analysis=updated_analysis,
        mode=result.mode,
        config=config,
        target_generator=active_gen,
        assumptions=base_assumptions,
    )
    # Prompt changed from user-edited assumptions -> any prior Tier 2 images no longer reflect the new prompt
    reset_tier2 = Tier2VerificationReport(
        enabled=False,
        status="not_run",
        max_generations_cap=1 if result.mode == "video" else min(config.tier2_max_generations, 4),
    )
    return result.model_copy(
        update={
            "target_generator": active_gen,
            "analysis": updated_analysis,
            "assumptions": base_assumptions,
            "structured_prompt": structured,
            "variants": variants,
            "best_prompt": structured.main_prompt,
            "tier2_report": reset_tier2,
        }
    )


def hydrate_media_result_view(
    result: MediaOptimizationResult,
    config: AppConfig,
) -> MediaOptimizationResult:
    """Ensure older cached Media runs expose assumptions, structured fields, variants, and checks."""
    if result.structured_prompt is not None and result.variants and result.assumptions:
        return result
    assumptions = result.assumptions or reconcile_media_assumptions(
        result.raw_idea, result.analysis, result.mode
    )
    structured, variants = build_media_variants_and_structured(
        raw_idea=result.raw_idea,
        best_prompt=result.best_prompt,
        analysis=result.analysis,
        mode=result.mode,
        config=config,
        target_generator=result.target_generator,
        assumptions=assumptions,
    )
    return result.model_copy(
        update={
            "assumptions": assumptions,
            "structured_prompt": result.structured_prompt or structured,
            "variants": result.variants or variants,
        }
    )
