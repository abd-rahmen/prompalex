"""Unit & pipeline tests for Media Mode (Image & Video Tier 1 + Tier 2)."""

from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from src.agents import AnalyzerValidationError
from src.cache import compute_cache_key
from src.export import export_media_bundle_json
from src.llm import ImageGenerationBlockedError, ImageGenerationResponse, QuotaLimitZeroError
from src.media_agents import MediaAnalyzerAgent
from src.media_pipeline import MediaPrompalexPipeline
from src.schemas import (
    ArchitectPayload,
    MediaExportBundle,
    MediaPromptJudgePayload,
    RubricVerdict,
    VisionJudgePayload,
)
from src.validators import (
    detect_prompt_contradictions,
    evaluate_media_deterministic,
    validate_media_analysis_payload,
)
from tests.conftest import (
    MockLLMClient,
    make_test_config,
    make_valid_media_analysis_payload,
)


def test_media_schema_validation_enforces_video_shot_list_and_rubric(tmp_path):
    cfg = make_test_config(tmp_path)
    good_img = make_valid_media_analysis_payload(video=False)
    assert validate_media_analysis_payload(good_img, "image", cfg) == []

    good_vid = make_valid_media_analysis_payload(video=True)
    assert validate_media_analysis_payload(good_vid, "video", cfg) == []

    bad_vid = make_valid_media_analysis_payload(video=True)
    bad_vid.shot_list = bad_vid.shot_list[:2]  # < 3 shots
    bad_vid.rubric = bad_vid.rubric[:4]  # < 5 rubric criteria
    errors = validate_media_analysis_payload(bad_vid, "video", cfg)
    assert any("3 to 5 shots" in e for e in errors)
    assert any("exactly 5 criteria" in e for e in errors)


async def test_media_analyzer_wraps_raw_idea_and_reasks_on_invalid_video_shots(tmp_path):
    cfg = make_test_config(tmp_path)
    bad_vid = make_valid_media_analysis_payload(video=True)
    bad_vid.shot_list = bad_vid.shot_list[:1]
    good_vid = make_valid_media_analysis_payload(video=True)

    def handler(_sys: str, user_prompt: str, call_idx: int):
        import json

        assert json.loads(user_prompt)["raw_idea"] == "astronaut cave"
        return bad_vid if call_idx == 0 else good_vid

    mock = MockLLMClient(media_analyzer_handler=handler)
    res = await MediaAnalyzerAgent(mock, cfg).analyze("astronaut cave", "video")
    assert len(res.shot_list) == 3
    assert len(mock.calls) == 2

    mock_always_bad = MockLLMClient(media_analyzer_handler=lambda _s, _u, _i: bad_vid)
    with pytest.raises(AnalyzerValidationError):
        await MediaAnalyzerAgent(mock_always_bad, cfg).analyze("astronaut cave", "video")


def test_contradiction_detection_ignores_negative_section(tmp_path):
    cfg = make_test_config(tmp_path)
    analysis = make_valid_media_analysis_payload(video=False)

    contradictory = (
        "Subject: A cat in space.\n"
        "Scene: Starfield in daylight at night.\n"
        "Style: Photorealistic anime oil painting.\n"
        "Lighting: Rim light.\n"
        "Camera: Wide shot.\n"
        "Constraints: Aspect ratio 16:9.\n"
        "Negative: blurry, watermark."
    )
    found = detect_prompt_contradictions(contradictory)
    assert any("daylight" in c and "night" in c for c in found)
    assert any("photorealistic" in c and "anime" in c for c in found)

    det_bad = evaluate_media_deterministic(contradictory, analysis, "image", cfg)
    assert det_bad.passed_no_contradictions is False

    # Same term 'daylight' placed under Negative: must NOT be flagged!
    clean_negative = (
        "Subject: An orange cat in a space suit floating gracefully.\n"
        "Scene: Deep dark starfield at night orbiting Saturn.\n"
        "Style: Cinematic digital illustration with crisp detail.\n"
        "Lighting: Cool nebula rim lighting and soft starlight.\n"
        "Camera: Medium wide 35mm composition.\n"
        "Constraints: Aspect ratio 16:9, clean framing.\n"
        "Negative: daylight, sunny day, cartoon, extra limbs."
    )
    assert detect_prompt_contradictions(clean_negative) == []
    det_good = evaluate_media_deterministic(clean_negative, analysis, "image", cfg)
    assert det_good.passed_required_elements is True
    assert det_good.passed_no_contradictions is True
    assert det_good.passed_length is True
    assert det_good.passed_specs is True
    assert det_good.passed_forbidden is True
    assert det_good.score == 40.0


def test_cache_key_includes_mode_and_image_model(tmp_path):
    cfg1 = make_test_config(tmp_path)
    cfg2 = replace(cfg1, image_model="gemini-3.1-flash-image")
    k_text = compute_cache_key("a cat in space", cfg1, mode="text")
    k_img1 = compute_cache_key("a cat in space", cfg1, mode="image")
    k_vid = compute_cache_key("a cat in space", cfg1, mode="video")
    k_img2 = compute_cache_key("a cat in space", cfg2, mode="image")
    assert len({k_text, k_img1, k_vid, k_img2}) == 4


async def test_media_ratchet_discards_worse_mutation_and_keeps_best(tmp_path):
    cfg = make_test_config(tmp_path)

    good_prompt = (
        "Subject: An orange tabby cat wearing a reflective space helmet.\n"
        "Scene: Floating calmly above Earth's blue horizon in deep orbit.\n"
        "Style: Cinematic digital illustration with fine fur detail.\n"
        "Lighting: Warm golden rim sunlight and cool cosmic glow.\n"
        "Camera: Medium wide 35mm lens, sharp focus.\n"
        "Constraints: Aspect ratio 16:9, centered composition.\n"
        "Negative: extra paws, text overlay, distortion."
    )
    worse_prompt = "Broken short prompt daylight night"

    def arch_handler(_s: str, _u: str, idx: int):
        if idx == 0:
            return (
                ArchitectPayload(
                    refined_prompt=good_prompt,
                    changes_made=["Added full structured media sections"],
                    targeted_failure="Raw idea missing specs",
                ),
                "openai/gpt-oss-120b",
            )
        return (
            ArchitectPayload(
                refined_prompt=worse_prompt,
                changes_made=["Bad contradictory mutation"],
                targeted_failure="Experiment",
            ),
            "openai/gpt-oss-120b",
        )

    def judge_handler(_s: str, user_prompt: str, _idx: int):
        import json

        cand = json.loads(user_prompt)["candidate_prompt"]
        if "Subject:" in cand and "Broken" not in cand:
            passed = [
                True,
                True,
                True,
                True,
                False,
            ]  # 40 det + 48 rubric = 88 (below 90 so iter 2 runs!)
        else:
            passed = [False, False, False, False, False]
        return (
            MediaPromptJudgePayload(
                verdicts=[
                    RubricVerdict(
                        criterion_id=f"C{i + 1}",
                        passed=ok,
                        evidence_quote=cand[:20] if ok else "",
                        failure_reason="" if ok else "Missing structure",
                    )
                    for i, ok in enumerate(passed)
                ]
            ),
            "gemini-3.5-flash-lite",
        )

    mock = MockLLMClient(architect_handler=arch_handler, media_judge_handler=judge_handler)
    res = await MediaPrompalexPipeline(mock, cfg).run("a cat in space", mode="image")

    assert res.tier1_label == "Prompt quality verified. Output quality NOT verified."
    assert res.iterations[1].kept_prompt is True
    assert res.iterations[2].kept_prompt is False  # worse mutation discarded!
    assert res.best_prompt == good_prompt
    assert res.best_score == 88.0
    assert res.tier2_report.enabled is False

    bundle = MediaExportBundle.model_validate_json(export_media_bundle_json(res, cfg))
    assert bundle.best_prompt == good_prompt


async def test_tier2_enforces_hard_cap_of_4_generations_and_reports_both_runs(tmp_path):
    # Even if config asks for more, hard cap of 4 generations must be enforced!
    cfg = replace(make_test_config(tmp_path), tier2_max_generations=10, tier2_runs_per_prompt=5)

    good_prompt = (
        "Subject: An orange tabby cat in a sleek white astronaut suit.\n"
        "Scene: Drifting above glowing nebula clouds in deep orbit.\n"
        "Style: Cinematic digital illustration, crisp textures.\n"
        "Lighting: Soft golden rim light and cool starlight.\n"
        "Camera: Medium wide 35mm framing.\n"
        "Constraints: Aspect ratio 16:9, clear focal subject.\n"
        "Negative: extra limbs, distorted visor."
    )

    def arch_handler(_s: str, _u: str, _idx: int):
        return (
            ArchitectPayload(
                refined_prompt=good_prompt,
                changes_made=["Structured sections"],
                targeted_failure="Under-specified idea",
            ),
            "openai/gpt-oss-120b",
        )

    def vision_handler(_bytes: bytes, _u: str, idx: int):
        # Raw runs (0, 1): 40, 60; Optimized runs (2, 3): 80, 100
        pass_counts = [2, 3, 4, 5]
        k = pass_counts[idx] if idx < len(pass_counts) else 5
        return (
            VisionJudgePayload(
                verdicts=[
                    RubricVerdict(
                        criterion_id=f"V{i + 1}",
                        passed=(i < k),
                        evidence_quote="Observed feature" if i < k else "Missing detail",
                        failure_reason="" if i < k else "Failed",
                    )
                    for i in range(5)
                ]
            ),
            "gemini-3.5-flash-lite",
        )

    mock = MockLLMClient(architect_handler=arch_handler, vision_judge_handler=vision_handler)
    res = await MediaPrompalexPipeline(mock, cfg).run(
        "a cat in space",
        mode="image",
        verify_with_generation=True,
    )

    assert res.tier2_report.enabled is True
    assert res.tier2_report.status == "completed"
    assert res.tier2_report.max_generations_cap == 4
    assert res.tier2_report.generations_attempted == 4
    assert res.tier2_report.generations_succeeded == 4
    assert res.tier2_report.raw_scores == [40.0, 60.0]
    assert res.tier2_report.optimized_scores == [80.0, 100.0]
    assert res.tier2_report.raw_mean_score == 50.0
    assert res.tier2_report.optimized_mean_score == 90.0
    assert "judged by a vision model" in res.tier2_report.disclosure
    assert sum(1 for c in mock.calls if c.role == "image") == 4


async def test_tier2_handles_blocked_and_rate_limited_gracefully(tmp_path):
    cfg = make_test_config(tmp_path)

    def blocked_img(_model: str, _prompt: str, _idx: int) -> ImageGenerationResponse:
        raise ImageGenerationBlockedError("Safety filter blocked prompt (IMAGE_SAFETY)")

    mock_blocked = MockLLMClient(image_handler=blocked_img)
    res_blocked = await MediaPrompalexPipeline(mock_blocked, cfg).run(
        "a cat in space",
        mode="image",
        verify_with_generation=True,
    )
    assert res_blocked.tier2_report.status == "blocked"
    assert "IMAGE_SAFETY" in res_blocked.tier2_report.error_message
    assert res_blocked.best_prompt  # Tier 1 result still returned intact!

    def quota_img(_model: str, _prompt: str, _idx: int) -> ImageGenerationResponse:
        raise QuotaLimitZeroError("429 RESOURCE_EXHAUSTED limit: 0")

    mock_quota = MockLLMClient(image_handler=quota_img)
    res_quota = await MediaPrompalexPipeline(mock_quota, cfg).run(
        "a cat in space",
        mode="image",
        verify_with_generation=True,
    )
    assert res_quota.tier2_report.status == "rate_limited"
    assert "limit: 0" in res_quota.tier2_report.error_message


async def test_video_mode_shot_list_and_unverified_label_and_keyframe_preview(tmp_path):
    cfg = make_test_config(tmp_path)
    video_prompt = (
        "Subject: An astronaut discovering a glowing bioluminescent flower.\n"
        "Scene: Inside a towering subterranean crystal cave with mist.\n"
        "Style: Photorealistic sci-fi cinematography on anamorphic lens.\n"
        "Lighting: Cool cyan crystal reflections and warm flower glow.\n"
        "Camera: Wide establishing to macro close-up progression.\n"
        "Movement: Slow smooth dolly-in transitions to macro orbit.\n"
        "Duration: 8s\n"
        "Shot List:\n"
        "Shot 1 (3s): Wide shot of astronaut entering crystal cavern.\n"
        "Shot 2 (3s): Macro orbit around pulsing bioluminescent flower.\n"
        "Shot 3 (2s): Over-the-shoulder visor reflection of soft light.\n"
        "Constraints: Aspect ratio 16:9, smooth temporal coherence.\n"
        "Negative: sudden jump cuts, distorted visor, flicker."
    )

    def arch_handler(_s: str, _u: str, _idx: int):
        return (
            ArchitectPayload(
                refined_prompt=video_prompt,
                changes_made=["Formatted 3-shot video storyboard"],
                targeted_failure="Raw idea lacked shot list and duration",
            ),
            "openai/gpt-oss-120b",
        )

    mock = MockLLMClient(architect_handler=arch_handler)
    res = await MediaPrompalexPipeline(mock, cfg).run(
        "astronaut in crystal cave",
        mode="video",
        verify_with_generation=True,  # ignored for video!
        preview_shot1_keyframe=True,
    )
    assert res.video_label == "Video output is not generated or verified."
    assert len(res.analysis.shot_list) == 3
    assert res.tier2_report.max_generations_cap == 1
    assert res.tier2_report.generations_succeeded == 1
    assert res.tier2_report.images[0].variant == "keyframe"


async def test_ui_modes_render_toggles_and_labels(tmp_path, monkeypatch):
    from pathlib import Path

    cfg = make_test_config(tmp_path)
    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception

    # Switch to Media -> Image mode -> toggle present and off by default
    at.radio[0].set_value("Media").run(timeout=15)
    assert not at.exception
    toggles = [t for t in at.toggle if t.label == "Verify with real generation"]
    assert len(toggles) == 1
    assert toggles[0].value is False

    # Switch Media Type to Video -> unverified video label shown
    at.radio[1].set_value("Video").run(timeout=15)
    assert not at.exception
    assert any("Video output is not generated or verified." in i.value for i in at.info)


async def test_assumptions_split_prevents_added_details_labeled_as_user(tmp_path):
    cfg = make_test_config(tmp_path)
    payload = make_valid_media_analysis_payload(video=False)
    # Intentionally mislabel an inferred detail ("golden retriever") as source="user"
    from src.schemas import MediaAssumption

    payload.subject = "golden retriever dog"
    payload.setting = "sunny beach"
    payload.assumptions = [
        MediaAssumption(key="details", value="dog, beach", source="user"),
        MediaAssumption(key="breed", value="golden retriever", source="user"),
        MediaAssumption(key="lighting", value="soft golden hour", source="added"),
    ]

    mock = MockLLMClient(media_analyzer_handler=lambda _s, _u, _i: payload)
    res = await MediaAnalyzerAgent(mock, cfg).analyze("a dog walking in beach", "image")

    by_key = {a.key: a for a in res.assumptions}
    assert by_key["details"].source == "user"
    assert by_key["breed"].source == "added"  # Must never claim user asked for golden retriever!
    assert by_key["lighting"].source == "added"
    assert all(
        a.source == "added"
        for a in res.assumptions
        if "golden retriever" in a.value or "35mm" in a.value
    )


async def test_edited_assumption_regenerates_prompt_variants_and_checks(tmp_path):
    from src.media_formatter import regenerate_media_from_assumptions
    from src.schemas import MediaAssumption

    cfg = make_test_config(tmp_path)
    payload = make_valid_media_analysis_payload(video=False)
    payload.subject = "dog"
    payload.setting = "sandy beach"
    payload.assumptions = [
        MediaAssumption(key="details", value="dog, beach", source="user"),
        MediaAssumption(key="breed", value="golden retriever", source="added"),
        MediaAssumption(key="aspect_ratio", value="16:9", source="added"),
    ]
    mock = MockLLMClient(media_analyzer_handler=lambda _s, _u, _i: payload)
    res = await MediaPrompalexPipeline(mock, cfg).run("a dog walking in beach", mode="image")

    assert res.structured_prompt is not None
    assert "golden retriever" in res.structured_prompt.main_prompt

    edited = [
        (
            MediaAssumption(key="breed", value="border collie", source="added")
            if a.key == "breed"
            else MediaAssumption(key="aspect_ratio", value="4:5", source="added")
            if a.key == "aspect_ratio"
            else a
        )
        for a in res.assumptions
    ]
    regen = regenerate_media_from_assumptions(res, edited, cfg)
    assert regen.structured_prompt is not None
    assert "border collie" in regen.structured_prompt.main_prompt
    assert "golden retriever" not in regen.structured_prompt.main_prompt
    assert regen.structured_prompt.settings.aspect_ratio == "4:5"
    assert len(regen.variants) == 3
    assert all(v.all_checks_passed for v in regen.variants)
    assert regen.tier2_report.status == "not_run"


def test_contradiction_detection_aspect_framing_and_negative_separation(tmp_path):
    from src.media_formatter import build_media_variants_and_structured
    from src.schemas import MediaSettings
    from src.validators import evaluate_media_structured_checks

    cfg = make_test_config(tmp_path)
    analysis = make_valid_media_analysis_payload(video=False)

    # 16:9 + vertical shot contradiction must fail
    checks_clash, _ = evaluate_media_structured_checks(
        main_prompt="A cat in space, deep starfield, digital illustration, rim light, vertical shot 35mm.",
        negative_prompt="watermark, blurry",
        settings=MediaSettings(aspect_ratio="16:9", generator_profile="generic"),
        analysis=analysis,
        mode="image",
        config=cfg,
    )
    clash_map = {c.check_id: c for c in checks_clash}
    assert clash_map["no_contradictions"].passed is False
    assert "16:9" in clash_map["no_contradictions"].reason

    # Negative terms / 'no people' inside main_prompt must fail negative_not_in_main
    checks_neg, _ = evaluate_media_structured_checks(
        main_prompt="Orange tabby cat in deep starfield, digital illustration, rim light, 35mm, no people, blurry.",
        negative_prompt="people, blurry, watermark",
        settings=MediaSettings(aspect_ratio="16:9", generator_profile="generic"),
        analysis=analysis,
        mode="image",
        config=cfg,
    )
    neg_map = {c.check_id: c for c in checks_neg}
    assert neg_map["negative_not_in_main"].passed is False

    checks_empty_negative, _ = evaluate_media_structured_checks(
        main_prompt="Orange tabby cat in deep starfield, digital illustration, rim light, 35mm, no people, no text.",
        negative_prompt="",
        settings=MediaSettings(aspect_ratio="16:9", generator_profile="generic"),
        analysis=analysis,
        mode="image",
        config=cfg,
    )
    empty_negative_map = {c.check_id: c for c in checks_empty_negative}
    assert empty_negative_map["negative_not_in_main"].passed is False

    # Formatter keeps 'no people / no text' out of main_prompt and cleanly in negative_prompt
    prompt_with_no = (
        "Subject: An orange cat floating.\n"
        "Scene: Starfield.\n"
        "Style: Digital art.\n"
        "Lighting: Rim light.\n"
        "Camera: 35mm.\n"
        "Constraints: Aspect ratio 16:9, no people, no text.\n"
        "Negative: blurry, watermark."
    )
    structured, variants = build_media_variants_and_structured(
        raw_idea="a cat in space",
        best_prompt=prompt_with_no,
        analysis=analysis,
        mode="image",
        config=cfg,
    )
    assert "no people" not in structured.main_prompt.lower()
    assert "no text" not in structured.main_prompt.lower()
    assert "people" in structured.negative_prompt.lower()
    assert "text" in structured.negative_prompt.lower()
    assert all(v.all_checks_passed for v in variants)


async def test_each_generator_profile_formatting_and_3_variants_pass_checks(tmp_path):
    cfg = make_test_config(tmp_path)

    # Image profiles: Generic, Midjourney, DALL-E, Stable Diffusion
    for prof_id in ("generic", "midjourney", "dalle", "stable_diffusion"):
        res = await MediaPrompalexPipeline(MockLLMClient(), cfg).run(
            "a cat in space",
            mode="image",
            target_generator=prof_id,  # type: ignore[arg-type]
        )
        assert res.target_generator == prof_id
        assert len(res.variants) == 3
        assert [v.level for v in res.variants] == ["minimal", "balanced", "detailed"]
        assert all(v.all_checks_passed for v in res.variants), (
            f"Variant failed checks for {prof_id}: {res.variants}"
        )
        assert res.structured_prompt is not None
        assert res.structured_prompt.negative_prompt

        balanced = res.variants[1].main_prompt
        if prof_id == "midjourney":
            assert "--ar 16:9" in balanced
        elif prof_id == "stable_diffusion":
            assert ":1.2)" in balanced
        elif prof_id == "dalle":
            assert "--ar" not in balanced
            assert ":1.2)" not in balanced
        elif prof_id == "generic":
            assert "Subject:" in balanced

    # Video profile: Veo / Runway-style
    vid_res = await MediaPrompalexPipeline(MockLLMClient(), cfg).run(
        "an astronaut discovering a glowing flower",
        mode="video",
        target_generator="veo_runway",
    )
    assert vid_res.target_generator == "veo_runway"
    assert len(vid_res.variants) == 3
    assert all(v.all_checks_passed for v in vid_res.variants)
    assert "Shot 1" in vid_res.variants[1].main_prompt
    assert vid_res.structured_prompt is not None
    assert vid_res.structured_prompt.settings.duration == "8s"


async def test_ui_media_all_presets_arabic_rtl_regenerate_and_offline_cached_run(
    tmp_path, monkeypatch
):
    from pathlib import Path
    import socket

    from src.cache import DiskCache
    from src.media_formatter import hydrate_media_result_view
    from src.presets import load_ui_presets

    cfg = make_test_config(tmp_path)
    img_presets = load_ui_presets(mode="image")
    vid_presets = load_ui_presets(mode="video")
    assert len(img_presets) == 3
    assert len(vid_presets) == 3

    # Pre-populate cache cleanly for all 6 presets + 1 Arabic prompt + 1 Tier 2 completed + 1 blocked run
    for preset in img_presets:
        await MediaPrompalexPipeline(MockLLMClient(), cfg).run(preset["raw_prompt"], mode="image")
    for preset in vid_presets:
        await MediaPrompalexPipeline(MockLLMClient(), cfg).run(preset["raw_prompt"], mode="video")

    arabic_idea = "قطة ترتدي خوذة فضاء تطفو بهدوء فوق كوكب الأرض"
    await MediaPrompalexPipeline(MockLLMClient(), cfg).run(arabic_idea, mode="image")

    # Save a Tier 2 completed image run (4 images) and a Tier 2 blocked image run
    t2_completed = await MediaPrompalexPipeline(MockLLMClient(), cfg).run(
        "a cat in space", mode="image", verify_with_generation=True
    )
    assert t2_completed.tier2_report.generations_succeeded == 4

    def blocked_img(_model: str, _prompt: str, _idx: int) -> ImageGenerationResponse:
        raise ImageGenerationBlockedError("Safety filter blocked (IMAGE_SAFETY)")

    blocked_res = await MediaPrompalexPipeline(MockLLMClient(image_handler=blocked_img), cfg).run(
        "a dramatic dragon scene", mode="image", verify_with_generation=True
    )
    DiskCache(cfg).save_media_run(blocked_res)

    # Confirm real stored repo runs hydrate cleanly without errors
    from src.config import load_config

    repo_cfg = load_config()
    repo_img_runs = DiskCache(repo_cfg).list_media_runs(mode="image")
    for stored in repo_img_runs:
        hydrated = hydrate_media_result_view(stored, repo_cfg)
        assert hydrated.assumptions
        assert hydrated.structured_prompt is not None
        assert len(hydrated.variants) == 3

    # Disable network strictly for offline AppTest verification
    def _deny_network(*args, **kwargs):
        raise OSError("Network disabled for offline verification")

    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not at.exception

    # Switch to Media -> test all 3 Image presets offline via Load cached run
    at.radio[0].set_value("Media").run(timeout=15)
    assert not at.exception
    for preset in img_presets:
        p_btn = next(b for b in at.button if b.label == preset["title"])
        p_btn.click().run(timeout=15)
        next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
        assert not at.exception
        assert any("Assumptions" in s.value for s in at.subheader)
        assert any("Tier 1 Prompt Checks" in s.value for s in at.subheader)
        assert any("Structured Prompt Output" in s.value for s in at.subheader)

    # Test Tier 2 completed disclosure & evidence rendering on Cat in Space (re-save completed run)
    DiskCache(cfg).save_media_run(t2_completed)
    next(b for b in at.button if b.label == img_presets[0]["title"]).click().run(timeout=15)
    next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
    assert not at.exception
    assert any("4 images, judged by a vision model" in c.value for c in at.caption)

    # Edit an assumption and click Regenerate
    at.text_input[0].set_value("edited sunlit golden coast").run(timeout=15)
    next(b for b in at.button if b.label == "Regenerate").click().run(timeout=15)
    assert not at.exception
    assert any("edited sunlit golden coast" in c.value for c in at.code)

    # Test Video mode & all 3 Video presets offline
    at.radio[1].set_value("Video").run(timeout=15)
    for preset in vid_presets:
        p_btn = next(b for b in at.button if b.label == preset["title"])
        p_btn.click().run(timeout=15)
        next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
        assert not at.exception
        assert any("Assumptions" in s.value for s in at.subheader)

    # Test Arabic UI + Arabic Media prompt offline
    lang_ctrl = next(s for s in at.segmented_control if s.label == "Language")
    lang_ctrl.set_value("العربية").run(timeout=15)
    at.radio[1].set_value("Image").run(timeout=15)
    at.text_area[0].set_value(arabic_idea).run(timeout=15)
    next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
    assert not at.exception
    assert any("الافتراضات" in s.value for s in at.subheader)
    assert any("صيغ الأمر" in s.value for s in at.subheader)

    # Test blocked Tier 2 run renders cleanly offline without crash
    lang_ctrl = next(s for s in at.segmented_control if s.label == "Language")
    lang_ctrl.set_value("English").run(timeout=15)
    at.text_area[0].set_value("a dramatic dragon scene").run(timeout=15)
    next(b for b in at.button if b.label == "Load saved example").click().run(timeout=15)
    assert not at.exception
    assert any("Tier 1 Prompt Checks" in s.value for s in at.subheader)
