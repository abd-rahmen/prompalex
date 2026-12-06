# Prompalex Demo Recording & Screenshot Script (45s)

Run `streamlit run app.py` locally with cached runs populated (`python -m eval.warm_cache`), then record a single 1080p browser capture following this sequence.

## 45-Second Screen-Recording Script

1. **0:00 – 0:12 | Text Mode Failure -> Fix Proof (`support_json_extract`)**
   - **Action**: Start on `Mode: Text`, click `Support Ticket JSON Extraction (EN)`, click **Load cached run**.
   - **Narration**: *"Users paste a rough prompt and a fast small model fails strict JSON formatting. Prompalex automatically writes 5 binary rubric checks, 3 train tests, and 3 hidden holdouts, then ratchets improvements without leaking holdouts."*
   - **Show**: `2. Final Optimized Prompt`, `3. Score Progression & Prompt Diff`, and `4. Side-by-Side Adversarial Proof` (baseline `40.0` vs optimized `96.0` holdout).

2. **0:12 – 0:23 | Hidden Holdout Verification & Telemetry**
   - **Action**: Scroll down to `5. Hidden Holdout Report` and `6. Run Telemetry & Trace Log`.
   - **Narration**: *"Only the final winning prompt runs once on the hidden holdout set, alongside overfitting checks, independence checks, and tokens per score gain."*

3. **0:23 – 0:34 | Media Mode (`Video` Tier 1)**
   - **Action**: Switch `Mode: Media` -> `Media Type: Video`, select `Astronaut Tending a Lunar Greenhouse (EN)`, click **Load cached run**.
   - **Narration**: *"In Image and Video modes, Tier 1 verifies prompt structure, contradictions, and a 3-to-5 shot list while stating clearly that video output is not generated or verified."*

4. **0:34 – 0:45 | Code Mode (Python Sandbox + Reference Validation)**
   - **Action**: Switch `Mode: Code`, select `Merge Overlapping Intervals (EN)`, click **Load cached run**.
   - **Narration**: *"In Code mode, an independent Reference Solver validates generated test data before running candidate Python in an AST-checked sandbox, exporting a portable `.txt` prompt and `.json` verification bundle."*

## Exact Screenshots to Capture (Save under `docs/assets/`)

| File Path | What to Capture |
| --- | --- |
| `docs/assets/demo.gif` | Full 45-second UI walkthrough above (recorded as MP4/GIF, <= 10 MB). |
| `docs/assets/screenshot-text-diff.png` | Text Mode `Score Progression & Prompt Diff` + `Side-by-Side Adversarial Proof` (`support_json_extract`). |
| `docs/assets/screenshot-holdout.png` | Text Mode `Hidden Holdout Report` + `Overfitting Check` + telemetry table. |
| `docs/assets/screenshot-media-video.png` | Video Mode shot list, structured prompt diff, and `"Video output is not generated or verified."` notice. |
| `docs/assets/screenshot-code-sandbox.png` | Code Mode `Validated Test Suite`, sandbox notice, and verification banner. |
