"""Comprehensive tests for Code Mode: sandbox security, validation, scoring, ratchet, and UI."""

from dataclasses import replace
import io
import json
from pathlib import Path
import shutil

import pytest
from streamlit.testing.v1 import AppTest

from src.agents import AnalyzerValidationError
from src.code_agents import (
    CodeAnalyzerAgent,
    CodeExecutor,
    validate_code_analyzer_payload,
    verify_cases_against_reference_code,
)
from src.code_pipeline import CodePrompalexPipeline
from src.code_sandbox import (
    SandboxUnavailableError,
    build_docker_command,
    extract_python_code,
    run_code_in_sandbox,
    scan_python_code,
)
from src.export import export_code_bundle_json
from src.presets import load_code_tasks
from src.schemas import (
    ArchitectPayload,
    CodeAnalysisResult,
    CodeExportBundle,
    CodeSpec,
    CodeTestCase,
    CodeTestCaseWire,
    LLMResponse,
    LLMUsage,
)
from tests.conftest import (
    MockLLMClient,
    make_test_config,
    make_valid_code_analyzer_payload,
)


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\ndef f(x):\n    return os.getcwd()\n",
        "from sys import exit\ndef f(x):\n    return x\n",
        "import subprocess\ndef f(x):\n    return x\n",
        "import socket\ndef f(x):\n    return x\n",
        "import requests\ndef f(x):\n    return x\n",
        "from urllib.request import urlopen\ndef f(x):\n    return x\n",
        "import shutil\ndef f(x):\n    return x\n",
        "from pathlib import Path\ndef f(x):\n    return Path('a').write_text('x')\n",
        "def f(x):\n    open('hack.txt', 'w').write('bad')\n    return x\n",
        "import io\ndef f(x):\n    io.open('hack.txt', 'w').write(x)\n    return x\n",
        "def f(x):\n    return eval('x + 1')\n",
        "def f(x):\n    exec('a = 1')\n    return x\n",
        "def f(x):\n    return __import__('os').listdir('.')\n",
    ],
)
def test_sandbox_ast_blocks_forbidden_imports_and_calls(bad_code):
    hard = scan_python_code(
        bad_code,
        expected_func="f",
        expected_sig="def f(x):",
    )
    assert hard.compiles is True
    assert hard.no_forbidden_imports_or_calls is False
    assert hard.score < 20.0


def test_multiple_code_blocks_cannot_receive_hard_check_points():
    hard = scan_python_code(
        "def f(x):\n    return x\n",
        expected_func="f",
        expected_sig="def f(x):",
        single_code_block=False,
    )

    assert hard.single_code_block is False
    assert hard.score == 0.0


@pytest.mark.parametrize(
    "code",
    [
        "class C:\n    print('executed')\n\ndef f(x):\n    return x\n",
        "def f(x=side_effect()):\n    return x\n",
        "@side_effect\n\ndef f(x):\n    return x\n",
        "class C:\n    value = side_effect()\n\ndef f(x):\n    return x\n",
    ],
)
def test_ast_quality_scanner_reviews_definition_time_and_class_expressions(code):
    checks = scan_python_code(code, expected_func="f", expected_sig="def f(x):")

    assert checks.no_top_level_side_effects is False
    assert checks.score < 20.0


def _run_fake_sandbox(
    monkeypatch, tmp_path, stdout, *, returncode=0, timed_out=False, process_error=None
):
    import src.code_sandbox as sandbox

    cleanup_names = []
    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox, "build_docker_command", lambda *_args, **_kwargs: ["fake-docker"])
    monkeypatch.setattr(
        sandbox,
        "_remove_timed_out_container",
        lambda name, _env: cleanup_names.append(name) or "",
    )
    if process_error is not None:

        def fake_run_bounded(*_args, **_kwargs):
            raise process_error
    else:

        def fake_run_bounded(*_args, **_kwargs):
            return returncode, stdout.encode("utf-8"), b"daemon detail", timed_out, False

    monkeypatch.setattr(sandbox, "_run_bounded", fake_run_bounded)

    cases = [
        CodeTestCase(id="case-a", args=[1], expected=1, split="train", kind="normal"),
        CodeTestCase(id="case-b", args=[2], expected=2, split="train", kind="normal"),
    ]
    output = run_code_in_sandbox(
        "def f(x):\n    return x\n", "f", cases, make_test_config(tmp_path), use_docker=True
    )
    return output, cases, cleanup_names


def _valid_harness_json(cases):
    return json.dumps(
        {
            "import_error": "",
            "results": [
                {
                    "case_id": case.id,
                    "args": case.args,
                    "expected": case.expected,
                    "actual": case.expected,
                    "passed": True,
                    "error": "",
                    "elapsed_ms": 1.0,
                }
                for case in cases
            ],
        }
    )


def test_sandbox_rejects_nonzero_exit_even_with_valid_json_stdout(tmp_path, monkeypatch):
    valid = _valid_harness_json(
        [
            CodeTestCase(id="case-a", args=[1], expected=1, split="train", kind="normal"),
            CodeTestCase(id="case-b", args=[2], expected=2, split="train", kind="normal"),
        ]
    )
    output, _, _ = _run_fake_sandbox(monkeypatch, tmp_path, valid, returncode=17)

    assert output.case_results == []
    assert output.passed_count == 0
    assert "status 17" in output.error
    assert "daemon detail" not in output.error


def test_sandbox_requires_passed_values_to_match_expected_case(tmp_path, monkeypatch):
    cases = [
        CodeTestCase(id="case-a", args=[1], expected=1, split="train", kind="normal"),
        CodeTestCase(id="case-b", args=[2], expected=2, split="train", kind="normal"),
    ]
    payload = json.loads(_valid_harness_json(cases))
    payload["results"][0]["actual"] = 999
    output, _, _ = _run_fake_sandbox(monkeypatch, tmp_path, json.dumps(payload))

    assert output.case_results == []
    assert "did not match the expected value" in output.error


def test_sandbox_rejects_bool_for_integer_in_submitted_case_data(tmp_path, monkeypatch):
    cases = [
        CodeTestCase(id="case-a", args=[1], expected=1, split="train", kind="normal"),
        CodeTestCase(id="case-b", args=[2], expected=2, split="train", kind="normal"),
    ]
    payload = json.loads(_valid_harness_json(cases))
    payload["results"][0]["expected"] = True
    output, _, _ = _run_fake_sandbox(monkeypatch, tmp_path, json.dumps(payload))

    assert output.case_results == []
    assert "did not match the submitted test case" in output.error


@pytest.mark.parametrize(
    ("stdout", "expected_error"),
    [
        ("not json", "complete JSON"),
        ('{"import_error":"","results":[]}', "incomplete"),
        (
            json.dumps(
                {
                    "import_error": "",
                    "results": [
                        {
                            "case_id": "case-a",
                            "args": [1],
                            "expected": 1,
                            "actual": 1,
                            "passed": True,
                            "error": "",
                        },
                        {
                            "case_id": "case-b",
                            "args": [2],
                            "expected": 2,
                            "actual": 2,
                            "passed": True,
                            "error": "",
                            "elapsed_ms": 1.0,
                        },
                    ],
                }
            ),
            "malformed test result",
        ),
        (
            json.dumps(
                {
                    "import_error": "",
                    "results": [
                        {
                            "case_id": "case-a",
                            "args": [1],
                            "expected": 1,
                            "actual": 1,
                            "passed": True,
                            "error": "",
                            "elapsed_ms": 1.0,
                        },
                        {
                            "case_id": "case-a",
                            "args": [1],
                            "expected": 1,
                            "actual": 1,
                            "passed": True,
                            "error": "",
                            "elapsed_ms": 1.0,
                        },
                    ],
                }
            ),
            "duplicate",
        ),
        (
            json.dumps(
                {
                    "import_error": "",
                    "results": [
                        {
                            "case_id": "unexpected",
                            "args": [1],
                            "expected": 1,
                            "actual": 1,
                            "passed": True,
                            "error": "",
                            "elapsed_ms": 1.0,
                        },
                        {
                            "case_id": "case-b",
                            "args": [2],
                            "expected": 2,
                            "actual": 2,
                            "passed": True,
                            "error": "",
                            "elapsed_ms": 1.0,
                        },
                    ],
                }
            ),
            "unexpected test case ID",
        ),
        (
            "noise\n"
            + _valid_harness_json(
                [
                    CodeTestCase(id="case-a", args=[1], expected=1, split="train", kind="normal"),
                    CodeTestCase(id="case-b", args=[2], expected=2, split="train", kind="normal"),
                ]
            ),
            "complete JSON",
        ),
    ],
)
def test_sandbox_rejects_malformed_or_unmatched_harness_results(
    tmp_path, monkeypatch, stdout, expected_error
):
    output, _, cleanup_names = _run_fake_sandbox(monkeypatch, tmp_path, stdout)

    assert output.case_results == []
    assert output.passed_count == 0
    assert expected_error in output.error
    assert len(cleanup_names) == 1


def test_sandbox_cleans_container_after_timeout_and_communication_failure(tmp_path, monkeypatch):
    import src.code_sandbox as sandbox

    original_run_bounded = sandbox._run_bounded
    timeout_output, _, timeout_names = _run_fake_sandbox(monkeypatch, tmp_path, "", timed_out=True)
    assert timeout_output.timed_out is True
    assert len(timeout_names) == 1

    communication_output, _, communication_names = _run_fake_sandbox(
        monkeypatch,
        tmp_path,
        "",
        process_error=RuntimeError("simulated broken communication"),
    )
    assert "communication" in communication_output.error
    assert len(communication_names) == 1

    stdin_fail = OSError("pipe failed")

    class BrokenInput:
        def write(self, _data):
            raise stdin_fail

        def flush(self):
            return None

        def close(self):
            return None

    class FakeProcess:
        stdin = BrokenInput()
        stdout = io.BytesIO()
        stderr = io.BytesIO()
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.returncode = self.returncode or -9
            return self.returncode

    monkeypatch.setattr(sandbox.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess())
    monkeypatch.setattr(sandbox, "_run_bounded", original_run_bounded)
    with pytest.raises(RuntimeError, match="receiving test data"):
        sandbox._run_bounded(
            ["fake"],
            cwd=tmp_path,
            env={},
            input_bytes=b"data",
            timeout_s=1.0,
            max_output_bytes=100,
        )


def test_sandbox_cleans_container_after_process_launch_failure(tmp_path, monkeypatch):
    import src.code_sandbox as sandbox

    cleanup_names = []
    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox, "build_docker_command", lambda *_args, **_kwargs: ["fake-docker"])
    monkeypatch.setattr(
        sandbox,
        "_remove_timed_out_container",
        lambda name, _env: cleanup_names.append(name) or "",
    )
    monkeypatch.setattr(
        sandbox.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("host path detail")),
    )
    output = run_code_in_sandbox(
        "def f(x):\n    return x\n",
        "f",
        [CodeTestCase(id="case-a", args=[1], expected=1, split="train", kind="normal")],
        make_test_config(tmp_path),
        use_docker=True,
    )

    assert output.case_results == []
    assert len(cleanup_names) == 1
    assert "host path detail" not in output.error


def test_sandbox_times_out_infinite_loop(tmp_path, local_docker):
    cfg = replace(make_test_config(tmp_path), code_sandbox_timeout_seconds=0.5)
    inf_code = "def loop_forever(n: int) -> int:\n    while True:\n        pass\n"
    cases = [CodeTestCase(id="c1", args=[1], expected=1, split="train", kind="normal")]
    out = run_code_in_sandbox(inf_code, "loop_forever", cases, cfg, use_docker=True)
    assert out.timed_out is True
    assert out.passed_count == 0
    assert "timed out" in out.error.lower()


def test_sandbox_stops_and_bounds_oversized_output(tmp_path, local_docker):
    cfg = replace(make_test_config(tmp_path), code_sandbox_max_output_bytes=1024)
    code = "def spam():\n    return 'x' * 100000\n"
    cases = [CodeTestCase(id="large", args=[], expected="", split="train", kind="normal")]

    out = run_code_in_sandbox(code, "spam", cases, cfg, use_docker=True)

    assert out.passed_count == 0
    assert "Output exceeded 1024 byte limit" in out.error
    assert len(out.raw_stdout.encode("utf-8")) <= 1024


def test_docker_cli_does_not_forward_environment_into_container(tmp_path):
    cmd = build_docker_command(tmp_path, "python:3.12-slim")
    assert not any(token in {"-e", "--env", "--env-file"} for token in cmd)


def test_harness_comparison_with_floats_and_strict_bools(tmp_path, local_docker):
    cfg = make_test_config(tmp_path)
    code = "def add_floats(a: float, b: float) -> float:\n    return a + b\n"
    cases = [
        # 0.1 + 0.2 == 0.30000000000000004 in IEEE-754 -> passes via math.isclose!
        CodeTestCase(id="f1", args=[0.1, 0.2], expected=0.3, split="train", kind="edge"),
        # Exact bool vs int must NOT confuse 1 with True
        CodeTestCase(id="f2", args=[1, 0], expected=True, split="train", kind="adversarial"),
    ]
    out = run_code_in_sandbox(code, "add_floats", cases, cfg, use_docker=True)
    res_map = {r.case_id: r for r in out.case_results}
    assert res_map["f1"].passed is True
    assert res_map["f2"].passed is False


def test_docker_command_and_missing_docker_handling(tmp_path, monkeypatch):
    cmd = build_docker_command(tmp_path, "python:3.12-slim", pids_limit=48)
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--user 65532:65532" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--pids-limit 48" in joined
    assert "--memory 256m" in joined
    assert "--memory-swap 256m" in joined
    assert "--cpus 1.0" in joined
    assert f"{tmp_path}:/work:ro" in cmd
    assert cmd[-4] == "python:3.12-slim"

    with pytest.raises(ValueError, match="pids_limit"):
        build_docker_command(tmp_path, "python:3.12-slim", pids_limit=257)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    cfg = make_test_config(tmp_path)
    with pytest.raises(SandboxUnavailableError, match="Docker CLI not found"):
        run_code_in_sandbox(
            "def f(x):\n    return x\n",
            "f",
            [CodeTestCase(id="c1", args=[1], expected=1, split="train", kind="normal")],
            cfg,
            use_docker=True,
        )


def test_code_analyzer_schema_count_and_reask(tmp_path):
    cfg = make_test_config(tmp_path)
    bad = make_valid_code_analyzer_payload()
    bad.cases = bad.cases[:8]  # Only 8 instead of 12 (6 train + 6 holdout)

    train_c, hold_c, errs = validate_code_analyzer_payload(bad, cfg)
    assert any("holdout cases must have exactly 6" in e for e in errs)

    good = make_valid_code_analyzer_payload()

    def handler(_sys: str, user_prompt: str, idx: int):
        import json

        assert json.loads(user_prompt)["raw_request"] == "add two floats"
        return bad if idx == 0 else good

    import asyncio

    mock = MockLLMClient(code_analyzer_handler=handler)
    res = asyncio.run(CodeAnalyzerAgent(mock, cfg).analyze("add two floats"))
    assert len(res.train_cases) == 6
    assert len(res.holdout_cases) == 6
    assert len(mock.calls) == 2

    mock_fail = MockLLMClient(code_analyzer_handler=lambda _s, _u, _i: bad)
    with pytest.raises(AnalyzerValidationError):
        asyncio.run(CodeAnalyzerAgent(mock_fail, cfg).analyze("add two floats"))


async def test_reference_validation_discards_wrong_tests_and_detects_unreliable(
    tmp_path, local_docker
):
    cfg = make_test_config(tmp_path)
    wire = make_valid_code_analyzer_payload()
    # Corrupt 1 train case and 1 holdout case -> 5/6 train and 5/6 holdout survive (reliable=True)
    wire.cases[0] = CodeTestCaseWire(
        id="t1", args_json="[0.1, 0.2]", expected_json="999.0", split="train", kind="normal"
    )
    wire.cases[6] = CodeTestCaseWire(
        id="h1", args_json="[2.0, 3.0]", expected_json="-10.0", split="holdout", kind="normal"
    )

    mock = MockLLMClient(code_analyzer_handler=lambda _s, _u, _i: wire)
    res = await CodePrompalexPipeline(mock, cfg).run("add two floats", use_docker=True)
    assert res.validation.discarded_train_count == 1
    assert res.validation.discarded_holdout_count == 1
    assert len(res.validation.validated_train) == 5
    assert len(res.validation.validated_holdout) == 5
    assert res.validation.reliable is True

    # Now corrupt 3 train cases -> only 3 survive (< 4) -> "tests not reliable for this task"
    bad_wire = make_valid_code_analyzer_payload()
    for i in range(3):
        bad_wire.cases[i] = CodeTestCaseWire(
            id=f"t{i + 1}",
            args_json="[1.0, 2.0]",
            expected_json="999.0",
            split="train",
            kind="normal",
        )
    mock_unreliable = MockLLMClient(code_analyzer_handler=lambda _s, _u, _i: bad_wire)
    res_unrel = await CodePrompalexPipeline(mock_unreliable, cfg).run(
        "add two floats", use_docker=True, use_analyzer_cache=False
    )
    assert res_unrel.validation.reliable is False
    assert res_unrel.stop_reason == "tests_not_reliable"
    assert res_unrel.status_message == "tests not reliable for this task"
    assert res_unrel.iterations == []


async def test_code_pipeline_requires_docker_before_llm_calls(tmp_path, monkeypatch):
    import src.code_pipeline as code_pipeline

    monkeypatch.setattr(code_pipeline, "docker_available", lambda: False)
    mock = MockLLMClient()

    with pytest.raises(SandboxUnavailableError, match="requires the Docker CLI"):
        await CodePrompalexPipeline(mock, make_test_config(tmp_path)).run("add two floats")
    assert mock.calls == []


async def test_code_scoring_weights_and_hard_checks(tmp_path, local_docker):
    cfg = make_test_config(tmp_path)
    spec = CodeSpec(
        function_name="add_floats",
        signature="def add_floats(a: float, b: float) -> float:",
        behavior_summary="Sum two floats.",
    )
    cases = [
        CodeTestCase(id="c1", args=[1.0, 2.0], expected=3.0, split="train", kind="normal"),
        CodeTestCase(id="c2", args=[2.0, 3.0], expected=5.0, split="train", kind="normal"),
    ]

    # Passes 1/2 tests (35.0) + top-level print drops hard checks to 15.0 + efficiency 10.0 = 60.0
    def exec_handler(_sys: str, _user: str, _idx: int) -> LLMResponse:
        code = (
            "```python\n"
            "print('side effect')\n"
            "def add_floats(a: float, b: float) -> float:\n"
            "    if a == 1.0:\n"
            "        return 3.0\n"
            "    return 0.0\n"
            "```"
        )
        return LLMResponse(
            content=code,
            model_used="qwen/qwen3.8-27b",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
        )

    mock = MockLLMClient(executor_handler=exec_handler)
    ev = await CodeExecutor(mock, cfg).evaluate_prompt(
        prompt_text="Write add_floats", spec=spec, cases=cases, use_docker=True
    )
    assert len(ev.runs) == 3
    assert ev.mean_pass_rate == 0.5
    assert ev.runs[0].tests_score == 35.0
    assert ev.runs[0].hard_checks.no_top_level_side_effects is False
    assert ev.runs[0].hard_checks.score == 15.0
    assert ev.runs[0].efficiency_score == 10.0
    assert ev.mean_score == 60.0


async def test_code_full_pipeline_ratchet_and_holdout_isolation(tmp_path, local_docker):
    cfg = make_test_config(tmp_path)

    # Baseline misses negative numbers; Iter 1 is worse; Iter 2 fixes negative numbers!
    def exec_handler(prompt: str, _user: str, _idx: int) -> LLMResponse:
        if "FIX_ALL" in prompt:
            code = "```python\ndef add_floats(a: float, b: float) -> float:\n    return a + b\n```"
        elif "WORSE" in prompt:
            code = "```python\ndef add_floats(a: float, b: float) -> float:\n    return 0.0\n```"
        else:
            code = (
                "```python\n"
                "def add_floats(a: float, b: float) -> float:\n"
                "    return abs(a) + abs(b)\n"
                "```"
            )
        return LLMResponse(
            content=code,
            model_used="qwen/qwen3.8-27b",
            latency_ms=10.0,
            usage=LLMUsage(prompt_tokens=25, completion_tokens=20, total_tokens=45),
        )

    architect_seen_prompts: list[str] = []

    def arch_handler(_sys: str, user_prompt: str, idx: int):
        architect_seen_prompts.append(user_prompt)
        # Holdout cases and reference solution must NEVER reach Architect
        assert "h1" not in user_prompt
        assert "-1000.5" not in user_prompt
        assert "hand_written" not in user_prompt
        if idx == 0:
            p = ArchitectPayload(
                refined_prompt="WORSE: always return zero.",
                changes_made=["Bad attempt"],
                targeted_failure="Wrong sign handling",
            )
        else:
            p = ArchitectPayload(
                refined_prompt="FIX_ALL: preserve signed arithmetic without abs().",
                changes_made=["Preserve negative signs"],
                targeted_failure="Negative numbers failed",
            )
        return p, "openai/gpt-oss-120b"

    mock = MockLLMClient(executor_handler=exec_handler, architect_handler=arch_handler)
    res = await CodePrompalexPipeline(mock, cfg).run("write add_floats", use_docker=True)

    assert len(architect_seen_prompts) == 2
    assert res.iterations[1].kept_prompt is False  # Worse mutation discarded!
    assert res.iterations[2].kept_prompt is True
    assert "FIX_ALL" in res.best_prompt
    assert res.best_train_score == 100.0
    assert res.holdout_report is not None
    assert res.holdout_report.best_holdout_score == 100.0
    assert "Verified by running 12 tests, 6 of them hidden." in res.verification_label

    bundle = CodeExportBundle.model_validate_json(export_code_bundle_json(res))
    assert bundle.spec.function_name == "add_floats"
    assert len(bundle.validated_train) == 6
    assert len(bundle.validated_holdout) == 6


def test_hand_written_code_tasks_all_valid(tmp_path, local_docker):
    cfg = make_test_config(tmp_path)
    tasks = load_code_tasks()
    assert len(tasks) == 8
    for task in tasks:
        assert len(task["cases"]) >= 8
        analysis = CodeAnalysisResult(
            spec=CodeSpec(**task["spec"]),
            train_cases=[CodeTestCase(**c) for c in task["cases"] if c["split"] == "train"],
            holdout_cases=[CodeTestCase(**c) for c in task["cases"] if c["split"] == "holdout"],
        )
        rep = verify_cases_against_reference_code(
            ref_code=task["reference_solution"],
            ref_model="hand_written",
            analysis=analysis,
            config=cfg,
            use_docker=True,
        )
        assert rep.reliable is True, (
            f"Task {task['id']} failed self-validation: {rep.discarded_cases}"
        )
        assert rep.discarded_cases == []


def test_extract_python_code_strips_unclosed_truncated_fence():
    truncated = "```python\ndef parse_csv_line(line: str) -> list[str]:\n    return []\n"
    extracted, single_ok = extract_python_code(truncated)
    assert single_ok is False
    assert extracted.startswith("def parse_csv_line")
    assert "```" not in extracted


def test_hand_written_hard_code_tasks_all_valid(tmp_path, local_docker):
    cfg = make_test_config(tmp_path)
    tasks = load_code_tasks(dataset="hard")
    assert len(tasks) == 8
    for task in tasks:
        assert len(task["cases"]) >= 10
        analysis = CodeAnalysisResult(
            spec=CodeSpec(**task["spec"]),
            train_cases=[CodeTestCase(**c) for c in task["cases"] if c["split"] == "train"],
            holdout_cases=[CodeTestCase(**c) for c in task["cases"] if c["split"] == "holdout"],
        )
        rep = verify_cases_against_reference_code(
            ref_code=task["reference_solution"],
            ref_model="hand_written",
            analysis=analysis,
            config=cfg,
            use_docker=True,
        )
        assert rep.reliable is True, (
            f"Hard task {task['id']} failed validation: {rep.discarded_cases}"
        )
        assert rep.discarded_cases == []


async def test_code_pipeline_circuit_breaker_override(tmp_path, local_docker):
    cfg = replace(make_test_config(tmp_path), circuit_breaker_seconds=0.0)
    mock = MockLLMClient()
    res_demo = await CodePrompalexPipeline(mock, cfg).run("write merge_intervals", use_docker=True)
    assert res_demo.stop_reason == "circuit_breaker"

    mock2 = MockLLMClient()
    res_bench = await CodePrompalexPipeline(mock2, cfg).run(
        "write merge_intervals",
        use_docker=True,
        use_analyzer_cache=False,
        circuit_breaker_seconds=30.0,
    )
    assert res_bench.stop_reason != "circuit_breaker"


async def test_ui_code_mode_renders_and_loads_cached_run(tmp_path, monkeypatch, local_docker):
    cfg = make_test_config(tmp_path)
    mock = MockLLMClient()
    await CodePrompalexPipeline(mock, cfg).run(
        "write a function that merges overlapping intervals", use_docker=True
    )

    monkeypatch.setenv("PROMPALEX_CACHE_DIR", str(cfg.cache_dir))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not at.exception

    # Top-level mode selector has Text | Media | Code
    assert list(at.radio[0].options) == ["Text", "Media", "Code"]

    at.radio[0].set_value("Code").run(timeout=15)
    assert not at.exception
    assert any("isolated Docker container" in c.value for c in at.caption)

    load_btn = next(b for b in at.button if b.label == "Load saved example")
    load_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Validated Test Suite" in s.value for s in at.subheader)
    assert any("Side-by-Side Proof" in s.value for s in at.subheader)
