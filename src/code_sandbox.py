"""AST safety scanner and Docker sandbox for untrusted Python code."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any
import uuid

from src.config import AppConfig
from src.schemas import CodeCaseRunResult, CodeHardChecks, CodeTestCase

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "requests",
        "urllib",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "multiprocessing",
        "threading",
        "_thread",
        "http",
        "ftplib",
        "smtplib",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
        "shelve",
        "sqlite3",
        "pty",
        "fcntl",
        "resource",
        "signal",
        "webbrowser",
        "builtins",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "__import__",
        "compile",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
    }
)

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__import__",
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "mkdir",
        "touch",
        "system",
        "popen",
    }
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNCLOSED_FENCE_RE = re.compile(r"^```(?:python|py)?\s*\n(.*)$", re.DOTALL | re.IGNORECASE)
MAX_SANDBOX_PIDS = 256
SANDBOX_UID = 65532

_HARNESS_SOURCE = """
import contextlib
import copy
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def _values_equal(actual, expected, rel_tol=1e-6, abs_tol=1e-6):
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(actual, bool):
        return False
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(float(expected)) and math.isnan(float(actual)):
            return True
        return math.isclose(float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(expected, list) and isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_values_equal(a, e, rel_tol, abs_tol) for a, e in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(actual[k], expected[k], rel_tol, abs_tol) for k in expected)
    return actual == expected

def _safe_json_val(val):
    try:
        json.dumps(val)
        return val
    except (TypeError, ValueError):
        return repr(val)

def main():
    payload = json.load(sys.stdin)
    func_name = payload["function_name"]
    cases = payload["cases"]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import solution
            fn = getattr(solution, func_name, None)
    except Exception as exc:
        print(json.dumps({"import_error": f"{type(exc).__name__}: {exc}", "results": []}))
        return
    if fn is None or not callable(fn):
        print(json.dumps({"import_error": f"Function '{func_name}' not found or not callable", "results": []}))
        return
    results = []
    for c in cases:
        t0 = time.perf_counter()
        args = copy.deepcopy(c["args"])
        expected = c["expected"]
        try:
            with contextlib.redirect_stdout(sys.stderr):
                actual = fn(*args)
            ok = _values_equal(actual, expected)
            err = "" if ok else f"Expected {expected!r}, got {actual!r}"
            results.append({
                "case_id": c["id"],
                "args": c["args"],
                "expected": expected,
                "actual": _safe_json_val(actual),
                "passed": bool(ok),
                "error": err,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        except Exception as exc:
            results.append({
                "case_id": c["id"],
                "args": c["args"],
                "expected": expected,
                "actual": None,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
    print(json.dumps({"import_error": "", "results": results}))

if __name__ == "__main__":
    main()
"""


class SandboxUnavailableError(RuntimeError):
    """Raised when the requested sandbox runner (e.g. Docker) is not available."""


def docker_available() -> bool:
    """Return whether Docker CLI and daemon are available to run untrusted Code Mode."""
    docker = shutil.which("docker")
    if docker is None:
        return False
    try:
        proc = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


@dataclass
class SandboxRunOutput:
    """Result of executing a candidate function across test cases inside the sandbox."""

    case_results: list[CodeCaseRunResult] = field(default_factory=list)
    passed_count: int = 0
    total_count: int = 0
    timed_out: bool = False
    error: str = ""
    raw_stdout: str = ""


def extract_python_code(raw_output: str) -> tuple[str, bool]:
    """Extract a single Python code block from model output.

    Returns (code, single_code_block_ok).
    """
    blocks = _CODE_BLOCK_RE.findall(raw_output or "")
    if len(blocks) == 1:
        return blocks[0].strip(), True
    if len(blocks) > 1:
        return blocks[0].strip(), False
    stripped = (raw_output or "").strip()
    unclosed = _UNCLOSED_FENCE_RE.match(stripped)
    if unclosed:
        # Unclosed markdown fence (e.g. output truncated mid-block): strip opening fence line.
        return unclosed.group(1).strip(), False
    return stripped, bool(stripped)


def _parse_expected_arity(expected_sig: str, expected_func: str) -> tuple[int, int, bool]:
    """Return (min_positional, max_positional, has_vararg) from a signature string."""
    cleaned = expected_sig.strip()
    if not cleaned.startswith("def "):
        cleaned = f"def {expected_func}({cleaned.lstrip('(').rstrip(')')})"
    if not cleaned.endswith(":"):
        cleaned += ":"
    sig_tree = ast.parse(f"{cleaned}\n    pass")
    fn = next((n for n in sig_tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return 0, 999, True
    pos_count = len(fn.args.posonlyargs) + len(fn.args.args)
    min_pos = pos_count - len(fn.args.defaults)
    has_vararg = fn.args.vararg is not None
    max_pos = 999 if has_vararg else pos_count
    return max(0, min_pos), max_pos, has_vararg


def _is_write_open_call(node: ast.Call) -> bool:
    """Check if an open(...) call specifies a write/append/create/update mode or dynamic mode."""
    mode_node: ast.AST | None = None
    if len(node.args) >= 2:
        mode_node = node.args[1]
    else:
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
                break
    if mode_node is None:
        return False  # Default open(path) is read-only
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return any(ch in mode_node.value for ch in ("w", "a", "x", "+"))
    return True  # Dynamic/unknown mode rejected


def scan_python_code(
    code: str,
    *,
    expected_func: str,
    expected_sig: str,
    single_code_block: bool = True,
    hard_weight: float = 20.0,
) -> CodeHardChecks:
    """Perform AST hard checks: compilation, signature, forbidden imports/calls, side effects."""
    violations: list[str] = []
    if not single_code_block:
        violations.append("Output contained multiple markdown code blocks instead of one")

    if not code.strip():
        return CodeHardChecks(
            compiles=False,
            correct_signature=False,
            no_forbidden_imports_or_calls=False,
            no_top_level_side_effects=False,
            single_code_block=single_code_block,
            violations=["Empty Python code"],
            score=0.0,
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return CodeHardChecks(
            compiles=False,
            correct_signature=False,
            no_forbidden_imports_or_calls=False,
            no_top_level_side_effects=False,
            single_code_block=single_code_block,
            violations=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            score=0.0,
        )

    compiles = True

    # 2. Correct function name & compatible parameter arity
    correct_signature = False
    target_fn = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == expected_func),
        None,
    )
    if target_fn is None:
        violations.append(f"Missing top-level function '{expected_func}'")
    else:
        try:
            exp_min, exp_max, _ = _parse_expected_arity(expected_sig, expected_func)
        except SyntaxError:
            exp_min, exp_max = 0, 999
        fn_pos = len(target_fn.args.posonlyargs) + len(target_fn.args.args)
        fn_min = fn_pos - len(target_fn.args.defaults)
        fn_max = 999 if target_fn.args.vararg is not None else fn_pos
        if fn_min <= exp_min and fn_max >= (exp_min if exp_max == 999 else exp_max):
            correct_signature = True
        else:
            violations.append(
                f"Signature mismatch for '{expected_func}': expected {exp_min}..{exp_max} "
                f"positional args, got {fn_min}..{fn_max}"
            )

    # 3. Forbidden imports and calls across the entire AST
    safety_violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in FORBIDDEN_MODULES:
                    safety_violations.append(f"Forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in FORBIDDEN_MODULES:
                safety_violations.append(f"Forbidden import from '{node.module}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                safety_violations.append(f"Forbidden attribute '{node.attr}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in FORBIDDEN_CALLS:
                    safety_violations.append(f"Forbidden call '{fname}()'")
                elif fname == "open" and _is_write_open_call(node):
                    safety_violations.append("Forbidden open() in write/append/dynamic mode")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in FORBIDDEN_CALLS:
                    safety_violations.append(f"Forbidden call '.{node.func.attr}()'")
                elif node.func.attr == "open" and _is_write_open_call(node):
                    safety_violations.append("Forbidden open() in write/append/dynamic mode")

    no_forbidden = len(safety_violations) == 0
    violations.extend(dict.fromkeys(safety_violations))

    # 4. Definition-time and top-level expressions are quality checks, not isolation.
    side_effects: list[str] = []

    def contains_call(node: ast.AST | None) -> bool:
        return node is not None and any(isinstance(child, ast.Call) for child in ast.walk(node))

    def check_definition_time(stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        if stmt.decorator_list:
            side_effects.append("Definition-time decorator execution detected")
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = [*stmt.args.defaults, *(value for value in stmt.args.kw_defaults if value)]
            defaults.extend(
                arg.annotation
                for arg in [*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs]
                if arg.annotation is not None
            )
            if stmt.returns is not None:
                defaults.append(stmt.returns)
            if any(contains_call(expression) for expression in defaults):
                side_effects.append("Definition-time default or annotation call detected")
        else:
            if any(contains_call(base) for base in stmt.bases) or any(
                contains_call(keyword.value) for keyword in stmt.keywords
            ):
                side_effects.append("Definition-time class base or keyword call detected")
            for class_stmt in stmt.body:
                if isinstance(class_stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    check_definition_time(class_stmt)
                elif isinstance(class_stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
                    continue
                elif isinstance(class_stmt, ast.Expr):
                    if not (
                        isinstance(class_stmt.value, ast.Constant)
                        and isinstance(class_stmt.value.value, str)
                    ):
                        side_effects.append("Executable expression in top-level class body")
                elif isinstance(class_stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    value = getattr(class_stmt, "value", None)
                    if contains_call(value):
                        side_effects.append("Call in top-level class body assignment")
                else:
                    side_effects.append(
                        f"Executable '{type(class_stmt).__name__}' in top-level class body"
                    )

    for stmt in tree.body:
        if isinstance(
            stmt,
            (
                ast.Import,
                ast.ImportFrom,
                ast.Pass,
            ),
        ):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            check_definition_time(stmt)
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # module docstring
            side_effects.append("Top-level executable expression detected")
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            if contains_call(stmt.value):
                side_effects.append("Call in top-level assignment")
        elif isinstance(stmt, ast.If):
            # Reject top-level executable if-blocks unless strictly empty main guard
            is_main_guard = (
                isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name)
                and stmt.test.left.id == "__name__"
            )
            if not is_main_guard:
                side_effects.append("Top-level conditional execution detected")
            else:
                for sub in stmt.body:
                    if not isinstance(sub, ast.Pass):
                        side_effects.append("Top-level __main__ block executes code")
                        break
        else:
            side_effects.append(f"Top-level statement '{type(stmt).__name__}' detected")

    # Also reject print() inside the function? Prompt specifies "no top-level side effects like input() or prints";
    # keep input() banned everywhere (caught above in FORBIDDEN_CALLS) and top-level print/calls caught here.
    no_top_level_side_effects = len(side_effects) == 0
    violations.extend(dict.fromkeys(side_effects))

    passed_checks = [
        compiles,
        correct_signature,
        no_forbidden,
        no_top_level_side_effects,
    ]
    score = (
        0.0
        if not single_code_block
        else round(hard_weight * (sum(1 for c in passed_checks if c) / len(passed_checks)), 2)
    )

    return CodeHardChecks(
        compiles=compiles,
        correct_signature=correct_signature,
        no_forbidden_imports_or_calls=no_forbidden,
        no_top_level_side_effects=no_top_level_side_effects,
        single_code_block=single_code_block,
        violations=violations,
        score=score,
    )


def build_docker_command(
    work_dir: Path,
    image: str,
    *,
    container_name: str | None = None,
    memory: str = "256m",
    cpus: str = "1.0",
    pids_limit: int = 64,
) -> list[str]:
    """Construct the hardened Docker command for running untrusted candidate code."""
    if not 1 <= pids_limit <= MAX_SANDBOX_PIDS:
        raise ValueError(f"pids_limit must be between 1 and {MAX_SANDBOX_PIDS}")
    command = [
        "docker",
        "run",
        "--network",
        "none",
        "--read-only",
        "--user",
        f"{SANDBOX_UID}:{SANDBOX_UID}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        str(pids_limit),
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size=64m,uid={SANDBOX_UID},gid={SANDBOX_UID}",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--cpus",
        cpus,
        "-v",
        f"{work_dir}:/work:ro",
        "-w",
        "/work",
        image,
        "python",
        "-I",
        "/work/_harness.py",
    ]
    if container_name:
        command[2:2] = ["--name", container_name]
    return command


def _run_bounded(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    input_bytes: bytes,
    timeout_s: float,
    max_output_bytes: int,
) -> tuple[int, bytes, bytes, bool, bool]:
    """Run a process while retaining at most max_output_bytes across both streams."""
    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    output = {"stdout": bytearray(), "stderr": bytearray()}
    output_size = 0
    lock = threading.Lock()
    exceeded = threading.Event()
    reader_errors: list[Exception] = []

    def drain(name: str, stream) -> None:
        nonlocal output_size
        try:
            while chunk := stream.read(4096):
                with lock:
                    available = max_output_bytes - output_size
                    if available > 0:
                        output[name].extend(chunk[:available])
                        output_size += min(len(chunk), available)
                    if len(chunk) > available:
                        exceeded.set()
                if exceeded.is_set():
                    try:
                        proc.kill()
                    except OSError:
                        pass
        except Exception as exc:
            with lock:
                reader_errors.append(exc)
            try:
                proc.kill()
            except OSError:
                pass

    readers = [
        threading.Thread(target=drain, args=("stdout", proc.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", proc.stderr), daemon=True),
    ]
    timed_out = False
    try:
        for reader in readers:
            reader.start()
        try:
            proc.stdin.write(input_bytes)
            proc.stdin.flush()
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            raise RuntimeError("Sandbox process failed while receiving test data") from None
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait()
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()
        for reader in readers:
            if reader.ident is not None:
                reader.join()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
    if reader_errors:
        raise RuntimeError("Sandbox process failed while collecting output") from None
    return (
        proc.returncode,
        bytes(output["stdout"]),
        bytes(output["stderr"]),
        timed_out,
        exceeded.is_set(),
    )


def _remove_timed_out_container(name: str, env: dict[str, str]) -> str:
    """Force-remove a named container after either successful or failed execution."""
    try:
        cleanup = subprocess.run(
            ["docker", "rm", "--force", "--volumes", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5.0,
            check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "Container cleanup failed; Docker may retain a stopped container."
    if cleanup.returncode != 0:
        return "Container cleanup failed; Docker may retain a stopped container."
    return ""


def _parse_harness_output(
    stdout_text: str,
    cases: list[CodeTestCase],
) -> list[CodeCaseRunResult]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Harness JSON contains a duplicate object key")
            result[key] = value
        return result

    def values_match(actual: Any, expected: Any) -> bool:
        if isinstance(expected, bool):
            return isinstance(actual, bool) and actual is expected
        if isinstance(actual, bool):
            return False
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6)
        if isinstance(expected, list) and isinstance(actual, list):
            return len(actual) == len(expected) and all(
                values_match(got, wanted) for got, wanted in zip(actual, expected, strict=True)
            )
        if isinstance(expected, dict) and isinstance(actual, dict):
            return set(actual) == set(expected) and all(
                values_match(actual[key], expected[key]) for key in expected
            )
        return actual == expected

    def submitted_values_match(actual: Any, expected: Any) -> bool:
        try:
            return json.dumps(
                actual, ensure_ascii=False, allow_nan=False, sort_keys=True
            ) == json.dumps(expected, ensure_ascii=False, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError):
            return False

    try:
        parsed = json.loads(
            stdout_text,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError:
        raise ValueError("Harness output was not one complete JSON document") from None
    if not isinstance(parsed, dict) or set(parsed) != {"import_error", "results"}:
        raise ValueError("Harness output has an unexpected structure")
    if not isinstance(parsed["import_error"], str) or not isinstance(parsed["results"], list):
        raise ValueError("Harness output fields have invalid types")
    if parsed["import_error"]:
        raise ValueError("Candidate module failed to load inside the sandbox")

    raw_results = parsed["results"]
    if len(raw_results) != len(cases):
        raise ValueError("Harness returned an incomplete or unexpected number of results")

    expected_ids = [case.id for case in cases]
    actual_ids: list[str] = []
    results: list[CodeCaseRunResult] = []
    row_keys = {"case_id", "args", "expected", "actual", "passed", "error", "elapsed_ms"}
    cases_by_id = {case.id: case for case in cases}
    for row in raw_results:
        if not isinstance(row, dict) or set(row) != row_keys:
            raise ValueError("Harness returned a malformed test result")
        case_id = row["case_id"]
        if not isinstance(case_id, str) or case_id not in cases_by_id:
            raise ValueError("Harness returned an unexpected test case ID")
        actual_ids.append(case_id)
        case = cases_by_id[case_id]
        if not submitted_values_match(row["args"], case.args) or not submitted_values_match(
            row["expected"], case.expected
        ):
            raise ValueError("Harness result did not match the submitted test case")
        if not isinstance(row["passed"], bool) or not isinstance(row["error"], str):
            raise ValueError("Harness result fields have invalid types")
        elapsed_ms = row["elapsed_ms"]
        if (
            isinstance(elapsed_ms, bool)
            or not isinstance(elapsed_ms, (int, float))
            or not math.isfinite(elapsed_ms)
            or elapsed_ms < 0
        ):
            raise ValueError("Harness result has an invalid elapsed time")
        if row["passed"] and row["error"]:
            raise ValueError("Passing harness result included an error")
        if row["passed"] and not values_match(row["actual"], case.expected):
            raise ValueError("Passing harness result did not match the expected value")
        if not row["passed"] and not row["error"]:
            raise ValueError("Failed harness result omitted its error")
        results.append(CodeCaseRunResult(**row))

    if len(set(actual_ids)) != len(actual_ids):
        raise ValueError("Harness returned duplicate test case IDs")
    if actual_ids != expected_ids:
        raise ValueError("Harness result IDs did not match submitted test cases")
    return results


def run_code_in_sandbox(
    code: str,
    func_name: str,
    cases: list[CodeTestCase],
    config: AppConfig,
    *,
    use_docker: bool = False,
) -> SandboxRunOutput:
    """Execute candidate Python code against data test cases in an isolated temp dir."""
    if not use_docker:
        raise SandboxUnavailableError(
            "Code Mode requires Docker because subprocess execution is not a security boundary."
        )
    if not cases:
        return SandboxRunOutput(error="No test cases provided")
    case_ids = [case.id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        return SandboxRunOutput(total_count=len(cases), error="Test case IDs must be unique")

    with tempfile.TemporaryDirectory(prefix="prompalex_code_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(code, encoding="utf-8")
        cases_payload = {
            "function_name": func_name,
            "cases": [{"id": c.id, "args": c.args, "expected": c.expected} for c in cases],
        }
        (tmp_path / "_harness.py").write_text(_HARNESS_SOURCE, encoding="utf-8")

        if not docker_available():
            raise SandboxUnavailableError(
                "Docker CLI not found in PATH; install Docker to use Code Mode."
            )
        container_name = f"prompalex-{uuid.uuid4().hex}"
        cmd = build_docker_command(
            tmp_path,
            config.code_docker_image,
            container_name=container_name,
            pids_limit=config.code_sandbox_pids_limit,
        )
        child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        result: SandboxRunOutput
        try:
            try:
                (
                    returncode,
                    raw_stdout_bytes,
                    _raw_stderr_bytes,
                    timed_out,
                    output_exceeded,
                ) = _run_bounded(
                    cmd,
                    cwd=tmp_path,
                    env=child_env,
                    input_bytes=json.dumps(cases_payload, ensure_ascii=False).encode("utf-8"),
                    timeout_s=config.code_sandbox_timeout_seconds,
                    max_output_bytes=config.code_sandbox_max_output_bytes,
                )
                if timed_out:
                    result = SandboxRunOutput(
                        total_count=len(cases),
                        timed_out=True,
                        error=f"Execution timed out after {config.code_sandbox_timeout_seconds:.1f}s",
                    )
                elif output_exceeded:
                    result = SandboxRunOutput(
                        total_count=len(cases),
                        error=f"Output exceeded {config.code_sandbox_max_output_bytes} byte limit",
                    )
                elif returncode != 0:
                    result = SandboxRunOutput(
                        total_count=len(cases),
                        error=f"Sandbox process exited with status {returncode}",
                    )
                else:
                    stdout_text = raw_stdout_bytes.decode("utf-8", errors="strict")
                    results = _parse_harness_output(stdout_text, cases)
                    result = SandboxRunOutput(
                        case_results=results,
                        passed_count=sum(1 for case_result in results if case_result.passed),
                        total_count=len(cases),
                        raw_stdout=stdout_text,
                    )
            except UnicodeDecodeError:
                result = SandboxRunOutput(
                    total_count=len(cases),
                    error="Sandbox output was not valid UTF-8",
                )
            except ValueError as exc:
                result = SandboxRunOutput(total_count=len(cases), error=str(exc))
            except Exception:
                result = SandboxRunOutput(
                    total_count=len(cases),
                    error="Sandbox process launch, communication, or output collection failed",
                )
        finally:
            try:
                cleanup_error = _remove_timed_out_container(container_name, child_env)
            except Exception:
                cleanup_error = "Container cleanup failed; Docker may retain a stopped container."

        if cleanup_error:
            combined_error = f"{result.error}; {cleanup_error}" if result.error else cleanup_error
            return SandboxRunOutput(total_count=len(cases), error=combined_error)
        return result
