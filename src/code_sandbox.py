"""AST safety scanner and isolated subprocess / optional Docker sandbox for untrusted Python code."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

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

_HARNESS_SOURCE = """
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
    with open("cases.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    func_name = payload["function_name"]
    cases = payload["cases"]
    try:
        import solution
    except Exception as exc:
        print(json.dumps({"import_error": f"{type(exc).__name__}: {exc}", "results": []}))
        return
    fn = getattr(solution, func_name, None)
    if fn is None or not callable(fn):
        print(json.dumps({"import_error": f"Function '{func_name}' not found or not callable", "results": []}))
        return
    results = []
    for c in cases:
        t0 = time.perf_counter()
        args = copy.deepcopy(c["args"])
        expected = c["expected"]
        try:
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
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                safety_violations.append(f"Forbidden call '.{node.func.attr}()'")

    no_forbidden = len(safety_violations) == 0
    violations.extend(dict.fromkeys(safety_violations))

    # 4. Top-level side effects (prints, inputs, top-level execution)
    side_effects: list[str] = []
    for stmt in tree.body:
        if isinstance(
            stmt,
            (
                ast.Import,
                ast.ImportFrom,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Pass,
            ),
        ):
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # module docstring
            if isinstance(stmt.value, ast.Call):
                side_effects.append("Top-level function call / print / input detected")
            else:
                side_effects.append("Top-level expression side effect detected")
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            val = stmt.value
            if val is not None and any(isinstance(n, ast.Call) for n in ast.walk(val)):
                # Allow simple typing constructors? Flag print/input or arbitrary calls
                for n in ast.walk(val):
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                        if n.func.id in {"print", "input"}:
                            side_effects.append(f"Top-level '{n.func.id}()' side effect")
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
    score = round(hard_weight * (sum(1 for c in passed_checks if c) / len(passed_checks)), 2)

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
    memory: str = "256m",
    cpus: str = "1.0",
) -> list[str]:
    """Construct the hardened Docker command for running untrusted candidate code."""
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--memory",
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


def run_code_in_sandbox(
    code: str,
    func_name: str,
    cases: list[CodeTestCase],
    config: AppConfig,
    *,
    use_docker: bool = False,
) -> SandboxRunOutput:
    """Execute candidate Python code against data test cases in an isolated temp dir."""
    if not cases:
        return SandboxRunOutput(error="No test cases provided")

    with tempfile.TemporaryDirectory(prefix="prompalex_code_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(code, encoding="utf-8")
        (tmp_path / "_harness.py").write_text(_HARNESS_SOURCE, encoding="utf-8")
        cases_payload = {
            "function_name": func_name,
            "cases": [{"id": c.id, "args": c.args, "expected": c.expected} for c in cases],
        }
        (tmp_path / "cases.json").write_text(
            json.dumps(cases_payload, ensure_ascii=False), encoding="utf-8"
        )

        if use_docker:
            if shutil.which("docker") is None:
                raise SandboxUnavailableError(
                    "Docker CLI not found in PATH; install Docker or omit --docker to use subprocess sandbox."
                )
            cmd = build_docker_command(tmp_path, config.code_docker_image)
        else:
            cmd = [sys.executable, "-I", str(tmp_path / "_harness.py")]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_path),
                env={"PYTHONIOENCODING": "utf-8"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=config.code_sandbox_timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return SandboxRunOutput(
                case_results=[
                    CodeCaseRunResult(
                        case_id=c.id,
                        args=c.args,
                        expected=c.expected,
                        actual=None,
                        passed=False,
                        error=f"Execution timed out after {config.code_sandbox_timeout_seconds:.1f}s",
                    )
                    for c in cases
                ],
                passed_count=0,
                total_count=len(cases),
                timed_out=True,
                error=f"Execution timed out after {config.code_sandbox_timeout_seconds:.1f}s",
            )
        except OSError as exc:
            return SandboxRunOutput(
                total_count=len(cases),
                error=f"Sandbox launch error: {exc}",
            )

        max_bytes = config.code_sandbox_max_output_bytes
        raw_stdout_bytes = (proc.stdout or b"")[:max_bytes]
        raw_stderr_bytes = (proc.stderr or b"")[:max_bytes]
        stdout_text = raw_stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = raw_stderr_bytes.decode("utf-8", errors="replace").strip()

        if len(proc.stdout or b"") > max_bytes:
            return SandboxRunOutput(
                total_count=len(cases),
                error=f"Output exceeded {max_bytes} byte limit",
                raw_stdout=stdout_text,
            )

        if proc.returncode != 0 and not stdout_text:
            return SandboxRunOutput(
                total_count=len(cases),
                error=stderr_text or f"Child exited with status {proc.returncode}",
            )

        last_line = stdout_text.splitlines()[-1] if stdout_text else ""
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError:
            return SandboxRunOutput(
                total_count=len(cases),
                error=f"Malformed harness output: {stdout_text[:200]} {stderr_text[:200]}".strip(),
                raw_stdout=stdout_text,
            )

        if parsed.get("import_error"):
            err_msg = str(parsed["import_error"])
            return SandboxRunOutput(
                case_results=[
                    CodeCaseRunResult(
                        case_id=c.id,
                        args=c.args,
                        expected=c.expected,
                        actual=None,
                        passed=False,
                        error=err_msg,
                    )
                    for c in cases
                ],
                passed_count=0,
                total_count=len(cases),
                error=err_msg,
            )

        results = [CodeCaseRunResult(**item) for item in parsed.get("results", [])]
        passed_count = sum(1 for r in results if r.passed)
        return SandboxRunOutput(
            case_results=results,
            passed_count=passed_count,
            total_count=len(cases),
            timed_out=False,
            error="",
            raw_stdout=stdout_text,
        )
