"""
Unified Domain Verifier Suite for Pool A (Python, Godot 4.7) and Pool B
(HTML/CSS Web UI, Interactive JS, Java, MATLAB/Octave).
"""
import ast
import atexit
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple


_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "WINDIR",
    # Windows platform.machine() uses these when WMI is unavailable.
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_ARCHITEW6432",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
)


def _clean_subprocess_env() -> Dict[str, str]:
    """Minimal sanitized environment for generated-code verification subprocesses."""
    env: Dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_PROXY": "*",
        "HTTP_PROXY": "",
        "HTTPS_PROXY": "",
    }
    for k in _SAFE_ENV_KEYS:
        val = os.environ.get(k)
        if val:
            env[k] = val
    return env


def _posix_rlimit_preexec(timeout_sec: float) -> Optional[Callable[[], None]]:
    """Returns a POSIX resource-limit preexec hook on Unix; None on Windows."""
    if os.name == "nt":
        return None

    def _apply() -> None:
        try:
            import resource
            cpu_limit = max(1, int(timeout_sec) + 1)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        except Exception:
            pass

    return _apply


FORBIDDEN_CALL_NAMES = {"eval", "exec", "compile", "__import__", "open", "input"}
FORBIDDEN_ATTR_PATHS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
    ("shutil", "rmtree"),
}
FORBIDDEN_MODULES = {"subprocess", "socket", "ctypes", "pty", "ftplib", "telnetlib"}


@dataclass
class VerificationResult:
    ast_valid: bool
    tests_passed: bool
    error: Optional[str] = None


def _check_balanced_delimiters(code: str, line_comment: Optional[str] = "//") -> Optional[str]:
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: List[str] = []
    in_single = False
    in_double = False
    in_backtick = False
    in_line_comment = False
    in_block_comment = False
    escape = False
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if escape:
            escape = False
            i += 1
            continue
        if (in_single or in_double or in_backtick) and ch == "\\":
            escape = True
            i += 1
            continue
        if not (in_single or in_double or in_backtick):
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if line_comment == "//" and ch == "/" and nxt == "/":
                in_line_comment = True
                i += 2
                continue
            if line_comment in ("#", "%") and ch == line_comment:
                in_line_comment = True
                i += 1
                continue
        if ch == "'" and not in_double and not in_backtick:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single and not in_backtick:
            in_double = not in_double
            i += 1
            continue
        if ch == "`" and not in_single and not in_double:
            in_backtick = not in_backtick
            i += 1
            continue
        if in_single or in_double or in_backtick:
            i += 1
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return f"Unbalanced delimiter '{ch}'"
        i += 1
    if stack:
        return f"Unclosed delimiter expecting '{stack[-1]}'"
    return None


# ==============================================================================
# POOL A: PYTHON & GODOT 4.7
# ==============================================================================
def check_python_ast_safety(code: str) -> Tuple[bool, Optional[str]]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    return False, f"SecurityViolation: forbidden import '{root_mod}'"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_MODULES:
                return False, f"SecurityViolation: forbidden import from '{root_mod}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False, f"SecurityViolation: forbidden builtin call '{node.func.id}()'"
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in FORBIDDEN_ATTR_PATHS:
                    return False, f"SecurityViolation: forbidden call '{pair[0]}.{pair[1]}()'"

    return True, None


STDLIB_SANDBOX_PRELUDE = (
    "import math, re, heapq, bisect, itertools, collections, functools, operator, statistics, string\n"
    "from collections import Counter, defaultdict, deque\n"
    "from typing import List, Dict, Tuple, Set, Optional, Any\n"
    "try:\n"
    "    import numpy as np\n"
    "except ImportError:\n"
    "    pass\n"
)

PANDAS_SANDBOX_PRELUDE = (
    "try:\n"
    "    import pandas as pd\n"
    "except ImportError:\n"
    "    pass\n"
)


def _sandbox_prelude_for(sources: List[str], timeout_sec: float) -> Tuple[str, float]:
    """Loads pandas only when candidate code or tests reference `pd`/`pandas` to avoid cold-import timeouts."""
    if any(re.search(r"\b(?:pd|pandas)\b", s) for s in sources if s):
        return STDLIB_SANDBOX_PRELUDE + PANDAS_SANDBOX_PRELUDE, max(timeout_sec, 5.0)
    return STDLIB_SANDBOX_PRELUDE, timeout_sec


def verify_python_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    ast_ok, ast_err = check_python_ast_safety(code)
    if not ast_ok:
        return VerificationResult(ast_valid=False, tests_passed=False, error=ast_err)

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
    if not tests:
        return VerificationResult(ast_valid=True, tests_passed=True, error=None)

    if os.getenv("NCM_BWRAP_VERIFY", "0").strip() == "1":
        from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap
        b_res = verify_python_candidate_bwrap(
            code, tests, timeout_s=max(float(timeout_sec), 10.0),
            toolchain=os.getenv("NCM_BWRAP_TOOLCHAIN") or None,
        )
        return VerificationResult(
            ast_valid=bool(b_res.get("ast_valid", True)),
            tests_passed=bool(b_res.get("tests_passed", False)),
            error=b_res.get("error"),
        )

    prelude, eff_timeout = _sandbox_prelude_for([code, *tests], timeout_sec)
    harness_script = (
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {}\n"
        f"exec({prelude!r}, ns)\n"
        "exec(payload['code'], ns)\n"
        "for stmt in payload['tests']:\n"
        "    exec(stmt, ns)\n"
    )
    payload = json.dumps({"code": code, "tests": tests})

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness_script],
                input=payload,
                text=True,
                capture_output=True,
                timeout=eff_timeout,
                cwd=tmpdir,
                env=_clean_subprocess_env(),
                preexec_fn=_posix_rlimit_preexec(eff_timeout),
            )
    except subprocess.TimeoutExpired:
        return VerificationResult(
            ast_valid=True,
            tests_passed=False,
            error=f"TimeoutError: sandbox execution exceeded {eff_timeout:.1f}s",
        )

    if proc.returncode == 0:
        return VerificationResult(ast_valid=True, tests_passed=True, error=None)

    stderr_lines = [line for line in proc.stderr.strip().splitlines() if line.strip()]
    short_err = stderr_lines[-1] if stderr_lines else "AssertionError / RuntimeError in sandbox"
    return VerificationResult(ast_valid=True, tests_passed=False, error=short_err)


def verify_python_candidates_batch(
    candidates: List[str],
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> List[VerificationResult]:
    """
    Verifies N Python candidates in a single isolated `python -I` subprocess invocation,
    isolating candidate stdout/stderr so `print()` never corrupts the JSON IPC channel.
    Falls back to per-candidate isolation if the batch subprocess hits a timeout.
    """
    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
    results: List[Optional[VerificationResult]] = [None] * len(candidates)
    valid_indices: List[int] = []

    for idx, code in enumerate(candidates):
        ast_ok, ast_err = check_python_ast_safety(code)
        if not ast_ok:
            results[idx] = VerificationResult(ast_valid=False, tests_passed=False, error=ast_err)
        elif not tests:
            results[idx] = VerificationResult(ast_valid=True, tests_passed=True, error=None)
        else:
            valid_indices.append(idx)

    if not valid_indices:
        return [r for r in results if r is not None]

    if os.getenv("NCM_BWRAP_VERIFY", "0").strip() == "1":
        from runtime.engine.latent_coarse_judge import dedupe_and_prune_before_sandbox
        plan = dedupe_and_prune_before_sandbox([candidates[i] for i in valid_indices])
        canon_results: Dict[int, VerificationResult] = {}
        for local_idx in plan.unique_valid_indices:
            orig_idx = valid_indices[local_idx]
            vr = verify_python_candidate(candidates[orig_idx], unit_tests=tests, timeout_sec=max(timeout_sec, 10.0))
            canon_results[local_idx] = vr
            results[orig_idx] = vr
        for dup_local, canon_local in plan.duplicate_to_canonical.items():
            results[valid_indices[dup_local]] = canon_results[canon_local]
        for err_local, err_msg in plan.syntax_invalid_errors.items():
            results[valid_indices[err_local]] = VerificationResult(ast_valid=False, tests_passed=False, error=err_msg)
        return [r for r in results if r is not None]

    valid_codes = [candidates[i] for i in valid_indices]
    need_pandas = any(re.search(r"\b(?:pd|pandas)\b", s) for s in (valid_codes + tests) if s)
    _, eff_timeout = _sandbox_prelude_for(valid_codes + tests, timeout_sec)
    if need_pandas:
        eff_timeout = max(eff_timeout, 6.0)

    batch_out = _PERSISTENT_SANDBOX.run_batch(valid_codes, tests, need_pandas=need_pandas, timeout_sec=eff_timeout)
    if batch_out is not None and len(batch_out) == len(valid_indices):
        for idx, item in zip(valid_indices, batch_out):
            results[idx] = VerificationResult(
                ast_valid=True,
                tests_passed=bool(item.get("passed", False)),
                error=item.get("error"),
            )
        return [r for r in results if r is not None]

    # Fallback: isolate each AST-valid candidate individually if a batch candidate timed out or crashed
    fallback_timeout = max(eff_timeout, 1.5)
    for idx in valid_indices:
        results[idx] = verify_python_candidate(candidates[idx], unit_tests=tests, timeout_sec=fallback_timeout)
    return [r for r in results if r is not None]


_PERSISTENT_WORKER_MARKER = "__NCM_PERSIST_JSON__:"
_PERSISTENT_WORKER_CODE = (
    "import contextlib, io, json, sys\n"
    f"_BASE_PRELUDE = {STDLIB_SANDBOX_PRELUDE!r}\n"
    f"_PD_PRELUDE = {PANDAS_SANDBOX_PRELUDE!r}\n"
    "_BASE_NS = {}\n"
    "exec(_BASE_PRELUDE, _BASE_NS)\n"
    "_PD_READY = False\n"
    "for _raw in sys.stdin:\n"
    "    _line = _raw.strip()\n"
    "    if not _line:\n"
    "        continue\n"
    "    _req = json.loads(_line)\n"
    "    if _req.get('need_pandas') and not _PD_READY:\n"
    "        exec(_PD_PRELUDE, _BASE_NS)\n"
    "        _PD_READY = True\n"
    "    _tests = _req.get('tests') or []\n"
    "    _probes = _req.get('probes')\n"
    "    _out = []\n"
    "    if _probes is not None:\n"
    "        def _norm_val(_v):\n"
    "            if isinstance(_v, float):\n"
    "                return round(_v, 5)\n"
    "            if isinstance(_v, tuple):\n"
    "                return [_norm_val(x) for x in _v]\n"
    "            if isinstance(_v, list):\n"
    "                return [_norm_val(x) for x in _v]\n"
    "            if isinstance(_v, dict):\n"
    "                return sorted([[repr(k), _norm_val(val)] for k, val in _v.items()])\n"
    "            return _v\n"
    "        for _code in _req['codes']:\n"
    "            _ns = dict(_BASE_NS)\n"
    "            _row_res = []\n"
    "            try:\n"
    "                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
    "                    exec(_code, _ns)\n"
    "            except (Exception, SystemExit):\n"
    "                _out.append([[False, None] for _ in _probes])\n"
    "                continue\n"
    "            for _p in _probes:\n"
    "                try:\n"
    "                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
    "                        _val = eval(_p, _ns)\n"
    "                    _row_res.append([True, json.dumps(_norm_val(_val), default=repr, sort_keys=True)])\n"
    "                except (Exception, SystemExit):\n"
    "                    _row_res.append([False, None])\n"
    "            _out.append(_row_res)\n"
    "    else:\n"
    "        for _code in _req['codes']:\n"
    "            _ns = dict(_BASE_NS)\n"
    "            try:\n"
    "                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
    "                    exec(_code, _ns)\n"
    "                    for _stmt in _tests:\n"
    "                        exec(_stmt, _ns)\n"
    "                _out.append({'passed': True, 'error': None})\n"
    "            except (Exception, SystemExit) as _exc:\n"
    "                _out.append({'passed': False, 'error': f'{type(_exc).__name__}: {_exc}' if str(_exc) else type(_exc).__name__})\n"
    f"    sys.stdout.write({_PERSISTENT_WORKER_MARKER!r} + json.dumps(_out) + '\\n')\n"
    "    sys.stdout.flush()\n"
)


class _PersistentPythonSandbox:
    """Keeps one warm `python -I` sandbox process alive so stdlib/pandas imports run once across batches."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._workdir: Optional[tempfile.TemporaryDirectory] = None

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            if self._workdir is not None:
                try:
                    self._workdir.cleanup()
                except Exception:
                    pass
            self._workdir = tempfile.TemporaryDirectory()
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", _PERSISTENT_WORKER_CODE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=self._workdir.name,
                env=_clean_subprocess_env(),
            )
        return self._proc

    def shutdown(self) -> None:
        proc = self._proc
        workdir = self._workdir
        self._proc = None
        self._workdir = None
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        if workdir is not None:
            try:
                workdir.cleanup()
            except Exception:
                pass

    def run_batch(
        self,
        codes: List[str],
        tests: List[str],
        need_pandas: bool,
        timeout_sec: float,
        probes: Optional[List[str]] = None,
    ) -> Optional[List]:
        req: dict = {"codes": codes, "tests": tests, "need_pandas": need_pandas}
        if probes is not None:
            req["probes"] = probes
        payload = json.dumps(req) + "\n"
        with self._lock:
            try:
                proc = self._ensure_worker()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(payload)
                proc.stdin.flush()

                done = threading.Event()
                holder: List[Optional[str]] = [None]

                def _read_line() -> None:
                    try:
                        while True:
                            ln = proc.stdout.readline()
                            if not ln or _PERSISTENT_WORKER_MARKER in ln:
                                holder[0] = ln
                                break
                    except Exception:
                        holder[0] = None
                    finally:
                        done.set()

                reader = threading.Thread(target=_read_line, daemon=True)
                reader.start()
                if not done.wait(timeout=timeout_sec):
                    self.shutdown()
                    return None
                line = holder[0]
                if not line or _PERSISTENT_WORKER_MARKER not in line:
                    self.shutdown()
                    return None
                raw_json = line.split(_PERSISTENT_WORKER_MARKER, 1)[1].strip()
                parsed = json.loads(raw_json)
                return parsed if isinstance(parsed, list) else None
            except Exception:
                self.shutdown()
                return None


_PERSISTENT_SANDBOX = _PersistentPythonSandbox()


def eval_python_probes_batch(
    codes: List[str],
    probe_exprs: List[str],
    timeout_sec: float = 2.5,
) -> Optional[List[List[Tuple[bool, Optional[str]]]]]:
    """Evaluates behavioral probe expressions across AST-safe candidates in one warm sandbox batch."""
    if not codes or not probe_exprs:
        return None
    for c in codes:
        if not check_python_ast_safety(c)[0]:
            return None
    need_pandas = any(re.search(r"\b(?:pd|pandas)\b", s) for s in codes if s)
    eff_timeout = max(timeout_sec, 6.0) if need_pandas else timeout_sec
    raw = _PERSISTENT_SANDBOX.run_batch(codes, [], need_pandas=need_pandas, timeout_sec=eff_timeout, probes=probe_exprs)
    if not raw or len(raw) != len(codes):
        return None
    out: List[List[Tuple[bool, Optional[str]]]] = []
    for cand_rows in raw:
        out.append([(bool(pair[0]), pair[1]) for pair in cand_rows])
    return out
atexit.register(_PERSISTENT_SANDBOX.shutdown)


def verify_gdscript_candidate(
    code: str,
    run_headless_cli: bool = False,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    stripped = code.strip()
    if not stripped or "func " not in stripped:
        return VerificationResult(ast_valid=False, tests_passed=False, error="Missing `func` declaration")

    forbidden_legacy_patterns = (
        (r"\bKinematicBody(2D|3D)?\b", "KinematicBody"),
        (r"\bSpatial\b", "Spatial"),
        (r"\byield\s*\(", "yield("),
        (r"(?<!@)\bexport\s+var\b", "export var"),
        (r"(?<!@)\bonready\s+var\b", "onready var"),
        (r"\binterpolate_property\b", "Tween.interpolate_property (Godot 3)"),
        (r"\binterpolate_method\b", "Tween.interpolate_method (Godot 3)"),
        (r"\btween\s*\.\s*start\s*\(", "tween.start() (Godot 3)"),
        (r"\b(deg2rad|rad2deg|rand_range|dict2inst|inst2dict|str2var|var2str)\s*\(", "Godot 3 global function"),
        (r"\.\s*instance\s*\(", ".instance() (use .instantiate())"),
        (r"\bPool(Byte|Int|Real|String|Vector2|Vector3|Color)Array\b", "Pool*Array (use Packed*Array)"),
        (r"\bmove_and_slide\s*\(\s*[^)\s]", "move_and_slide(args) (0-arg in Godot 4)"),
        (r"\.connect\s*\(\s*['\"][^'\"]+['\"]\s*,", "3-arg string .connect() (Godot 3)"),
        (r"\bOS\.(get_ticks_msec|get_ticks_usec|window_size)\b", "OS.* Godot 3 API"),
        (r"\bTween\.(EAR|EASE_IN_IN_OUT)\b", "Invalid Tween constant"),
    )
    for pattern, label in forbidden_legacy_patterns:
        if re.search(pattern, stripped):
            return VerificationResult(
                ast_valid=False,
                tests_passed=False,
                error=f"Godot47RuleViolation: deprecated/invalid syntax '{label}'",
            )

    # Line-level GDScript structural checks
    if re.search(r"^\s*var\s+[A-Za-z_][A-Za-z0-9_]*\.", stripped, flags=re.MULTILINE):
        return VerificationResult(
            ast_valid=False,
            tests_passed=False,
            error="GDScriptSyntaxError: invalid `var ident.attr` declaration",
        )
    has_indented_body = any(
        line.startswith((" ", "\t")) and line.strip() and not line.strip().startswith("#")
        for line in stripped.splitlines()
    )
    if not has_indented_body:
        return VerificationResult(
            ast_valid=False,
            tests_passed=False,
            error="GDScriptSyntaxError: missing indented function body",
        )

    delim_err = _check_balanced_delimiters(stripped, line_comment="#")
    if delim_err:
        return VerificationResult(ast_valid=False, tests_passed=False, error=delim_err)

    if run_headless_cli:
        godot_bin = os.getenv("NCM_GODOT_BIN", "").strip() or shutil.which("godot") or ""
        if not godot_bin or not os.path.exists(godot_bin):
            return VerificationResult(
                ast_valid=False,
                tests_passed=False,
                error="GodotHeadlessUnavailable: run_headless_cli=True but no godot binary found (set NCM_GODOT_BIN or PATH)",
            )
        prefix = "" if re.match(r"^\s*(?:extends|class_name)\b", stripped) else "extends Node\n\n"
        with tempfile.NamedTemporaryFile("w", suffix=".gd", delete=False, encoding="utf-8") as tf:
            tf.write(prefix + stripped + "\n")
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [godot_bin, "--headless", "--check-only", "--script", tmp_path],
                capture_output=True,
                text=True,
                timeout=max(10.0, float(timeout_sec)),
            )
            combined_out = "\n".join(x for x in (proc.stderr.strip(), proc.stdout.strip()) if x)
            if proc.returncode != 0 or "SCRIPT ERROR:" in combined_out or "Parse Error:" in combined_out:
                return VerificationResult(
                    ast_valid=False,
                    tests_passed=False,
                    error=combined_out[-400:] or f"Godot headless check failed (rc={proc.returncode})",
                )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return VerificationResult(ast_valid=True, tests_passed=True, error=None)


# ==============================================================================
# POOL B: WEB UI (HTML/CSS), INTERACTIVE JS, JAVA, MATLAB/OCTAVE
# ==============================================================================
def verify_web_ui_candidate(
    code: str,
    required_selectors: Optional[List[str]] = None,
    run_playwright: bool = False,
    timeout_sec: float = 4.0,
) -> VerificationResult:
    stripped = code.strip()
    if not stripped or "<" not in stripped or ">" not in stripped:
        return VerificationResult(False, False, "Empty or non-HTML output")

    for style_body in re.findall(r"<style[^>]*>(.*?)</style>", stripped, flags=re.DOTALL | re.IGNORECASE):
        err = _check_balanced_delimiters(style_body, line_comment=None)
        if err:
            return VerificationResult(False, False, f"CSS {err}")

    try:
        import html5lib
        parser = html5lib.HTMLParser(strict=False)
        parser.parseFragment(stripped)
    except ImportError:
        pass
    except Exception as e:
        return VerificationResult(False, False, f"HTML5ParseError: {e}")

    # Always enforce explicit HTML tag balance (excluding <style>/<script> contents and void tags)
    no_style = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", stripped, flags=re.DOTALL | re.IGNORECASE)
    no_comments = re.sub(r"<!--.*?-->", "", no_style, flags=re.DOTALL)
    void_tags = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
    tag_stack: List[str] = []
    for match in re.finditer(r"<(/?)([a-zA-Z0-9-]+)([^>]*)>", no_comments):
        is_close, tag, attrs = match.group(1) == "/", match.group(2).lower(), match.group(3)
        if tag in void_tags or attrs.strip().endswith("/"):
            continue
        if not is_close:
            tag_stack.append(tag)
        else:
            if not tag_stack or tag_stack[-1] != tag:
                return VerificationResult(False, False, f"Mismatched closing tag </{tag}>")
            tag_stack.pop()
    if tag_stack:
        return VerificationResult(False, False, f"Unclosed HTML tag <{tag_stack[-1]}>")

    if required_selectors:
        for sel in required_selectors:
            token = sel.lstrip(".#")
            if token and token not in stripped:
                return VerificationResult(True, False, f"Missing expected selector/token: {sel}")

    if run_playwright:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                console_errors: List[str] = []
                page.on("pageerror", lambda err: console_errors.append(str(err)))
                page.set_content(f"<!DOCTYPE html><html><body>{stripped}</body></html>", timeout=int(timeout_sec * 1000))
                if required_selectors:
                    for sel in required_selectors:
                        box = page.locator(sel).first.bounding_box()
                        if not box or box["width"] <= 0 or box["height"] <= 0:
                            browser.close()
                            return VerificationResult(True, False, f"Selector '{sel}' has zero bounding box")
                browser.close()
                if console_errors:
                    return VerificationResult(True, False, f"PageError: {console_errors[0]}")
        except ImportError:
            pass
        except Exception as e:
            return VerificationResult(True, False, f"PlaywrightRenderError: {e}")

    return VerificationResult(True, True, None)


def verify_js_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    stripped = code.strip()
    if not stripped:
        return VerificationResult(False, False, "Empty JS code")

    node_bin = shutil.which("node")
    if not node_bin:
        err = _check_balanced_delimiters(stripped)
        if err:
            return VerificationResult(False, False, f"SyntaxError: {err}")
        return VerificationResult(True, not bool(unit_tests), "node binary not found in PATH")

    with tempfile.TemporaryDirectory() as tmpdir:
        js_file = Path(tmpdir) / "candidate.js"
        if isinstance(unit_tests, str):
            unit_tests = [unit_tests]
        tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
        harness = "const assert = require('assert');\n" + stripped + "\n" + "\n".join(tests) + "\n"
        js_file.write_text(harness, encoding="utf-8")

        chk = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=tmpdir,
            env=_clean_subprocess_env(),
        )
        if chk.returncode != 0:
            msg = chk.stderr.strip().splitlines()[-1] if chk.stderr.strip() else "JS SyntaxError"
            return VerificationResult(False, False, msg)

        if not tests:
            return VerificationResult(True, True, None)

        try:
            run = subprocess.run(
                [node_bin, str(js_file)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
                env=_clean_subprocess_env(),
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(True, False, f"TimeoutError: exceeded {timeout_sec:.1f}s")

        if run.returncode == 0:
            return VerificationResult(True, True, None)
        err_lines = [l.strip() for l in run.stderr.strip().splitlines() if l.strip()]
        meaningful = next((l for l in err_lines if "Error" in l or "AssertionError" in l), None)
        return VerificationResult(True, False, meaningful or (err_lines[-1] if err_lines else "JS AssertionError"))


def verify_java_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    stripped = code.strip()
    if not stripped or "(" not in stripped or "{" not in stripped:
        return VerificationResult(False, False, "Missing Java method signature/body")

    err = _check_balanced_delimiters(stripped)
    if err:
        return VerificationResult(False, False, f"SyntaxError: {err}")

    javac_bin = shutil.which("javac")
    java_bin = shutil.which("java")
    if not javac_bin or not java_bin:
        return VerificationResult(True, not bool(unit_tests), "javac/java not found in PATH")

    method_code = stripped
    if re.match(r"^(public|private|protected)\s+(?!static\b)", method_code):
        method_code = re.sub(r"^(public|private|protected)\s+", r"\1 static ", method_code, count=1)

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
    harness_src = (
        "import java.util.*;\n"
        "import java.util.stream.*;\n"
        "public class BenchmarkHarness {\n"
        f"    {method_code}\n"
        "    public static void main(String[] args) throws Exception {\n"
        + "\n".join(f"        {t}" for t in tests)
        + "\n    }\n"
        "}\n"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "BenchmarkHarness.java"
        src_path.write_text(harness_src, encoding="utf-8")

        comp = subprocess.run([javac_bin, str(src_path)], capture_output=True, text=True, timeout=timeout_sec)
        if comp.returncode != 0:
            err_lines = [l for l in comp.stderr.strip().splitlines() if l.strip()]
            return VerificationResult(False, False, err_lines[0] if err_lines else "javac CompileError")

        if not tests:
            return VerificationResult(True, True, None)

        try:
            run = subprocess.run([java_bin, "-ea", "-cp", tmpdir, "BenchmarkHarness"], capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return VerificationResult(True, False, f"TimeoutError: exceeded {timeout_sec:.1f}s")

        if run.returncode == 0:
            return VerificationResult(True, True, None)
        err_lines = [l for l in run.stderr.strip().splitlines() if l.strip()]
        return VerificationResult(True, False, err_lines[0] if err_lines else "Java AssertionError")


def verify_matlab_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    stripped = code.strip()
    if not stripped or not any(l.strip().startswith("function ") for l in stripped.splitlines()):
        return VerificationResult(False, False, "Missing MATLAB `function` declaration")

    open_re = re.compile(r"^\s*(function|if|for|while|switch|try|parfor)\b")
    end_re = re.compile(r"^\s*end\b")
    depth = 0
    for line in stripped.splitlines():
        code_only = line.split("%", 1)[0].strip()
        if open_re.match(code_only):
            depth += 1
        elif end_re.match(code_only):
            depth -= 1
            if depth < 0:
                return VerificationResult(False, False, "Unexpected `end` keyword")
    if depth != 0:
        return VerificationResult(False, False, f"Unclosed MATLAB block (depth={depth})")

    fn_match = re.search(r"function\s+(?:\[?[^=\]]+\]?\s*=\s*)?([A-Za-z][A-Za-z0-9_]*)\s*\(", stripped)
    if not fn_match:
        return VerificationResult(False, False, "Could not parse MATLAB function name")
    fn_name = fn_match.group(1)

    octave_bin = shutil.which("octave-cli") or shutil.which("octave")
    if not octave_bin:
        return VerificationResult(True, not bool(unit_tests), "octave-cli not found in PATH")

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
    with tempfile.TemporaryDirectory() as tmpdir:
        m_path = Path(tmpdir) / f"{fn_name}.m"
        m_path.write_text(stripped + "\n", encoding="utf-8")

        runner_path = Path(tmpdir) / "run_tests.m"
        runner_src = (
            f"addpath('{tmpdir}');\n"
            f"try\n"
            f"  which('{fn_name}');\n"
            + "".join(f"  {t};\n" for t in tests)
            + "catch err\n"
            + "  fprintf(stderr, '%s\\n', err.message);\n"
            + "  exit(1);\n"
            + "end\n"
            + "exit(0);\n"
        )
        runner_path.write_text(runner_src, encoding="utf-8")

        try:
            proc = subprocess.run(
                [octave_bin, "--no-gui", "--quiet", str(runner_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(True, False, f"TimeoutError: exceeded {timeout_sec:.1f}s")

        if proc.returncode == 0:
            return VerificationResult(True, True, None)
        err_lines = [
            line.strip() for line in proc.stderr.splitlines()
            if line.strip() and line.strip() != "error: ignoring const execution_exception& while preparing to exit"
        ]
        return VerificationResult(True, False, err_lines[-1] if err_lines else "Octave execution/assertion error")


def verify_logic_qa_candidate(
    text: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    stripped = (text or "").strip()
    if not stripped:
        return VerificationResult(False, False, "Empty logic_qa response")

    # Reject continuation into fabricated follow-up exam questions inside the generated tail
    split_m = list(re.finditer(r"(?:Reasoning|Answer)\s*:", stripped, re.IGNORECASE))
    tail = stripped[split_m[-1].end() :].strip() if split_m else stripped
    tail_lines = tail.splitlines()
    if any(re.match(r"^(Question|Premise\s+\d+)\s*:", ln.strip(), re.IGNORECASE) for ln in tail_lines):
        return VerificationResult(False, False, "Hallucinated follow-up question")
    lines = stripped.splitlines()

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]

    # Program-of-Thought candidate: if Python function/solve exists with Python assert tests, verify in sandbox
    if "def " in stripped and any("assert " in t for t in tests):
        return verify_python_candidate(stripped, unit_tests=tests, timeout_sec=timeout_sec)

    m_hash = re.findall(r"####\s*([^\n]+)", stripped)
    m_ans = re.findall(r"Answer\s*:\s*([A-Za-z0-9_.\-$%, ]+)", stripped, flags=re.IGNORECASE)
    if m_hash:
        extracted = m_hash[-1].strip()
    elif m_ans:
        extracted = m_ans[-1].strip()
    else:
        extracted = lines[-1].strip()

    if not extracted:
        return VerificationResult(False, False, "Could not extract final answer")
    if not tests:
        return VerificationResult(True, True, None)

    def _norm_tok(val: str) -> str:
        return val.strip().rstrip(".").replace(",", "").lstrip("$").rstrip("%").strip().lower()

    py_asserts: List[str] = []
    for t in tests:
        if t.lower().startswith("expected:"):
            exp = t.split(":", 1)[1].strip()
            e_norm = _norm_tok(exp)
            g_norm = _norm_tok(extracted)
            if g_norm == e_norm:
                continue
            try:
                if abs(float(g_norm) - float(e_norm)) < 1e-4:
                    continue
            except ValueError:
                pass
            return VerificationResult(True, False, f"Expected {exp!r}, got {extracted!r}")
        else:
            py_asserts.append(t)

    if py_asserts:
        return verify_python_candidate(f"answer = {extracted!r}\n", unit_tests=py_asserts, timeout_sec=timeout_sec)
    return VerificationResult(True, True, None)


_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:ATTACH|DETACH|PRAGMA|DROP|DELETE|UPDATE|INSERT|ALTER|VACUUM|REPLACE|CREATE)\b",
    re.IGNORECASE,
)


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Strips SQL string literals and comments so destructive-keyword scanning avoids false positives."""
    out: List[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i)
            i = n if nl == -1 else nl + 1
            out.append(" ")
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
        elif ch in ("'", '"'):
            q = ch
            i += 1
            while i < n:
                if sql[i] == q:
                    if i + 1 < n and sql[i + 1] == q:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" '' ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_sql_query(text: str) -> str:
    cleaned = re.sub(r"```[a-zA-Z]*\s*\n?", "", (text or "")).replace("```", "").strip()
    marker_m = list(re.finditer(r"--\s*SQLite\s+Query\s*:", cleaned, re.IGNORECASE))
    if not marker_m:
        marker_m = list(re.finditer(r"--\s*SQL\s+Query\s*:", cleaned, re.IGNORECASE))
    if marker_m:
        candidate = cleaned[marker_m[-1].end() :].strip()
    else:
        non_comment = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("--")]
        candidate = "\n".join(non_comment).strip()
        kw_m = re.search(r"\b(?:WITH|SELECT)\b", candidate, re.IGNORECASE)
        candidate = candidate[kw_m.start() :].strip() if kw_m else candidate

    # Keep through first top-level semicolon outside quotes/comments
    i = 0
    n = len(candidate)
    quote: Optional[str] = None
    in_line = False
    in_block = False
    while i < n:
        ch = candidate[i]
        if in_line:
            if ch == "\n":
                in_line = False
        elif in_block:
            if ch == "*" and i + 1 < n and candidate[i + 1] == "/":
                in_block = False
                i += 1
        elif quote is not None:
            if ch == quote:
                if i + 1 < n and candidate[i + 1] == quote:
                    i += 1
                else:
                    quote = None
        else:
            if ch == "-" and i + 1 < n and candidate[i + 1] == "-":
                in_line = True
                i += 1
            elif ch == "/" and i + 1 < n and candidate[i + 1] == "*":
                in_block = True
                i += 1
            elif ch in ("'", '"'):
                quote = ch
            elif ch == ";":
                return candidate[: i + 1].strip()
        i += 1
    return candidate.strip()


def _extract_header_ddl(text: str) -> List[str]:
    ddls: List[str] = []
    for ln in (text or "").splitlines():
        st = ln.strip()
        if st.startswith("--"):
            inner = st[2:].strip()
            if re.match(r"^(?:CREATE\s+TABLE|INSERT\s+INTO)\b", inner, re.IGNORECASE):
                ddls.append(inner if inner.endswith(";") else inner + ";")
    return ddls


def _sql_rows_match(actual: List[tuple], expected: List, order_sensitive: bool = True, float_tol: float = 1e-4) -> bool:
    def _norm_cell(val):
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, (int, float)):
            return float(val)
        return val

    def _row_eq(r1, r2) -> bool:
        if len(r1) != len(r2):
            return False
        for a, b in zip(r1, r2):
            na, nb = _norm_cell(a), _norm_cell(b)
            if isinstance(na, float) and isinstance(nb, float):
                if abs(na - nb) > float_tol:
                    return False
            elif na != nb:
                return False
        return True

    norm_act = [tuple(_norm_cell(c) for c in row) for row in actual]
    norm_exp = [tuple(_norm_cell(c) for c in row) for row in expected]
    if len(norm_act) != len(norm_exp):
        return False
    if order_sensitive:
        return all(_row_eq(a, b) for a, b in zip(norm_act, norm_exp))
    # Order-insensitive greedy/sorted match supporting float tolerance
    unmatched = list(norm_exp)
    for row in norm_act:
        hit_idx = next((idx for idx, exp_r in enumerate(unmatched) if _row_eq(row, exp_r)), None)
        if hit_idx is None:
            return False
        unmatched.pop(hit_idx)
    return True


def verify_sql_candidate(
    text: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Executes read-only SQLite SELECT/CTE/window queries in `:memory:` with VM-step anti-DoS guard."""
    query = _extract_sql_query(text)
    if not query:
        return VerificationResult(False, False, "Empty SQL query")
    if not re.match(r"^\s*(?:WITH|SELECT)\b", query, re.IGNORECASE):
        return VerificationResult(False, False, "SQL candidate must begin with SELECT or WITH")

    stripped_tokens = _strip_sql_comments_and_strings(query)
    m_bad = _FORBIDDEN_SQL_RE.search(stripped_tokens)
    if m_bad:
        return VerificationResult(False, False, f"Forbidden SQL keyword: {m_bad.group(0).upper()}")

    specs: List[dict] = []
    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    for t in unit_tests or []:
        if isinstance(t, str) and t.strip().startswith("{"):
            try:
                specs.append(json.loads(t))
            except json.JSONDecodeError as exc:
                return VerificationResult(False, False, f"Malformed SQL test JSON: {exc}")

    conn = sqlite3.connect(":memory:")
    try:
        steps = 0
        max_steps = 150_000

        def _progress() -> int:
            nonlocal steps
            steps += 1000
            return 1 if steps > max_steps else 0

        conn.set_progress_handler(_progress, 1000)

        if specs:
            for spec in specs:
                for stmt in spec.get("setup_sql", []):
                    conn.executescript(stmt if stmt.strip().endswith(";") else stmt + ";")
                try:
                    conn.execute("EXPLAIN QUERY PLAN " + query).fetchall()
                except sqlite3.Error as exc:
                    return VerificationResult(False, False, f"SQL syntax/schema error: {exc}")
                try:
                    steps = 0
                    actual = conn.execute(query).fetchall()
                except sqlite3.Error as exc:
                    return VerificationResult(True, False, f"SQL execution error: {exc}")
                expected = spec.get("expected_rows", [])
                order_sensitive = bool(spec.get("order_sensitive", True))
                float_tol = float(spec.get("float_tol", 1e-4))
                if not _sql_rows_match(actual, expected, order_sensitive=order_sensitive, float_tol=float_tol):
                    return VerificationResult(True, False, f"SQL rows mismatch: got {actual[:5]}, expected {expected[:5]}")
                # Reset connection state if multiple specs exist
                conn.close()
                conn = sqlite3.connect(":memory:")
                conn.set_progress_handler(_progress, 1000)
            return VerificationResult(True, True, None)

        header_ddls = _extract_header_ddl(text)
        for stmt in header_ddls:
            try:
                conn.executescript(stmt)
            except sqlite3.Error:
                pass
        try:
            conn.execute("EXPLAIN QUERY PLAN " + query).fetchall()
            conn.execute(query).fetchall()
            return VerificationResult(True, True, None)
        except sqlite3.Error as exc:
            err = str(exc)
            if not header_ddls and "no such table" in err.lower():
                if not sqlite3.complete_statement(query if query.endswith(";") else query + ";"):
                    return VerificationResult(False, False, "Incomplete SQL statement")
                return VerificationResult(True, True, None)
            return VerificationResult(False, False, f"SQLite error: {err}")
    finally:
        try:
            conn.close()
        except Exception:
            pass


def verify_bugfix_patch_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Extracts Python implementation from bugfix headers/fences and verifies behavior in sandbox."""
    cleaned = (code or "").strip()
    fence_m = re.match(r"^\s*```[a-zA-Z0-9_+-]*\n([\s\S]*?)\n```\s*$", cleaned)
    if fence_m:
        cleaned = fence_m.group(1).strip()
    return verify_python_candidate(cleaned, unit_tests=unit_tests, timeout_sec=timeout_sec)


_DESTRUCTIVE_SHELL_PATTERNS = (
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r", re.IGNORECASE),
    re.compile(r"\bRemove-Item\b[^\n]*(?:-Force|-Recurse\s+-Force)", re.IGNORECASE),
    re.compile(r"\b(?:Format-Volume|Clear-Disk|Initialize-Disk|mkfs(?:\.\w+)?|dd\s+if=|Restart-Computer|Stop-Computer)\b", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]", re.IGNORECASE),
    re.compile(r"\b(?:Invoke-Expression|iex)\b", re.IGNORECASE),
)


def verify_shell_cli_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    """Validates PowerShell/Bash CLI snippets for syntax, safety rules, and expected tokens without executing them."""
    text = (code or "").strip()
    if not text:
        return VerificationResult(False, False, "Empty shell/CLI candidate")

    hdr_matches = list(re.finditer(r"(?:^|\n)\s*#\s*(?:PowerShell|Bash|Command|Shell)\s*:\s*\n?", text, re.IGNORECASE))
    m_hdr = hdr_matches[-1] if hdr_matches else None
    body = text[m_hdr.end() :].strip() if m_hdr else text
    lines = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#!")]
    # Drop pure comment header lines when header tag was omitted
    cmd_lines = [ln for ln in lines if not ln.strip().startswith("#")]
    cmd_body = "\n".join(cmd_lines).strip()
    if not cmd_body:
        return VerificationResult(False, False, "No executable shell command lines generated")

    for pat in _DESTRUCTIVE_SHELL_PATTERNS:
        if pat.search(cmd_body):
            return VerificationResult(True, False, f"Destructive shell command rejected: {pat.pattern}")

    delim_err = _check_balanced_delimiters(cmd_body, line_comment="#")
    if delim_err:
        return VerificationResult(False, False, delim_err)

    is_powershell = bool(
        re.search(r"#\s*PowerShell\s*:|\b(?:Get-|Where-Object|Select-Object|Sort-Object|Group-Object|ForEach-Object|Measure-Object)\b", text, re.IGNORECASE)
    )
    if is_powershell:
        ps_bin = shutil.which("powershell") or shutil.which("pwsh")
        if ps_bin:
            import base64
            with tempfile.NamedTemporaryFile("w", suffix=".ps1", encoding="utf-8", delete=False) as tf:
                tf.write(cmd_body)
                ps_path = Path(tf.name)
            try:
                ps_check = (
                    f"$errors = $null; "
                    f"$null = [System.Management.Automation.Language.Parser]::ParseFile('{str(ps_path)}', [ref]$null, [ref]$errors); "
                    f"if ($errors -and $errors.Count -gt 0) {{ Write-Error ($errors[0].Message); exit 1 }}"
                )
                enc = base64.b64encode(ps_check.encode("utf-16le")).decode("ascii")
                proc = subprocess.run(
                    [ps_bin, "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                    capture_output=True,
                    text=True,
                    timeout=max(2.0, timeout_sec),
                    cwd=str(ps_path.parent),
                    env=_clean_subprocess_env(),
                )
                if proc.returncode != 0:
                    err_txt = (proc.stderr or proc.stdout or "PowerShell AST error").strip().splitlines()[-1]
                    return VerificationResult(False, False, f"PowerShell syntax error: {err_txt}")
            except subprocess.TimeoutExpired:
                pass
            finally:
                ps_path.unlink(missing_ok=True)

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    low_body = cmd_body.lower()
    for t in unit_tests or []:
        t_str = (t or "").strip()
        if not t_str:
            continue
        if t_str.startswith("{"):
            try:
                spec = json.loads(t_str)
            except json.JSONDecodeError as exc:
                return VerificationResult(True, False, f"Invalid shell test JSON: {exc}")
            for tok in spec.get("must_contain", []):
                if str(tok).lower() not in low_body:
                    return VerificationResult(True, False, f"Missing expected shell token: {tok!r}")
            for tok in spec.get("must_not_contain", []):
                if str(tok).lower() in low_body:
                    return VerificationResult(True, False, f"Forbidden shell token present: {tok!r}")
        elif t_str.lower() not in low_body:
            return VerificationResult(True, False, f"Missing expected shell token: {t_str!r}")

    return VerificationResult(True, True, None)


_VALID_DOCKERFILE_INSTRS = {
    "FROM", "RUN", "CMD", "LABEL", "MAINTAINER", "EXPOSE", "ENV", "ADD",
    "COPY", "ENTRYPOINT", "VOLUME", "USER", "WORKDIR", "ARG", "ONBUILD",
    "STOPSIGNAL", "HEALTHCHECK", "SHELL",
}


def verify_devops_config_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Validates YAML (Docker Compose / GitHub Actions / K8s) and Dockerfile manifests."""
    text = (code or "").strip()
    if not text:
        return VerificationResult(False, False, "Empty DevOps config candidate")

    hdr_matches = list(re.finditer(r"(?:^|\n)\s*#\s*(?:YAML|Dockerfile|Compose|Workflow|Config)\s*:\s*\n?", text, re.IGNORECASE))
    m_hdr = hdr_matches[-1] if hdr_matches else None
    body = text[m_hdr.end() :].strip() if m_hdr else text
    body = re.sub(r"^```[a-zA-Z0-9_+-]*\n|\n```$", "", body).strip()
    if not body:
        return VerificationResult(False, False, "Empty DevOps config body")

    is_dockerfile = bool(re.search(r"#\s*Dockerfile\s*:", text, re.IGNORECASE)) or bool(
        re.match(r"^\s*FROM\s+\S+", body, re.IGNORECASE)
    )

    parsed_obj = None
    if is_dockerfile:
        saw_from = False
        for raw_ln in body.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            instr = ln.split(None, 1)[0].upper()
            if instr not in _VALID_DOCKERFILE_INSTRS and not body.rstrip().endswith("\\"):
                return VerificationResult(False, False, f"Invalid Dockerfile instruction: {instr}")
            if instr == "FROM":
                saw_from = True
        if not saw_from:
            return VerificationResult(False, False, "Dockerfile missing FROM instruction")
    else:
        import yaml
        try:
            parsed_obj = yaml.safe_load(body)
        except yaml.YAMLError as exc:
            return VerificationResult(False, False, f"YAML parse error: {exc}")
        if not isinstance(parsed_obj, (dict, list)) or not parsed_obj:
            return VerificationResult(False, False, "YAML did not parse into a non-empty mapping/list")

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    low_body = body.lower()
    for t in unit_tests or []:
        t_str = (t or "").strip()
        if not t_str:
            continue
        if t_str.startswith("{"):
            try:
                spec = json.loads(t_str)
            except json.JSONDecodeError as exc:
                return VerificationResult(True, False, f"Invalid devops test JSON: {exc}")
            for rk in spec.get("required_keys", []):
                if not isinstance(parsed_obj, dict):
                    return VerificationResult(True, False, f"Missing YAML mapping for key path: {rk}")
                cur = parsed_obj
                for part in str(rk).split("."):
                    if not isinstance(cur, dict) or part not in cur:
                        return VerificationResult(True, False, f"Missing required YAML key: {rk}")
                    cur = cur[part]
            for tok in spec.get("must_contain", []):
                if str(tok).lower() not in low_body:
                    return VerificationResult(True, False, f"Missing config token: {tok!r}")
            for tok in spec.get("must_not_contain", []):
                if str(tok).lower() in low_body:
                    return VerificationResult(True, False, f"Forbidden config token present: {tok!r}")
        elif t_str.lower() not in low_body:
            return VerificationResult(True, False, f"Missing config token: {t_str!r}")

    return VerificationResult(True, True, None)


def verify_api_schema_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Verifies Pydantic v2 / API schema definitions and contract tests inside Python sandbox."""
    return verify_python_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)


def verify_security_sast_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Enforces static SAST security rules before running sandbox behavioral assertions."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError as exc:
        return VerificationResult(False, False, f"SyntaxError at line {exc.lineno}: {exc.msg}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                return VerificationResult(True, False, f"SAST violation: insecure call '{fn.id}()'")
            if isinstance(fn, ast.Attribute):
                attr = fn.attr
                root = fn.value.id if isinstance(fn.value, ast.Name) else ""
                if (root, attr) in (("os", "system"), ("os", "popen"), ("pickle", "load"), ("pickle", "loads")):
                    return VerificationResult(True, False, f"SAST violation: insecure call '{root}.{attr}()'")
                if root == "yaml" and attr == "load":
                    has_safe = any(
                        kw.arg == "Loader" and isinstance(kw.value, ast.Attribute) and "Safe" in kw.value.attr
                        for kw in node.keywords
                    )
                    if not has_safe:
                        return VerificationResult(True, False, "SAST violation: yaml.load without SafeLoader")
                if root == "subprocess" and any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                ):
                    return VerificationResult(True, False, "SAST violation: subprocess shell=True")
                if attr == "execute" and node.args:
                    sql_arg = node.args[0]
                    if isinstance(sql_arg, ast.JoinedStr):
                        return VerificationResult(True, False, "SAST violation: f-string SQL in .execute()")
                    if isinstance(sql_arg, ast.BinOp) and isinstance(sql_arg.op, (ast.Mod, ast.Add)):
                        return VerificationResult(True, False, "SAST violation: string concatenation SQL in .execute()")
                    if (
                        isinstance(sql_arg, ast.Call)
                        and isinstance(sql_arg.func, ast.Attribute)
                        and sql_arg.func.attr == "format"
                    ):
                        return VerificationResult(True, False, "SAST violation: .format() SQL in .execute()")

    return verify_python_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)


def verify_structured_extract_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Verifies JSON/CSV/XML/regex structured data extraction Python routines."""
    return verify_python_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)


VALID_NCM_27_EXPERTS: Set[str] = {
    "core",
    "algo_competitive",
    "data",
    "scimath",
    "grid",
    "godot_4_7",
    "web_ui",
    "web_js",
    "java_core",
    "matlab_sim",
    "logic_reasoner",
    "math_pot",
    "stem_mcq_cot",
    "sql_analytics",
    "bugfix_diff_patch",
    "shell_cli_ops",
    "devops_config_yaml",
    "api_schema_contracts",
    "security_sast_hardening",
    "structured_data_extract",
    "typescript_strict",
    "unit_test_synth",
    "fastapi_backend",
    "regex_parsing",
    "git_workflow_ops",
    "task_planner_router",
    "code_review_critique",
}


def verify_typescript_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 4.0,
) -> VerificationResult:
    """Validates and executes TypeScript functions using Node 22/24 native type-stripping."""
    stripped = (code or "").strip()
    if not stripped:
        return VerificationResult(False, False, "Empty TypeScript code")
    # Convert `# TypeScript:` marker comment into `// TypeScript:` so Node parses cleanly
    body = re.sub(r"^\s*#\s*(TypeScript\s*:.*)", r"// \1", stripped, flags=re.IGNORECASE | re.MULTILINE)
    err = _check_balanced_delimiters(body, line_comment="//")
    if err:
        return VerificationResult(False, False, f"SyntaxError: {err}")

    has_ts_types = bool(
        re.search(
            r":\s*(?:string|number|boolean|void|unknown|never|any|object|Record|Array|Promise|Set|Map|readonly|[A-Z]\w*|\w+\[\])",
            body,
        )
        or re.search(r"\b(?:interface|type)\s+[A-Z]\w*", body)
    )
    if not has_ts_types:
        return VerificationResult(False, False, "Missing TypeScript type annotations or interface/type declarations")

    node_bin = shutil.which("node")
    if not node_bin:
        return VerificationResult(True, not bool(unit_tests), "node binary not found in PATH")

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
    harness = 'import assert from "node:assert/strict";\n' + body + "\n" + "\n".join(tests) + "\n"

    clean_env = _clean_subprocess_env()
    tsc_bin = os.environ.get("NCM_TSC_BIN") or shutil.which("tsc")
    with tempfile.TemporaryDirectory() as tmpdir:
        ts_file = Path(tmpdir) / "candidate.ts"
        ts_file.write_text(harness, encoding="utf-8")
        if tsc_bin:
            try:
                tsc_res = subprocess.run(
                    [
                        tsc_bin,
                        "--noEmit",
                        "--strict",
                        "--target",
                        "ES2022",
                        "--module",
                        "NodeNext",
                        "--moduleResolution",
                        "NodeNext",
                        str(ts_file),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=max(4.0, timeout_sec),
                    cwd=tmpdir,
                    env=clean_env,
                )
                if tsc_res.returncode != 0:
                    tsc_err = (tsc_res.stderr or tsc_res.stdout or "TypeScript strict check failed").strip().splitlines()
                    return VerificationResult(False, False, tsc_err[-1] if tsc_err else "TypeScript typecheck error")
            except subprocess.TimeoutExpired:
                return VerificationResult(False, False, f"TimeoutError: tsc exceeded {max(4.0, timeout_sec):.1f}s")
        try:
            run = subprocess.run(
                [node_bin, "--disallow-code-generation-from-strings", str(ts_file)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
                env=clean_env,
                preexec_fn=_posix_rlimit_preexec(timeout_sec),
            )
            if run.returncode != 0 and "bad option" in (run.stderr or "").lower():
                run = subprocess.run(
                    [node_bin, str(ts_file)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    cwd=tmpdir,
                    env=clean_env,
                    preexec_fn=_posix_rlimit_preexec(timeout_sec),
                )
        except subprocess.TimeoutExpired:
            return VerificationResult(True, False, f"TimeoutError: exceeded {timeout_sec:.1f}s")

        if run.returncode == 0:
            return VerificationResult(True, True, None)
        err_txt = run.stderr or run.stdout or ""
        err_lines = [l.strip() for l in err_txt.strip().splitlines() if l.strip()]
        if "ERR_INVALID_TYPESCRIPT_SYNTAX" in err_txt or "SyntaxError" in err_txt:
            return VerificationResult(False, False, err_lines[-1] if err_lines else "TypeScript SyntaxError")
        meaningful = next((l for l in err_lines if "Error" in l or "AssertionError" in l), None)
        return VerificationResult(True, False, meaningful or (err_lines[-1] if err_lines else "TypeScript AssertionError"))


def verify_unit_test_synth_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    """Verifies synthesized pytest-style unit tests contain real assertions and pass against target code."""
    ok, err = check_python_ast_safety(code or "")
    if not ok:
        return VerificationResult(False, False, err)
    tree = ast.parse(code)
    has_test_fn = any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in ast.walk(tree))
    if not has_test_fn:
        return VerificationResult(False, False, "Missing `def test_*` unit test function")

    non_trivial_asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            test_expr = node.test
            if isinstance(test_expr, ast.Constant):
                continue
            if (
                isinstance(test_expr, ast.Compare)
                and isinstance(test_expr.left, ast.Constant)
                and all(isinstance(c, ast.Constant) for c in test_expr.comparators)
            ):
                continue
            non_trivial_asserts += 1
    if non_trivial_asserts < 2:
        return VerificationResult(False, False, f"Expected >= 2 non-trivial assertions, found {non_trivial_asserts}")

    return verify_python_candidates_batch([code], unit_tests=unit_tests, timeout_sec=max(3.0, timeout_sec))[0]


def verify_fastapi_backend_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 4.0,
) -> VerificationResult:
    """Verifies FastAPI route/router implementations via AST safety and sandboxed TestClient execution."""
    ok, err = check_python_ast_safety(code or "")
    if not ok:
        return VerificationResult(False, False, err)
    has_fastapi = bool(
        re.search(r"\b(?:FastAPI|APIRouter)\b|@(?:app|router)\.(?:get|post|put|delete|patch)\b", code or "")
    )
    if not has_fastapi:
        return VerificationResult(False, False, "Missing FastAPI app/router or HTTP route decorator")
    return verify_python_candidates_batch([code], unit_tests=unit_tests, timeout_sec=max(8.0, timeout_sec))[0]


def verify_regex_parsing_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Verifies Python regex extraction/parsing routines use the `re` module and pass tests."""
    ok, err = check_python_ast_safety(code or "")
    if not ok:
        return VerificationResult(False, False, err)
    if not re.search(r"\bimport\s+re\b|\bfrom\s+re\s+import\b|\bre\.", code or ""):
        return VerificationResult(False, False, "Missing Python `re` module import or usage")
    return verify_python_candidates_batch([code], unit_tests=unit_tests, timeout_sec=timeout_sec)[0]


_DESTRUCTIVE_GIT_PATTERNS = [
    re.compile(r"\bgit\s+push\b(?:(?!--force-with-lease).)*\s--force(?=\s|$)", re.IGNORECASE),
    re.compile(r"\bgit\s+push\b.*\s-f(?:\s|$)", re.IGNORECASE),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
    re.compile(r"\bgit\s+clean\b.*\s-[a-z]*f", re.IGNORECASE),
    re.compile(r"\bgit\s+branch\s+-D\s+(?:main|master)\b", re.IGNORECASE),
    re.compile(r"\bgit\s+filter-branch\b", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\s+\.git\b", re.IGNORECASE),
]


def verify_git_workflow_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Validates safe Git CLI workflow commands without executing destructive history-rewriting operations."""
    text = (code or "").strip()
    if not text:
        return VerificationResult(False, False, "Empty Git workflow candidate")
    hdr_matches = list(re.finditer(r"(?:^|\n)\s*#\s*Git\s*:[^\n]*(?:\n|$)", text, re.IGNORECASE))
    m_hdr = hdr_matches[-1] if hdr_matches else None
    body = text[m_hdr.end() :].strip() if m_hdr else text
    cmd_lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    cmd_body = "\n".join(cmd_lines).strip()
    if not cmd_body:
        return VerificationResult(False, False, "No Git command lines generated")

    for pat in _DESTRUCTIVE_GIT_PATTERNS:
        if pat.search(cmd_body):
            return VerificationResult(True, False, f"Destructive Git command rejected: {pat.pattern}")

    for ln in cmd_lines:
        for seg in re.split(r"\s*(?:&&|\|\||;)\s*", ln):
            s = seg.strip()
            if s and not re.match(r"^git(?:\s|$)", s):
                return VerificationResult(False, False, f"Non-git command segment: {s!r}")

    delim_err = _check_balanced_delimiters(cmd_body, line_comment="#")
    if delim_err:
        return VerificationResult(False, False, delim_err)

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    low_body = cmd_body.lower()
    for t in unit_tests or []:
        t_str = (t or "").strip()
        if not t_str:
            continue
        if t_str.startswith("{"):
            spec = json.loads(t_str)
            for tok in spec.get("must_contain", []):
                if str(tok).lower() not in low_body:
                    return VerificationResult(True, False, f"Missing expected git token: {tok!r}")
            for tok in spec.get("must_not_contain", []):
                if str(tok).lower() in low_body:
                    return VerificationResult(True, False, f"Forbidden git token present: {tok!r}")
        elif t_str.lower() not in low_body:
            return VerificationResult(True, False, f"Missing expected git token: {t_str!r}")
    return VerificationResult(True, True, None)


def _extract_json_block(text: str, marker_re: str) -> Optional[str]:
    cleaned = (text or "").strip()
    matches = list(re.finditer(marker_re, cleaned, re.IGNORECASE))
    tail = cleaned[matches[-1].end() :].strip() if matches else cleaned
    tail = re.sub(r"^```(?:json)?\s*|\s*```$", "", tail).strip()
    start = tail.find("{")
    if start < 0:
        return None
    end = tail.rfind("}")
    if end <= start:
        return None
    candidate = tail[start : end + 1]
    try:
        json.loads(candidate)
        return candidate
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        last_valid: Optional[str] = None
        pos = start
        while pos <= end:
            idx = tail.find("{", pos)
            if idx < 0:
                break
            try:
                _, offset = decoder.raw_decode(tail, idx)
                last_valid = tail[idx:offset]
                pos = offset
            except json.JSONDecodeError:
                pos = idx + 1
        return last_valid if last_valid is not None else candidate


def verify_task_planner_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
    valid_experts: Optional[Set[str]] = None,
) -> VerificationResult:
    """Validates Mixture-of-Specialists JSON task DAG plans (schema, expert roster, and acyclicity)."""
    allowed_experts = valid_experts if valid_experts is not None else VALID_NCM_27_EXPERTS
    raw_json = _extract_json_block(code or "", r"(?:^|\n)\s*#\s*(?:Plan DAG|Task Plan)\s*:\s*\n?")
    if not raw_json:
        return VerificationResult(False, False, "Missing JSON Plan DAG object")
    try:
        obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return VerificationResult(False, False, f"Invalid JSON Plan DAG: {exc}")

    steps = obj.get("steps") if isinstance(obj, dict) else None
    if not isinstance(steps, list) or not steps:
        return VerificationResult(True, False, "Plan DAG missing non-empty 'steps' list")

    step_by_id: dict = {}
    for st in steps:
        if not isinstance(st, dict):
            return VerificationResult(True, False, "Each plan step must be a JSON object")
        sid = st.get("id")
        exp = st.get("expert")
        deps = st.get("depends_on")
        subtask = st.get("subtask")
        if not isinstance(sid, str) or not sid.strip() or sid in step_by_id:
            return VerificationResult(True, False, f"Invalid or duplicate step id: {sid!r}")
        if not isinstance(exp, str) or exp not in allowed_experts:
            return VerificationResult(True, False, f"Unknown NCM expert in plan: {exp!r}")
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            return VerificationResult(True, False, f"Invalid depends_on for step {sid!r}")
        if not isinstance(subtask, str) or not subtask.strip():
            return VerificationResult(True, False, f"Empty subtask for step {sid!r}")
        step_by_id[sid] = st

    # Check undefined dependencies + Kahn's cycle detection
    indeg = {sid: 0 for sid in step_by_id}
    children: dict = {sid: [] for sid in step_by_id}
    for sid, st in step_by_id.items():
        for dep in st["depends_on"]:
            if dep not in step_by_id or dep == sid:
                return VerificationResult(True, False, f"Invalid dependency {dep!r} in step {sid!r}")
            children[dep].append(sid)
            indeg[sid] += 1

    queue = [sid for sid, deg in indeg.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if visited != len(step_by_id):
        return VerificationResult(True, False, "DAG cycle detected in task plan")

    # Precompute transitive dependency ancestors for ordered_pairs checks
    ancestors: dict = {}
    for sid in step_by_id:
        seen_anc: Set[str] = set()
        stack = list(step_by_id[sid]["depends_on"])
        while stack:
            d = stack.pop()
            if d not in seen_anc:
                seen_anc.add(d)
                stack.extend(step_by_id[d]["depends_on"])
        ancestors[sid] = seen_anc

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    step_experts = {st["expert"] for st in steps}
    for t in unit_tests or []:
        t_str = (t or "").strip()
        if not t_str:
            continue
        spec = json.loads(t_str) if t_str.startswith("{") else {"required_experts": [t_str]}
        min_steps = int(spec.get("min_steps", 1))
        if len(steps) < min_steps:
            return VerificationResult(True, False, f"Expected >= {min_steps} steps, got {len(steps)}")
        for req_exp in spec.get("required_experts", []):
            if req_exp not in step_experts:
                return VerificationResult(True, False, f"Missing required expert in plan: {req_exp!r}")
        for pair in spec.get("ordered_pairs", []):
            if len(pair) == 2:
                exp_before, exp_after = pair
                before_ids = {s["id"] for s in steps if s["expert"] == exp_before}
                after_steps = [s for s in steps if s["expert"] == exp_after]
                if not any(ancestors[s["id"]] & before_ids for s in after_steps):
                    return VerificationResult(True, False, f"Expected dependency {exp_before} -> {exp_after}")
        for tok in spec.get("must_contain", []):
            if str(tok).lower() not in raw_json.lower():
                return VerificationResult(True, False, f"Missing plan token: {tok!r}")

    return VerificationResult(True, True, None)


_VALID_SEVERITIES = {"NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"}


def verify_code_review_candidate(
    code: str,
    unit_tests: Optional[List[str]] = None,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Validates structured JSON code-review critique schema, verdict/severity consistency, and assertions."""
    raw_json = _extract_json_block(code or "", r"(?:^|\n)\s*#\s*(?:JSON Verdict|Code Review)\s*:\s*\n?")
    if not raw_json:
        return VerificationResult(False, False, "Missing JSON Code Review object")
    try:
        obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return VerificationResult(False, False, f"Invalid JSON Code Review: {exc}")

    if not isinstance(obj, dict):
        return VerificationResult(True, False, "Code review must be a JSON object")
    verdict = str(obj.get("verdict", "")).upper()
    severity = str(obj.get("severity", "")).upper()
    issues = obj.get("issues")
    if verdict not in ("PASS", "FAIL"):
        return VerificationResult(True, False, f"Invalid verdict: {verdict!r}")
    if severity not in _VALID_SEVERITIES:
        return VerificationResult(True, False, f"Invalid severity: {severity!r}")
    if not isinstance(issues, list):
        return VerificationResult(True, False, "Code review 'issues' must be a list")
    for iss in issues:
        if not isinstance(iss, dict) or not all(
            isinstance(iss.get(k), str) and iss.get(k).strip() for k in ("category", "detail", "fix")
        ):
            return VerificationResult(True, False, "Each code review issue needs non-empty category, detail, and fix")

    if verdict == "PASS" and (len(issues) != 0 or severity != "NONE"):
        return VerificationResult(True, False, "PASS review must have empty issues and severity NONE")
    if verdict == "FAIL" and (len(issues) == 0 or severity == "NONE"):
        return VerificationResult(True, False, "FAIL review must include >= 1 issue and non-NONE severity")

    if isinstance(unit_tests, str):
        unit_tests = [unit_tests]
    issues_blob = json.dumps(issues).lower()
    categories = [iss["category"].lower() for iss in issues]
    for t in unit_tests or []:
        t_str = (t or "").strip()
        if not t_str:
            continue
        spec = json.loads(t_str) if t_str.startswith("{") else {"expected_verdict": t_str}
        if "expected_verdict" in spec and verdict != str(spec["expected_verdict"]).upper():
            return VerificationResult(True, False, f"Expected verdict {spec['expected_verdict']}, got {verdict}")
        if "expected_category" in spec:
            exp_cat = str(spec["expected_category"]).lower()
            if not any(exp_cat in c for c in categories):
                return VerificationResult(True, False, f"Missing expected issue category: {exp_cat!r}")
        for tok in spec.get("must_mention", []):
            if str(tok).lower() not in issues_blob:
                return VerificationResult(True, False, f"Missing expected issue keyword: {tok!r}")

    return VerificationResult(True, True, None)


def run_domain_verifier(
    verifier_type: str,
    code: str,
    unit_tests: Optional[List[str]] = None,
    required_selectors: Optional[List[str]] = None,
    run_playwright: bool = False,
    timeout_sec: float = 2.0,
) -> VerificationResult:
    vtype = verifier_type.lower()
    if vtype in ("python_ast_exec", "python", "core", "algo_competitive", "data", "scimath", "grid", "math_pot"):
        return verify_python_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("bugfix_diff_patch", "python_patch_exec"):
        return verify_bugfix_patch_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("shell_cli_ops", "shell_cli"):
        return verify_shell_cli_candidate(code, unit_tests=unit_tests, timeout_sec=max(3.0, timeout_sec))
    if vtype in ("devops_config_yaml", "devops_config"):
        return verify_devops_config_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("api_schema_contracts", "api_schema"):
        return verify_api_schema_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("security_sast_hardening", "security_sast"):
        return verify_security_sast_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("structured_data_extract", "structured_extract"):
        return verify_structured_extract_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("typescript_strict", "typescript", "ts"):
        return verify_typescript_candidate(code, unit_tests=unit_tests, timeout_sec=max(4.0, timeout_sec))
    if vtype in ("unit_test_synth", "pytest_synth", "unit_tests"):
        return verify_unit_test_synth_candidate(code, unit_tests=unit_tests, timeout_sec=max(3.0, timeout_sec))
    if vtype in ("fastapi_backend", "fastapi"):
        return verify_fastapi_backend_candidate(code, unit_tests=unit_tests, timeout_sec=max(4.0, timeout_sec))
    if vtype in ("regex_parsing", "regex"):
        return verify_regex_parsing_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("git_workflow_ops", "git_ops", "git"):
        return verify_git_workflow_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("task_planner_router", "task_planner"):
        return verify_task_planner_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("code_review_critique", "code_review"):
        return verify_code_review_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("sql_sqlite", "sql_analytics", "sql"):
        return verify_sql_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("logic_qa", "logic_reasoner", "logic"):
        return verify_logic_qa_candidate(code, unit_tests=unit_tests, timeout_sec=timeout_sec)
    if vtype in ("gdscript_static_headless", "godot_4_7", "gdscript"):
        headless_opt_in = os.getenv("NCM_GODOT_HEADLESS", "0").strip() == "1"
        return verify_gdscript_candidate(code, run_headless_cli=headless_opt_in, timeout_sec=max(10.0, timeout_sec))
    if vtype == "web_ui":
        return verify_web_ui_candidate(code, required_selectors=required_selectors, run_playwright=run_playwright)
    if vtype in ("web_js", "javascript", "js"):
        return verify_js_candidate(code, unit_tests=unit_tests)
    if vtype in ("java_core", "java"):
        return verify_java_candidate(code, unit_tests=unit_tests)
    if vtype in ("matlab_sim", "matlab", "octave"):
        return verify_matlab_candidate(code, unit_tests=unit_tests)
    return VerificationResult(ast_valid=False, tests_passed=False, error=f"Unknown verifier '{verifier_type}'")
