import ast
import multiprocessing as mp
import re
from typing import Dict, List, Optional, Tuple

FORBIDDEN_CALLS = {
    "os.system", "os.popen", "os.remove", "os.rmdir",
    "subprocess.run", "subprocess.Popen", "subprocess.call",
    "shutil.rmtree", "eval", "exec", "open", "__import__"
}

FORBIDDEN_GDSCRIPT = ("KinematicBody", "Spatial", "yield(", "export var", "onready var")


def _check_python_ast_safety(code: str) -> Tuple[bool, Optional[str]]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in {"os", "subprocess", "shutil", "socket", "sys"}:
                    return False, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in {"os", "subprocess", "shutil", "socket", "sys"}:
                return False, f"Forbidden import from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {node.func.id}"
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                full_call = f"{node.func.value.id}.{node.func.attr}"
                if full_call in FORBIDDEN_CALLS:
                    return False, f"Forbidden call: {full_call}"
    return True, None


def _sandbox_worker(code: str, unit_tests: List[str], queue: mp.Queue):
    try:
        ns = {}
        exec(code, ns)
        for stmt in unit_tests:
            exec(stmt, ns)
        queue.put((True, None))
    except Exception as e:
        queue.put((False, repr(e)))


def verify_python_candidate(code: str, unit_tests: Optional[List[str]] = None, timeout_sec: float = 2.0) -> Dict:
    ast_ok, err = _check_python_ast_safety(code)
    if not ast_ok:
        return {"ast_valid": False, "tests_passed": False, "error": err}

    if not unit_tests:
        return {"ast_valid": True, "tests_passed": True, "error": None}

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_sandbox_worker, args=(code, unit_tests, q))
    proc.start()
    proc.join(timeout=timeout_sec)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {"ast_valid": True, "tests_passed": False, "error": f"TimeoutError: exceeded {timeout_sec}s"}

    if not q.empty():
        passed, run_err = q.get()
        return {"ast_valid": True, "tests_passed": passed, "error": run_err}

    return {"ast_valid": True, "tests_passed": False, "error": "Sandbox exited without result"}


def verify_gdscript_candidate(code: str) -> Dict:
    stripped = code.strip()
    if "func " not in stripped:
        return {"ast_valid": False, "tests_passed": False, "error": "Missing `func` declaration"}

    for bad in FORBIDDEN_GDSCRIPT:
        if bad in stripped:
            return {"ast_valid": False, "tests_passed": False, "error": f"Legacy Godot 3 syntax: {bad}"}

    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for ch in stripped:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return {"ast_valid": False, "tests_passed": False, "error": "Unbalanced delimiters"}
    if stack:
        return {"ast_valid": False, "tests_passed": False, "error": "Unclosed delimiters"}

    return {"ast_valid": True, "tests_passed": True, "error": None}
