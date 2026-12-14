"""Isolated EvalPlus Grader & Provenance Utilities (Closure Items 1 & 2).

Separates untrusted candidate execution from ground-truth evaluation:
  1. Official expected outputs are computed/loaded via `evalplus.evaluate.get_groundtruth`
     in the trusted parent process.
  2. Untrusted candidate code runs in a dedicated child subprocess that receives ONLY
     the candidate code, entry_point, and test inputs (never canonical_solution or
     expected outputs).
  3. Returned candidate outputs are compared against official expected outputs in the
     parent process using EvalPlus's `is_floats` / `np.allclose` / exact equality rules.
  4. Selected completions are exported to official `samples.jsonl` format with SHA-256
     digests so `evalplus.evaluate` on Linux/WSL/Docker can independently re-grade them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def compute_file_sha256(path: Path | str, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Stream-hash a file (safe for multi-GB GGUF checkpoints) and return lowercase hex SHA-256."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def export_evalplus_samples_jsonl(
    out_path: Path | str,
    samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Export official EvalPlus `samples.jsonl` (`task_id`, `solution`) with SHA-256 provenance."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"task_id": str(s["task_id"]), "solution": str(s["solution"])}, ensure_ascii=True)
        for s in samples
    ]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "path": str(p),
        "count": len(lines),
        "bytes": p.stat().st_size,
        "sha256": compute_file_sha256(p),
    }


def _is_floats(x: Any) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False


def _evalplus_equal(got: Any, exp: Any, atol: float) -> bool:
    """Match official EvalPlus equality semantics (evalplus/eval/__init__.py)."""
    if atol == 0 and _is_floats(exp):
        atol = 1e-6
    try:
        if atol != 0:
            if isinstance(got, (int, float, list, tuple, np.ndarray)) and isinstance(
                exp, (int, float, list, tuple, np.ndarray)
            ):
                if np.allclose(got, exp, rtol=0, atol=atol, equal_nan=True):
                    return True
        if isinstance(exp, np.ndarray) or isinstance(got, np.ndarray):
            return bool(np.array_equal(got, exp))
        return bool(got == exp)
    except Exception:
        return False


# Child subprocess script: receives ONLY (cand_code, entry_point, base_inputs, plus_inputs).
# Never sees canonical_solution, expected outputs, or grading logic.
_CANDIDATE_ONLY_WORKER = r"""
import copy, os, pickle, sys, tempfile

payload = pickle.loads(sys.stdin.buffer.read())
cand_code = payload["cand_code"]
entry_point = payload["entry_point"]
base_inputs = payload["base_inputs"]
plus_inputs = payload["plus_inputs"]

def _run_inputs(fn, inputs):
    outs = []
    for args in inputs:
        try:
            res = fn(*copy.deepcopy(args))
            outs.append(("ok", res))
        except Exception as exc:
            outs.append(("err", f"{type(exc).__name__}: {exc}"))
    return outs

orig_cwd = os.getcwd()
with tempfile.TemporaryDirectory() as tmpd:
    try:
        os.chdir(tmpd)
        ns = {}
        try:
            exec(cand_code, ns)
        except Exception as exc:
            sys.stdout.buffer.write(pickle.dumps({
                "compile_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "base_outputs": [],
                "plus_outputs": [],
            }))
            sys.exit(0)
        if entry_point not in ns or not callable(ns[entry_point]):
            sys.stdout.buffer.write(pickle.dumps({
                "compile_ok": False,
                "error": f"Missing callable entry_point: {entry_point}",
                "base_outputs": [],
                "plus_outputs": [],
            }))
            sys.exit(0)
        fn = ns[entry_point]
        base_out = _run_inputs(fn, base_inputs)
        plus_out = _run_inputs(fn, plus_inputs)
        sys.stdout.buffer.write(pickle.dumps({
            "compile_ok": True,
            "error": None,
            "base_outputs": base_out,
            "plus_outputs": plus_out,
        }))
    finally:
        os.chdir(orig_cwd)
"""


def load_official_groundtruth(
    dataset: str,
    problems: Mapping[str, Any],
) -> Dict[str, Any]:
    """Load/compute official EvalPlus expected outputs in the trusted parent process."""
    from evalplus.data import get_human_eval_plus_hash, get_mbpp_plus_hash
    from evalplus.evaluate import MBPP_OUTPUT_NOT_NONE_TASKS, get_groundtruth

    if dataset == "humaneval":
        dhash = get_human_eval_plus_hash()
        not_none: Sequence[str] = ()
    elif dataset == "mbpp":
        dhash = get_mbpp_plus_hash()
        not_none = MBPP_OUTPUT_NOT_NONE_TASKS
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    gt = get_groundtruth(dict(problems), dhash, list(not_none))
    return {"dataset": dataset, "dataset_hash": dhash, "expected_output": gt}


def grade_candidate_isolated(
    *,
    task: Mapping[str, Any],
    cand_code: str,
    expected_entry: Mapping[str, Any],
    timeout_s: float = 8.0,
) -> Dict[str, Any]:
    """Execute candidate in an isolated subprocess (no canonical/expected data) and grade in parent."""
    t0 = time.perf_counter()
    payload = pickle.dumps({
        "cand_code": cand_code,
        "entry_point": task["entry_point"],
        "base_inputs": task["base_input"],
        "plus_inputs": task["plus_input"],
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _CANDIDATE_ONLY_WORKER],
            input=payload,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "base_ok": False,
            "plus_ok": False,
            "status": "timeout",
            "error": f"candidate_timeout_{timeout_s}s",
            "grading_s": round(time.perf_counter() - t0, 6),
        }
    except Exception as exc:
        return {
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"subproc_error:{type(exc).__name__}:{exc}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    if proc.returncode != 0 or not proc.stdout:
        return {
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"subproc_rc_{proc.returncode}:{(proc.stderr or b'').decode('utf-8', 'replace')[:180]}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    try:
        res = pickle.loads(proc.stdout)
    except Exception as exc:
        return {
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"unpickle_error:{exc}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    if not res.get("compile_ok"):
        return {
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": str(res.get("error") or "compile_failed")[:200],
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    atol = float(task.get("atol") or 0.0)
    exp_base = expected_entry["base"]
    exp_plus = expected_entry["plus"]

    def _grade_list(got_list: List[Tuple[str, Any]], exp_list: Sequence[Any]) -> Tuple[bool, Optional[str]]:
        if len(got_list) != len(exp_list):
            return False, f"len_mismatch:{len(got_list)}!={len(exp_list)}"
        for idx, ((tag, val), exp) in enumerate(zip(got_list, exp_list)):
            if tag != "ok":
                return False, f"runtime_error@{idx}:{val}"
            if not _evalplus_equal(val, exp, atol):
                return False, f"wrong_output@{idx}"
        return True, None

    base_ok, base_err = _grade_list(res["base_outputs"], exp_base)
    if not base_ok:
        return {
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"base:{base_err}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }
    plus_ok, plus_err = _grade_list(res["plus_outputs"], exp_plus)
    return {
        "base_ok": True,
        "plus_ok": bool(plus_ok),
        "status": "pass" if plus_ok else "fail",
        "error": None if plus_ok else f"plus:{plus_err}",
        "grading_s": round(time.perf_counter() - t0, 6),
    }
