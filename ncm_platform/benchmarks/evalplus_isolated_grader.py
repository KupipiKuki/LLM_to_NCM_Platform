"""EvalPlus Grader & Provenance Utilities (Sol v3 Security-Hardened).

Provides:
  1. `grade_samples_official_wsl(...)`: invokes the LITERAL official Linux
     `evalplus.evaluate` CLI inside isolated WSL Ubuntu (`~/.evalplus-venv`)
     with POSIX `reliability_guard`, `resource.setrlimit`, and `SIGALRM`.
  2. `grade_candidate_isolated(...)`: local diagnostic fallback using STRICT,
     NON-EXECUTABLE JSON transport (zero `pickle.loads` on untrusted stdout!)
     inside a dedicated child subprocess with no canonical code or expected
     outputs. Clearly marked `diagnostic_local` — official reporting MUST use
     `grade_samples_official_wsl` or Linux/Docker `evalplus.evaluate`.
  3. `export_evalplus_samples_jsonl(...)` and `compute_file_sha256(...)` for
     full cryptographic provenance binding.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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


def _to_wsl_path(win_path: Path | str) -> str:
    p = Path(win_path).resolve()
    drive = p.drive.rstrip(":").lower()
    rest = p.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def grade_samples_official_wsl(
    *,
    dataset: str,
    samples_jsonl: Path | str,
    wsl_distro: str = "Ubuntu",
    wsl_python: str = "/home/jmc53/.evalplus-venv/bin/python",
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    """Grade an exported `samples.jsonl` using official Linux `evalplus` inside WSL Ubuntu."""
    samples_path = Path(samples_jsonl).resolve()
    runner_path = (Path(__file__).resolve().parent / "wsl_official_evalplus_runner.py").resolve()
    wsl_samples = _to_wsl_path(samples_path)
    wsl_runner = _to_wsl_path(runner_path)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "wsl", "-d", wsl_distro, "--",
            wsl_python, "-B", wsl_runner, dataset, wsl_samples,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Official WSL evalplus failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}"
        )
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not out_lines:
        raise RuntimeError(f"No JSON payload returned by official WSL evalplus: {proc.stdout[-400:]}")
    result = json.loads(out_lines[-1])
    result["samples_sha256"] = compute_file_sha256(samples_path)
    result["wsl_runner_sha256"] = compute_file_sha256(runner_path)
    result["grading_wall_s"] = elapsed_s
    return result


def _is_floats(x: Any) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False


def _evalplus_equal(got: Any, exp: Any, atol: float) -> bool:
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


def _json_encode_val(v: Any) -> Any:
    """Lossless, strictly non-executable JSON encoding for Python test values."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return {"__t__": "float", "v": "nan"}
        if math.isinf(v):
            return {"__t__": "float", "v": "inf" if v > 0 else "-inf"}
        return v
    if isinstance(v, tuple):
        return {"__t__": "tuple", "v": [_json_encode_val(x) for x in v]}
    if isinstance(v, list):
        return [_json_encode_val(x) for x in v]
    if isinstance(v, set):
        return {"__t__": "set", "v": [_json_encode_val(x) for x in sorted(v, key=repr)]}
    if isinstance(v, dict):
        return {"__t__": "dict", "v": [[_json_encode_val(k), _json_encode_val(val)] for k, val in v.items()]}
    return {"__t__": "repr", "v": repr(v)}


def _json_decode_val(obj: Any) -> Any:
    """Decode strictly non-executable JSON tagged values back to Python primitives."""
    if isinstance(obj, list):
        return [_json_decode_val(x) for x in obj]
    if isinstance(obj, dict) and "__t__" in obj:
        t = obj["__t__"]
        v = obj["v"]
        if t == "float":
            return float(v)
        if t == "tuple":
            return tuple(_json_decode_val(x) for x in v)
        if t == "set":
            return set(_json_decode_val(x) for x in v)
        if t == "dict":
            return {_json_decode_val(k): _json_decode_val(val) for k, val in v}
        return str(v)
    return obj


# Child subprocess script: STRICT JSON ONLY (zero pickle!).
# Never sees canonical_solution, expected outputs, or grading logic.
_CANDIDATE_ONLY_JSON_WORKER = r"""
import copy, json, math, os, sys, tempfile

def _enc(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return {"__t__": "float", "v": "nan"}
        if math.isinf(v):
            return {"__t__": "float", "v": "inf" if v > 0 else "-inf"}
        return v
    if isinstance(v, tuple):
        return {"__t__": "tuple", "v": [_enc(x) for x in v]}
    if isinstance(v, list):
        return [_enc(x) for x in v]
    if isinstance(v, set):
        return {"__t__": "set", "v": [_enc(x) for x in sorted(v, key=repr)]}
    if isinstance(v, dict):
        return {"__t__": "dict", "v": [[_enc(k), _enc(val)] for k, val in v.items()]}
    return {"__t__": "repr", "v": repr(v)}

def _dec(obj):
    if isinstance(obj, list):
        return [_dec(x) for x in obj]
    if isinstance(obj, dict) and "__t__" in obj:
        t, v = obj["__t__"], obj["v"]
        if t == "float":
            return float(v)
        if t == "tuple":
            return tuple(_dec(x) for x in v)
        if t == "set":
            return set(_dec(x) for x in v)
        if t == "dict":
            return {_dec(k): _dec(val) for k, val in v}
        return str(v)
    return obj

payload = json.loads(sys.stdin.read())
cand_code = payload["cand_code"]
entry_point = payload["entry_point"]
base_inputs = _dec(payload["base_inputs"])
plus_inputs = _dec(payload["plus_inputs"])

def _run_inputs(fn, inputs):
    outs = []
    for args in inputs:
        try:
            res = fn(*copy.deepcopy(args))
            outs.append(["ok", _enc(res)])
        except Exception as exc:
            outs.append(["err", f"{type(exc).__name__}: {exc}"])
    return outs

orig_cwd = os.getcwd()
with tempfile.TemporaryDirectory() as tmpd:
    try:
        os.chdir(tmpd)
        ns = {}
        try:
            exec(cand_code, ns)
        except Exception as exc:
            sys.stdout.write(json.dumps({
                "compile_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "base_outputs": [],
                "plus_outputs": [],
            }))
            sys.exit(0)
        if entry_point not in ns or not callable(ns[entry_point]):
            sys.stdout.write(json.dumps({
                "compile_ok": False,
                "error": f"Missing callable entry_point: {entry_point}",
                "base_outputs": [],
                "plus_outputs": [],
            }))
            sys.exit(0)
        fn = ns[entry_point]
        base_out = _run_inputs(fn, base_inputs)
        plus_out = _run_inputs(fn, plus_inputs)
        sys.stdout.write(json.dumps({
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
    """Local diagnostic grader using strict non-executable JSON transport (zero pickle)."""
    t0 = time.perf_counter()
    payload = json.dumps({
        "cand_code": cand_code,
        "entry_point": task["entry_point"],
        "base_inputs": _json_encode_val(task["base_input"]),
        "plus_inputs": _json_encode_val(task["plus_input"]),
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _CANDIDATE_ONLY_JSON_WORKER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "evaluator": "diagnostic_local_json",
            "base_ok": False,
            "plus_ok": False,
            "status": "timeout",
            "error": f"candidate_timeout_{timeout_s}s",
            "grading_s": round(time.perf_counter() - t0, 6),
        }
    except Exception as exc:
        return {
            "evaluator": "diagnostic_local_json",
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"subproc_error:{type(exc).__name__}:{exc}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    if proc.returncode != 0 or not proc.stdout:
        return {
            "evaluator": "diagnostic_local_json",
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"subproc_rc_{proc.returncode}:{(proc.stderr or '')[:180]}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    try:
        res = json.loads(proc.stdout)
    except Exception as exc:
        return {
            "evaluator": "diagnostic_local_json",
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"json_decode_error:{exc}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    if not res.get("compile_ok"):
        return {
            "evaluator": "diagnostic_local_json",
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": str(res.get("error") or "compile_failed")[:200],
            "grading_s": round(time.perf_counter() - t0, 6),
        }

    atol = float(task.get("atol") or 0.0)
    exp_base = expected_entry["base"]
    exp_plus = expected_entry["plus"]

    def _grade_list(got_list: List[List[Any]], exp_list: Sequence[Any]) -> Tuple[bool, Optional[str]]:
        if len(got_list) != len(exp_list):
            return False, f"len_mismatch:{len(got_list)}!={len(exp_list)}"
        for idx, (pair, exp) in enumerate(zip(got_list, exp_list)):
            tag, raw_val = pair[0], pair[1]
            if tag != "ok":
                return False, f"runtime_error@{idx}:{raw_val}"
            val = _json_decode_val(raw_val)
            if not _evalplus_equal(val, exp, atol):
                return False, f"wrong_output@{idx}"
        return True, None

    base_ok, base_err = _grade_list(res["base_outputs"], exp_base)
    if not base_ok:
        return {
            "evaluator": "diagnostic_local_json",
            "base_ok": False,
            "plus_ok": False,
            "status": "fail",
            "error": f"base:{base_err}",
            "grading_s": round(time.perf_counter() - t0, 6),
        }
    plus_ok, plus_err = _grade_list(res["plus_outputs"], exp_plus)
    return {
        "evaluator": "diagnostic_local_json",
        "base_ok": True,
        "plus_ok": bool(plus_ok),
        "status": "pass" if plus_ok else "fail",
        "error": None if plus_ok else f"plus:{plus_err}",
        "grading_s": round(time.perf_counter() - t0, 6),
    }
