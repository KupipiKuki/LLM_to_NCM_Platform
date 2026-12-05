r"""
Tier 2 Official EvalPlus HumanEval+ & MBPP+ Evaluator (`v2.3.0`):
Runs with zero hidden-test leakage against the local NCM OpenAI/NCM/Ensemble endpoints using
exact tasks and augmented `plus_input` suites from `evalplus.data` inside isolated Windows
subprocesses (bypassing POSIX `SIGALRM`/`resource.setrlimit`).

Must be executed using `.venv-bench\Scripts\python.exe` (which has `evalplus` installed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List

import httpx
from evalplus.data import get_human_eval_plus, get_mbpp_plus

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"

# Isolated child runner comparing candidate execution against canonical reference on base + plus inputs
_SUBPROC_EVAL = r"""
import copy, json, math, sys
import numpy as np

payload = json.loads(sys.stdin.read())
canonical_code = payload["canonical_code"]
cand_code = payload["cand_code"]
entry_point = payload["entry_point"]
base_inputs = payload["base_inputs"]
plus_inputs = payload["plus_inputs"]
atol = float(payload.get("atol") or 0.0)

def _equal(a, b, tol):
    if isinstance(a, float) or isinstance(b, float):
        try:
            if math.isnan(a) and math.isnan(b):
                return True
            return abs(float(a) - float(b)) <= max(1e-6, tol)
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_equal(a[k], b[k], tol) for k in a)
    try:
        if type(a) != type(b) and isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) <= max(1e-6, tol)
        res = (a == b)
        if hasattr(res, "all"):
            return bool(res.all())
        return bool(res)
    except Exception:
        return False

gt_ns = {}
exec(canonical_code, gt_ns)
gt_fn = gt_ns[entry_point]

cand_ns = {}
try:
    exec(cand_code, cand_ns)
except Exception:
    print(json.dumps({"base_ok": False, "plus_ok": False}))
    sys.exit(0)

if entry_point not in cand_ns:
    print(json.dumps({"base_ok": False, "plus_ok": False}))
    sys.exit(0)
cand_fn = cand_ns[entry_point]

def _check_suite(inputs):
    for args in inputs:
        try:
            exp = gt_fn(*copy.deepcopy(args))
            got = cand_fn(*copy.deepcopy(args))
        except Exception:
            return False
        if not _equal(got, exp, atol):
            return False
    return True

base_ok = _check_suite(base_inputs)
plus_ok = base_ok and _check_suite(plus_inputs)
print(json.dumps({"base_ok": base_ok, "plus_ok": plus_ok}))
"""


def _eval_candidate(task: Dict[str, Any], cand_code: str, timeout_sec: float = 4.0) -> Dict[str, bool]:
    canonical_code = task["prompt"] + task["canonical_solution"]
    payload = {
        "canonical_code": canonical_code,
        "cand_code": cand_code,
        "entry_point": task["entry_point"],
        "base_inputs": task["base_input"],
        "plus_inputs": task["plus_input"],
        "atol": task.get("atol", 0.0),
    }
    try:
        # Skip pickle/JSON issues cleanly if exotic types appear; default=repr fallback isn't needed for JSON-safe inputs
        encoded = json.dumps(payload)
    except TypeError:
        return {"base_ok": False, "plus_ok": False}

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROC_EVAL],
            input=encoded,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {"base_ok": False, "plus_ok": False}


def run_evalplus_mode(
    client: httpx.Client,
    tasks: List[Dict[str, Any]],
    mode_name: str,
    use_ncm_generate: bool = False,
    use_ensemble: bool = False,
    model_or_expert: str = "ncm-core",
    seed: int = 3200,
) -> Dict[str, Any]:
    headers = {"X-NCM-No-Log": "1"}
    base_pass = 0
    plus_pass = 0
    latencies: List[float] = []

    for idx, task in enumerate(tasks):
        t0 = time.perf_counter()
        task_seed = (seed + idx) if (seed and seed > 0) else None
        if use_ensemble:
            # Strict zero test leakage: only prompt header is sent (unit_tests=[]).
            ens_payload: Dict[str, Any] = {
                "header": task["prompt"],
                "unit_tests": [],
                "experts": ["auto"],
                "candidates_per_expert": 2,
                "temperature": 0.45,
                "max_iterations": 2,
                "target_score": 70.0,
                "fast_path_primary": True,
            }
            if task_seed is not None:
                ens_payload["seed"] = task_seed
            resp = client.post(
                "/v1/ncm/ensemble",
                headers=headers,
                json=ens_payload,
            )
            resp.raise_for_status()
            body = resp.json()
            lat_ms = float(body["total_latency_ms"])
            cand_code = body["best_code"] or task["prompt"]
        elif use_ncm_generate:
            # Strict zero test leakage: only prompt header is sent (unit_tests=[]).
            gen_payload: Dict[str, Any] = {
                "expert": model_or_expert,
                "header": task["prompt"],
                "unit_tests": [],
                "num_candidates": 4,
            }
            if task_seed is not None:
                gen_payload["seed"] = task_seed
            resp = client.post(
                "/v1/ncm/generate",
                headers=headers,
                json=gen_payload,
            )
            resp.raise_for_status()
            body = resp.json()
            lat_ms = float(body["latency_ms"])
            cand_code = body["code"]
        else:
            resp = client.post(
                "/v1/completions",
                headers=headers,
                json={"model": model_or_expert, "prompt": task["prompt"], "max_tokens": 160, "temperature": 0.0},
            )
            resp.raise_for_status()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            comp = resp.json()["choices"][0]["text"]
            cand_code = task["prompt"] + comp

        latencies.append(lat_ms)
        ver = _eval_candidate(task, cand_code)
        if ver["base_ok"]:
            base_pass += 1
        if ver["plus_ok"]:
            plus_pass += 1

    n = len(tasks)
    return {
        "mode": mode_name,
        "tasks": n,
        "passed_base": base_pass,
        "base_pct": round(100.0 * base_pass / max(1, n), 2),
        "passed_plus": plus_pass,
        "plus_pct": round(100.0 * plus_pass / max(1, n), 2),
        "humaneval_passed": base_pass,
        "humaneval_pct": round(100.0 * base_pass / max(1, n), 2),
        "humaneval_plus_passed": plus_pass,
        "humaneval_plus_pct": round(100.0 * plus_pass / max(1, n), 2),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvalPlus HumanEval+ or MBPP+ benchmark on Windows.")
    parser.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    parser.add_argument("--dataset", choices=("humaneval", "mbpp"), default="humaneval")
    parser.add_argument("--limit", type=int, default=0, help="0 runs all tasks in the selected dataset.")
    parser.add_argument("--include-ensemble", action="store_true")
    parser.add_argument("--skip-raw-baselines", action="store_true")
    parser.add_argument("--seed", type=int, default=3200, help="Deterministic paired sampling seed (<=0 disables).")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dataset = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
    ordered_keys = sorted(dataset.keys(), key=lambda k: int(k.split("/")[1]))
    tasks = [dataset[k] for k in ordered_keys]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    is_local = any(h in args.daemon_url for h in ("127.0.0.1", "localhost", "::1"))
    with httpx.Client(base_url=args.daemon_url, timeout=360.0, trust_env=not is_local) as client:
        modes: Dict[str, Any] = {}
        if not args.skip_raw_baselines:
            modes["ncm_base_pass1"] = run_evalplus_mode(client, tasks, "ncm_base_pass1", model_or_expert="ncm-base", seed=args.seed)
            modes["ncm_core_pass1"] = run_evalplus_mode(client, tasks, "ncm_core_pass1", model_or_expert="ncm-core", seed=args.seed)
        m_n4 = run_evalplus_mode(client, tasks, "ncm_core_n4_doctest", use_ncm_generate=True, model_or_expert="core", seed=args.seed)
        modes["ncm_core_n4_doctest"] = m_n4
        if args.include_ensemble:
            modes["ncm_ensemble_zero_leak"] = run_evalplus_mode(
                client, tasks, "ncm_ensemble_zero_leak", use_ensemble=True, seed=args.seed
            )

    m_base = modes.get("ncm_base_pass1", {})
    m_core = modes.get("ncm_core_pass1", {})
    out = {
        "tier": f"TIER_2_EVALPLUS_{args.dataset.upper()}_PLUS",
        "version": "2.5.0",
        "dataset": args.dataset,
        "tasks": len(tasks),
        "zero_test_leakage": True,
        "modes": modes,
        "lora_specialist_lift_base_pct": round(m_core["base_pct"] - m_base["base_pct"], 2) if (m_base and m_core) else 0.0,
        "doctest_verifier_lift_base_pct": round(m_n4["base_pct"] - m_core["base_pct"], 2) if m_core else 0.0,
        "doctest_verifier_lift_plus_pct": round(m_n4["plus_pct"] - m_core["plus_pct"], 2) if m_core else 0.0,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    default_name = "tier2_evalplus_humaneval.json" if args.dataset == "humaneval" else "tier2_evalplus_mbpp.json"
    out_path = Path(args.out) if args.out else (RESULTS_DIR / default_name)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
