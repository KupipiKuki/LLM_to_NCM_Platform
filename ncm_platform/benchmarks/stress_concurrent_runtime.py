"""
Concurrent Mixed-Adapter Stress & Recovery Runner (Promotion Gate #2):
Executes N mixed requests across `/v1/ncm/generate`, `/v1/ncm/infill`, `/v1/completions`, and `/v1/ncm/orchestrate`
at concurrency 1, 2, and 4 against a live `ManagedNCMDaemon`, enforcing:
- Zero non-200 HTTP responses (`total_4xx == 0` and `total_5xx == 0`)
- Zero wrong-adapter executions (`executed_expert` / `ncm_resolved_expert` exact parity, no silent fallback)
- Zero OOMs (`memory_gib <= max_vram_gb` and `cuda_peak_allocated_gib <= max_vram_gb`)
- Zero telemetry DB pollution (`verify_zero_pollution`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_local_validation import (
    ManagedNCMDaemon,
    RESULTS_DIR,
    _collect_run_provenance,
    _registry_max_vram_gb,
    snapshot_db_invocations,
    verify_zero_pollution,
)


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1))
    return round(sorted_vals[idx], 2)


def _build_workload(loaded_experts: set[str]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = [
        {
            "kind": "generate",
            "endpoint": "/v1/ncm/generate",
            "expected_expert": "core",
            "payload": {
                "expert": "core",
                "header": "def add_two(a: int, b: int) -> int:\n    \"\"\"Add ints.\"\"\"",
                "unit_tests": ["assert add_two(2, 3) == 5"],
                "num_candidates": 1,
                "temperature": 0.0,
                "enable_branching": False,
            },
        },
        {
            "kind": "generate",
            "endpoint": "/v1/ncm/generate",
            "expected_expert": "scimath",
            "payload": {
                "expert": "scimath",
                "header": "import numpy as np\n# SciMath: dot product\ndef np_sum(xs):",
                "unit_tests": ["assert np_sum([1, 2, 3]) == 6"],
                "num_candidates": 1,
                "temperature": 0.0,
                "enable_branching": False,
            },
        },
        {
            "kind": "generate",
            "endpoint": "/v1/ncm/generate",
            "expected_expert": "sql_analytics",
            "payload": {
                "expert": "sql_analytics",
                "header": "-- SQLite Query: count rows\nSELECT",
                "unit_tests": [],
                "num_candidates": 1,
                "temperature": 0.0,
                "enable_branching": False,
            },
        },
        {
            "kind": "infill",
            "endpoint": "/v1/ncm/infill",
            "expected_expert": "core",
            "payload": {
                "expert": "core",
                "prefix_code": "def mul(a, b):\n    ",
                "suffix_code": "\n",
                "unit_tests": ["assert mul(3, 4) == 12"],
                "num_candidates": 1,
                "temperature": 0.0,
            },
        },
        {
            "kind": "completions",
            "endpoint": "/v1/completions",
            "expected_expert": "base",
            "payload": {"model": "ncm-base", "prompt": "Question: 2 + 2 = ? Answer: 4", "max_tokens": 0, "echo": True, "logprobs": 1},
        },
        {
            "kind": "completions",
            "endpoint": "/v1/completions",
            "expected_expert": "core",
            "payload": {"model": "ncm-auto", "prompt": "def square(x: int) -> int:\n", "max_tokens": 12, "temperature": 0.0},
        },
    ]
    if "typescript_strict" in loaded_experts:
        items.append({
            "kind": "generate",
            "endpoint": "/v1/ncm/generate",
            "expected_expert": "typescript_strict",
            "payload": {
                "expert": "typescript_strict",
                "header": "// TypeScript: double n\nfunction dbl(n: number): number {",
                "unit_tests": ["assert.strictEqual(dbl(4), 8);"],
                "num_candidates": 1,
                "temperature": 0.0,
                "enable_branching": False,
            },
        })
    if {"task_planner_router", "unit_test_synth"}.issubset(loaded_experts):
        items.append({
            "kind": "orchestrate",
            "endpoint": "/v1/ncm/orchestrate",
            "expected_expert": "orchestrate",
            "expected_step_experts": ["core", "unit_test_synth"],
            "payload": {
                "goal": "Implement clamp_int(x: int, lo: int, hi: int) -> int in core Python clamping x between lo and hi, then synthesize pytest unit tests",
                "num_candidates": 2,
                "max_retries_per_step": 2,
            },
        })
    return items


def _send_one(
    base_url: str,
    item: Dict[str, Any],
    post_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], httpx.Response]] = None,
) -> Dict[str, Any]:
    headers = {"X-NCM-No-Log": "1"}
    t0 = time.perf_counter()
    try:
        if post_fn is not None:
            resp = post_fn(item["endpoint"], headers, item["payload"])
        else:
            with httpx.Client(base_url=base_url, trust_env=False, timeout=180.0) as client:
                resp = client.post(item["endpoint"], headers=headers, json=item["payload"])
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = int(resp.status_code)
        is_5xx = status >= 500
        is_4xx = 400 <= status < 500
        if status != 200:
            return {
                "ok": False,
                "status_code": status,
                "4xx": is_4xx,
                "5xx": is_5xx,
                "wrong_adapter": False,
                "outcome_failed": False,
                "executed_expert": None,
                "latency_ms": lat_ms,
                "error": f"HTTP {status}",
            }

        body = resp.json()
        wrong_adapter = False
        outcome_failed = False
        reported: Any = None
        if item["kind"] in ("generate", "infill"):
            reported = body.get("executed_expert")
            if not isinstance(reported, str) or not reported or reported != item["expected_expert"]:
                wrong_adapter = True
        elif item["kind"] == "completions":
            reported = body.get("ncm_resolved_expert")
            if not isinstance(reported, str) or not reported or reported != item["expected_expert"]:
                wrong_adapter = True
        elif item["kind"] == "orchestrate":
            steps = body.get("step_results")
            if steps is None:
                steps = body.get("steps")
            experts_used = body.get("experts_used")
            reported = [s.get("executed_expert") for s in steps] if isinstance(steps, list) else None
            has_valid_steps = (
                isinstance(steps, list)
                and len(steps) > 0
                and all(
                    isinstance(s, dict)
                    and isinstance(s.get("expert"), str)
                    and bool(s.get("expert"))
                    and isinstance(s.get("executed_expert"), str)
                    and s.get("executed_expert") == s.get("expert")
                    for s in steps
                )
            )
            expected_steps = set(item.get("expected_step_experts") or [])
            has_expected_steps = (not expected_steps) or expected_steps.issubset(set(reported or []))
            has_valid_experts = (experts_used is None) or (isinstance(experts_used, list) and len(experts_used) > 0)
            if not has_valid_steps or not has_expected_steps or not has_valid_experts:
                wrong_adapter = True
            if (
                body.get("plan_valid") is not True
                or body.get("success") is not True
                or not isinstance(steps, list)
                or not all(isinstance(s, dict) and s.get("status") == "passed" for s in steps)
            ):
                outcome_failed = True

        err_msg: Optional[str] = None
        if wrong_adapter:
            err_msg = f"Adapter mismatch: expected={item['expected_expert']} got={reported}"
        elif outcome_failed:
            err_msg = f"Orchestrate outcome failed: plan_valid={body.get('plan_valid')} success={body.get('success')}"

        return {
            "ok": (not wrong_adapter and not outcome_failed),
            "status_code": status,
            "4xx": False,
            "5xx": False,
            "wrong_adapter": wrong_adapter,
            "outcome_failed": outcome_failed,
            "executed_expert": reported,
            "latency_ms": lat_ms,
            "error": err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": 0,
            "4xx": False,
            "5xx": True,
            "wrong_adapter": False,
            "outcome_failed": False,
            "executed_expert": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": repr(exc),
        }


def summarize_stress_results(
    stages: List[Dict[str, Any]],
    health_start: Dict[str, Any],
    max_vram_gb: float,
    iso: Dict[str, Any],
    registry_path: Path,
) -> Dict[str, Any]:
    total_requests = sum(int(s.get("requests", 0)) for s in stages)
    total_ok = sum(int(s.get("ok_count", 0)) for s in stages)
    total_4xx = sum(int(s.get("unexpected_4xx", 0)) for s in stages)
    total_5xx = sum(int(s.get("unexpected_5xx", 0)) for s in stages)
    total_non_200 = sum(int(s.get("non_200_count", s.get("unexpected_4xx", 0) + s.get("unexpected_5xx", 0))) for s in stages)
    total_wrong = sum(int(s.get("wrong_adapter_count", 0)) for s in stages)
    total_outcome_failures = sum(int(s.get("outcome_failure_count", 0)) for s in stages)

    startup_mem = float(health_start.get("memory_gib", health_start.get("memory_gb", 0.0)))
    peak_mem = max([startup_mem] + [float(s.get("memory_gib_after", 0.0)) for s in stages])
    startup_cuda_alloc = float(health_start.get("cuda_peak_allocated_gib", 0.0))
    peak_cuda_alloc = max([startup_cuda_alloc] + [float(s.get("cuda_peak_allocated_gib_after", 0.0)) for s in stages])
    startup_cuda_res = float(health_start.get("cuda_peak_reserved_gib", 0.0))
    peak_cuda_res = max([startup_cuda_res] + [float(s.get("cuda_peak_reserved_gib_after", 0.0)) for s in stages])

    gate_passed = (
        total_requests > 0
        and total_ok == total_requests
        and total_non_200 == 0
        and total_4xx == 0
        and total_5xx == 0
        and total_wrong == 0
        and total_outcome_failures == 0
        and peak_mem <= max_vram_gb
        and peak_cuda_alloc <= max_vram_gb
        and bool(iso.get("zero_pollution"))
    )
    return {
        "report": "v321_concurrent_stress_report",
        "gate_passed": gate_passed,
        "provenance": _collect_run_provenance(registry_path, []),
        "vram_cap_gib": max_vram_gb,
        "total_requests": total_requests,
        "total_ok": total_ok,
        "total_4xx": total_4xx,
        "total_5xx": total_5xx,
        "total_non_200": total_non_200,
        "total_wrong_adapter": total_wrong,
        "total_outcome_failures": total_outcome_failures,
        "startup_memory_gib": startup_mem,
        "peak_memory_gib": peak_mem,
        "startup_cuda_peak_allocated_gib": startup_cuda_alloc,
        "peak_cuda_allocated_gib": peak_cuda_alloc,
        "peak_cuda_reserved_gib": peak_cuda_res,
        "cuda_reserved_within_cap": peak_cuda_res <= max_vram_gb,
        "telemetry_isolation": iso,
        "stages": stages,
    }


def summarize_stage(
    conc: int,
    requests_count: int,
    wall_s: float,
    results: List[Dict[str, Any]],
    h_after: Dict[str, Any],
) -> Dict[str, Any]:
    latencies = sorted(float(r["latency_ms"]) for r in results)
    ok_count = sum(1 for r in results if r.get("ok"))
    err_4xx = sum(1 for r in results if r.get("4xx"))
    err_5xx = sum(1 for r in results if r.get("5xx"))
    non_200 = sum(1 for r in results if int(r.get("status_code", 0)) != 200)
    wrong_adapter = sum(1 for r in results if r.get("wrong_adapter"))
    outcome_failures = sum(1 for r in results if r.get("outcome_failed"))
    errors = [str(r["error"]) for r in results if r.get("error")][:10]
    return {
        "concurrency": conc,
        "requests": requests_count,
        "wall_s": wall_s,
        "ok_count": ok_count,
        "unexpected_4xx": err_4xx,
        "unexpected_5xx": err_5xx,
        "non_200_count": non_200,
        "wrong_adapter_count": wrong_adapter,
        "outcome_failure_count": outcome_failures,
        "p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_ms": _percentile(latencies, 95.0),
        "memory_gib_after": float(h_after.get("memory_gib", h_after.get("memory_gb", 0.0))),
        "cuda_peak_allocated_gib_after": float(h_after.get("cuda_peak_allocated_gib", 0.0)),
        "cuda_peak_reserved_gib_after": float(h_after.get("cuda_peak_reserved_gib", 0.0)),
        "sample_errors": errors,
    }


def run_stress(
    registry_path: Path,
    total_requests: int = 1000,
    concurrencies: List[int] = [1, 2, 4],
    port: int = 8767,
) -> Dict[str, Any]:
    pre_db = snapshot_db_invocations(ROOT_DIR)
    max_vram_gb = _registry_max_vram_gb(registry_path)
    daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag="concurrent_stress")
    stages: List[Dict[str, Any]] = []
    try:
        health_start = daemon.start()
        loaded = set(health_start.get("loaded_experts", []))
        workload = _build_workload(loaded)
        per_stage = max(1, total_requests // max(1, len(concurrencies)))

        for idx, conc in enumerate(concurrencies):
            req_count = per_stage if idx < len(concurrencies) - 1 else max(1, total_requests - per_stage * (len(concurrencies) - 1))
            batch = [workload[i % len(workload)] for i in range(req_count)]
            results: List[Dict[str, Any]] = []

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [ex.submit(_send_one, daemon.url, item) for item in batch]
                for fut in as_completed(futs):
                    results.append(fut.result())
            wall_s = round(time.perf_counter() - t0, 2)
            with httpx.Client(base_url=daemon.url, trust_env=False, timeout=30.0) as hc:
                h_after = hc.get("/health").json()

            stages.append(summarize_stage(conc, len(batch), wall_s, results, h_after))
    finally:
        daemon.stop()

    iso = verify_zero_pollution(pre_db, ROOT_DIR)
    return summarize_stress_results(stages, health_start, max_vram_gb, iso, registry_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Promotion Gate #2 concurrent mixed-adapter stress runner.")
    parser.add_argument("--registry", default="config/registry_v32_15b_27experts.json")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--out", default="benchmarks/results/v321_concurrent_stress_report.json")
    args = parser.parse_args()

    reg_path = Path(args.registry)
    if not reg_path.is_absolute():
        reg_path = ROOT_DIR / reg_path
    rep = run_stress(reg_path, total_requests=args.requests, concurrencies=args.concurrency, port=args.port)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
