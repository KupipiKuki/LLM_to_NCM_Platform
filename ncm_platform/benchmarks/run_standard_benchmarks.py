"""
Tier 1 Standard Holdout Ablation Runner (`v2.2.1` / R11-05):
Evaluates NCM against staged local benchmarks completely offline via live HTTP daemon:
  1. Full 252-task Google MBPP holdout (`benchmarks/mbpp_test_holdout.jsonl`):
       - ncm-base raw pass@1 (/v1/completions)
       - ncm-core raw pass@1 (/v1/completions)
       - ncm-core N=4 sandbox-verified (/v1/ncm/generate)
     Quantifies LoRA Specialist Lift and Verifier Lift cleanly.
  2. 48-task 8-domain specialist holdout (`benchmarks/eval_domains_pool_a_b.jsonl`):
       - Measures `ncm-auto` router accuracy + verified pass rate.
  3. 30-task Logic & Quantitative holdout (`benchmarks/eval_logic_reasoner.jsonl`):
       - Compares `ncm-base` vs. `ncm-logic_reasoner`.
Also verifies zero pollution of `ncm_knowledge.db` using `X-NCM-No-Log: 1`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import run_domain_verifier, verify_python_candidate
from runtime.telemetry.knowledge_db import NCMKnowledgeDB


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def _db_invocation_count(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    return int(NCMKnowledgeDB(db_path).get_summary_stats()["invocations"])


def _run_openai_code_pass(
    client: httpx.Client,
    items: List[Dict[str, Any]],
    model_name: str,
    headers: Dict[str, str],
) -> Dict[str, Any]:
    ast_ok = 0
    passed = 0
    latencies: List[float] = []
    for item in items:
        prompt = item["header"].rstrip() + "\n"
        t0 = time.perf_counter()
        resp = client.post(
            "/v1/completions",
            headers=headers,
            json={"model": model_name, "prompt": prompt, "max_tokens": 160, "temperature": 0.0},
        )
        resp.raise_for_status()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        comp = resp.json()["choices"][0]["text"]
        full_code = (prompt + comp).rstrip()
        ver = verify_python_candidate(full_code, item.get("unit_tests", []))
        if ver.ast_valid:
            ast_ok += 1
            if ver.tests_passed:
                passed += 1
    n = len(items)
    return {
        "model": model_name,
        "mode": "openai_completions_greedy_pass1",
        "tasks": n,
        "ast_valid": ast_ok,
        "passed": passed,
        "ast_rate": round(ast_ok / max(1, n), 4),
        "pass_rate": round(passed / max(1, n), 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def _run_ncm_verified_pass(
    client: httpx.Client,
    items: List[Dict[str, Any]],
    expert: str,
    headers: Dict[str, str],
    num_candidates: int = 4,
) -> Dict[str, Any]:
    ast_ok = 0
    passed = 0
    latencies: List[float] = []
    for item in items:
        resp = client.post(
            "/v1/ncm/generate",
            headers=headers,
            json={
                "expert": expert,
                "header": item["header"],
                "unit_tests": item.get("unit_tests", []),
                "required_selectors": item.get("required_selectors"),
                "num_candidates": num_candidates,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        latencies.append(float(body["latency_ms"]))
        if body["ast_valid"]:
            ast_ok += 1
        if body["ast_valid"] and body["tests_passed"]:
            passed += 1
    n = len(items)
    return {
        "model": f"ncm-{expert}",
        "mode": f"ncm_generate_n{num_candidates}_verified",
        "tasks": n,
        "ast_valid": ast_ok,
        "passed": passed,
        "ast_rate": round(ast_ok / max(1, n), 4),
        "pass_rate": round(passed / max(1, n), 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def _run_ncm_ensemble_pass(
    client: httpx.Client,
    items: List[Dict[str, Any]],
    headers: Dict[str, str],
    experts: List[str],
) -> Dict[str, Any]:
    ast_ok = 0
    passed = 0
    latencies: List[float] = []
    for item in items:
        resp = client.post(
            "/v1/ncm/ensemble",
            headers=headers,
            json={
                "header": item["header"],
                "unit_tests": item.get("unit_tests", []),
                "experts": experts,
                "candidates_per_expert": 2,
                "temperature": 0.45,
                "max_iterations": 2,
                "target_score": 70.0,
                "fast_path_primary": True,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        latencies.append(float(body["total_latency_ms"]))
        if body["success"]:
            ast_ok += 1
            passed += 1
    n = len(items)
    return {
        "model": "+".join(experts),
        "mode": "ncm_ensemble_refactor_loop",
        "tasks": n,
        "ast_valid": ast_ok,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def _run_domains_auto_router(
    client: httpx.Client,
    items: List[Dict[str, Any]],
    headers: Dict[str, str],
    available_experts: set[str],
) -> Dict[str, Any]:
    routed_correct = 0
    ast_ok = 0
    passed = 0
    per_domain: Dict[str, Dict[str, int]] = {}
    latencies: List[float] = []
    for item in items:
        exp_dom = item["domain"]
        predicted = NCMInferenceEngine.route_expert(item["header"], available_experts)
        if predicted == exp_dom:
            routed_correct += 1
        resp = client.post(
            "/v1/ncm/generate",
            headers=headers,
            json={
                "expert": "auto",
                "header": item["header"],
                "unit_tests": item.get("unit_tests", []),
                "required_selectors": item.get("required_selectors"),
                "num_candidates": 4,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        latencies.append(float(body["latency_ms"]))
        slot = per_domain.setdefault(exp_dom, {"tasks": 0, "routed_exact": 0, "ast_valid": 0, "passed": 0})
        slot["tasks"] += 1
        if predicted == exp_dom:
            slot["routed_exact"] += 1
        if body["ast_valid"]:
            ast_ok += 1
            slot["ast_valid"] += 1
        if body["ast_valid"] and body["tests_passed"]:
            passed += 1
            slot["passed"] += 1
    n = len(items)
    return {
        "tasks": n,
        "router_exact_matches": routed_correct,
        "router_accuracy": round(routed_correct / max(1, n), 4),
        "ast_valid": ast_ok,
        "passed": passed,
        "ast_rate": round(ast_ok / max(1, n), 4),
        "pass_rate": round(passed / max(1, n), 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "per_domain": per_domain,
    }


def _run_logic_comparison(
    client: httpx.Client,
    items: List[Dict[str, Any]],
    headers: Dict[str, str],
) -> Dict[str, Any]:
    out = {}
    for model_name in ("ncm-base", "ncm-logic_reasoner"):
        passed = 0
        ast_ok = 0
        latencies: List[float] = []
        for item in items:
            t0 = time.perf_counter()
            if model_name == "ncm-base":
                resp = client.post(
                    "/v1/completions",
                    headers=headers,
                    json={"model": model_name, "prompt": item["header"], "max_tokens": 160, "temperature": 0.0},
                )
                resp.raise_for_status()
                lat_ms = (time.perf_counter() - t0) * 1000.0
                full_text = item["header"] + resp.json()["choices"][0]["text"]
                ver = run_domain_verifier("logic_qa", full_text, unit_tests=item.get("unit_tests", []))
                ok_ast, ok_pass = ver.ast_valid, ver.tests_passed
            else:
                resp = client.post(
                    "/v1/ncm/generate",
                    headers=headers,
                    json={
                        "expert": "logic_reasoner",
                        "header": item["header"],
                        "unit_tests": item.get("unit_tests", []),
                        "num_candidates": 4,
                    },
                )
                resp.raise_for_status()
                b = resp.json()
                lat_ms = float(b["latency_ms"])
                ok_ast, ok_pass = bool(b["ast_valid"]), bool(b["tests_passed"])
            latencies.append(lat_ms)
            if ok_ast:
                ast_ok += 1
            if ok_ast and ok_pass:
                passed += 1
        n = len(items)
        out[model_name] = {
            "tasks": n,
            "ast_valid": ast_ok,
            "passed": passed,
            "pass_rate": round(passed / max(1, n), 4),
            "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        }
    out["lora_logic_lift_pct"] = round(
        (out["ncm-logic_reasoner"]["pass_rate"] - out["ncm-base"]["pass_rate"]) * 100.0, 2
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 1 standard holdout benchmarks.")
    parser.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    parser.add_argument("--mbpp-limit", type=int, default=0, help="0 runs all 252 MBPP holdout tasks.")
    parser.add_argument("--include-ensemble", action="store_true")
    args = parser.parse_args()

    reg = json.loads((ROOT_DIR / "config" / "registry.json").read_text(encoding="utf-8"))
    db_path = ROOT_DIR / reg.get("knowledge_db_path", "ncm_knowledge.db")
    db_before = _db_invocation_count(db_path)

    mbpp_items = _load_jsonl(ROOT_DIR / "benchmarks" / "mbpp_test_holdout.jsonl")
    if args.mbpp_limit > 0:
        mbpp_items = mbpp_items[: args.mbpp_limit]
    domain_items = _load_jsonl(ROOT_DIR / "benchmarks" / "eval_domains_pool_a_b.jsonl")
    exp_v25_path = ROOT_DIR / "benchmarks" / "eval_specialists_v25.jsonl"
    expanded_items = _load_jsonl(exp_v25_path) if exp_v25_path.exists() else []
    logic_items = _load_jsonl(ROOT_DIR / "benchmarks" / "eval_logic_reasoner.jsonl")

    headers = {"X-NCM-No-Log": "1"}
    is_local = any(h in args.daemon_url for h in ("127.0.0.1", "localhost", "::1"))
    with httpx.Client(base_url=args.daemon_url, timeout=360.0, trust_env=not is_local) as client:
        health = client.get("/health").json()
        experts = set(health["loaded_experts"])

        mbpp_base = _run_openai_code_pass(client, mbpp_items, "ncm-base", headers)
        mbpp_core_raw = _run_openai_code_pass(client, mbpp_items, "ncm-core", headers)
        mbpp_core_ver = _run_ncm_verified_pass(client, mbpp_items, "core", headers, num_candidates=4)
        mbpp_ensemble = None
        if args.include_ensemble:
            mbpp_ensemble = _run_ncm_ensemble_pass(client, mbpp_items, headers, ["auto"])

        domains_auto = _run_domains_auto_router(client, domain_items, headers, experts)
        expanded_auto = _run_domains_auto_router(client, expanded_items, headers, experts) if expanded_items else None
        logic_cmp = _run_logic_comparison(client, logic_items, headers)

    db_after = _db_invocation_count(db_path)
    mbpp_block: Dict[str, Any] = {
        "ncm_base_raw_pass1": mbpp_base,
        "ncm_core_raw_pass1": mbpp_core_raw,
        "ncm_core_n4_verified": mbpp_core_ver,
        "lora_specialist_lift_pct": round((mbpp_core_raw["pass_rate"] - mbpp_base["pass_rate"]) * 100.0, 2),
        "verifier_lift_pct": round((mbpp_core_ver["pass_rate"] - mbpp_core_raw["pass_rate"]) * 100.0, 2),
        "total_lift_over_base_pct": round((mbpp_core_ver["pass_rate"] - mbpp_base["pass_rate"]) * 100.0, 2),
    }
    if mbpp_ensemble is not None:
        mbpp_block["ncm_ensemble_verified"] = mbpp_ensemble
        mbpp_block["ensemble_lift_over_core_n4_pct"] = round(
            (mbpp_ensemble["pass_rate"] - mbpp_core_ver["pass_rate"]) * 100.0, 2
        )

    out = {
        "tier": "TIER_1_OFFLINE_STANDARD_HOLDOUTS",
        "version": "2.5.0",
        "memory_gb": health["memory_gb"],
        "telemetry_isolation": {
            "db_invocations_before": db_before,
            "db_invocations_after": db_after,
            "zero_pollution": db_before == db_after,
        },
        "mbpp_holdout": mbpp_block,
        "multi_domain_48_auto_routed": domains_auto,
        "expanded_specialists_100": expanded_auto,
        "logic_reasoner_30_ablation": logic_cmp,
    }
    res_dir = ROOT_DIR / "benchmarks" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "tier1_standard_holdout.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
