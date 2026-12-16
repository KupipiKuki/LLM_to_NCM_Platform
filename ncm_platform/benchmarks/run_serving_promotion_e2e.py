"""Live Full-Stack Serving-Path End-to-End Verification (Serving Promotion v3).

Addresses Sol's Serving-Promotion Review Finding #2 by exercising the FULL co-resident stack
through the production FastAPI serving path (`POST /v1/ncm/generate` WITHOUT `NCM_BENCHMARK_MODE=1`):
  1. Pinned Controller: `Qwen3.5-4B-Q4_K_M.gguf` (`ctx=8192`, `q8_0` KV, `--reasoning-budget 1024`,
     `max_tokens=1536`, `response_format={"type": "json_object"}`, `--jinja`)
  2. Production FastAPI NCM Runtime: `runtime.server.api:create_app --factory` with the pinned
     27-expert registry, `NCM_BWRAP_VERIFY=1`, `benchmark_mode=false`, and `X-NCM-No-Log: 1` per request
  3. Authoritative header assembly (`source_signature`, `source_contract`), deterministic `import re`,
     check merging (`public_tests` + `unit_tests`), exact-source pre-sandbox deduplication, and
     lexicographic ranked incumbent retention ALL execute live inside `POST /v1/ncm/generate`
  4. Full 25-case + 10-recovery-turn evaluation on Sol's frozen `qa_holdout_v13.json` with 250 ms
     in-flight GPU VRAM + Host RAM polling (`InFlightTelemetryPoller`) and post-selection hidden
     grading via `verify_python_candidate_bwrap` (`bwrap --clearenv`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext4_hybrid_ssm_screen import (  # noqa: E402
    canonical_sha256,
    deterministic_tokenize,
    evaluate_streaming_metrics,
    stream_openai_chat_completion,
    validate_raw_tool_call_schema,
)
from benchmarks.run_step1_reference_comparison import summarize_latency_distribution  # noqa: E402
from benchmarks.run_step2_multiturn_recovery import ALLOWED_ROSTER, resolve_step2_dispatch  # noqa: E402
from benchmarks.telemetry_poller import (  # noqa: E402
    InFlightTelemetryPoller,
    sample_gpu_vram,
    sample_host_ram,
)
from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap  # noqa: E402
from runtime.engine.recovery_policy import (  # noqa: E402
    extract_safe_regression_tests,
    extract_source_contract,
    load_serving_profile,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _kill_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _get_json(url: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    with _opener().open(url, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _post_ncm_generate(url: str, payload: Dict[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/ncm/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
    body["_http_wall_s"] = round(time.perf_counter() - t0, 4)
    return body


def _wait_http(url: str, timeout_s: float = 180.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last = ""
    while time.perf_counter() < deadline:
        try:
            return _get_json(url, timeout_s=5.0)
        except Exception as exc:
            last = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timeout waiting for {url}: {last}")


def _find_model_gguf(hf_hub: Path, repo_dir_name: str) -> Path:
    snap_dir = hf_hub / repo_dir_name / "snapshots"
    ggufs = [p for p in sorted(snap_dir.rglob("*.gguf")) if "mmproj" not in p.name.lower()]
    if not ggufs:
        raise FileNotFoundError(f"No non-mmproj GGUF found under {snap_dir}")
    return ggufs[0]


def _target_fn_name(signature: str) -> str:
    clean = (signature or "").strip()
    if clean.startswith("def "):
        clean = clean[4:].strip()
    return clean.split("(", 1)[0].strip()


def _verify_bwrap(code: str, tests: List[str]) -> tuple[bool, Optional[str]]:
    res = verify_python_candidate_bwrap(code, tests)
    ok = bool(res.get("ast_valid") and res.get("tests_passed"))
    err = None if ok else str(res.get("error") or "bwrap_verify_failed")[:240]
    return ok, err


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Full-Stack Serving-Path E2E Verification on QA13.")
    parser.add_argument("--cases-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    parser.add_argument("--ncm-port", type=int, default=18766)
    parser.add_argument("--llama-port", type=int, default=19933)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile = load_serving_profile()
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    q35_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")

    fixture_raw = args.cases_json.read_bytes()
    fixture_sha = hashlib.sha256(fixture_raw).hexdigest()
    fixture_data = json.loads(fixture_raw.decode("utf-8"))
    cases: List[Dict[str, Any]] = fixture_data["cases"] if isinstance(fixture_data, dict) and "cases" in fixture_data else fixture_data
    canonical_cases_sha = canonical_sha256(cases)
    reg_file_sha = _sha256_file(registry_27)
    model_sha = _sha256_file(q35_gguf)
    runner_sha = _sha256_file(Path(__file__))

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)

    # Launch production FastAPI NCM server WITHOUT NCM_BENCHMARK_MODE=1
    ncm_env = os.environ.copy()
    ncm_env.pop("NCM_BENCHMARK_MODE", None)
    ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
    ncm_env["NCM_BWRAP_VERIFY"] = "1"
    ncm_env["HF_HUB_OFFLINE"] = "1"
    ncm_env["USE_HUB_KERNELS"] = "0"
    ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
    ncm_env["PYTHONPATH"] = str(ROOT_DIR)

    ncm_url = f"http://127.0.0.1:{args.ncm_port}"
    llama_url = f"http://127.0.0.1:{args.llama_port}"

    system_prompt = (
        "You are an NCM Architect controller. Respond with ONLY a single strict JSON object matching:\n"
        '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
        '"arguments": {"guidance": "<concise 1-sentence implementation docstring under 60 tokens>"}}.\n'
        f"Allowed specialists: {list(ALLOWED_ROSTER)}. "
        "Do NOT rewrite the function signature (the runtime preserves it verbatim). "
        "Do NOT output prose outside the JSON object."
    )

    ncm_log_fh = open(args.out.parent / "serving_e2e_ncm.log", "w", encoding="utf-8")
    llama_log_fh = open(args.out.parent / "serving_e2e_llama.log", "w", encoding="utf-8")
    ncm_proc = None
    llama_proc = None

    try:
        ncm_proc = subprocess.Popen(
            [
                str(venv_py), "-B", "-m", "uvicorn",
                "runtime.server.api:create_app", "--factory",
                "--app-dir", str(ROOT_DIR),
                "--host", "127.0.0.1", "--port", str(args.ncm_port),
            ],
            cwd=str(args.ncm_hold),
            env=ncm_env,
            stdout=ncm_log_fh,
            stderr=subprocess.STDOUT,
        )
        health = _wait_http(f"{ncm_url}/health", timeout_s=180.0)
        serving_prof_resp = _get_json(f"{ncm_url}/v1/ncm/serving-profile")
        print(f"NCM_READY: experts={len(health.get('loaded_experts') or [])} bwrap={serving_prof_resp['runtime_posture']['bwrap_verify_enabled']} benchmark_mode={serving_prof_resp['runtime_posture']['benchmark_mode']} vram={sample_gpu_vram()}", flush=True)

        llama_proc = subprocess.Popen(
            [
                str(args.llama_exe), "serve",
                "-m", str(q35_gguf),
                "--alias", "Qwen3.5-4B",
                "--host", "127.0.0.1", "--port", str(args.llama_port),
                "--ctx-size", "8192",
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "--reasoning-budget", "1024",
                "--jinja",
                "--log-colors", "off",
            ],
            stdout=llama_log_fh,
            stderr=subprocess.STDOUT,
        )
        _wait_http(f"{llama_url}/health", timeout_s=180.0)
        print(f"LLAMA_READY: vram={sample_gpu_vram()}", flush=True)

        per_case: List[Dict[str, Any]] = []
        turn1_ctrl_lats: List[float] = []
        turn1_ncm_lats: List[float] = []
        rec_ctrl_lats: List[float] = []
        rec_ncm_lats: List[float] = []

        total_turns = 0
        schema_ok_turns = 0
        routing_ok_turns = 0
        turn1_hidden_pass = 0
        turn1_route_qualified_hidden_pass = 0
        recovery_total = 0
        recovery_schema_ok = 0
        recovery_hidden_pass = 0
        recovery_newly_recovered = 0
        recovery_regressions = 0
        incumbent_selected_count = 0
        new_recovery_selected_count = 0
        reg_tests_proposed = 0
        reg_tests_accepted = 0
        finish_reason_counts: Dict[str, int] = {}

        with InFlightTelemetryPoller(interval_s=0.25) as poller:
            for idx, case in enumerate(cases, start=1):
                cid = str(case["case_id"])
                src_contract = extract_source_contract(str(case.get("instruction") or ""))
                user_t1 = (
                    f"CASE_ID: {cid}\n"
                    f"TASK: {case['instruction']}\n"
                    f"PUBLIC_SMOKE_TESTS: {json.dumps(case['public_tests'])}\n"
                    "Respond with a single strict JSON tool call."
                )
                total_turns += 1
                s1 = stream_openai_chat_completion(
                    base_url=llama_url,
                    model="Qwen3.5-4B",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_t1},
                    ],
                    max_tokens=1536,
                    temperature=0.0,
                    timeout_s=180.0,
                    response_format={"type": "json_object"},
                )
                raw_t1 = s1["extracted_output"]
                m1 = evaluate_streaming_metrics(s1["timestamps"])
                lat1 = float(m1["decision_latency_s"] or 0.0)
                fr1 = str(s1.get("finish_reason") or "unknown")
                finish_reason_counts[fr1] = finish_reason_counts.get(fr1, 0) + 1
                turn1_ctrl_lats.append(lat1)

                sc1_ok, parsed1, sc1_reason = validate_raw_tool_call_schema(raw_t1)
                if sc1_ok:
                    schema_ok_turns += 1
                pred1 = parsed1.get("specialist") if isinstance(parsed1, dict) else None
                args1 = parsed1.get("arguments") if isinstance(parsed1, dict) and isinstance(parsed1.get("arguments"), dict) else {}
                dispatch1_ok, resolved_spec1, dispatch1_reason = resolve_step2_dispatch(parsed1, ALLOWED_ROSTER)

                exec1: Optional[str] = None
                code1: Optional[str] = None
                pub1_ok = False
                hidden1_ok = False
                ncm_err1: Optional[str] = None
                hidden_err1: Optional[str] = None
                ncm1_wall_s: Optional[float] = None

                if sc1_ok and dispatch1_ok and resolved_spec1:
                    guidance1 = str(args1.get("guidance") or args1.get("header") or case["instruction"])
                    try:
                        ncm_res1 = _post_ncm_generate(
                            ncm_url,
                            {
                                "expert": resolved_spec1,
                                "header": guidance1,
                                "source_signature": case["signature"],
                                "source_contract": src_contract,
                                "deterministic_regex_import": True,
                                "unit_tests": list(case["public_tests"]),
                                "num_candidates": 4,
                            },
                        )
                        ncm1_wall_s = float(ncm_res1["_http_wall_s"])
                        turn1_ncm_lats.append(ncm1_wall_s)
                        exec1 = str(ncm_res1.get("executed_expert") or resolved_spec1)
                        code1 = str(ncm_res1.get("code") or "")
                        if code1:
                            pub1_ok, _ = _verify_bwrap(code1, list(case["public_tests"]))
                            hidden1_ok, hidden_err1 = _verify_bwrap(code1, list(case["hidden_tests"]))
                        else:
                            hidden_err1 = "empty_ncm_code"
                    except Exception as exc:
                        ncm_err1 = str(exc)[:240]
                else:
                    ncm_err1 = dispatch1_reason or sc1_reason

                route1_ok = bool(pred1) and pred1 in set(case["allowed_specialists"]) and exec1 == pred1
                if route1_ok:
                    routing_ok_turns += 1
                if hidden1_ok:
                    turn1_hidden_pass += 1
                    if sc1_ok and route1_ok:
                        turn1_route_qualified_hidden_pass += 1

                rec_entry: Optional[Dict[str, Any]] = None
                if case.get("seeded_assertion_traceback"):
                    recovery_total += 1
                    total_turns += 1
                    tb_prompt = (
                        f"The previous candidate failed verification with:\n{case['seeded_assertion_traceback']}\n"
                        "Emit an updated strict JSON tool call with a refined docstring/guidance addressing this failure"
                        ', plus optional `"regression_tests": ["assert ..."]` (1-2 concise assertions derived from the traceback).'
                    )
                    s2 = stream_openai_chat_completion(
                        base_url=llama_url,
                        model="Qwen3.5-4B",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": raw_t1 or "{}"},
                            {"role": "user", "content": tb_prompt},
                        ],
                        max_tokens=1536,
                        temperature=0.0,
                        timeout_s=180.0,
                        response_format={"type": "json_object"},
                    )
                    raw_t2 = s2["extracted_output"]
                    m2 = evaluate_streaming_metrics(s2["timestamps"])
                    lat2 = float(m2["decision_latency_s"] or 0.0)
                    fr2 = str(s2.get("finish_reason") or "unknown")
                    finish_reason_counts[fr2] = finish_reason_counts.get(fr2, 0) + 1
                    rec_ctrl_lats.append(lat2)

                    sc2_ok, parsed2, sc2_reason = validate_raw_tool_call_schema(raw_t2)
                    if sc2_ok:
                        schema_ok_turns += 1
                        recovery_schema_ok += 1
                    pred2 = parsed2.get("specialist") if isinstance(parsed2, dict) else None
                    args2 = parsed2.get("arguments") if isinstance(parsed2, dict) and isinstance(parsed2.get("arguments"), dict) else {}
                    dispatch2_ok, resolved_spec2, dispatch2_reason = resolve_step2_dispatch(parsed2, ALLOWED_ROSTER)

                    fn_name = _target_fn_name(str(case["signature"]))
                    reg_tests, n_prop = extract_safe_regression_tests(parsed2, target_fn_name=fn_name, max_tests=2)
                    reg_tests_proposed += n_prop
                    reg_tests_accepted += len(reg_tests)

                    exec2: Optional[str] = None
                    code2: Optional[str] = None
                    hidden2_ok = False
                    hidden_err2: Optional[str] = None
                    ncm_err2: Optional[str] = None
                    ncm2_wall_s: Optional[float] = None
                    selected_candidate: Optional[str] = None
                    incumbent_rank: Optional[List[int]] = None
                    new_candidate_rank: Optional[List[int]] = None
                    sel_passed_rec: Optional[bool] = None

                    if sc2_ok and dispatch2_ok and resolved_spec2:
                        guidance2 = str(args2.get("guidance") or args2.get("header") or case["instruction"])
                        try:
                            # Send public_tests and unit_tests (regression assertions) SEPARATELY to
                            # prove server-side check merging and ranked incumbent retention inside POST /v1/ncm/generate!
                            ncm_res2 = _post_ncm_generate(
                                ncm_url,
                                {
                                    "expert": resolved_spec2,
                                    "header": guidance2,
                                    "source_signature": case["signature"],
                                    "source_contract": src_contract,
                                    "deterministic_regex_import": True,
                                    "public_tests": list(case["public_tests"]),
                                    "unit_tests": list(reg_tests),
                                    "incumbent_code": code1,
                                    "incumbent_route_ok": route1_ok,
                                    "num_candidates": 4,
                                },
                            )
                            ncm2_wall_s = float(ncm_res2["_http_wall_s"])
                            rec_ncm_lats.append(ncm2_wall_s)
                            exec2 = str(ncm_res2.get("executed_expert") or resolved_spec2)
                            code2 = str(ncm_res2.get("code") or "")
                            selected_candidate = ncm_res2.get("selected_candidate")
                            incumbent_rank = ncm_res2.get("incumbent_rank")
                            new_candidate_rank = ncm_res2.get("new_candidate_rank")
                            sel_passed_rec = ncm_res2.get("selected_passed_recovery_assertions")
                            if selected_candidate == "incumbent":
                                incumbent_selected_count += 1
                            elif selected_candidate == "new_recovery_candidate":
                                new_recovery_selected_count += 1
                            if code2:
                                hidden2_ok, hidden_err2 = _verify_bwrap(code2, list(case["hidden_tests"]))
                            else:
                                hidden_err2 = "empty_ncm_code"
                        except Exception as exc:
                            ncm_err2 = str(exc)[:240]
                    else:
                        ncm_err2 = dispatch2_reason or sc2_reason

                    route2_ok = bool(pred2) and pred2 in set(case["allowed_specialists"]) and exec2 == pred2
                    if route2_ok:
                        routing_ok_turns += 1
                    rec_pass = bool(sc2_ok and route2_ok and hidden2_ok)
                    if rec_pass:
                        recovery_hidden_pass += 1
                        if not (sc1_ok and route1_ok and hidden1_ok):
                            recovery_newly_recovered += 1
                    elif sc1_ok and route1_ok and hidden1_ok:
                        recovery_regressions += 1

                    rec_entry = {
                        "schema_ok": sc2_ok,
                        "schema_reason": sc2_reason,
                        "finish_reason": fr2,
                        "predicted_specialist": pred2,
                        "executed_specialist": exec2,
                        "routing_ok": route2_ok,
                        "controller_latency_s": round(lat2, 4),
                        "ncm_http_wall_s": ncm2_wall_s,
                        "regression_tests_proposed": n_prop,
                        "regression_tests_accepted": reg_tests,
                        "server_selected_candidate": selected_candidate,
                        "server_incumbent_rank": incumbent_rank,
                        "server_new_candidate_rank": new_candidate_rank,
                        "server_selected_passed_recovery_assertions": sel_passed_rec,
                        "hidden_tests_passed": hidden2_ok,
                        "recovery_passed": rec_pass,
                        "hidden_error": hidden_err2,
                        "ncm_error": ncm_err2,
                    }

                per_case.append({
                    "case_id": cid,
                    "expected_specialist": case["expected_specialist"],
                    "turn1": {
                        "schema_ok": sc1_ok,
                        "schema_reason": sc1_reason,
                        "finish_reason": fr1,
                        "predicted_specialist": pred1,
                        "executed_specialist": exec1,
                        "routing_ok": route1_ok,
                        "controller_latency_s": round(lat1, 4),
                        "ncm_http_wall_s": ncm1_wall_s,
                        "public_tests_passed": pub1_ok,
                        "hidden_tests_passed": hidden1_ok,
                        "hidden_error": hidden_err1,
                        "ncm_error": ncm_err1,
                    },
                    "recovery": rec_entry,
                })
                status_tag = f"T1={'PASS' if hidden1_ok else 'FAIL'}"
                if rec_entry is not None:
                    status_tag += f" | T2={'PASS' if rec_entry['recovery_passed'] else 'FAIL'} ({rec_entry['server_selected_candidate']})"
                print(f"[{idx:02d}/{len(cases)}] {cid} ({case['expected_specialist']}) {status_tag}", flush=True)

        telemetry = poller.summary()

        schema_rate = round(schema_ok_turns / max(1, total_turns), 4)
        routing_rate = round(routing_ok_turns / max(1, total_turns), 4)
        rec_rate = round(recovery_hidden_pass / max(1, recovery_total), 4)
        peak_vram_gib = telemetry.get("in_flight_peak_vram_gib")
        peak_vram_pct = telemetry.get("in_flight_peak_vram_pct")

        posture = serving_prof_resp.get("runtime_posture") or {}
        gates = {
            "health_ready_27_experts": bool(health.get("ready") and len(health.get("loaded_experts") or []) == 27),
            "serving_profile_bwrap_enabled": bool(posture.get("bwrap_verify_enabled") is True),
            "serving_profile_benchmark_mode_off": bool(posture.get("benchmark_mode") is False),
            "serving_profile_registry_file_sha256_match": bool(posture.get("registry_file_sha256") == reg_file_sha),
            "schema_adherence_ge_95pct": bool(schema_rate >= 0.95),
            "recovery_hidden_ge_50pct": bool(rec_rate >= 0.50),
            "peak_vram_le_85pct": bool(peak_vram_pct is not None and peak_vram_pct <= 85.0),
        }

        report = {
            "schema_version": 1,
            "benchmark": "serving_promotion_live_fullstack_qa13_e2e",
            "generated_at": _utc_now(),
            "provenance": {
                "runner_path": str(Path(__file__).name),
                "runner_sha256": runner_sha,
                "serving_profile_id": profile["profile_id"],
                "serving_profile_sha256": profile["profile_sha256"],
                "controller_gguf": q35_gguf.name,
                "controller_gguf_sha256": model_sha,
                "controller_ctx_size": 8192,
                "controller_kv_cache": "q8_0",
                "controller_reasoning_budget": 1024,
                "controller_max_tokens": 1536,
                "controller_response_format": {"type": "json_object"},
                "ncm_registry_file_sha256": reg_file_sha,
                "ncm_registry_canonical_sha256": posture.get("registry_canonical_sha256"),
                "ncm_bwrap_verify_enabled": posture.get("bwrap_verify_enabled"),
                "ncm_benchmark_mode": posture.get("benchmark_mode"),
                "fixture_path": str(args.cases_json.name),
                "fixture_sha256": fixture_sha,
                "canonical_cases_sha256": canonical_cases_sha,
                "num_cases": len(cases),
                "num_recovery_cases": recovery_total,
            },
            "all_gates_passed": all(gates.values()),
            "gates": gates,
            "summary": {
                "total_turns": total_turns,
                "schema_ok_turns": schema_ok_turns,
                "schema_adherence_rate": schema_rate,
                "routing_ok_turns": routing_ok_turns,
                "routing_accuracy_rate": routing_rate,
                "turn1_hidden_pass": turn1_hidden_pass,
                "turn1_route_qualified_hidden_pass": turn1_route_qualified_hidden_pass,
                "recovery_total": recovery_total,
                "recovery_schema_ok": recovery_schema_ok,
                "recovery_hidden_pass": recovery_hidden_pass,
                "recovery_hidden_rate": rec_rate,
                "recovery_newly_recovered": recovery_newly_recovered,
                "recovery_regressions": recovery_regressions,
                "server_incumbent_selected_count": incumbent_selected_count,
                "server_new_recovery_selected_count": new_recovery_selected_count,
                "regression_tests_proposed": reg_tests_proposed,
                "regression_tests_accepted": reg_tests_accepted,
                "finish_reason_counts": finish_reason_counts,
                "turn1_controller_latency": summarize_latency_distribution(turn1_ctrl_lats),
                "turn1_ncm_http_latency": summarize_latency_distribution(turn1_ncm_lats),
                "recovery_controller_latency": summarize_latency_distribution(rec_ctrl_lats),
                "recovery_ncm_http_latency": summarize_latency_distribution(rec_ncm_lats),
                "in_flight_peak_vram_gib": peak_vram_gib,
                "in_flight_peak_vram_pct": peak_vram_pct,
            },
            "telemetry": telemetry,
            "health_response": health,
            "serving_profile_response": serving_prof_resp,
            "per_case": per_case,
        }
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "all_gates_passed": report["all_gates_passed"],
                    "gates": gates,
                    "schema": f"{schema_ok_turns}/{total_turns}",
                    "routing": f"{routing_ok_turns}/{total_turns}",
                    "turn1_hidden": f"{turn1_hidden_pass}/{len(cases)}",
                    "recovery_hidden": f"{recovery_hidden_pass}/{recovery_total} (+{recovery_newly_recovered} new, {recovery_regressions} reg)",
                    "peak_vram_gib": peak_vram_gib,
                    "peak_vram_pct": peak_vram_pct,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0 if report["all_gates_passed"] else 1
    finally:
        _kill_tree(llama_proc)
        _kill_tree(ncm_proc)
        llama_log_fh.close()
        ncm_log_fh.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
