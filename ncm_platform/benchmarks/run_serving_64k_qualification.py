"""Live 64K Serving-Path Qualification (`m1-qwen35-4b-ncm-27experts-v1` in `--mode 64k`).

Uses the unified production stack launcher (`scripts/start_ncm_serving_stack.py`) in `--mode 64k`
(`ctx=73728`, `q8_0` KV cache, `--reasoning-budget 1024`, `NCM_BWRAP_VERIFY=1`,
`benchmark_mode=false`, 27-expert registry) to verify:
  1. Startup SHA-256 digest binding (`validate_profile_digests`), `/health` (27 experts), and
     `/v1/ncm/serving-profile` production posture
  2. Calibrated 4K, 16K, 32K, and 64K (`>= 65,000` prompt tokens) live controller-to-NCM
     end-to-end tool calls through production `POST /v1/ncm/generate` (`response_format=json_object`)
     with post-selection `verify_python_candidate_bwrap` grading
  3. 250 ms full-stack GPU VRAM + Host RAM polling (`InFlightTelemetryPoller`) confirming
     peak VRAM <= 85% at 64K context and clean teardown.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext4_hybrid_ssm_screen import (  # noqa: E402
    evaluate_streaming_metrics,
    stream_openai_chat_completion,
    validate_raw_tool_call_schema,
)
from benchmarks.run_step2_multiturn_recovery import ALLOWED_ROSTER, resolve_step2_dispatch  # noqa: E402
from benchmarks.telemetry_poller import (  # noqa: E402
    InFlightTelemetryPoller,
    sample_gpu_vram,
    sample_host_ram,
)
from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap  # noqa: E402
from runtime.engine.recovery_policy import load_serving_profile  # noqa: E402
from scripts.start_ncm_serving_stack import (  # noqa: E402
    _get_json,
    _kill_tree,
    _opener,
    _wait_http,
    build_llama_command,
    build_ncm_command,
    find_controller_gguf,
    validate_profile_digests,
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tokenize_count(llama_url: str, text: str) -> int:
    req = urllib.request.Request(
        f"{llama_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _opener().open(req, timeout=30.0) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    return len(body.get("tokens") or [])


def _post_ncm(ncm_url: str, payload: Dict[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{ncm_url.rstrip('/')}/v1/ncm/generate",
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


def _build_calibrated_repo_prompt(llama_url: str, target_tokens: int, task_block: str) -> Tuple[str, int]:
    """Build a calibrated repository-context prompt hitting within ~150 tokens of `target_tokens`."""
    prefix = "Repository context index (read-only reference modules):\n"
    unit = "module_ref alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu;\n"
    u_toks = max(1, _tokenize_count(llama_url, unit))
    base_toks = _tokenize_count(llama_url, prefix + "\n" + task_block)
    need = max(1, (target_tokens - base_toks) // u_toks)
    lo, hi = max(1, int(need * 0.75)), max(2, int(need * 1.25))
    best_txt = prefix + (unit * need) + "\n" + task_block
    best_toks = _tokenize_count(llama_url, best_txt)
    for _ in range(8):
        if abs(best_toks - target_tokens) <= 120:
            break
        mid = (lo + hi) // 2
        cand_txt = prefix + (unit * mid) + "\n" + task_block
        cand_toks = _tokenize_count(llama_url, cand_txt)
        if abs(cand_toks - target_tokens) < abs(best_toks - target_tokens):
            best_txt, best_toks = cand_txt, cand_toks
        if cand_toks < target_tokens:
            lo = mid + 1
        else:
            hi = max(lo, mid - 1)
    return best_txt, best_toks


PROBE_TASKS = [
    {
        "target_tokens": 4096,
        "case_id": "SERVE64K-4K",
        "specialist": "core",
        "signature": "clamp_nonneg(x: int, hi: int) -> int",
        "contract": "Return x clamped to [0, hi] assuming hi >= 0.",
        "public_tests": ["assert clamp_nonneg(5, 10) == 5"],
        "hidden_tests": ["assert clamp_nonneg(-3, 10) == 0", "assert clamp_nonneg(15, 10) == 10"],
    },
    {
        "target_tokens": 16384,
        "case_id": "SERVE64K-16K",
        "specialist": "data",
        "signature": "sum_positive(nums: list) -> int",
        "contract": "Return the sum of all strictly positive integers in nums (0 if none).",
        "public_tests": ["assert sum_positive([1, -2, 3]) == 4"],
        "hidden_tests": ["assert sum_positive([-1, -2]) == 0", "assert sum_positive([]) == 0"],
    },
    {
        "target_tokens": 32768,
        "case_id": "SERVE64K-32K",
        "specialist": "security_sast_hardening",
        "signature": "strip_crlf(s: str) -> str",
        "contract": "Remove all CR ('\\r') and LF ('\\n') characters from s.",
        "public_tests": ["assert strip_crlf('ok') == 'ok'"],
        "hidden_tests": ["assert strip_crlf('a\\r\\nb\\nc') == 'abc'"],
    },
    {
        "target_tokens": 65536,
        "case_id": "SERVE64K-64K",
        "specialist": "regex_parsing",
        "signature": "is_hex_byte(s: str) -> bool",
        "contract": "Return True iff s is a str of exactly 2 lowercase hex characters [0-9a-f] with no trailing newline.",
        "public_tests": ["assert is_hex_byte('af') is True"],
        "hidden_tests": ["assert is_hex_byte('af\\n') is False", "assert is_hex_byte('AF') is False", "assert is_hex_byte('123') is False"],
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Live 64K Serving-Path Qualification.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    parser.add_argument("--ncm-port", type=int, default=18770)
    parser.add_argument("--llama-port", type=int, default=19936)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile = load_serving_profile()
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_path = args.ncm_hold / profile["ncm_runtime"]["registry_path"]
    gguf_path = find_controller_gguf(args.hf_hub, profile["controller"]["model_gguf"])
    digests = validate_profile_digests(profile, gguf_path=gguf_path, registry_path=registry_path)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)

    ncm_cmd, ncm_env = build_ncm_command(
        venv_python=venv_py,
        app_dir=ROOT_DIR,
        registry_path=registry_path,
        host="127.0.0.1",
        port=args.ncm_port,
    )
    llama_cmd = build_llama_command(
        profile,
        llama_exe=args.llama_exe,
        gguf_path=gguf_path,
        mode="64k",
        host="127.0.0.1",
        port=args.llama_port,
    )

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

    ncm_log = open(args.out.parent / "serve64k_ncm.log", "w", encoding="utf-8")
    llama_log = open(args.out.parent / "serve64k_llama.log", "w", encoding="utf-8")
    ncm_proc = None
    llama_proc = None

    try:
        ncm_proc = subprocess.Popen(ncm_cmd, cwd=str(args.ncm_hold), env=ncm_env, stdout=ncm_log, stderr=subprocess.STDOUT)
        health = _wait_http(f"{ncm_url}/health", timeout_s=180.0)
        prof_resp = _get_json(f"{ncm_url}/v1/ncm/serving-profile")
        print(f"NCM_READY: experts={len(health.get('loaded_experts') or [])} vram={sample_gpu_vram()}", flush=True)

        llama_proc = subprocess.Popen(llama_cmd, stdout=llama_log, stderr=subprocess.STDOUT)
        _wait_http(f"{llama_url}/health", timeout_s=180.0)
        print(f"LLAMA_64K_READY (ctx=73728, q8_0): vram={sample_gpu_vram()}", flush=True)

        probe_results: List[Dict[str, Any]] = []
        with InFlightTelemetryPoller(interval_s=0.25) as poller:
            for item in PROBE_TASKS:
                task_block = (
                    f"CASE_ID: {item['case_id']}\n"
                    f"TASK: Route to `{item['specialist']}` to implement `def {item['signature']}:` — {item['contract']}\n"
                    f"PUBLIC_SMOKE_TESTS: {json.dumps(item['public_tests'])}\n"
                    "Respond with a single strict JSON tool call."
                )
                user_prompt, tok_cnt = _build_calibrated_repo_prompt(llama_url, item["target_tokens"], task_block)
                s_res = stream_openai_chat_completion(
                    base_url=llama_url,
                    model=profile["controller"]["model_alias"],
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=1536,
                    temperature=0.0,
                    timeout_s=300.0,
                    response_format={"type": "json_object"},
                )
                raw_out = s_res["extracted_output"]
                m = evaluate_streaming_metrics(s_res["timestamps"])
                sc_ok, parsed, sc_reason = validate_raw_tool_call_schema(raw_out)
                disp_ok, resolved_spec, _ = resolve_step2_dispatch(parsed, ALLOWED_ROSTER)
                args_d = parsed.get("arguments") if isinstance(parsed, dict) and isinstance(parsed.get("arguments"), dict) else {}
                guidance = str(args_d.get("guidance") or args_d.get("header") or item["contract"])

                ncm_wall_s = None
                exec_spec = None
                hidden_ok = False
                hidden_err = None
                if sc_ok and disp_ok and resolved_spec:
                    ncm_res = _post_ncm(
                        ncm_url,
                        {
                            "expert": resolved_spec,
                            "header": guidance,
                            "source_signature": item["signature"],
                            "source_contract": item["contract"],
                            "deterministic_regex_import": True,
                            "unit_tests": list(item["public_tests"]),
                            "num_candidates": 4,
                        },
                    )
                    ncm_wall_s = ncm_res["_http_wall_s"]
                    exec_spec = str(ncm_res.get("executed_expert") or resolved_spec)
                    code = str(ncm_res.get("code") or "")
                    if code:
                        bwrap_r = verify_python_candidate_bwrap(code, list(item["hidden_tests"]))
                        hidden_ok = bool(bwrap_r.get("ast_valid") and bwrap_r.get("tests_passed"))
                        hidden_err = None if hidden_ok else str(bwrap_r.get("error") or "bwrap_failed")[:200]

                vram_now = sample_gpu_vram()
                row = {
                    "case_id": item["case_id"],
                    "target_tokens": item["target_tokens"],
                    "calibrated_prompt_tokens": tok_cnt,
                    "controller_latency_s": round(float(m["decision_latency_s"] or 0.0), 3),
                    "ttft_ms": m["ttft_ms"],
                    "finish_reason": s_res.get("finish_reason"),
                    "schema_ok": sc_ok,
                    "schema_reason": sc_reason,
                    "predicted_specialist": parsed.get("specialist") if isinstance(parsed, dict) else None,
                    "executed_specialist": exec_spec,
                    "routing_ok": bool(exec_spec == item["specialist"]),
                    "ncm_http_wall_s": ncm_wall_s,
                    "hidden_tests_passed": hidden_ok,
                    "hidden_error": hidden_err,
                    "post_probe_vram_gib": vram_now.used_gib if vram_now else None,
                }
                probe_results.append(row)
                print(
                    f"[{item['case_id']}] tokens={tok_cnt} ctrl={row['controller_latency_s']}s ncm={ncm_wall_s}s schema={sc_ok} hidden={hidden_ok} vram={row['post_probe_vram_gib']}GiB",
                    flush=True,
                )

        telemetry = poller.summary()
        posture = prof_resp.get("runtime_posture") or {}
        p64 = probe_results[-1]
        peak_vram_pct = telemetry.get("in_flight_peak_vram_pct")
        gates = {
            "digests_verified": True,
            "health_ready_27_experts": bool(health.get("ready") and len(health.get("loaded_experts") or []) == 27),
            "bwrap_enabled_benchmark_mode_off": bool(posture.get("bwrap_verify_enabled") is True and posture.get("benchmark_mode") is False),
            "all_probes_schema_valid": all(r["schema_ok"] for r in probe_results),
            "all_probes_hidden_passed": all(r["hidden_tests_passed"] for r in probe_results),
            "prompt_64k_accepted_ge_65000": bool(p64["calibrated_prompt_tokens"] >= 65000),
            "peak_vram_le_85pct": bool(peak_vram_pct is not None and peak_vram_pct <= 85.0),
        }
        report = {
            "schema_version": 1,
            "benchmark": "serving_64k_mode_fullstack_qualification",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runner_sha256": _sha256_file(Path(__file__)),
            "digests": digests,
            "all_gates_passed": all(gates.values()),
            "gates": gates,
            "telemetry": telemetry,
            "probes": probe_results,
            "serving_profile_posture": posture,
        }
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"all_gates_passed": report["all_gates_passed"], "gates": gates, "peak_vram_gib": telemetry.get("in_flight_peak_vram_gib"), "peak_vram_pct": peak_vram_pct}, indent=2), flush=True)
        return 0 if report["all_gates_passed"] else 1
    finally:
        _kill_tree(llama_proc)
        _kill_tree(ncm_proc)
        llama_log.close()
        ncm_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
