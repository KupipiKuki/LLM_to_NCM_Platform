"""Track 3A: Live Held-Out QA13 Evaluation & Stretch Goal Stop Gate S1 Benchmark.

Evaluates the distilled `Qwen2.5-Coder-1.5B-Instruct + Track3 LoRA` student (loaded in 4-bit NF4
co-resident with the production 27-expert FastAPI NCM server under `NCM_BWRAP_VERIFY=1`) on Sol's
held-out `qa_holdout_v13.json` (strictly excluded from Track 3 training), and scores it directly
against Stretch Goal Stop Gate S1 relative to the approved `Qwen3.5-4B` teacher baseline.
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

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext4_hybrid_ssm_screen import (  # noqa: E402
    canonical_sha256,
    validate_raw_tool_call_schema,
)
from benchmarks.run_step1_reference_comparison import summarize_latency_distribution  # noqa: E402
from benchmarks.run_step2_multiturn_recovery import ALLOWED_ROSTER, resolve_step2_dispatch  # noqa: E402
from benchmarks.telemetry_poller import InFlightTelemetryPoller, sample_gpu_vram  # noqa: E402
from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap  # noqa: E402
from runtime.distillation.teacher_trace_pipeline import (  # noqa: E402
    DISTILL_SYSTEM_PROMPT,
    evaluate_distillation_stop_gate_s1,
    strip_and_compress_reasoning,
)
from runtime.engine.recovery_policy import (  # noqa: E402
    extract_safe_regression_tests,
    extract_source_contract,
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _kill_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _wait_http(url: str, timeout_s: float = 180.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last = ""
    while time.perf_counter() < deadline:
        try:
            with _opener().open(url, timeout=5.0) as resp:  # noqa: S310
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timeout waiting for {url}: {last}")


def _post_ncm(url: str, payload: Dict[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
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


def _target_fn_name(signature: str) -> str:
    clean = (signature or "").strip()
    if clean.startswith("def "):
        clean = clean[4:].strip()
    return clean.split("(", 1)[0].strip()


def _verify_bwrap(code: str, tests: List[str]) -> tuple[bool, Optional[str]]:
    res = verify_python_candidate_bwrap(code, tests)
    ok = bool(res.get("ast_valid") and res.get("tests_passed"))
    return ok, (None if ok else str(res.get("error") or "bwrap_verify_failed")[:240])


@torch.inference_mode()
def _generate_student_json(model: Any, tok: Any, messages: List[Dict[str, str]], max_new_tokens: int = 256) -> tuple[str, float]:
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
    t0 = time.perf_counter()
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    elapsed_s = time.perf_counter() - t0
    gen_text = tok.decode(out_ids[0][inputs["input_ids"].size(1) :], skip_special_tokens=True)
    return strip_and_compress_reasoning(gen_text), elapsed_s


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 3A Held-Out QA13 Student Eval & Stop Gate S1.")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--cases-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--ncm-port", type=int, default=18768)
    # Pinned teacher reference metrics from approved serving_promotion_e2e_qa13_live.json (Qwen3.5-4B)
    parser.add_argument("--teacher-schema-rate", type=float, default=1.0)
    parser.add_argument("--teacher-recovery-rate", type=float, default=0.60)
    parser.add_argument("--teacher-vram-gib", type=float, default=5.8721)
    parser.add_argument("--teacher-tttc-ms", type=float, default=10576.535)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"

    fixture_raw = args.cases_json.read_bytes()
    fixture_sha = hashlib.sha256(fixture_raw).hexdigest()
    fixture_data = json.loads(fixture_raw.decode("utf-8"))
    cases: List[Dict[str, Any]] = fixture_data["cases"] if isinstance(fixture_data, dict) and "cases" in fixture_data else fixture_data

    ncm_env = os.environ.copy()
    ncm_env.pop("NCM_BENCHMARK_MODE", None)
    ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
    ncm_env["NCM_BWRAP_VERIFY"] = "1"
    ncm_env["HF_HUB_OFFLINE"] = "1"
    ncm_env["USE_HUB_KERNELS"] = "0"
    ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
    ncm_env["PYTHONPATH"] = str(ROOT_DIR)

    ncm_url = f"http://127.0.0.1:{args.ncm_port}"
    ncm_log = open(args.out.parent / "track3_gate_s1_ncm.log", "w", encoding="utf-8")
    ncm_proc = None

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
            stdout=ncm_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http(f"{ncm_url}/health", timeout_s=180.0)
        print(f"NCM_READY: vram={sample_gpu_vram()}", flush=True)

        # Load distilled 1.5B student in 4-bit NF4 co-resident on GPU
        tok = AutoTokenizer.from_pretrained(str(args.adapter_dir), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_m = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            local_files_only=True,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        student = PeftModel.from_pretrained(base_m, str(args.adapter_dir))
        student.eval()
        print(f"STUDENT_READY (4-bit NF4 + LoRA): vram={sample_gpu_vram()}", flush=True)

        per_case: List[Dict[str, Any]] = []
        t1_ctrl_lats: List[float] = []
        rec_ctrl_lats: List[float] = []
        total_turns = schema_ok = routing_ok = t1_hidden_pass = rec_total = rec_hidden_pass = 0
        rec_new = rec_reg = 0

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
                raw_t1, lat1 = _generate_student_json(
                    student,
                    tok,
                    [{"role": "system", "content": DISTILL_SYSTEM_PROMPT}, {"role": "user", "content": user_t1}],
                )
                t1_ctrl_lats.append(lat1)
                sc1_ok, parsed1, sc1_reason = validate_raw_tool_call_schema(raw_t1)
                if sc1_ok:
                    schema_ok += 1
                pred1 = parsed1.get("specialist") if isinstance(parsed1, dict) else None
                args1 = parsed1.get("arguments") if isinstance(parsed1, dict) and isinstance(parsed1.get("arguments"), dict) else {}
                dispatch1_ok, resolved_spec1, _ = resolve_step2_dispatch(parsed1, ALLOWED_ROSTER)

                exec1 = code1 = hidden_err1 = None
                hidden1_ok = False
                if sc1_ok and dispatch1_ok and resolved_spec1:
                    guidance1 = str(args1.get("guidance") or args1.get("header") or case["instruction"])
                    res1 = _post_ncm(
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
                    exec1 = str(res1.get("executed_expert") or resolved_spec1)
                    code1 = str(res1.get("code") or "")
                    if code1:
                        hidden1_ok, hidden_err1 = _verify_bwrap(code1, list(case["hidden_tests"]))

                route1_ok = bool(pred1) and pred1 in set(case["allowed_specialists"]) and exec1 == pred1
                if route1_ok:
                    routing_ok += 1
                if hidden1_ok:
                    t1_hidden_pass += 1

                rec_entry = None
                if case.get("seeded_assertion_traceback"):
                    rec_total += 1
                    total_turns += 1
                    tb_prompt = (
                        f"The previous candidate failed verification with:\n{case['seeded_assertion_traceback']}\n"
                        "Emit an updated strict JSON tool call with a refined docstring/guidance addressing this failure"
                        ', plus optional `"regression_tests": ["assert ..."]` (1-2 concise assertions derived from the traceback).'
                    )
                    raw_t2, lat2 = _generate_student_json(
                        student,
                        tok,
                        [
                            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": raw_t1 or "{}"},
                            {"role": "user", "content": tb_prompt},
                        ],
                    )
                    rec_ctrl_lats.append(lat2)
                    sc2_ok, parsed2, sc2_reason = validate_raw_tool_call_schema(raw_t2)
                    if sc2_ok:
                        schema_ok += 1
                    pred2 = parsed2.get("specialist") if isinstance(parsed2, dict) else None
                    args2 = parsed2.get("arguments") if isinstance(parsed2, dict) and isinstance(parsed2.get("arguments"), dict) else {}
                    dispatch2_ok, resolved_spec2, _ = resolve_step2_dispatch(parsed2, ALLOWED_ROSTER)
                    reg_tests, _ = extract_safe_regression_tests(parsed2, target_fn_name=_target_fn_name(str(case["signature"])), max_tests=2)

                    exec2 = code2 = hidden_err2 = sel_cand = None
                    hidden2_ok = False
                    if sc2_ok and dispatch2_ok and resolved_spec2:
                        guidance2 = str(args2.get("guidance") or args2.get("header") or case["instruction"])
                        res2 = _post_ncm(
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
                        exec2 = str(res2.get("executed_expert") or resolved_spec2)
                        code2 = str(res2.get("code") or "")
                        sel_cand = res2.get("selected_candidate")
                        if code2:
                            hidden2_ok, hidden_err2 = _verify_bwrap(code2, list(case["hidden_tests"]))

                    route2_ok = bool(pred2) and pred2 in set(case["allowed_specialists"]) and exec2 == pred2
                    if route2_ok:
                        routing_ok += 1
                    rec_pass = bool(sc2_ok and route2_ok and hidden2_ok)
                    if rec_pass:
                        rec_hidden_pass += 1
                        if not (sc1_ok and route1_ok and hidden1_ok):
                            rec_new += 1
                    elif sc1_ok and route1_ok and hidden1_ok:
                        rec_reg += 1
                    rec_entry = {
                        "schema_ok": sc2_ok,
                        "schema_reason": sc2_reason,
                        "predicted_specialist": pred2,
                        "executed_specialist": exec2,
                        "routing_ok": route2_ok,
                        "controller_latency_s": round(lat2, 4),
                        "regression_tests_accepted": reg_tests,
                        "server_selected_candidate": sel_cand,
                        "hidden_tests_passed": hidden2_ok,
                        "recovery_passed": rec_pass,
                        "hidden_error": hidden_err2,
                    }

                per_case.append({
                    "case_id": cid,
                    "turn1": {
                        "schema_ok": sc1_ok,
                        "schema_reason": sc1_reason,
                        "predicted_specialist": pred1,
                        "executed_specialist": exec1,
                        "routing_ok": route1_ok,
                        "controller_latency_s": round(lat1, 4),
                        "hidden_tests_passed": hidden1_ok,
                        "hidden_error": hidden_err1,
                    },
                    "recovery": rec_entry,
                })
                tag = f"T1={'PASS' if hidden1_ok else 'FAIL'} ({lat1:.2f}s)"
                if rec_entry is not None:
                    tag += f" | T2={'PASS' if rec_entry['recovery_passed'] else 'FAIL'} ({rec_entry['server_selected_candidate']})"
                print(f"[{idx:02d}/{len(cases)}] {cid} {tag}", flush=True)

        telemetry = poller.summary()
        t1_lat_dist = summarize_latency_distribution(t1_ctrl_lats)
        rec_lat_dist = summarize_latency_distribution(rec_ctrl_lats)
        student_schema_rate = round(schema_ok / max(1, total_turns), 4)
        student_rec_rate = round(rec_hidden_pass / max(1, rec_total), 4)
        student_peak_vram = float(telemetry.get("in_flight_peak_vram_gib") or 0.0)
        student_tttc_ms = float((t1_lat_dist.get("warm_p50_s") or t1_lat_dist.get("first_request_s") or 1.0) * 1000.0)

        gate_s1 = evaluate_distillation_stop_gate_s1(
            teacher_schema_rate=args.teacher_schema_rate,
            student_schema_rate=student_schema_rate,
            teacher_recovery_rate=args.teacher_recovery_rate,
            student_recovery_rate=student_rec_rate,
            teacher_vram_32k_gib=args.teacher_vram_gib,
            student_vram_32k_gib=student_peak_vram,
            teacher_tttc_ms=args.teacher_tttc_ms,
            student_tttc_ms=student_tttc_ms,
        )

        report = {
            "schema_version": 1,
            "benchmark": "track3_student_1_5b_distilled_qa13_gate_s1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "student_base_model": args.base_model,
            "adapter_dir": str(args.adapter_dir),
            "fixture_sha256": fixture_sha,
            "canonical_cases_sha256": canonical_sha256(cases),
            "summary": {
                "total_turns": total_turns,
                "schema_ok_turns": schema_ok,
                "schema_adherence_rate": student_schema_rate,
                "routing_ok_turns": routing_ok,
                "routing_accuracy_rate": round(routing_ok / max(1, total_turns), 4),
                "turn1_hidden_pass": t1_hidden_pass,
                "recovery_total": rec_total,
                "recovery_hidden_pass": rec_hidden_pass,
                "recovery_hidden_rate": student_rec_rate,
                "recovery_newly_recovered": rec_new,
                "recovery_regressions": rec_reg,
                "turn1_controller_latency": t1_lat_dist,
                "recovery_controller_latency": rec_lat_dist,
                "student_warm_tttc_ms": round(student_tttc_ms, 2),
                "in_flight_peak_vram_gib": student_peak_vram,
                "in_flight_peak_vram_pct": telemetry.get("in_flight_peak_vram_pct"),
            },
            "stop_gate_s1": gate_s1,
            "telemetry": telemetry,
            "per_case": per_case,
        }
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"summary": report["summary"], "stop_gate_s1": gate_s1}, indent=2), flush=True)
        return 0
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
