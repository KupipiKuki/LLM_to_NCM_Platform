"""Track 3A: Live Verified Teacher Trace Harvester (`Qwen3.5-4B` -> Compressed SFT Dataset).

Runs the approved `Qwen3.5-4B-Q4_K_M` teacher (`ctx=8192`, `q8_0` KV, `--reasoning-budget 512`,
`max_tokens=1024`, `response_format={"type": "json_object"}`) against the production FastAPI
`POST /v1/ncm/generate` server (`NCM_BWRAP_VERIFY=1`, 27-expert registry) across 100 frozen
non-QA multi-turn tasks (`MULTI_TURN_25 + FRESH + HOLDOUT_V5 + HOLDOUT_V9`, 100 Turn-1 + 40
recovery turns across all 5 specialists — strictly excluding `qa_holdout_v13.json`).

Every accepted trace preserves the teacher's ACTUAL verified `guidance` and vetted
`regression_tests` (with `<think>` stripped), guarantees zero hidden-test leakage, and exports
0%-overlap `distill_sft_train.jsonl` + `distill_sft_val.jsonl` ready for Track 3A LoRA training.
"""

from __future__ import annotations

import argparse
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
    stream_openai_chat_completion,
    validate_raw_tool_call_schema,
)
from benchmarks.run_step2_multiturn_recovery import (  # noqa: E402
    ALLOWED_ROSTER,
    MULTI_TURN_25_CASES,
    MULTI_TURN_FRESH_25_CASES,
    MULTI_TURN_HOLDOUT_V5_25_CASES,
    MULTI_TURN_HOLDOUT_V9_25_CASES,
    resolve_step2_dispatch,
)
from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap  # noqa: E402
from runtime.distillation.teacher_trace_pipeline import (  # noqa: E402
    DISTILL_SYSTEM_PROMPT,
    VerifiedTeacherTrace,
    build_compressed_sft_dataset,
    filter_verified_teacher_traces,
)
from runtime.engine.recovery_policy import (  # noqa: E402
    extract_safe_regression_tests,
    extract_source_contract,
)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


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
    with _opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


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


def _verify_bwrap(code: str, tests: List[str]) -> bool:
    res = verify_python_candidate_bwrap(code, tests)
    return bool(res.get("ast_valid") and res.get("tests_passed"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 3A Live Teacher Trace Harvest (Qwen3.5-4B -> Compressed SFT).")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    parser.add_argument("--reasoning-budget", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--ncm-port", type=int, default=18767)
    parser.add_argument("--llama-port", type=int, default=19934)
    parser.add_argument("--seed-pair", action="append", default=[], help="Optional '<report>::<cases>' pairs to merge.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    q35_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")

    cases = (
        list(MULTI_TURN_25_CASES)
        + list(MULTI_TURN_FRESH_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V5_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V9_25_CASES)
    )[: args.limit]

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

    ncm_log = open(args.out_dir / "t3_harvest_ncm.log", "w", encoding="utf-8")
    llama_log = open(args.out_dir / "t3_harvest_llama.log", "w", encoding="utf-8")
    ncm_proc = None
    llama_proc = None
    traces: List[VerifiedTeacherTrace] = []
    t1_ok_cnt = t2_ok_cnt = t1_tot = t2_tot = 0
    t0 = time.perf_counter()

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
        llama_proc = subprocess.Popen(
            [
                str(args.llama_exe), "serve",
                "-m", str(q35_gguf),
                "--alias", "Qwen3.5-4B",
                "--host", "127.0.0.1", "--port", str(args.llama_port),
                "--ctx-size", "8192",
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "--reasoning-budget", str(args.reasoning_budget),
                "--jinja",
                "--log-colors", "off",
            ],
            stdout=llama_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http(f"{llama_url}/health", timeout_s=180.0)
        print(f"SERVERS_READY: harvesting {len(cases)} non-QA tasks (budget={args.reasoning_budget})", flush=True)

        for idx, case in enumerate(cases, start=1):
            cid = str(case["case_id"])
            src_contract = extract_source_contract(str(case.get("instruction") or ""))
            psha = _sha256_str(str(case.get("signature") or "") + "|" + str(case.get("instruction") or ""))
            user_t1 = (
                f"CASE_ID: {cid}\n"
                f"TASK: {case['instruction']}\n"
                f"PUBLIC_SMOKE_TESTS: {json.dumps(case['public_tests'])}\n"
                "Respond with a single strict JSON tool call."
            )
            t1_tot += 1
            s1 = stream_openai_chat_completion(
                base_url=llama_url,
                model="Qwen3.5-4B",
                messages=[
                    {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_t1},
                ],
                max_tokens=args.max_tokens,
                temperature=0.0,
                timeout_s=180.0,
                response_format={"type": "json_object"},
            )
            raw_t1 = s1["extracted_output"]
            sc1_ok, parsed1, _ = validate_raw_tool_call_schema(raw_t1)
            dispatch1_ok, resolved_spec1, _ = resolve_step2_dispatch(parsed1, ALLOWED_ROSTER)
            pred1 = parsed1.get("specialist") if isinstance(parsed1, dict) else None
            args1 = parsed1.get("arguments") if isinstance(parsed1, dict) and isinstance(parsed1.get("arguments"), dict) else {}

            code1: Optional[str] = None
            exec1: Optional[str] = None
            hidden1_ok = False
            guidance1 = str(args1.get("guidance") or args1.get("header") or src_contract).strip()
            if sc1_ok and dispatch1_ok and resolved_spec1:
                try:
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
                        hidden1_ok = _verify_bwrap(code1, list(case["hidden_tests"]))
                except Exception:
                    pass

            route1_ok = bool(pred1) and pred1 in set(case["allowed_specialists"]) and exec1 == pred1
            clean_t1_json = json.dumps(
                {
                    "role": "ncm-delivery",
                    "specialist": resolved_spec1 or case["expected_specialist"],
                    "tool": "ncm_generate_function",
                    "arguments": {"guidance": " ".join(guidance1.split()[:45])},
                },
                sort_keys=True,
            )
            if sc1_ok and route1_ok and hidden1_ok and resolved_spec1 in ALLOWED_ROSTER:
                t1_ok_cnt += 1
                traces.append(
                    VerifiedTeacherTrace(
                        case_id=cid,
                        turn="turn1",
                        prompt_sha256=psha,
                        specialist=resolved_spec1,
                        messages=[
                            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": clean_t1_json},
                        ],
                        target_json=clean_t1_json,
                        source_report="track3_live_teacher_harvest",
                    )
                )

            if case.get("seeded_assertion_traceback"):
                t2_tot += 1
                tb_prompt = (
                    f"The previous candidate failed verification with:\n{case['seeded_assertion_traceback']}\n"
                    "Emit an updated strict JSON tool call with a refined docstring/guidance addressing this failure"
                    ', plus optional `"regression_tests": ["assert ..."]` (1-2 concise assertions derived from the traceback).'
                )
                s2 = stream_openai_chat_completion(
                    base_url=llama_url,
                    model="Qwen3.5-4B",
                    messages=[
                        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                        {"role": "user", "content": user_t1},
                        {"role": "assistant", "content": raw_t1 or "{}"},
                        {"role": "user", "content": tb_prompt},
                    ],
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    timeout_s=180.0,
                    response_format={"type": "json_object"},
                )
                raw_t2 = s2["extracted_output"]
                sc2_ok, parsed2, _ = validate_raw_tool_call_schema(raw_t2)
                dispatch2_ok, resolved_spec2, _ = resolve_step2_dispatch(parsed2, ALLOWED_ROSTER)
                pred2 = parsed2.get("specialist") if isinstance(parsed2, dict) else None
                args2 = parsed2.get("arguments") if isinstance(parsed2, dict) and isinstance(parsed2.get("arguments"), dict) else {}
                reg_tests, _ = extract_safe_regression_tests(parsed2, target_fn_name=_target_fn_name(str(case["signature"])), max_tests=2)
                guidance2 = str(args2.get("guidance") or args2.get("header") or src_contract).strip()

                exec2: Optional[str] = None
                hidden2_ok = False
                if sc2_ok and dispatch2_ok and resolved_spec2:
                    try:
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
                        if code2:
                            hidden2_ok = _verify_bwrap(code2, list(case["hidden_tests"]))
                    except Exception:
                        pass

                route2_ok = bool(pred2) and pred2 in set(case["allowed_specialists"]) and exec2 == pred2
                if sc2_ok and route2_ok and hidden2_ok and resolved_spec2 in ALLOWED_ROSTER:
                    t2_ok_cnt += 1
                    t2_args: Dict[str, Any] = {"guidance": " ".join(guidance2.split()[:45])}
                    if reg_tests:
                        t2_args["regression_tests"] = reg_tests[:2]
                    clean_t2_json = json.dumps(
                        {
                            "role": "ncm-delivery",
                            "specialist": resolved_spec2,
                            "tool": "ncm_generate_function",
                            "arguments": t2_args,
                        },
                        sort_keys=True,
                    )
                    traces.append(
                        VerifiedTeacherTrace(
                            case_id=cid,
                            turn="recovery",
                            prompt_sha256=psha,
                            specialist=resolved_spec2,
                            messages=[
                                {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                                {"role": "user", "content": user_t1},
                                {"role": "assistant", "content": clean_t1_json},
                                {"role": "user", "content": tb_prompt},
                                {"role": "assistant", "content": clean_t2_json},
                            ],
                            target_json=clean_t2_json,
                            source_report="track3_live_teacher_harvest",
                        )
                    )

            if idx % 10 == 0 or idx == len(cases):
                print(
                    f"[{idx:03d}/{len(cases)}] t1_verified={t1_ok_cnt}/{t1_tot} t2_verified={t2_ok_cnt}/{t2_tot} total_traces={len(traces)} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # Merge optional seed pairs (e.g., QA11 + QA12, never QA13)
        for pair in args.seed_pair:
            rep_s, cas_s = pair.split("::", 1)
            rep_d = json.loads(Path(rep_s).read_text(encoding="utf-8"))
            cas_raw = json.loads(Path(cas_s).read_text(encoding="utf-8"))
            cas_rows = cas_raw["cases"] if isinstance(cas_raw, dict) and "cases" in cas_raw else cas_raw
            cas_map = {str(c["case_id"]): c for c in cas_rows if isinstance(c, dict) and "case_id" in c}
            seed_tr, _ = filter_verified_teacher_traces(rep_d, cases_by_id=cas_map, source_name=Path(rep_s).name)
            traces.extend(seed_tr)

        ds = build_compressed_sft_dataset(traces, out_dir=args.out_dir, train_ratio=0.85)
        report = {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "teacher_model": q35_gguf.name,
            "reasoning_budget": args.reasoning_budget,
            "live_harvest": {
                "tasks": len(cases),
                "turn1_verified": t1_ok_cnt,
                "turn1_total": t1_tot,
                "recovery_verified": t2_ok_cnt,
                "recovery_total": t2_tot,
                "wall_s": round(time.perf_counter() - t0, 2),
            },
            "dataset": ds,
        }
        (args.out_dir / "track3_teacher_harvest_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        _kill_tree(llama_proc)
        _kill_tree(ncm_proc)
        llama_log.close()
        ncm_log.close()
        time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
