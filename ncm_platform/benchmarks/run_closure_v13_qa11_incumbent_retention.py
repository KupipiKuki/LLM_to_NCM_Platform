"""Sol v12/v13 Incumbent Candidate Retention Replay Runner (Committed in Git for Full Provenance):
Holds `Qwen3.5-4B-Q4_K_M` (`ctx=8192`, `q8_0` KV, `--reasoning-budget 1024`, `max_tokens=1536`,
`response_format: {"type": "json_object"}`), 27-Expert NCM (`NCM_BWRAP_VERIFY=1`), the four-new-candidate
(`num_candidates=4`) generation budget, and the clean empty `bwrap --clearenv` namespace strictly FIXED.

Replays BOTH source-contract arms on Sol's frozen `qa_holdout_v11.json` with `--retain-incumbent-candidate`:
  - Arm 1 (`source_contract_only_retain`): `--preserve-source-contract --retain-incumbent-candidate`
  - Arm 2 (`source_contract_and_imports_retain`): `--preserve-source-contract --explicit-stdlib-imports --retain-incumbent-candidate`

Reports incumbent eligibility, candidate choice, newly recovered cases, regressions, route-qualified
Turn-1 hidden counts, routing, schema, verification overhead, and VRAM alongside the v12 non-retained arms.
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

from benchmarks.telemetry_poller import sample_gpu_vram, sample_host_ram  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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


def _wait_http(url: str, timeout_s: float = 180.0) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            with opener.open(url, timeout=5.0) as resp:  # noqa: S310
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def _find_model_gguf(hf_hub: Path, repo_dir_name: str) -> Path:
    snap_dir = hf_hub / repo_dir_name / "snapshots"
    ggufs = [p for p in sorted(snap_dir.rglob("*.gguf")) if "mmproj" not in p.name.lower()]
    if not ggufs:
        raise FileNotFoundError(f"No non-mmproj GGUF found under {snap_dir}")
    return ggufs[0]


def _summarize_arm(label: str, rep: Dict[str, Any]) -> Dict[str, Any]:
    s = rep["summary"]
    g = rep["gates"]
    t = rep["in_flight_telemetry"]
    lat = rep["latency"]
    rec_cases = [c for c in rep["per_case"] if c.get("recovery_turn") is not None]
    t1_rq = sum(1 for c in rep["per_case"] if c["turn1"]["schema_ok"] and c["turn1"]["routing_ok"] and c["turn1"]["hidden_tests_passed"])
    seeded_t1_rq = sum(1 for c in rec_cases if c["turn1"]["schema_ok"] and c["turn1"]["routing_ok"] and c["turn1"]["hidden_tests_passed"])
    rec_rq = s["recovery_hidden_pass_count"]
    improved = sum(
        1 for c in rec_cases
        if not (c["turn1"]["schema_ok"] and c["turn1"]["routing_ok"] and c["turn1"]["hidden_tests_passed"])
        and (c["recovery_turn"]["schema_ok"] and c["recovery_turn"]["routing_ok"] and c["recovery_turn"]["hidden_tests_passed"])
    )
    regressed = sum(
        1 for c in rec_cases
        if (c["turn1"]["schema_ok"] and c["turn1"]["routing_ok"] and c["turn1"]["hidden_tests_passed"])
        and not (c["recovery_turn"]["schema_ok"] and c["recovery_turn"]["routing_ok"] and c["recovery_turn"]["hidden_tests_passed"])
    )
    return {
        "arm": label,
        "preserve_source_contract": bool(rep["provenance"].get("preserve_source_contract", False)),
        "explicit_stdlib_imports": bool(rep["provenance"].get("explicit_stdlib_imports", False)),
        "retain_incumbent_candidate": bool(rep["provenance"].get("retain_incumbent_candidate", False)),
        "schema_adherence_pct": s["schema_adherence_pct"],
        "routing_accuracy_pct": s["routing_accuracy_pct"],
        "turn1_route_qualified_hidden_pass_count": t1_rq,
        "seeded_10_t1_route_qualified_pass": seeded_t1_rq,
        "recovery_hidden_pass_count": rec_rq,
        "recovery_hidden_pass_pct": s["recovery_hidden_pass_pct"],
        "seeded_10_improved": improved,
        "seeded_10_regressed": regressed,
        "incumbent_eligible_count": s.get("incumbent_eligible_count", 0),
        "incumbent_selected_count": s.get("incumbent_selected_count", 0),
        "new_recovery_selected_count": s.get("new_recovery_selected_count", 0),
        "total_retention_verify_overhead_s": s.get("total_retention_verify_overhead_s", 0.0),
        "regression_tests_proposed": s["regression_tests_proposed_count"],
        "regression_tests_accepted": s["regression_tests_accepted_count"],
        "regression_tests_dispatched": s["regression_tests_dispatched_count"],
        "finish_reason_counts": s["finish_reason_counts"],
        "turn1_warm_p50_s": lat["turn1"]["warm_p50_s"],
        "recovery_warm_p50_s": lat["recovery_turn"]["warm_p50_s"],
        "in_flight_peak_vram_gib": t["in_flight_peak_vram_gib"],
        "in_flight_peak_vram_pct": t["in_flight_peak_vram_pct"],
        "stop_gate_0_passed": g["stop_gate_0_passed"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v13 QA11 Incumbent Retention Replay.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--cases-json",
        type=Path,
        default=Path(r"C:\Users\jmc53\OneDrive\Documents\ChatGPT\LLM_to_NCM_Platform\first-milestone-ssm-handoff\qa_holdout_v11.json"),
    )
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    reg_sha = _sha256_file(registry_27)
    runner_sha = _sha256_file(Path(__file__))
    fixture_sha = _sha256_file(args.cases_json)
    q35_4b_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")
    q35_4b_sha = _sha256_file(q35_4b_gguf)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_env = os.environ.copy()
    ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
    ncm_env["NCM_BENCHMARK_MODE"] = "1"
    ncm_env["NCM_BWRAP_VERIFY"] = "1"
    ncm_env["HF_HUB_OFFLINE"] = "1"
    ncm_env["USE_HUB_KERNELS"] = "0"
    ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
    ncm_env["PYTHONPATH"] = str(ROOT_DIR)

    arms = [
        ("source_contract_only_retain", True, False, True),
        ("source_contract_and_imports_retain", True, True, True),
    ]
    arm_runs: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []

    ncm_proc = llama_proc = None
    ncm_log = open(args.out_dir / "v13_ncm.log", "w", encoding="utf-8")
    llama_log = open(args.out_dir / "v13_qwen35.log", "w", encoding="utf-8")
    try:
        ncm_proc = subprocess.Popen(
            [
                str(venv_py), "-B", "-m", "uvicorn",
                "runtime.server.api:create_app", "--factory",
                "--app-dir", str(ROOT_DIR),
                "--host", "127.0.0.1", "--port", "18765",
            ],
            cwd=str(args.ncm_hold), env=ncm_env, stdout=ncm_log, stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:18765/health", timeout_s=180.0)
        print(f"NCM_READY: vram={sample_gpu_vram()}", flush=True)

        llama_proc = subprocess.Popen(
            [
                str(args.llama_exe), "serve",
                "-m", str(q35_4b_gguf),
                "--alias", "Qwen3.5-4B",
                "--host", "127.0.0.1", "--port", "19932",
                "--ctx-size", "8192",
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                "--reasoning-budget", "1024",
                "--jinja", "--log-colors", "off",
            ],
            stdout=llama_log, stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
        print(f"QWEN3.5-4B READY: vram={sample_gpu_vram()}", flush=True)

        for label, preserve_contract, explicit_imports, retain_inc in arms:
            print(f"\n=== ARM {label} ===", flush=True)
            out_arm = args.out_dir / f"v13_qa11_{label}_live.json"
            scfg = {
                "model_gguf": q35_4b_gguf.name,
                "model_sha256": q35_4b_sha,
                "ncm_registry_sha256": reg_sha,
                "qa_fixture_file": args.cases_json.name,
                "qa_fixture_sha256": fixture_sha,
                "ctx_size": 8192,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "reasoning_budget": 1024,
                "max_tokens": 1536,
                "num_candidates": 4,
                "response_format": {"type": "json_object"},
                "preserve_source_contract": preserve_contract,
                "explicit_stdlib_imports": explicit_imports,
                "retain_incumbent_candidate": retain_inc,
                "ncm_candidate_selection_containment": "bwrap_clearenv",
                "hidden_grading_containment": "bwrap_clearenv",
                "verification_namespace_contract": "clean_empty_namespace_both_stages",
            }
            cmd = [
                str(venv_py), str(BENCH_DIR / "run_step2_multiturn_recovery.py"),
                "--live-url", "http://127.0.0.1:19932",
                "--model", "Qwen3.5-4B",
                "--ncm-url", "http://127.0.0.1:18765",
                "--max-tokens", "1536",
                "--timeout", "180",
                "--cases-json", str(args.cases_json),
                "--contract-mode", "authoritative_specialist_immutable_signature",
                "--bwrap-verifier",
                "--response-format-json",
                "--matched-context-slope-ok",
                "--serving-config-json", json.dumps(scfg),
                "--registry-path", str(registry_27),
                "--out", str(out_arm),
            ]
            if preserve_contract:
                cmd.append("--preserve-source-contract")
            if explicit_imports:
                cmd.append("--explicit-stdlib-imports")
            if retain_inc:
                cmd.append("--retain-incumbent-candidate")
            subprocess.run(cmd, cwd=str(ROOT_DIR), env=ncm_env, capture_output=True, text=True, check=False)
            rep = json.loads(out_arm.read_text(encoding="utf-8"))
            arm_runs[label] = rep
            row = _summarize_arm(label, rep)
            table_rows.append(row)
            print(f"DONE {label}: {json.dumps(row, indent=2)}", flush=True)
    finally:
        _kill_tree(llama_proc)
        _kill_tree(ncm_proc)
        llama_log.close()
        ncm_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    recovery_matrix: List[Dict[str, Any]] = []
    ref_cases = [c for c in arm_runs["source_contract_only_retain"]["per_case"] if c.get("recovery_turn") is not None]
    for rc in ref_cases:
        cid = rc["case_id"]
        entry: Dict[str, Any] = {"case_id": cid, "domain": rc["expected_specialist"]}
        for label in ("source_contract_only_retain", "source_contract_and_imports_retain"):
            c = [x for x in arm_runs[label]["per_case"] if x["case_id"] == cid][0]
            rt = c["recovery_turn"]
            entry[label] = {
                "t1_rq_hid": bool(c["turn1"]["schema_ok"] and c["turn1"]["routing_ok"] and c["turn1"]["hidden_tests_passed"]),
                "rec_rq_hid": bool(rt["schema_ok"] and rt["routing_ok"] and rt["hidden_tests_passed"]),
                "incumbent_eligible": rt.get("incumbent_eligible"),
                "new_cand_avail_ok": rt.get("new_candidate_avail_checks_passed"),
                "selected_candidate": rt.get("selected_candidate"),
                "retention_verify_overhead_s": rt.get("retention_verify_overhead_s"),
                "rec_err": rt.get("hidden_error"),
            }
        recovery_matrix.append(entry)

    report = {
        "schema_version": 1,
        "benchmark": "qa_holdout_v11_incumbent_candidate_retention_replay",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runner_sha256": runner_sha,
        "qa_fixture_file": args.cases_json.name,
        "qa_fixture_sha256": fixture_sha,
        "model_gguf": q35_4b_gguf.name,
        "model_sha256": q35_4b_sha,
        "ncm_registry_sha256": reg_sha,
        "comparison_table": table_rows,
        "recovery_per_case_matrix": recovery_matrix,
        "runs": arm_runs,
    }
    out_summary = args.out_dir / "v13_qa11_incumbent_retention_live.json"
    out_summary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== V13_RETENTION_SUMMARY ===", flush=True)
    print(json.dumps(table_rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
