"""Sol v8/v9 Closure Runner (Committed in Git for Full Provenance):
`Qwen3.5-4B` Reasoning-Budget Sweep (`0`, `512`, `1024`) at pinned `max_tokens = 1536`,
`ctx = 8192`, `q8_0` KV cache, and end-to-end `bwrap --clearenv` containment (`NCM_BWRAP_VERIFY=1`
for candidate selection + `bwrap` hidden grading) on `MTH-01..25` (`holdout_v5`).

All three budgets share identical controller weights, cache precision, containment, dispatch contract,
and total output limit (`1536` tokens, leaving >=512 tokens for JSON even at budget 1024).
"""

from __future__ import annotations

import argparse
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

from benchmarks.evalplus_isolated_grader import compute_file_sha256  # noqa: E402
from benchmarks.telemetry_poller import sample_gpu_vram, sample_host_ram  # noqa: E402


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v9 Qwen3.5-4B Reasoning-Budget Sweep (0, 512, 1024).")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 512, 1024])
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--suite", choices=("default25", "fresh25", "holdout_v5"), default="holdout_v5")
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    reg_sha = compute_file_sha256(registry_27)
    runner_sha = compute_file_sha256(Path(__file__))
    q35_4b_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")
    q35_4b_sha = compute_file_sha256(q35_4b_gguf)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_proc = None
    ncm_log = open(args.out_dir / "v9_ncm_bwrap.log", "w", encoding="utf-8")
    sweep_results: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []

    try:
        ncm_env = os.environ.copy()
        ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
        ncm_env["HF_HUB_OFFLINE"] = "1"
        ncm_env["USE_HUB_KERNELS"] = "0"
        ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
        ncm_env["NCM_BENCHMARK_MODE"] = "1"
        ncm_env["NCM_BWRAP_VERIFY"] = "1"
        ncm_env["PYTHONPATH"] = str(ROOT_DIR)
        ncm_proc = subprocess.Popen(
            [
                str(venv_py), "-B", "-m", "uvicorn",
                "runtime.server.api:create_app", "--factory",
                "--app-dir", str(ROOT_DIR),
                "--host", "127.0.0.1", "--port", "18765",
            ],
            cwd=str(args.ncm_hold),
            env=ncm_env,
            stdout=ncm_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:18765/health", timeout_s=180.0)
        print(f"NCM_READY (NCM_BWRAP_VERIFY=1): vram={sample_gpu_vram()}", flush=True)

        for budget in args.budgets:
            bkey = f"budget_{budget}"
            print(f"\n=== Qwen3.5-4B reasoning_budget={budget} (max_tokens={args.max_tokens}, ctx={args.ctx_size}, q8_0 KV) ===", flush=True)
            llama_proc = None
            llama_log = open(args.out_dir / f"v9_qwen35_4b_{bkey}.log", "w", encoding="utf-8")
            try:
                llama_proc = subprocess.Popen(
                    [
                        str(args.llama_exe), "serve",
                        "-m", str(q35_4b_gguf),
                        "--alias", "Qwen3.5-4B",
                        "--host", "127.0.0.1", "--port", "19932",
                        "--ctx-size", str(args.ctx_size),
                        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                        "--reasoning-budget", str(budget),
                        "--jinja", "--log-colors", "off",
                    ],
                    stdout=llama_log,
                    stderr=subprocess.STDOUT,
                )
                _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
                print(f"QWEN3.5-4B READY ({bkey}): vram={sample_gpu_vram()}", flush=True)

                out_b = args.out_dir / f"v9_qwen35_4b_{bkey}_recovery_live.json"
                scfg = {
                    "model_gguf": q35_4b_gguf.name,
                    "model_sha256": q35_4b_sha,
                    "ncm_registry_sha256": reg_sha,
                    "ctx_size": args.ctx_size,
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                    "reasoning_budget": budget,
                    "max_tokens": args.max_tokens,
                    "ncm_candidate_selection_containment": "bwrap_clearenv",
                    "hidden_grading_containment": "bwrap_clearenv",
                    "verification_namespace_contract": "clean_empty_namespace_both_stages",
                }
                rec_cmd = [
                    str(venv_py), str(BENCH_DIR / "run_step2_multiturn_recovery.py"),
                    "--live-url", "http://127.0.0.1:19932",
                    "--model", "Qwen3.5-4B",
                    "--ncm-url", "http://127.0.0.1:18765",
                    "--max-tokens", str(args.max_tokens),
                    "--timeout", "180",
                    "--suite", args.suite,
                    "--contract-mode", "authoritative_specialist_immutable_signature",
                    "--bwrap-verifier",
                    "--serving-config-json", json.dumps(scfg),
                    "--registry-path", str(registry_27),
                    "--out", str(out_b),
                ]
                subprocess.run(rec_cmd, cwd=str(ROOT_DIR), env=ncm_env, capture_output=True, text=True, check=False)
                rep = json.loads(out_b.read_text(encoding="utf-8"))
                summ = rep["summary"]
                gates = rep["gates"]
                telem = rep["in_flight_telemetry"]
                lat = rep["latency"]
                clears_recovery_and_schema = bool(
                    gates["schema_adherence_ge_95"]
                    and gates["recovery_hidden_pass_ge_50"]
                    and gates["in_flight_vram_le_85_pct"]
                )
                row = {
                    "reasoning_budget": budget,
                    "max_tokens": args.max_tokens,
                    "schema_adherence_pct": summ["schema_adherence_pct"],
                    "recovery_schema_ok_pct": summ["recovery_schema_ok_pct"],
                    "routing_accuracy_pct": summ["routing_accuracy_pct"],
                    "turn1_hidden_pass_count": summ["turn1_hidden_pass_count"],
                    "turn1_hidden_pass_pct": summ["turn1_hidden_pass_pct"],
                    "recovery_hidden_pass_count": summ["recovery_hidden_pass_count"],
                    "recovery_hidden_pass_pct": summ["recovery_hidden_pass_pct"],
                    "regression_tests_proposed": summ["regression_tests_proposed_count"],
                    "regression_tests_accepted": summ["regression_tests_accepted_count"],
                    "regression_tests_dispatched": summ["regression_tests_dispatched_count"],
                    "finish_reason_counts": summ["finish_reason_counts"],
                    "structured_output_failure_count": summ["structured_output_failure_count"],
                    "mean_think_chars": summ["mean_think_chars"],
                    "turn1_warm_p50_s": lat["turn1"]["warm_p50_s"],
                    "recovery_warm_p50_s": lat["recovery_turn"]["warm_p50_s"],
                    "in_flight_peak_vram_gib": telem["in_flight_peak_vram_gib"],
                    "in_flight_peak_vram_pct": telem["in_flight_peak_vram_pct"],
                    "clears_recovery_and_schema_gates": clears_recovery_and_schema,
                }
                comparison_rows.append(row)
                sweep_results[bkey] = rep
                print(f"DONE {bkey}: {json.dumps(row, indent=2)}", flush=True)
            finally:
                _kill_tree(llama_proc)
                llama_log.close()
                time.sleep(3.0)
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(3.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    passing_budgets = [r["reasoning_budget"] for r in comparison_rows if r["clears_recovery_and_schema_gates"]]
    sweep_report = {
        "schema_version": 1,
        "benchmark": "qwen35_4b_reasoning_budget_sweep_e2e_bwrap",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runner_sha256": runner_sha,
        "model_gguf": q35_4b_gguf.name,
        "model_sha256": q35_4b_sha,
        "ncm_registry_sha256": reg_sha,
        "suite": args.suite,
        "pinned_config": {
            "ctx_size": args.ctx_size,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "max_tokens": args.max_tokens,
            "contract_mode": "authoritative_specialist_immutable_signature",
            "containment": "bwrap --unshare-all --die-with-parent --new-session --clearenv (both candidate selection and hidden grading)",
            "verification_namespace_contract": "clean_empty_namespace_both_stages",
        },
        "comparison_table": comparison_rows,
        "passing_budgets": passing_budgets,
        "recommended_budget": min(passing_budgets) if passing_budgets else None,
        "runs": sweep_results,
    }
    sweep_path = args.out_dir / "v9_qwen35_4b_reasoning_budget_sweep_live.json"
    sweep_path.write_text(json.dumps(sweep_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== V9_SWEEP_SUMMARY ===", flush=True)
    print(json.dumps({
        "passing_budgets": passing_budgets,
        "recommended_budget": sweep_report["recommended_budget"],
        "comparison_table": comparison_rows,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
