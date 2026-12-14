"""Sol v3/v4 Closure Runner B: Full 164-Task HumanEval+ Export + Official Linux EvalPlus Grading in WSL.

Committed in Git (`ncm_platform/benchmarks/`) for full provenance binding.
Runs all 164 official HumanEval+ tasks sequentially on:
  - Arm A: `Qwen2.5-Coder-32B-Instruct-128K:Q4_K_M` (single attempt)
  - Arm B: 27-Expert NCM (single-attempt N=1 and public-doctest verifier-assisted N=4)
Exports all 3 full 164-task `samples/*.jsonl` files with SHA-256 digests and grades every arm
via the literal official Linux `evalplus` evaluator inside WSL Ubuntu (`grade_samples_official_wsl`).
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

import evalplus  # noqa: E402
from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash  # noqa: E402
from benchmarks.evalplus_isolated_grader import (  # noqa: E402
    compute_file_sha256,
    export_evalplus_samples_jsonl,
    grade_samples_official_wsl,
)
from benchmarks.run_step1_evalplus_matched import (  # noqa: E402
    _call_chat_completion,
    _call_ncm_generate,
    _extract_python_code,
    canonical_sha256,
    compute_paired_breakdown,
    extract_public_doctest_asserts,
    summarize_latency_distribution,
)
from benchmarks.telemetry_poller import InFlightTelemetryPoller, sample_gpu_vram, sample_host_ram  # noqa: E402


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Full 164-task HumanEval+ Export & Official WSL EvalPlus Grading.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    reg_sha = compute_file_sha256(registry_27)
    runner_sha = compute_file_sha256(Path(__file__))

    q32_snap = args.hf_hub / "models--unsloth--Qwen2.5-Coder-32B-Instruct-128K-GGUF" / "snapshots"
    q32_gguf = [p for p in sorted(q32_snap.rglob("*.gguf")) if "mmproj" not in p.name.lower()][0]
    q32_sha = compute_file_sha256(q32_gguf)

    all_tasks = get_human_eval_plus()
    dhash = get_human_eval_plus_hash()
    ordered_ids = sorted(all_tasks.keys(), key=lambda x: int(x.split("/")[1]))
    tasks = [all_tasks[tid] for tid in ordered_ids]

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    print(f"ARM A: Qwen2.5-Coder-32B ({q32_gguf.name}) on ALL {len(tasks)} HumanEval+ tasks", flush=True)

    # --- ARM A: Qwen2.5-Coder-32B (generate only; official WSL grading happens after) ---
    ref_samples: List[Dict[str, str]] = []
    ref_lats: List[float] = []
    ref_fails = ref_tos = 0
    llama_proc = None
    llama_log = open(args.out_dir / "v4_he164_q32.log", "w", encoding="utf-8")
    try:
        llama_proc = subprocess.Popen(
            [
                str(args.llama_exe), "serve",
                "-m", str(q32_gguf),
                "--alias", "Qwen2.5-Coder-32B-Instruct-128K:Q4_K_M",
                "--host", "127.0.0.1",
                "--port", "19932",
                "--ctx-size", "8192",
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "--jinja",
                "--log-colors", "off",
            ],
            stdout=llama_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
        with InFlightTelemetryPoller(interval_s=0.25) as poller_ref:
            for task in tasks:
                prompt = task["prompt"]
                cand = ""
                t0 = time.perf_counter()
                try:
                    res = _call_chat_completion(
                        base_url="http://127.0.0.1:19932",
                        model="Qwen2.5-Coder-32B-Instruct-128K:Q4_K_M",
                        messages=[{
                            "role": "user",
                            "content": (
                                "Complete the following Python function. Return ONLY valid Python code "
                                "(including the function signature and any needed imports), no explanation.\n\n"
                                f"```python\n{prompt}\n```"
                            ),
                        }],
                        max_tokens=512,
                        temperature=0.0,
                        timeout_s=180.0,
                    )
                    lat = float(res["elapsed_s"])
                    cand = _extract_python_code(res["full_text"], prompt)
                except Exception as exc:
                    lat = time.perf_counter() - t0
                    ref_fails += 1
                    if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                        ref_tos += 1
                ref_lats.append(lat)
                ref_samples.append({"task_id": task["task_id"], "solution": cand})
        ref_telemetry = poller_ref.summary()
    finally:
        _kill_tree(llama_proc)
        llama_log.close()
        time.sleep(3.0)
        print(f"GPU_BETWEEN_ARMS: {sample_gpu_vram()}", flush=True)

    ref_samples_path = samples_dir / "he164_qwen32b.jsonl"
    ref_samples_meta = export_evalplus_samples_jsonl(ref_samples_path, ref_samples)

    # --- ARM B: 27-Expert NCM (single-attempt N=1 and public-doctest verifier-assisted N=4) ---
    print(f"ARM B: 27-Expert NCM on ALL {len(tasks)} HumanEval+ tasks", flush=True)
    single_samples: List[Dict[str, str]] = []
    ver_samples: List[Dict[str, str]] = []
    single_lats: List[float] = []
    ver_lats: List[float] = []
    s_fails = s_tos = v_fails = v_tos = 0
    ncm_proc = None
    ncm_log = open(args.out_dir / "v4_he164_ncm27.log", "w", encoding="utf-8")
    try:
        ncm_env = os.environ.copy()
        ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
        ncm_env["NCM_BENCHMARK_MODE"] = "1"
        ncm_env["HF_HUB_OFFLINE"] = "1"
        ncm_env["USE_HUB_KERNELS"] = "0"
        ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
        ncm_env["PYTHONPATH"] = str(ROOT_DIR)
        ncm_proc = subprocess.Popen(
            [str(venv_py), "-B", "-m", "uvicorn", "runtime.server.api:create_app", "--factory", "--host", "127.0.0.1", "--port", "18765"],
            cwd=str(args.ncm_hold),
            env=ncm_env,
            stdout=ncm_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:18765/health", timeout_s=180.0)
        with InFlightTelemetryPoller(interval_s=0.25) as poller_ncm:
            for task in tasks:
                tid = task["task_id"]
                prompt = task["prompt"]
                t0 = time.perf_counter()
                c1 = ""
                try:
                    r1 = _call_ncm_generate("http://127.0.0.1:18765", expert="core", header=prompt, unit_tests=[], num_candidates=1, temperature=0.0, timeout_s=90.0)
                    l1 = float(r1.get("_wall_s", time.perf_counter() - t0))
                    c1 = str(r1.get("code", ""))
                except Exception as exc:
                    l1 = time.perf_counter() - t0
                    s_fails += 1
                    if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                        s_tos += 1
                single_lats.append(l1)
                single_samples.append({"task_id": tid, "solution": c1})

                pub_tests = extract_public_doctest_asserts(prompt, task["entry_point"])
                t1 = time.perf_counter()
                c4 = ""
                try:
                    r4 = _call_ncm_generate("http://127.0.0.1:18765", expert="core", header=prompt, unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                    l4 = float(r4.get("_wall_s", time.perf_counter() - t1))
                    c4 = str(r4.get("code", ""))
                except Exception as exc:
                    l4 = time.perf_counter() - t1
                    v_fails += 1
                    if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                        v_tos += 1
                ver_lats.append(l4)
                ver_samples.append({"task_id": tid, "solution": c4})
        ncm_telemetry = poller_ncm.summary()
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    single_samples_path = samples_dir / "he164_ncm_single.jsonl"
    ver_samples_path = samples_dir / "he164_ncm_verifier_public.jsonl"
    single_samples_meta = export_evalplus_samples_jsonl(single_samples_path, single_samples)
    ver_samples_meta = export_evalplus_samples_jsonl(ver_samples_path, ver_samples)

    # --- OFFICIAL LINUX EVALPLUS GRADING IN WSL ---
    print("Grading all 3 exported 164-task samples.jsonl via official Linux EvalPlus in WSL...", flush=True)
    ref_grade = grade_samples_official_wsl(dataset="humaneval", samples_jsonl=ref_samples_path)
    single_grade = grade_samples_official_wsl(dataset="humaneval", samples_jsonl=single_samples_path)
    ver_grade = grade_samples_official_wsl(dataset="humaneval", samples_jsonl=ver_samples_path)

    ref_peak = ref_telemetry["in_flight_peak_vram_gib"]
    ncm_peak = ncm_telemetry["in_flight_peak_vram_gib"]
    report = {
        "schema_version": 3,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "evalplus_humaneval_plus_official_wsl",
        "evaluator": "official_evalplus_linux_wsl",
        "evalplus_version": str(getattr(evalplus, "__version__", "0.3.1")),
        "dataset_hash": dhash,
        "runner_sha256": runner_sha,
        "task_count": len(tasks),
        "task_ids_sha256": canonical_sha256(ordered_ids),
        "provenance": {
            "reference_gguf": q32_gguf.name,
            "reference_gguf_bytes": q32_gguf.stat().st_size,
            "reference_gguf_sha256": q32_sha,
            "reference_ctx_size": 8192,
            "reference_kv_cache": "q8_0",
            "ncm_registry_path": str(registry_27),
            "ncm_registry_sha256": reg_sha,
            "llama_cpp_build": "1.1.1-dev (build 13112)",
        },
        "reference_arm": {
            "mode": "single_attempt",
            "total": ref_grade["total"],
            "base_passed": ref_grade["base_passed"],
            "base_pass_pct": ref_grade["base_pass_pct"],
            "plus_passed": ref_grade["plus_passed"],
            "plus_pass_pct": ref_grade["plus_pass_pct"],
            "failure_count": ref_fails,
            "timeout_count": ref_tos + ref_grade["timeout_count"],
            "request_to_candidate_latency": summarize_latency_distribution(ref_lats),
            "official_grading_wall_s": ref_grade["grading_wall_s"],
            "in_flight_telemetry": ref_telemetry,
            "exported_samples": ref_samples_meta,
            "per_case": ref_grade["per_case"],
        },
        "ncm_arm": {
            "single_attempt": {
                "mode": "single_attempt",
                "total": single_grade["total"],
                "base_passed": single_grade["base_passed"],
                "base_pass_pct": single_grade["base_pass_pct"],
                "plus_passed": single_grade["plus_passed"],
                "plus_pass_pct": single_grade["plus_pass_pct"],
                "failure_count": s_fails,
                "timeout_count": s_tos + single_grade["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(single_lats),
                "official_grading_wall_s": single_grade["grading_wall_s"],
                "exported_samples": single_samples_meta,
                "per_case": single_grade["per_case"],
            },
            "verifier_assisted_public_doctests": {
                "mode": "verifier_assisted_public_doctests",
                "total": ver_grade["total"],
                "base_passed": ver_grade["base_passed"],
                "base_pass_pct": ver_grade["base_pass_pct"],
                "plus_passed": ver_grade["plus_passed"],
                "plus_pass_pct": ver_grade["plus_pass_pct"],
                "failure_count": v_fails,
                "timeout_count": v_tos + ver_grade["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(ver_lats),
                "official_grading_wall_s": ver_grade["grading_wall_s"],
                "exported_samples": ver_samples_meta,
                "per_case": ver_grade["per_case"],
            },
            "in_flight_telemetry": ncm_telemetry,
        },
        "paired_plus_vs_single": compute_paired_breakdown(ref_grade["per_case"], single_grade["per_case"], "plus_ok"),
        "paired_plus_vs_verifier_assisted": compute_paired_breakdown(ref_grade["per_case"], ver_grade["per_case"], "plus_ok"),
        "memory_fraction_ncm_direct_vs_ref": round(ncm_peak / ref_peak, 4) if (ref_peak and ncm_peak) else None,
    }
    out_path = args.out_dir / "v4_official_wsl_evalplus_he164_qwen32b_vs_ncm27_live.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== V4_OFFICIAL_WSL_HE164_SUMMARY ===", flush=True)
    print(json.dumps({
        "task_count": len(tasks),
        "reference_base_pct": ref_grade["base_pass_pct"],
        "reference_plus_pct": ref_grade["plus_pass_pct"],
        "ncm_single_base_pct": single_grade["base_pass_pct"],
        "ncm_single_plus_pct": single_grade["plus_pass_pct"],
        "ncm_verifier_base_pct": ver_grade["base_pass_pct"],
        "ncm_verifier_plus_pct": ver_grade["plus_pass_pct"],
        "paired_plus_vs_single": report["paired_plus_vs_single"],
        "paired_plus_vs_verifier_assisted": report["paired_plus_vs_verifier_assisted"],
        "memory_fraction_ncm_direct_vs_ref": report["memory_fraction_ncm_direct_vs_ref"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
