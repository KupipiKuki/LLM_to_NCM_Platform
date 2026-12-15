"""Sol v7/v8 Closure Runner (Committed in Git for Full Provenance):
  Part A: `Qwen3.5-4B` (`--ctx-size 73728 --cache-type-k q8_0 --cache-type-v q8_0 --reasoning-budget 0`)
          co-resident with 27-Expert NCM (`NCM_BWRAP_VERIFY=1`, `--app-dir <main>`):
          1. Live integrated tokenizer-calibrated `4K / 8K / 16K / 32K / 64K` context slope.
          2. Live end-to-end `bwrap --clearenv` recovery qualification (`MTH-01..25`) with
             per-turn proposed/accepted/dispatched assertion counters and live-derived `slope_ok`.
  Part B: Comparable 50-Gap OpenAI `HumanEval-SingleLineInfilling` graded inside `bwrap --clearenv`
          via the non-pickle JSON-pipe evaluator (`wsl_openai_infilling_runner.py`), reporting BOTH
          unconstrained native `/v1/ncm/infill` AND matched single-line-constrained (`<= 1` nonblank line)
          output alongside `Qwen2.5-Coder-32B` on the exact same 50-gap cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evalplus_isolated_grader import compute_file_sha256  # noqa: E402
from benchmarks.run_closure_v4_matched_slope_and_recovery import measure_calibrated_context_slope  # noqa: E402
from benchmarks.telemetry_poller import InFlightTelemetryPoller, sample_gpu_vram, sample_host_ram  # noqa: E402
from benchmarks.wsl_sandboxed_evalplus import grade_openai_infilling_sandboxed_bwrap  # noqa: E402


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 6)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 6)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 6)


def summarize_latency_distribution(latencies: Sequence[float]) -> Dict[str, Any]:
    vals = [float(x) for x in latencies if x is not None]
    n = len(vals)
    if n == 0:
        return {"n": 0, "first_request_s": None, "warm_n": 0, "warm_p50_s": None, "warm_p95_s": None, "warm_observation_s": None}
    warm = vals[1:]
    wn = len(warm)
    return {
        "n": n,
        "first_request_s": round(vals[0], 6),
        "warm_n": wn,
        "warm_observation_s": round(warm[0], 6) if wn == 1 else None,
        "warm_p50_s": _percentile(warm, 50.0) if wn >= 2 else None,
        "warm_p95_s": _percentile(warm, 95.0) if wn >= 2 else None,
    }


def extract_public_doctest_asserts(prompt: str, entry_point: str) -> List[str]:
    lines = prompt.splitlines()
    asserts: List[str] = []
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith(">>>") and entry_point in s:
            call_expr = s[3:].strip()
            if idx + 1 < len(lines):
                exp = lines[idx + 1].strip()
                if exp and not exp.startswith(">>>") and not exp.startswith('"""') and not exp.startswith("'''"):
                    if len(exp) <= 80 and not any(tok in exp for tok in ("Traceback", "Error:", "...")):
                        asserts.append(f"assert {call_expr} == {exp}")
    return asserts[:4]


def _call_ncm_infill(
    ncm_url: str,
    *,
    expert: str,
    prefix_code: str,
    suffix_code: str,
    unit_tests: Sequence[str],
    num_candidates: int,
    temperature: Optional[float],
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "expert": expert,
        "prefix_code": prefix_code,
        "suffix_code": suffix_code,
        "unit_tests": list(unit_tests),
        "num_candidates": int(num_candidates),
    }
    if temperature is not None:
        body["temperature"] = float(temperature)
    req = urllib.request.Request(
        f"{ncm_url.rstrip('/')}/v1/ncm/infill",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _no_proxy_opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        out = json.loads(resp.read().decode("utf-8"))
    out["_wall_s"] = time.perf_counter() - t0
    return out


def _load_openai_singleline_cohort(limit: int = 50) -> tuple[List[Dict[str, Any]], str]:
    proc = subprocess.run(
        [
            "wsl", "-d", "Ubuntu", "--", "bash", "-lc",
            "sha256sum ~/.cache/humaneval_infilling/HumanEval-SingleLineInfilling.jsonl.gz && zcat ~/.cache/humaneval_infilling/HumanEval-SingleLineInfilling.jsonl.gz",
        ],
        capture_output=True,
        text=True,
        timeout=60.0,
        check=True,
    )
    lines = proc.stdout.splitlines()
    file_sha = lines[0].split()[0].strip()
    seen_base_ids: set[str] = set()
    cohort: List[Dict[str, Any]] = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        row = json.loads(ln)
        raw_tid = str(row["task_id"])
        parts = raw_tid.split("/")
        if len(parts) >= 3 and parts[1] == "HumanEval":
            base_tid = f"{parts[1]}/{parts[2]}"
        elif len(parts) >= 2 and parts[0] == "HumanEval":
            base_tid = f"{parts[0]}/{parts[1]}"
        else:
            base_tid = raw_tid
        if base_tid in seen_base_ids:
            continue
        seen_base_ids.add(base_tid)
        cohort.append({
            "infill_task_id": raw_tid,
            "task_id": base_tid,
            "entry_point": row["entry_point"],
            "prompt": row["prompt"],
            "prefix_code": row["prompt"],
            "suffix_code": row["suffix"],
            "canonical_middle": row["canonical_solution"],
        })
        if len(cohort) >= limit:
            break
    return cohort, file_sha


def _extract_raw_middle(full_code: str, prefix: str, suffix: str) -> str:
    if full_code.startswith(prefix) and full_code.endswith(suffix):
        end_idx = len(full_code) - len(suffix) if suffix else len(full_code)
        return full_code[len(prefix):end_idx]
    return full_code


def _export_raw_middle_jsonl(out_path: Path, rows: List[Dict[str, str]]) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"task_id": r["task_id"], "completion": r["completion"]}, ensure_ascii=True) for r in rows]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"path": str(out_path), "count": len(lines), "bytes": out_path.stat().st_size, "sha256": compute_file_sha256(out_path)}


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


def _truncate_to_single_nonblank_line(raw_middle: str) -> str:
    """Enforce matched single-line output policy (keep first nonblank line + trailing newline)."""
    for ln in raw_middle.splitlines(keepends=True):
        if ln.strip():
            return ln if ln.endswith("\n") else (ln + "\n")
    return raw_middle


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v8 Qwen3.5-4B Qualification + Comparable Hardened OpenAI Infill.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--q32-raw-middle-jsonl", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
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
    q35_4b_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")
    q35_4b_sha = compute_file_sha256(q35_4b_gguf)
    openai_sl_splits, openai_sl_sha = _load_openai_singleline_cohort(limit=args.limit)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_proc = None
    llama_proc = None
    ncm_log = open(args.out_dir / "v8_ncm_bwrap.log", "w", encoding="utf-8")
    try:
        ncm_env = os.environ.copy()
        ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
        ncm_env["NCM_BENCHMARK_MODE"] = "1"
        ncm_env["NCM_BWRAP_VERIFY"] = "1"
        ncm_env["HF_HUB_OFFLINE"] = "1"
        ncm_env["USE_HUB_KERNELS"] = "0"
        ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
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

        # --- PART A: Qwen3.5-4B Integrated 4K-64K Calibrated Slope + E2E bwrap Recovery (MTH-01..25) ---
        print("\n=== PART A: Qwen3.5-4B (ctx=73728, q8_0, --reasoning-budget 0) 4K-64K Slope + Recovery ===", flush=True)
        q35_log = open(args.out_dir / "v8_qwen35_4b_72k.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(q35_4b_gguf),
                    "--alias", "Qwen3.5-4B",
                    "--host", "127.0.0.1", "--port", "19932",
                    "--ctx-size", "73728",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                    "--reasoning-budget", "0",
                    "--jinja", "--log-colors", "off",
                ],
                stdout=q35_log, stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            print(f"QWEN3.5-4B READY (ctx=73728, q8_0): vram={sample_gpu_vram()}", flush=True)

            slope_report = measure_calibrated_context_slope(
                "http://127.0.0.1:19932", "Qwen3.5-4B", buckets=(4096, 8192, 16384, 32768, 65536)
            )
            print(f"QWEN3.5-4B 4K-64K SLOPE: {json.dumps(slope_report)}", flush=True)

            rec_out = args.out_dir / "v8_qwen35_4b_72k_slope_and_e2e_bwrap_recovery_live.json"
            scfg_json = json.dumps({
                "gguf_file": q35_4b_gguf.name,
                "gguf_sha256": q35_4b_sha,
                "ctx_size": 73728,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "reasoning_budget": 0,
                "max_tokens": 1024,
                "ncm_candidate_selection_containment": "bwrap_unshare_all_clearenv (NCM_BWRAP_VERIFY=1)",
                "hidden_grading_containment": "bwrap_unshare_all_clearenv",
                "registry_sha256": reg_sha,
                "runner_sha256": runner_sha,
            })
            rec_cmd = [
                str(venv_py), "-B",
                str(BENCH_DIR / "run_step2_multiturn_recovery.py"),
                "--live-url", "http://127.0.0.1:19932",
                "--model", "Qwen3.5-4B",
                "--ncm-url", "http://127.0.0.1:18765",
                "--max-tokens", "1024",
                "--timeout", "180",
                "--suite", "holdout_v5",
                "--contract-mode", "authoritative_specialist_immutable_signature",
                "--bwrap-verifier",
                "--registry-path", str(registry_27),
                "--serving-config-json", scfg_json,
                "--out", str(rec_out),
            ]
            if slope_report["slope_ok"]:
                rec_cmd.append("--matched-context-slope-ok")
            rec_env = os.environ.copy()
            rec_env["PYTHONPATH"] = str(ROOT_DIR)
            rec_env["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run(rec_cmd, env=rec_env, stdout=subprocess.DEVNULL, check=False)
            rec_rep = json.loads(rec_out.read_text(encoding="utf-8"))
            rec_rep["matched_context_slope"] = slope_report
            rec_out.write_text(json.dumps(rec_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print("PART A DONE:", json.dumps({
                "slope_ok": slope_report["slope_ok"],
                "delta_4k_to_64k_gib": slope_report["delta_first_to_last_gib"],
                "summary": rec_rep["summary"],
                "gates": rec_rep["gates"],
                "peak_vram_gib": rec_rep["in_flight_telemetry"]["in_flight_peak_vram_gib"],
            }, indent=2), flush=True)
        finally:
            _kill_tree(llama_proc)
            llama_proc = None
            q35_log.close()
            time.sleep(3.0)

        # --- PART B: Comparable 50-Gap OpenAI SingleLineInfilling (Unconstrained + 1-Line Constrained) ---
        print("\n=== PART B: Comparable OpenAI SingleLineInfilling (n=50) — Post-Trailing-Comment Fix ===", flush=True)
        ncm_s_raw, ncm_v_raw = [], []
        ncm_s_1l, ncm_v_1l = [], []
        ncm_s_lats, ncm_v_lats = [], []
        with InFlightTelemetryPoller(interval_s=0.25) as poller_inf:
            for sp in openai_sl_splits:
                pub_tests = extract_public_doctest_asserts(sp["prompt"], sp["entry_point"])
                r1 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=[], num_candidates=1, temperature=0.0, timeout_s=90.0)
                ncm_s_lats.append(float(r1.get("_wall_s", 0.0)))
                m1 = _extract_raw_middle(str(r1.get("code", "")), sp["prefix_code"], sp["suffix_code"])
                ncm_s_raw.append({"task_id": sp["infill_task_id"], "completion": m1})
                ncm_s_1l.append({"task_id": sp["infill_task_id"], "completion": _truncate_to_single_nonblank_line(m1)})

                r4 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                ncm_v_lats.append(float(r4.get("_wall_s", 0.0)))
                m4 = _extract_raw_middle(str(r4.get("code", "")), sp["prefix_code"], sp["suffix_code"])
                ncm_v_raw.append({"task_id": sp["infill_task_id"], "completion": m4})
                ncm_v_1l.append({"task_id": sp["infill_task_id"], "completion": _truncate_to_single_nonblank_line(m4)})
        inf_tel = poller_inf.summary()
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    p_s_raw = samples_dir / "v8_openai_singleline50_raw_middle_ncm_single.jsonl"
    p_v_raw = samples_dir / "v8_openai_singleline50_raw_middle_ncm_verifier_public.jsonl"
    p_s_1l = samples_dir / "v8_openai_singleline50_1line_ncm_single.jsonl"
    p_v_1l = samples_dir / "v8_openai_singleline50_1line_ncm_verifier_public.jsonl"
    m_s_raw = _export_raw_middle_jsonl(p_s_raw, ncm_s_raw)
    m_v_raw = _export_raw_middle_jsonl(p_v_raw, ncm_v_raw)
    m_s_1l = _export_raw_middle_jsonl(p_s_1l, ncm_s_1l)
    m_v_1l = _export_raw_middle_jsonl(p_v_1l, ncm_v_1l)

    wsl_problems_gz = "/home/jmc53/.cache/humaneval_infilling/HumanEval-SingleLineInfilling.jsonl.gz"
    print("Grading all 5 OpenAI SingleLine50 exports via NON-PICKLE JSON-PIPE bwrap evaluator...", flush=True)
    g_q32 = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=args.q32_raw_middle_jsonl)
    g_s_raw = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_s_raw)
    g_v_raw = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_v_raw)
    g_s_1l = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_s_1l)
    g_v_1l = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_v_1l)

    infill_rep = {
        "schema_version": 6,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "published_openai_singleline50_comparable_json_pipe",
        "source_dataset_file": "HumanEval-SingleLineInfilling.jsonl.gz",
        "source_dataset_sha256": openai_sl_sha,
        "evaluator": g_q32["evaluator"],
        "result_transport": g_q32["result_transport"],
        "containment": g_q32["containment"],
        "runner_sha256": runner_sha,
        "task_count": len(openai_sl_splits),
        "infill_task_ids_sha256": canonical_sha256([s["infill_task_id"] for s in openai_sl_splits]),
        "ncm_registry_sha256": reg_sha,
        "reference_qwen32b": {
            "source_completions_sha256": compute_file_sha256(args.q32_raw_middle_jsonl),
            "ast_valid_pct": g_q32["ast_valid_pct"],
            "single_line_pct": g_q32["single_line_pct"],
            "passed": g_q32["passed"],
            "pass_pct": g_q32["pass_pct"],
            "single_line_passed": g_q32["single_line_passed"],
            "single_line_pass_pct": g_q32["single_line_pass_pct"],
            "per_case": g_q32["per_case"],
        },
        "ncm_unconstrained": {
            "single": {
                "ast_valid_pct": g_s_raw["ast_valid_pct"],
                "single_line_pct": g_s_raw["single_line_pct"],
                "passed": g_s_raw["passed"],
                "pass_pct": g_s_raw["pass_pct"],
                "single_line_passed": g_s_raw["single_line_passed"],
                "single_line_pass_pct": g_s_raw["single_line_pass_pct"],
                "latency": summarize_latency_distribution(ncm_s_lats),
                "exported_completions": m_s_raw,
                "per_case": g_s_raw["per_case"],
            },
            "verifier_public": {
                "ast_valid_pct": g_v_raw["ast_valid_pct"],
                "single_line_pct": g_v_raw["single_line_pct"],
                "passed": g_v_raw["passed"],
                "pass_pct": g_v_raw["pass_pct"],
                "single_line_passed": g_v_raw["single_line_passed"],
                "single_line_pass_pct": g_v_raw["single_line_pass_pct"],
                "latency": summarize_latency_distribution(ncm_v_lats),
                "exported_completions": m_v_raw,
                "per_case": g_v_raw["per_case"],
            },
        },
        "ncm_single_line_constrained": {
            "single": {
                "ast_valid_pct": g_s_1l["ast_valid_pct"],
                "single_line_pct": g_s_1l["single_line_pct"],
                "passed": g_s_1l["passed"],
                "pass_pct": g_s_1l["pass_pct"],
                "single_line_passed": g_s_1l["single_line_passed"],
                "single_line_pass_pct": g_s_1l["single_line_pass_pct"],
                "exported_completions": m_s_1l,
                "per_case": g_s_1l["per_case"],
            },
            "verifier_public": {
                "ast_valid_pct": g_v_1l["ast_valid_pct"],
                "single_line_pct": g_v_1l["single_line_pct"],
                "passed": g_v_1l["passed"],
                "pass_pct": g_v_1l["pass_pct"],
                "single_line_passed": g_v_1l["single_line_passed"],
                "single_line_pass_pct": g_v_1l["single_line_pass_pct"],
                "exported_completions": m_v_1l,
                "per_case": g_v_1l["per_case"],
            },
        },
        "in_flight_telemetry": inf_tel,
    }
    (args.out_dir / "v8_comparable_openai_singleline50_json_pipe_bwrap_live.json").write_text(
        json.dumps(infill_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n=== V8_COMPLETE_SUMMARY ===", flush=True)
    print(json.dumps({
        "qwen35_4b_slope_ok": slope_report["slope_ok"],
        "qwen35_4b_peak_vram_gib": rec_rep["in_flight_telemetry"]["in_flight_peak_vram_gib"],
        "qwen35_4b_recovery_summary": {
            k: rec_rep["summary"][k]
            for k in ("schema_adherence_pct", "routing_accuracy_pct", "turn1_hidden_pass_pct", "recovery_hidden_pass_pct", "regression_tests_proposed_count", "regression_tests_accepted_count", "regression_tests_dispatched_count")
        },
        "qwen35_4b_gates": rec_rep["gates"],
        "openai_singleline50_json_pipe": {
            "qwen32b_pass_pct": g_q32["pass_pct"],
            "qwen32b_1line_pass_pct": g_q32["single_line_pass_pct"],
            "ncm_unconstrained_single_pct": g_s_raw["pass_pct"],
            "ncm_unconstrained_verifier_pct": g_v_raw["pass_pct"],
            "ncm_1line_constrained_single_pct": g_s_1l["pass_pct"],
            "ncm_1line_constrained_verifier_pct": g_v_1l["pass_pct"],
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
