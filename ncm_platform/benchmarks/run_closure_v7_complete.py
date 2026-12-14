"""Sol v6/v7 Closure Runner (Committed in Git for Full Provenance):
  Part A: Live v7 Recovery Retest (`Falcon-H1R-7B` on `MTH-01..25`) with END-TO-END `bwrap --clearenv`
          containment (`NCM_BWRAP_VERIFY=1` inside NCM candidate selection + `bwrap` hidden grading)
          and verified per-turn proposed/accepted/dispatched regression-test counters.
  Part B: Published OpenAI `HumanEval-SingleLineInfilling` Protocol (`n=50` cohort) exporting raw
          middle-only completions keyed by original OpenAI infill IDs (`SingleLineInfilling/HumanEval/...`)
          and graded inside `bwrap --clearenv` via `grade_openai_infilling_sandboxed_bwrap` (post inline-join fix).
  Part C: Single-Session Matched `ctx=8192` / `q8_0` KV Full-Stack Footprint & Quality Check (`HumanEval+` n=50):
          `Qwen3.5-4B` (hybrid Gated DeltaNet 4B, `ctx=8192`, `q8_0` KV, `--reasoning-budget 0`) + 27-Expert NCM
          vs `Qwen2.5-Coder-32B-Instruct` (`ctx=8192`, `q8_0` KV), targeting strictly `<= 50%` VRAM ratio
          under identical cache precision and graded inside `bwrap --clearenv`.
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

from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash  # noqa: E402
from benchmarks.evalplus_isolated_grader import (  # noqa: E402
    compute_file_sha256,
    export_evalplus_samples_jsonl,
)
from benchmarks.run_closure_v5_footprint_and_infill import (  # noqa: E402
    _call_ncm_infill,
    _extract_infill_middle,
)
from benchmarks.run_closure_v6_infill_and_matched_footprint import (  # noqa: E402
    _load_openai_singleline_cohort,
)
from benchmarks.run_step1_evalplus_matched import (  # noqa: E402
    _call_chat_completion,
    _call_ncm_generate,
    _extract_json_object,
    _extract_python_code,
    canonical_sha256,
    compute_paired_breakdown,
    extract_public_doctest_asserts,
    resolve_authoritative_specialist,
    summarize_latency_distribution,
)
from benchmarks.telemetry_poller import InFlightTelemetryPoller, sample_gpu_vram, sample_host_ram  # noqa: E402
from benchmarks.wsl_sandboxed_evalplus import (  # noqa: E402
    grade_openai_infilling_sandboxed_bwrap,
    grade_samples_sandboxed_bwrap,
)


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v7 Complete Closure Suite.")
    parser.add_argument("--out-dir", type=Path, required=True)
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

    falcon_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Falcon-H1R-7B-GGUF")
    q35_4b_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")
    q32_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen2.5-Coder-32B-Instruct-128K-GGUF")

    falcon_sha = compute_file_sha256(falcon_gguf)
    q35_4b_sha = compute_file_sha256(q35_4b_gguf)
    q32_sha = compute_file_sha256(q32_gguf)

    he_all = get_human_eval_plus()
    dhash = get_human_eval_plus_hash()
    he50_ids = sorted(he_all.keys(), key=lambda x: int(x.split("/")[1]))[: args.limit]
    he50_tasks = [he_all[tid] for tid in he50_ids]
    openai_sl_splits, openai_sl_sha = _load_openai_singleline_cohort(limit=args.limit)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_proc = None
    llama_proc = None
    ncm_log = open(args.out_dir / "v7_ncm_bwrap.log", "w", encoding="utf-8")
    try:
        # Start NCM with --app-dir <main> AND NCM_BWRAP_VERIFY=1 (OS-contained candidate selection!)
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

        # --- PART A: Live v7 Recovery Retest with End-to-End bwrap --clearenv Containment ---
        print("\n=== PART A: Falcon-H1R-7B End-to-End bwrap Recovery Retest (MTH-01..25) ===", flush=True)
        falcon_log = open(args.out_dir / "v7_falcon_recovery.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(falcon_gguf),
                    "--alias", "Falcon-H1R-7B",
                    "--host", "127.0.0.1", "--port", "19932",
                    "--ctx-size", "40960",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                    "--jinja", "--log-colors", "off",
                ],
                stdout=falcon_log, stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            rec_out = args.out_dir / "v7_falcon_e2e_bwrap_recovery_holdout_live.json"
            scfg_json = json.dumps({
                "gguf_file": falcon_gguf.name,
                "gguf_sha256": falcon_sha,
                "ctx_size": 40960,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "max_tokens": 4096,
                "ncm_candidate_selection_containment": "bwrap_unshare_all_clearenv (NCM_BWRAP_VERIFY=1)",
                "hidden_grading_containment": "bwrap_unshare_all_clearenv",
                "registry_sha256": reg_sha,
                "runner_sha256": runner_sha,
            })
            rec_env = os.environ.copy()
            rec_env["PYTHONPATH"] = str(ROOT_DIR)
            rec_env["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run(
                [
                    str(venv_py), "-B",
                    str(BENCH_DIR / "run_step2_multiturn_recovery.py"),
                    "--live-url", "http://127.0.0.1:19932",
                    "--model", "Falcon-H1R-7B",
                    "--ncm-url", "http://127.0.0.1:18765",
                    "--max-tokens", "4096",
                    "--timeout", "240",
                    "--suite", "holdout_v5",
                    "--contract-mode", "authoritative_specialist_immutable_signature",
                    "--matched-context-slope-ok",
                    "--bwrap-verifier",
                    "--registry-path", str(registry_27),
                    "--serving-config-json", scfg_json,
                    "--out", str(rec_out),
                ],
                env=rec_env,
                stdout=subprocess.DEVNULL,
                check=False,
            )
            rec_rep = json.loads(rec_out.read_text(encoding="utf-8"))
            print("PART A DONE:", json.dumps({
                "summary": rec_rep["summary"],
                "gates": rec_rep["gates"],
                "peak_vram_gib": rec_rep["in_flight_telemetry"]["in_flight_peak_vram_gib"],
            }, indent=2), flush=True)
        finally:
            _kill_tree(llama_proc)
            llama_proc = None
            falcon_log.close()
            time.sleep(3.0)

        # --- PART B1: Published OpenAI SingleLineInfilling (Raw Middle-Only Exports, NCM) ---
        print("\n=== PART B1: Published OpenAI SingleLineInfilling (n=50) — 27-Expert NCM ===", flush=True)
        oai_s_raw, oai_v_raw = [], []
        oai_s_lats, oai_v_lats = [], []
        with InFlightTelemetryPoller(interval_s=0.25) as poller_oai_ncm:
            for sp in openai_sl_splits:
                pub_tests = extract_public_doctest_asserts(sp["prompt"], sp["entry_point"])
                r1 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=[], num_candidates=1, temperature=0.0, timeout_s=90.0)
                oai_s_lats.append(float(r1.get("_wall_s", 0.0)))
                oai_s_raw.append({"task_id": sp["infill_task_id"], "completion": _extract_raw_middle(str(r1.get("code", "")), sp["prefix_code"], sp["suffix_code"])})

                r4 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                oai_v_lats.append(float(r4.get("_wall_s", 0.0)))
                oai_v_raw.append({"task_id": sp["infill_task_id"], "completion": _extract_raw_middle(str(r4.get("code", "")), sp["prefix_code"], sp["suffix_code"])})
        oai_ncm_tel = poller_oai_ncm.summary()

        # --- PART C1: Single-Session Matched q8_0 KV Full-Stack (<50% VRAM): Qwen3.5-4B + 27-Expert NCM ---
        print("\n=== PART C1: Matched Session Arm 1 — Qwen3.5-4B (ctx=8192, q8_0 KV, --reasoning-budget 0) + NCM ===", flush=True)
        q35_log = open(args.out_dir / "v7_qwen35_4b_ctx8192_q8.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(q35_4b_gguf),
                    "--alias", "Qwen3.5-4B",
                    "--host", "127.0.0.1", "--port", "19932",
                    "--ctx-size", "8192",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                    "--reasoning-budget", "0",
                    "--jinja", "--log-colors", "off",
                ],
                stdout=q35_log, stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            print(f"QWEN3.5-4B READY (ctx=8192, q8_0): vram={sample_gpu_vram()}", flush=True)

            allowed_experts = ("core", "algo_competitive", "data", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch")
            sys_prompt = (
                "You are an NCM Architect controller. Respond with ONLY a single strict JSON object:\n"
                '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
                '"arguments": {"guidance": "<concise 1-sentence implementation hint under 40 words>"}}\n'
                f"Allowed specialists: {list(allowed_experts)}. "
                "Do NOT rewrite the function signature or imports. Do NOT emit prose outside JSON."
            )
            fs_samples, ctrl_lats, ncm_lats, e2e_lats = [], [], [], []
            dispatched = undispatched = fails = tos = 0
            with InFlightTelemetryPoller(interval_s=0.25) as poller_fs:
                for task in he50_tasks:
                    tid = task["task_id"]
                    prompt = task["prompt"]
                    pub_tests = extract_public_doctest_asserts(prompt, task["entry_point"])
                    t0 = time.perf_counter()
                    raw_txt = ""
                    try:
                        cres = _call_chat_completion(
                            base_url="http://127.0.0.1:19932",
                            model="Qwen3.5-4B",
                            messages=[
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": f"TASK_ID: {tid}\nPROMPT:\n```python\n{prompt}\n```\nRespond with strict JSON only."},
                            ],
                            max_tokens=512,
                            temperature=0.0,
                            timeout_s=120.0,
                        )
                        c_lat = float(cres["elapsed_s"])
                        raw_txt = cres["full_text"]
                    except Exception as exc:
                        c_lat = time.perf_counter() - t0
                        fails += 1
                        if "timeout" in str(exc).lower():
                            tos += 1
                    ctrl_lats.append(c_lat)

                    parsed = _extract_json_object(raw_txt)
                    ok_exp, routed, _ = resolve_authoritative_specialist(parsed, allowed_experts)
                    schema_ok = isinstance(parsed, dict) and parsed.get("tool") == "ncm_generate_function" and isinstance(parsed.get("arguments"), dict)
                    cand_code = ""
                    n_lat = 0.0
                    if schema_ok and ok_exp and routed:
                        dispatched += 1
                        guidance = str(parsed["arguments"].get("guidance") or "").strip().replace("\n", " ")[:200]
                        hdr = f"{prompt.rstrip()}\n    # Guidance: {guidance}\n" if guidance else prompt
                        tn0 = time.perf_counter()
                        rncm = _call_ncm_generate("http://127.0.0.1:18765", expert=routed, header=hdr, unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                        n_lat = float(rncm.get("_wall_s", time.perf_counter() - tn0))
                        cand_code = str(rncm.get("code", ""))
                        ncm_lats.append(n_lat)
                    else:
                        undispatched += 1
                    e2e_lats.append(c_lat + n_lat)
                    fs_samples.append({"task_id": tid, "solution": cand_code})
            fs_telemetry = poller_fs.summary()
        finally:
            _kill_tree(llama_proc)
            llama_proc = None
            q35_log.close()
            time.sleep(3.0)
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(3.0)
        print(f"GPU_BETWEEN_SESSIONS: {sample_gpu_vram()}", flush=True)

    # --- PART B2 + C2: Qwen2.5-Coder-32B (ctx=8192, q8_0 KV) in the EXACT SAME SESSION ---
    print("\n=== PART B2 + C2: Qwen2.5-Coder-32B (ctx=8192, q8_0 KV) — OpenAI SingleLine50 + Matched HE50 ===", flush=True)
    oai_q32_raw, oai_q32_lats = [], []
    he50_q32_samples, he50_q32_lats = [], []
    q32_log = open(args.out_dir / "v7_q32_matched.log", "w", encoding="utf-8")
    try:
        llama_proc = subprocess.Popen(
            [
                str(args.llama_exe), "serve",
                "-m", str(q32_gguf),
                "--alias", "Qwen2.5-Coder-32B-Instruct-128K:Q4_K_M",
                "--host", "127.0.0.1", "--port", "19932",
                "--ctx-size", "8192",
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                "--jinja", "--log-colors", "off",
            ],
            stdout=q32_log, stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)

        with InFlightTelemetryPoller(interval_s=0.25) as poller_oai_q32:
            for sp in openai_sl_splits:
                res = _call_chat_completion(
                    base_url="http://127.0.0.1:19932",
                    model="Qwen2.5-Coder-32B-Instruct-128K:Q4_K_M",
                    messages=[{
                        "role": "user",
                        "content": (
                            "Fill in the single missing Python line between PREFIX and SUFFIX. "
                            "Return ONLY the missing line (with proper indentation) inside a ```python``` block; "
                            "do NOT repeat PREFIX or SUFFIX.\n\n"
                            f"PREFIX:\n```python\n{sp['prefix_code']}```\n\n"
                            f"SUFFIX:\n```python\n{sp['suffix_code']}```"
                        ),
                    }],
                    max_tokens=128,
                    temperature=0.0,
                    timeout_s=180.0,
                )
                oai_q32_lats.append(float(res["elapsed_s"]))
                oai_q32_raw.append({"task_id": sp["infill_task_id"], "completion": _extract_infill_middle(res["full_text"])})
        oai_q32_tel = poller_oai_q32.summary()

        with InFlightTelemetryPoller(interval_s=0.25) as poller_he50_q32:
            for task in he50_tasks:
                prompt = task["prompt"]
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
                he50_q32_lats.append(float(res["elapsed_s"]))
                he50_q32_samples.append({"task_id": task["task_id"], "solution": _extract_python_code(res["full_text"], prompt)})
        he50_q32_tel = poller_he50_q32.summary()
    finally:
        _kill_tree(llama_proc)
        q32_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    # --- EXPORT & GRADE INSIDE HARDENED `bwrap --clearenv` ---
    p_oai_q32 = samples_dir / "v7_openai_singleline50_raw_middle_qwen32b.jsonl"
    p_oai_s = samples_dir / "v7_openai_singleline50_raw_middle_ncm_single.jsonl"
    p_oai_v = samples_dir / "v7_openai_singleline50_raw_middle_ncm_verifier_public.jsonl"
    p_fs = samples_dir / "v7_matched_q8_fullstack_qwen35_4b_he50.jsonl"
    p_ref = samples_dir / "v7_matched_q8_qwen32b_he50.jsonl"

    m_oai_q32 = _export_raw_middle_jsonl(p_oai_q32, oai_q32_raw)
    m_oai_s = _export_raw_middle_jsonl(p_oai_s, oai_s_raw)
    m_oai_v = _export_raw_middle_jsonl(p_oai_v, oai_v_raw)
    m_fs = export_evalplus_samples_jsonl(p_fs, fs_samples)
    m_ref = export_evalplus_samples_jsonl(p_ref, he50_q32_samples)

    wsl_problems_gz = "/home/jmc53/.cache/humaneval_infilling/HumanEval-SingleLineInfilling.jsonl.gz"
    print("Grading OpenAI SingleLine50 under PUBLISHED OpenAI protocol inside bwrap --clearenv...", flush=True)
    g_oai_q32 = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_oai_q32)
    g_oai_s = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_oai_s)
    g_oai_v = grade_openai_infilling_sandboxed_bwrap(problems_wsl_gz=wsl_problems_gz, completions_jsonl=p_oai_v)

    print("Grading Matched q8_0 Full-Stack HE50 inside bwrap --clearenv...", flush=True)
    g_fs = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_fs)
    g_ref = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_ref)

    oai_report = {
        "schema_version": 5,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "published_openai_humaneval_single_line_infilling_n50",
        "source_dataset_file": "HumanEval-SingleLineInfilling.jsonl.gz",
        "source_dataset_sha256": openai_sl_sha,
        "evaluator": g_oai_q32["evaluator"],
        "protocol": g_oai_q32["protocol"],
        "containment": g_oai_q32["containment"],
        "runner_sha256": runner_sha,
        "task_count": len(openai_sl_splits),
        "infill_task_ids_sha256": canonical_sha256([s["infill_task_id"] for s in openai_sl_splits]),
        "provenance": {
            "reference_gguf": q32_gguf.name,
            "reference_gguf_sha256": q32_sha,
            "ncm_registry_sha256": reg_sha,
        },
        "reference_arm": {
            "ast_valid_pct": g_oai_q32["ast_valid_pct"],
            "passed": g_oai_q32["passed"],
            "pass_pct": g_oai_q32["pass_pct"],
            "timeout_count": g_oai_q32["timeout_count"],
            "request_to_candidate_latency": summarize_latency_distribution(oai_q32_lats),
            "in_flight_telemetry": oai_q32_tel,
            "exported_completions": m_oai_q32,
            "per_case": g_oai_q32["per_case"],
        },
        "ncm_arm": {
            "single_attempt": {
                "ast_valid_pct": g_oai_s["ast_valid_pct"],
                "passed": g_oai_s["passed"],
                "pass_pct": g_oai_s["pass_pct"],
                "timeout_count": g_oai_s["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(oai_s_lats),
                "exported_completions": m_oai_s,
                "per_case": g_oai_s["per_case"],
            },
            "verifier_assisted_public_doctests": {
                "ast_valid_pct": g_oai_v["ast_valid_pct"],
                "passed": g_oai_v["passed"],
                "pass_pct": g_oai_v["pass_pct"],
                "timeout_count": g_oai_v["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(oai_v_lats),
                "exported_completions": m_oai_v,
                "per_case": g_oai_v["per_case"],
            },
            "in_flight_telemetry": oai_ncm_tel,
        },
    }
    (args.out_dir / "v7_published_openai_singleline50_bwrap_live.json").write_text(
        json.dumps(oai_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fs_peak = fs_telemetry["in_flight_peak_vram_gib"]
    ref_peak = he50_q32_tel["in_flight_peak_vram_gib"]
    matched_ratio = round(fs_peak / ref_peak, 4) if (fs_peak and ref_peak) else None
    matched_report = {
        "schema_version": 5,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "single_session_matched_q8_fullstack_qwen35_4b_vs_qwen32b_he50",
        "evaluator": g_fs["evaluator"],
        "containment": g_fs["containment"],
        "dataset_hash": dhash,
        "runner_sha256": runner_sha,
        "task_count": len(he50_tasks),
        "task_ids_sha256": canonical_sha256(he50_ids),
        "provenance": {
            "controller_gguf": q35_4b_gguf.name,
            "controller_gguf_sha256": q35_4b_sha,
            "controller_ctx_size": 8192,
            "controller_kv_cache": "q8_0",
            "controller_reasoning_budget": 0,
            "reference_gguf": q32_gguf.name,
            "reference_gguf_sha256": q32_sha,
            "reference_ctx_size": 8192,
            "reference_kv_cache": "q8_0",
            "ncm_registry_sha256": reg_sha,
        },
        "matched_vram_ratio_fullstack_vs_ref": matched_ratio,
        "passes_le_50_pct_vram_target": bool(matched_ratio is not None and matched_ratio <= 0.50),
        "fullstack_arm": {
            "controller_model": "Qwen3.5-4B",
            "dispatched_count": dispatched,
            "undispatched_count": undispatched,
            "failure_count": fails,
            "timeout_count": tos + g_fs["timeout_count"],
            "base_passed": g_fs["base_passed"],
            "base_pass_pct": g_fs["base_pass_pct"],
            "plus_passed": g_fs["plus_passed"],
            "plus_pass_pct": g_fs["plus_pass_pct"],
            "controller_latency": summarize_latency_distribution(ctrl_lats),
            "ncm_latency_dispatched_only": summarize_latency_distribution(ncm_lats),
            "e2e_request_to_candidate_latency": summarize_latency_distribution(e2e_lats),
            "in_flight_telemetry": fs_telemetry,
            "exported_samples": m_fs,
            "per_case": g_fs["per_case"],
        },
        "reference_arm": {
            "base_passed": g_ref["base_passed"],
            "base_pass_pct": g_ref["base_pass_pct"],
            "plus_passed": g_ref["plus_passed"],
            "plus_pass_pct": g_ref["plus_pass_pct"],
            "timeout_count": g_ref["timeout_count"],
            "request_to_candidate_latency": summarize_latency_distribution(he50_q32_lats),
            "in_flight_telemetry": he50_q32_tel,
            "exported_samples": m_ref,
            "per_case": g_ref["per_case"],
        },
        "paired_plus_fullstack_vs_ref": compute_paired_breakdown(g_ref["per_case"], g_fs["per_case"], "plus_ok"),
    }
    (args.out_dir / "v7_matched_q8_fullstack_qwen35_4b_vs_qwen32b_he50_bwrap_live.json").write_text(
        json.dumps(matched_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n=== V7_COMPLETE_SUMMARY ===", flush=True)
    print(json.dumps({
        "part_a_e2e_bwrap_recovery": {
            "schema_pct": rec_rep["summary"]["schema_adherence_pct"],
            "t1_pct": rec_rep["summary"]["turn1_hidden_pass_pct"],
            "rec_pct": rec_rep["summary"]["recovery_hidden_pass_pct"],
            "reg_proposed": rec_rep["summary"]["regression_tests_proposed_count"],
            "reg_accepted": rec_rep["summary"]["regression_tests_accepted_count"],
            "reg_dispatched": rec_rep["summary"]["regression_tests_dispatched_count"],
            "stop_gate_0_passed": rec_rep["gates"]["stop_gate_0_passed"],
        },
        "part_b_published_openai_singleline50": {
            "ref_pass_pct": g_oai_q32["pass_pct"],
            "ncm_single_pass_pct": g_oai_s["pass_pct"],
            "ncm_verifier_pass_pct": g_oai_v["pass_pct"],
        },
        "part_c_matched_q8_fullstack_he50": {
            "fullstack_vram_gib": fs_peak,
            "ref_vram_gib": ref_peak,
            "matched_vram_ratio": matched_ratio,
            "passes_le_50_pct": matched_report["passes_le_50_pct_vram_target"],
            "fullstack_plus_pct": g_fs["plus_pass_pct"],
            "ref_plus_pct": g_ref["plus_pass_pct"],
            "dispatched": dispatched,
            "e2e_warm_p50_s": matched_report["fullstack_arm"]["e2e_request_to_candidate_latency"]["warm_p50_s"],
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
