"""Sol v9 Single-Controller Qualification Closure Runner (Committed in Git for Full Provenance):
Qualifies `Qwen3.5-4B-Q4_K_M` at the winning reasoning budget (`--reasoning-budget 1024`, `max_tokens=1536`,
`q8_0` KV cache, end-to-end `bwrap --clearenv` containment) across ALL THREE remaining single-controller gates:

  Part 1: Single-session cache-precision-matched (`ctx=8192`, `q8_0` KV) full-stack footprint check:
          `Qwen3.5-4B` (`--reasoning-budget 1024`, `max_tokens=1536`) + 27-Expert NCM (`NCM_BWRAP_VERIFY=1`)
          vs. `Qwen2.5-Coder-32B-Instruct` on `HumanEval+` (`n=50`), graded inside `bwrap --clearenv`.
  Part 2: Live integrated `4K / 8K / 16K / 32K / 64K` tokenizer-calibrated context slope (`ctx=73728`, `q8_0` KV,
          `--reasoning-budget 1024`) co-resident with 27-Expert NCM.
  Part 3: Live end-to-end `bwrap --clearenv` recovery confirmation on the brand-new frozen independent holdout
          suite `holdout_v9` (`MTH9-01..25`, 25 unseen prompts + 10 recovery turns) at `max_tokens=1536`.

Must be run with `.venv-bench\\Scripts\\python.exe` (which has `evalplus==0.3.1` installed).
"""

from __future__ import annotations

import argparse
import json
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

from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash  # noqa: E402

from benchmarks.evalplus_isolated_grader import (  # noqa: E402
    compute_file_sha256,
    export_evalplus_samples_jsonl,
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
from benchmarks.wsl_sandboxed_evalplus import grade_samples_sandboxed_bwrap  # noqa: E402


def _no_proxy_opener() -> urllib.request.OpenerDirector:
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


def _wait_http(url: str, timeout_s: float = 180.0) -> dict:
    opener = _no_proxy_opener()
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


def _tokenize_count(base_url: str, text: str, timeout_s: float = 30.0) -> int:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _no_proxy_opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    return len(body.get("tokens") or [])


def _build_calibrated_prompt(base_url: str, target_tokens: int) -> tuple[str, int]:
    """Binary-search a deterministic filler prompt calibrated to `target_tokens` via live `/tokenize`."""
    header = "Analyze the following repository module index and respond with the single token OK.\n\n"
    unit = "module_entry_idx alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu;\n"
    u_toks = max(1, _tokenize_count(base_url, unit))
    est = max(1, (target_tokens - 160) // u_toks)
    lo, hi = max(1, int(est * 0.7)), max(2, int(est * 1.4))
    best_text = header + unit * est
    best_n = _tokenize_count(base_url, best_text)
    target_adj = target_tokens - 160
    for _ in range(10):
        mid = (lo + hi) // 2
        cand = header + unit * mid
        n = _tokenize_count(base_url, cand)
        if abs(n - target_adj) < abs(best_n - target_adj):
            best_text, best_n = cand, n
        if n < target_adj:
            lo = mid + 1
        elif n > target_adj:
            hi = mid - 1
        else:
            break
    return best_text, best_n


def measure_calibrated_context_slope(
    base_url: str,
    model_name: str,
    buckets: Sequence[int] = (4096, 8192, 16384, 32768, 65536),
) -> Dict[str, Any]:
    points: Dict[str, Any] = {}
    all_ok = True
    for b in buckets:
        prompt_text, cal_est = _build_calibrated_prompt(base_url, int(b))
        t0 = time.perf_counter()
        err: Optional[str] = None
        acc_toks: Optional[int] = None
        with InFlightTelemetryPoller(interval_s=0.25) as poller:
            try:
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/v1/chat/completions",
                    data=json.dumps({
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "stream": False,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _no_proxy_opener().open(req, timeout=240.0) as resp:  # noqa: S310
                    body = json.loads(resp.read().decode("utf-8"))
                acc_toks = int((body.get("usage") or {}).get("prompt_tokens") or 0)
            except Exception as exc:
                err = str(exc)[:200]
        lat_s = round(time.perf_counter() - t0, 4)
        tel = poller.summary()
        peak_vram = tel.get("in_flight_peak_vram_gib")
        peak_pct = tel.get("in_flight_peak_vram_pct")
        ok = bool(err is None and acc_toks is not None and acc_toks >= int(b * 0.90) and peak_pct is not None and peak_pct <= 85.0)
        if not ok:
            all_ok = False
        points[str(b)] = {
            "ok": ok,
            "error": err,
            "calibrated_est_tokens": cal_est,
            "accepted_prompt_tokens": acc_toks,
            "latency_s": lat_s,
            "in_flight_peak_vram_gib": peak_vram,
            "in_flight_peak_vram_pct": peak_pct,
            "in_flight_peak_host_ram_gib": tel.get("in_flight_peak_host_ram_gib"),
            "samples": tel.get("gpu_sample_count"),
        }
    v_first = points[str(buckets[0])]["in_flight_peak_vram_gib"]
    v_last = points[str(buckets[-1])]["in_flight_peak_vram_gib"]
    v_32k = points.get("32768", {}).get("in_flight_peak_vram_gib")
    return {
        "buckets": list(buckets),
        "points": points,
        "delta_first_to_last_gib": round(v_last - v_first, 4) if (v_first is not None and v_last is not None) else None,
        "delta_4k_to_32k_gib": round(v_32k - v_first, 4) if (v_first is not None and v_32k is not None) else None,
        "all_buckets_accepted_and_le_85pct": all_ok,
        "slope_ok": all_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v9 Qwen3.5-4B (budget=1024) Full Single-Controller Qualification.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reasoning-budget", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=1536)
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
    q32_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen2.5-Coder-32B-Instruct-128K-GGUF")
    q35_4b_sha = compute_file_sha256(q35_4b_gguf)
    q32_sha = compute_file_sha256(q32_gguf)

    he_all = get_human_eval_plus()
    dhash = get_human_eval_plus_hash()
    he50_ids = sorted(he_all.keys(), key=lambda x: int(x.split("/")[1]))[: args.limit]
    he50_tasks = [he_all[tid] for tid in he50_ids]

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)

    ncm_env = os.environ.copy()
    ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
    ncm_env["NCM_BENCHMARK_MODE"] = "1"
    ncm_env["NCM_BWRAP_VERIFY"] = "1"
    ncm_env["HF_HUB_OFFLINE"] = "1"
    ncm_env["USE_HUB_KERNELS"] = "0"
    ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
    ncm_env["PYTHONPATH"] = str(ROOT_DIR)

    # =========================================================================
    # PART 1A + PART 2/3 (NCM co-resident):
    #   1A: Matched ctx=8192 q8_0 Full-Stack Arm 1 (Qwen3.5-4B budget=1024 + NCM)
    #   2/3: 4K-64K Calibrated Slope (ctx=73728, q8_0, budget=1024) + Independent Holdout v9 (MTH9-01..25)
    # =========================================================================
    ncm_proc = None
    llama_proc = None
    ncm_log = open(args.out_dir / "v9_qual_ncm_bwrap.log", "w", encoding="utf-8")
    try:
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

        # --- PART 1A: Matched ctx=8192 q8_0 Full-Stack Arm 1 (Qwen3.5-4B budget=1024 + NCM) ---
        print(f"\n=== PART 1A: Matched Session Arm 1 — Qwen3.5-4B (ctx=8192, q8_0 KV, budget={args.reasoning_budget}) + NCM ===", flush=True)
        q35_8k_log = open(args.out_dir / "v9_qwen35_4b_b1024_ctx8192.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(q35_4b_gguf),
                    "--alias", "Qwen3.5-4B",
                    "--host", "127.0.0.1", "--port", "19932",
                    "--ctx-size", "8192",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                    "--reasoning-budget", str(args.reasoning_budget),
                    "--jinja", "--log-colors", "off",
                ],
                stdout=q35_8k_log, stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            print(f"QWEN3.5-4B READY (ctx=8192, b={args.reasoning_budget}): vram={sample_gpu_vram()}", flush=True)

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
                            max_tokens=args.max_tokens,
                            temperature=0.0,
                            timeout_s=180.0,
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
            print(f"PART 1A DONE: dispatched={dispatched}/{len(he50_tasks)}, peak_vram={fs_telemetry['in_flight_peak_vram_gib']} GiB", flush=True)
        finally:
            _kill_tree(llama_proc)
            llama_proc = None
            q35_8k_log.close()
            time.sleep(3.0)

        # --- PART 2 & 3: Qwen3.5-4B (ctx=73728, q8_0, budget=1024) 4K-64K Slope + Independent Holdout v9 ---
        print(f"\n=== PART 2 & 3: Qwen3.5-4B (ctx=73728, q8_0, budget={args.reasoning_budget}) 4K-64K Slope + Holdout v9 ===", flush=True)
        q35_72k_log = open(args.out_dir / "v9_qwen35_4b_b1024_ctx73728.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(q35_4b_gguf),
                    "--alias", "Qwen3.5-4B",
                    "--host", "127.0.0.1", "--port", "19932",
                    "--ctx-size", "73728",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                    "--reasoning-budget", str(args.reasoning_budget),
                    "--jinja", "--log-colors", "off",
                ],
                stdout=q35_72k_log, stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            print(f"QWEN3.5-4B READY (ctx=73728, b={args.reasoning_budget}): vram={sample_gpu_vram()}", flush=True)

            slope_report = measure_calibrated_context_slope(
                "http://127.0.0.1:19932", "Qwen3.5-4B", buckets=(4096, 8192, 16384, 32768, 65536)
            )
            print(f"QWEN3.5-4B 4K-64K SLOPE (b={args.reasoning_budget}): {json.dumps(slope_report)}", flush=True)

            holdout_out = args.out_dir / "v9_qwen35_4b_b1024_72k_slope_and_holdout_v9_e2e_bwrap_live.json"
            scfg = {
                "model_gguf": q35_4b_gguf.name,
                "model_sha256": q35_4b_sha,
                "ncm_registry_sha256": reg_sha,
                "ctx_size": 73728,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "reasoning_budget": args.reasoning_budget,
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
                "--suite", "holdout_v9",
                "--contract-mode", "authoritative_specialist_immutable_signature",
                "--bwrap-verifier",
                "--serving-config-json", json.dumps(scfg),
                "--registry-path", str(registry_27),
                "--out", str(holdout_out),
            ]
            if slope_report["slope_ok"]:
                rec_cmd.append("--matched-context-slope-ok")
            subprocess.run(rec_cmd, cwd=str(ROOT_DIR), env=ncm_env, capture_output=True, text=True, check=False)
            holdout_rep = json.loads(holdout_out.read_text(encoding="utf-8"))
            holdout_rep["matched_context_slope"] = slope_report
            holdout_rep["runner_sha256"] = runner_sha
            holdout_out.write_text(json.dumps(holdout_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"PART 2 & 3 DONE: gates={holdout_rep['gates']}, summary={json.dumps(holdout_rep['summary'], indent=2)}", flush=True)
        finally:
            _kill_tree(llama_proc)
            llama_proc = None
            q35_72k_log.close()
            time.sleep(3.0)
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(3.0)
        print(f"GPU_BETWEEN_ARMS: {sample_gpu_vram()}", flush=True)

    # =========================================================================
    # PART 1B: Single-Session Matched Arm 2 — Qwen2.5-Coder-32B (ctx=8192, q8_0 KV)
    # =========================================================================
    print("\n=== PART 1B: Matched Session Arm 2 — Qwen2.5-Coder-32B (ctx=8192, q8_0 KV) ===", flush=True)
    he50_q32_samples, he50_q32_lats = [], []
    q32_log = open(args.out_dir / "v9_q32_matched.log", "w", encoding="utf-8")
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
        with InFlightTelemetryPoller(interval_s=0.25) as poller_q32:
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
        he50_q32_tel = poller_q32.summary()
    finally:
        _kill_tree(llama_proc)
        q32_log.close()
        time.sleep(3.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    # --- Export & Grade Matched HE50 inside bwrap --clearenv ---
    p_fs = samples_dir / "v9_matched_q8_fullstack_qwen35_4b_b1024_he50.jsonl"
    p_ref = samples_dir / "v9_matched_q8_qwen32b_he50.jsonl"
    m_fs = export_evalplus_samples_jsonl(p_fs, fs_samples)
    m_ref = export_evalplus_samples_jsonl(p_ref, he50_q32_samples)

    print("Grading Matched q8_0 Full-Stack HE50 (b=1024) inside bwrap --clearenv...", flush=True)
    g_fs = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_fs)
    g_ref = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_ref)

    fs_peak = fs_telemetry["in_flight_peak_vram_gib"]
    ref_peak = he50_q32_tel["in_flight_peak_vram_gib"]
    matched_ratio = round(fs_peak / ref_peak, 4) if (fs_peak and ref_peak) else None
    matched_report = {
        "schema_version": 6,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "single_session_matched_q8_fullstack_qwen35_4b_b1024_vs_qwen32b_he50",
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
            "controller_reasoning_budget": args.reasoning_budget,
            "controller_max_tokens": args.max_tokens,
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
    (args.out_dir / "v9_matched_q8_fullstack_qwen35_4b_b1024_vs_qwen32b_he50_bwrap_live.json").write_text(
        json.dumps(matched_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n=== V9_FULL_QUALIFICATION_SUMMARY ===", flush=True)
    print(json.dumps({
        "matched_8k_footprint": {
            "fs_peak_vram_gib": fs_peak,
            "ref_peak_vram_gib": ref_peak,
            "matched_vram_ratio": matched_ratio,
            "passes_le_50_pct_vram_target": matched_report["passes_le_50_pct_vram_target"],
            "fs_dispatched": dispatched,
            "fs_plus_pct": g_fs["plus_pass_pct"],
            "ref_plus_pct": g_ref["plus_pass_pct"],
            "fs_e2e_warm_p50_s": matched_report["fullstack_arm"]["e2e_request_to_candidate_latency"]["warm_p50_s"],
        },
        "slope_64k_ok": slope_report["slope_ok"],
        "slope_4k_to_64k_delta_gib": slope_report["delta_first_to_last_gib"],
        "holdout_v9_gates": holdout_rep["gates"],
        "holdout_v9_summary": {
            "schema_adherence_pct": holdout_rep["summary"]["schema_adherence_pct"],
            "recovery_schema_ok_pct": holdout_rep["summary"]["recovery_schema_ok_pct"],
            "routing_accuracy_pct": holdout_rep["summary"]["routing_accuracy_pct"],
            "turn1_hidden_pass_pct": holdout_rep["summary"]["turn1_hidden_pass_pct"],
            "recovery_hidden_pass_pct": holdout_rep["summary"]["recovery_hidden_pass_pct"],
            "regression_tests_proposed": holdout_rep["summary"]["regression_tests_proposed_count"],
            "regression_tests_accepted": holdout_rep["summary"]["regression_tests_accepted_count"],
            "regression_tests_dispatched": holdout_rep["summary"]["regression_tests_dispatched_count"],
            "finish_reason_counts": holdout_rep["summary"]["finish_reason_counts"],
            "peak_vram_gib": holdout_rep["in_flight_telemetry"]["in_flight_peak_vram_gib"],
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
