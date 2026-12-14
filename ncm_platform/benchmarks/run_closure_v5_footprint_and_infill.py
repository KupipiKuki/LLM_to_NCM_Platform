"""Sol v4/v5 Closure Runner:
  Part A: Matched `ctx=8192` Full-Stack Footprint & Quality Check (`Falcon-H1R-7B` + 27-Expert NCM
          on `HumanEval+` n=50, matching Qwen2.5-Coder-32B's `ctx=8192`, graded in hardened `bwrap` sandbox).
  Part B: Public HumanEval-Derived Multi-Line Infilling Qualification (n=50 official HumanEval+ tasks
          with deterministic middle-block FIM split: `Qwen2.5-Coder-32B` vs 27-Expert NCM `/v1/ncm/infill`
          single-attempt & public-doctest verifier-assisted, graded in hardened `bwrap` sandbox).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
)
from benchmarks.run_step1_evalplus_matched import (  # noqa: E402
    _call_chat_completion,
    _call_ncm_generate,
    _extract_json_object,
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


def build_deterministic_infill_splits(
    all_tasks: Dict[str, Dict[str, Any]],
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Deterministically build middle-block FIM splits from official HumanEval+ tasks with >=3 body lines."""
    ordered_ids = sorted(all_tasks.keys(), key=lambda x: int(x.split("/")[1]))
    splits: List[Dict[str, Any]] = []
    for tid in ordered_ids:
        t = all_tasks[tid]
        body_lines = [ln for ln in t["canonical_solution"].splitlines(keepends=True) if ln.strip()]
        raw_lines = t["canonical_solution"].splitlines(keepends=True)
        if len(body_lines) < 3 or len(raw_lines) < 3:
            continue
        n = len(raw_lines)
        start = max(1, n // 3)
        end = max(start + 1, min(n - 1, (2 * n) // 3))
        prefix_code = t["prompt"] + "".join(raw_lines[:start])
        middle_gold = "".join(raw_lines[start:end])
        suffix_code = "".join(raw_lines[end:])
        if not middle_gold.strip() or not suffix_code.strip():
            continue
        splits.append({
            "task_id": tid,
            "entry_point": t["entry_point"],
            "prompt": t["prompt"],
            "prefix_code": prefix_code,
            "middle_gold": middle_gold,
            "suffix_code": suffix_code,
        })
        if len(splits) >= limit:
            break
    return splits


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


def _extract_infill_middle(raw_text: str) -> str:
    txt = re.sub(r"<think>[\s\S]*?</think>", "", (raw_text or ""))
    m = re.search(r"```(?:python)?\n([\s\S]*?)```", txt)
    if m:
        return m.group(1)
    return txt.strip("\r\n") + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v5 Matched ctx=8192 Full-Stack Footprint + Public Infill Qualification.")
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
    q32_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen2.5-Coder-32B-Instruct-128K-GGUF")
    falcon_sha = compute_file_sha256(falcon_gguf)
    q32_sha = compute_file_sha256(q32_gguf)

    he_all = get_human_eval_plus()
    dhash = get_human_eval_plus_hash()
    he50_ids = sorted(he_all.keys(), key=lambda x: int(x.split("/")[1]))[: args.limit]
    he50_tasks = [he_all[tid] for tid in he50_ids]
    infill_splits = build_deterministic_infill_splits(he_all, limit=args.limit)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_proc = None
    llama_proc = None
    ncm_log = open(args.out_dir / "v5_ncm.log", "w", encoding="utf-8")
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
        print(f"NCM_READY: vram={sample_gpu_vram()}", flush=True)

        # --- PART A: Matched ctx=8192 Full-Stack Falcon-H1R-7B + 27-Expert NCM (HumanEval+ n=50) ---
        falcon_log = open(args.out_dir / "v5_falcon_ctx8192.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(falcon_gguf),
                    "--alias", "Falcon-H1R-7B",
                    "--host", "127.0.0.1",
                    "--port", "19932",
                    "--ctx-size", "8192",
                    "--cache-type-k", "q8_0",
                    "--cache-type-v", "q8_0",
                    "--jinja",
                    "--log-colors", "off",
                ],
                stdout=falcon_log,
                stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            print(f"PART A READY (Falcon ctx=8192 + NCM): vram={sample_gpu_vram()}", flush=True)

            allowed_experts = ("core", "algo_competitive", "data", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch")
            sys_prompt = (
                "You are an NCM Architect controller. Respond with ONLY a single strict JSON object:\n"
                '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
                '"arguments": {"guidance": "<concise 1-sentence implementation hint under 40 words>"}}\n'
                f"Allowed specialists: {list(allowed_experts)}. "
                "Do NOT rewrite the function signature or imports. Do NOT emit prose outside JSON."
            )
            fs_samples: List[Dict[str, str]] = []
            ctrl_lats: List[float] = []
            ncm_lats: List[float] = []
            e2e_lats: List[float] = []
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
                            model="Falcon-H1R-7B",
                            messages=[
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": f"TASK_ID: {tid}\nPROMPT:\n```python\n{prompt}\n```\nRespond with strict JSON only."},
                            ],
                            max_tokens=4096,
                            temperature=0.0,
                            timeout_s=240.0,
                        )
                        c_lat = float(cres["elapsed_s"])
                        raw_txt = cres["full_text"]
                    except Exception as exc:
                        c_lat = time.perf_counter() - t0
                        fails += 1
                        if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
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
                        try:
                            rncm = _call_ncm_generate("http://127.0.0.1:18765", expert=routed, header=hdr, unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                            n_lat = float(rncm.get("_wall_s", time.perf_counter() - tn0))
                            cand_code = str(rncm.get("code", ""))
                        except Exception as exc:
                            n_lat = time.perf_counter() - tn0
                            fails += 1
                            if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                                tos += 1
                        ncm_lats.append(n_lat)
                    else:
                        undispatched += 1
                    e2e_lats.append(c_lat + n_lat)
                    fs_samples.append({"task_id": tid, "solution": cand_code})
            fs_telemetry = poller_fs.summary()
        finally:
            _kill_tree(llama_proc)
            llama_proc = None
            falcon_log.close()
            time.sleep(3.0)

        fs_samples_path = samples_dir / "v5_fullstack_falcon_ctx8192_he50.jsonl"
        fs_samples_meta = export_evalplus_samples_jsonl(fs_samples_path, fs_samples)
        fs_grade = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=fs_samples_path)
        fs_peak = fs_telemetry["in_flight_peak_vram_gib"]
        fs_report = {
            "schema_version": 3,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "benchmark": "evalplus_humaneval_plus_fullstack_matched_ctx8192",
            "evaluator": fs_grade["evaluator"],
            "containment": fs_grade["containment"],
            "dataset_hash": dhash,
            "runner_sha256": runner_sha,
            "task_count": len(he50_tasks),
            "task_ids_sha256": canonical_sha256(he50_ids),
            "provenance": {
                "controller_gguf": falcon_gguf.name,
                "controller_gguf_sha256": falcon_sha,
                "controller_ctx_size": 8192,
                "controller_kv_cache": "q8_0",
                "controller_max_tokens": 4096,
                "ncm_registry_sha256": reg_sha,
                "llama_cpp_build": "1.1.1-dev (build 13112)",
            },
            "summary": {
                "dispatched_count": dispatched,
                "undispatched_count": undispatched,
                "failure_count": fails,
                "timeout_count": tos + fs_grade["timeout_count"],
                "base_passed": fs_grade["base_passed"],
                "base_pass_pct": fs_grade["base_pass_pct"],
                "plus_passed": fs_grade["plus_passed"],
                "plus_pass_pct": fs_grade["plus_pass_pct"],
                "vram_ratio_vs_qwen32b_he164_14_374gib": round(fs_peak / 14.374, 4) if fs_peak else None,
                "vram_ratio_vs_qwen32b_he50_14_705gib": round(fs_peak / 14.705, 4) if fs_peak else None,
            },
            "controller_latency": summarize_latency_distribution(ctrl_lats),
            "ncm_latency_dispatched_only": summarize_latency_distribution(ncm_lats),
            "e2e_request_to_candidate_latency": summarize_latency_distribution(e2e_lats),
            "official_sandboxed_grading_wall_s": fs_grade["grading_wall_s"],
            "in_flight_telemetry": fs_telemetry,
            "exported_samples": fs_samples_meta,
            "per_case": fs_grade["per_case"],
        }
        (args.out_dir / "v5_fullstack_falcon_ctx8192_he50_bwrap_live.json").write_text(
            json.dumps(fs_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print("PART A DONE:", json.dumps(fs_report["summary"], indent=2), flush=True)

        # --- PART B1: Public HumanEval Infilling (n=50) — 27-Expert NCM `/v1/ncm/infill` ---
        print(f"\nPART B1: 27-Expert NCM `/v1/ncm/infill` on {len(infill_splits)} official HumanEval+ FIM splits", flush=True)
        ncm_inf_s_samples: List[Dict[str, str]] = []
        ncm_inf_v_samples: List[Dict[str, str]] = []
        ncm_inf_s_lats: List[float] = []
        ncm_inf_v_lats: List[float] = []
        with InFlightTelemetryPoller(interval_s=0.25) as poller_inf_ncm:
            for sp in infill_splits:
                tid = sp["task_id"]
                pub_tests = extract_public_doctest_asserts(sp["prompt"], sp["entry_point"])
                r1 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=[], num_candidates=1, temperature=0.0, timeout_s=90.0)
                ncm_inf_s_lats.append(float(r1.get("_wall_s", 0.0)))
                ncm_inf_s_samples.append({"task_id": tid, "solution": str(r1.get("code", ""))})

                r4 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                ncm_inf_v_lats.append(float(r4.get("_wall_s", 0.0)))
                ncm_inf_v_samples.append({"task_id": tid, "solution": str(r4.get("code", ""))})
        inf_ncm_telemetry = poller_inf_ncm.summary()
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(3.0)
        print(f"GPU_BETWEEN_INFILL_ARMS: {sample_gpu_vram()}", flush=True)

    # --- PART B2: Public HumanEval Infilling (n=50) — Qwen2.5-Coder-32B ---
    print(f"\nPART B2: Qwen2.5-Coder-32B on {len(infill_splits)} official HumanEval+ FIM splits", flush=True)
    q32_inf_samples: List[Dict[str, str]] = []
    q32_inf_lats: List[float] = []
    q32_log = open(args.out_dir / "v5_infill_q32.log", "w", encoding="utf-8")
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
            stdout=q32_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
        with InFlightTelemetryPoller(interval_s=0.25) as poller_inf_q32:
            for sp in infill_splits:
                tid = sp["task_id"]
                res = _call_chat_completion(
                    base_url="http://127.0.0.1:19932",
                    model="Qwen2.5-Coder-32B-Instruct-128K:Q4_K_M",
                    messages=[{
                        "role": "user",
                        "content": (
                            "Fill in the missing middle Python code between PREFIX and SUFFIX. "
                            "Return ONLY the missing middle lines (with proper indentation) inside a ```python``` block; "
                            "do NOT repeat PREFIX or SUFFIX.\n\n"
                            f"PREFIX:\n```python\n{sp['prefix_code']}```\n\n"
                            f"SUFFIX:\n```python\n{sp['suffix_code']}```"
                        ),
                    }],
                    max_tokens=256,
                    temperature=0.0,
                    timeout_s=180.0,
                )
                q32_inf_lats.append(float(res["elapsed_s"]))
                mid = _extract_infill_middle(res["full_text"])
                full_sol = sp["prefix_code"] + mid + sp["suffix_code"]
                q32_inf_samples.append({"task_id": tid, "solution": full_sol})
        inf_q32_telemetry = poller_inf_q32.summary()
    finally:
        _kill_tree(llama_proc)
        q32_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    p_q32 = samples_dir / "v5_infill50_qwen32b.jsonl"
    p_s = samples_dir / "v5_infill50_ncm_single.jsonl"
    p_v = samples_dir / "v5_infill50_ncm_verifier_public.jsonl"
    m_q32 = export_evalplus_samples_jsonl(p_q32, q32_inf_samples)
    m_s = export_evalplus_samples_jsonl(p_s, ncm_inf_s_samples)
    m_v = export_evalplus_samples_jsonl(p_v, ncm_inf_v_samples)

    print("Grading all 3 public infill50 exports inside hardened bwrap Linux EvalPlus container...", flush=True)
    g_q32 = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_q32)
    g_s = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_s)
    g_v = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_v)

    ref_peak = inf_q32_telemetry["in_flight_peak_vram_gib"]
    ncm_peak = inf_ncm_telemetry["in_flight_peak_vram_gib"]
    infill_report = {
        "schema_version": 3,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "public_humaneval_plus_middle_block_infilling_n50",
        "evaluator": g_q32["evaluator"],
        "containment": g_q32["containment"],
        "dataset_hash": dhash,
        "runner_sha256": runner_sha,
        "task_count": len(infill_splits),
        "splits_sha256": canonical_sha256([{"task_id": s["task_id"], "prefix": s["prefix_code"], "suffix": s["suffix_code"]} for s in infill_splits]),
        "provenance": {
            "reference_gguf": q32_gguf.name,
            "reference_gguf_sha256": q32_sha,
            "reference_ctx_size": 8192,
            "ncm_registry_sha256": reg_sha,
            "llama_cpp_build": "1.1.1-dev (build 13112)",
        },
        "reference_arm": {
            "base_passed": g_q32["base_passed"],
            "base_pass_pct": g_q32["base_pass_pct"],
            "plus_passed": g_q32["plus_passed"],
            "plus_pass_pct": g_q32["plus_pass_pct"],
            "timeout_count": g_q32["timeout_count"],
            "request_to_candidate_latency": summarize_latency_distribution(q32_inf_lats),
            "official_sandboxed_grading_wall_s": g_q32["grading_wall_s"],
            "in_flight_telemetry": inf_q32_telemetry,
            "exported_samples": m_q32,
            "per_case": g_q32["per_case"],
        },
        "ncm_arm": {
            "single_attempt": {
                "base_passed": g_s["base_passed"],
                "base_pass_pct": g_s["base_pass_pct"],
                "plus_passed": g_s["plus_passed"],
                "plus_pass_pct": g_s["plus_pass_pct"],
                "timeout_count": g_s["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(ncm_inf_s_lats),
                "official_sandboxed_grading_wall_s": g_s["grading_wall_s"],
                "exported_samples": m_s,
                "per_case": g_s["per_case"],
            },
            "verifier_assisted_public_doctests": {
                "base_passed": g_v["base_passed"],
                "base_pass_pct": g_v["base_pass_pct"],
                "plus_passed": g_v["plus_passed"],
                "plus_pass_pct": g_v["plus_pass_pct"],
                "timeout_count": g_v["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(ncm_inf_v_lats),
                "official_sandboxed_grading_wall_s": g_v["grading_wall_s"],
                "exported_samples": m_v,
                "per_case": g_v["per_case"],
            },
            "in_flight_telemetry": inf_ncm_telemetry,
        },
        "paired_plus_vs_single": compute_paired_breakdown(g_q32["per_case"], g_s["per_case"], "plus_ok"),
        "paired_plus_vs_verifier_assisted": compute_paired_breakdown(g_q32["per_case"], g_v["per_case"], "plus_ok"),
        "memory_fraction_ncm_direct_vs_ref": round(ncm_peak / ref_peak, 4) if (ref_peak and ncm_peak) else None,
    }
    (args.out_dir / "v5_public_infill50_qwen32b_vs_ncm27_bwrap_live.json").write_text(
        json.dumps(infill_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n=== V5_PUBLIC_INFILL50_SUMMARY ===", flush=True)
    print(json.dumps({
        "task_count": len(infill_splits),
        "reference_base_pct": g_q32["base_pass_pct"],
        "reference_plus_pct": g_q32["plus_pass_pct"],
        "ncm_single_base_pct": g_s["base_pass_pct"],
        "ncm_single_plus_pct": g_s["plus_pass_pct"],
        "ncm_verifier_base_pct": g_v["base_pass_pct"],
        "ncm_verifier_plus_pct": g_v["plus_pass_pct"],
        "paired_plus_vs_single": infill_report["paired_plus_vs_single"],
        "paired_plus_vs_verifier_assisted": infill_report["paired_plus_vs_verifier_assisted"],
        "memory_fraction_ncm_direct_vs_ref": infill_report["memory_fraction_ncm_direct_vs_ref"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
