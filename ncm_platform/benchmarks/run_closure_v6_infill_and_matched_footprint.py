"""Sol v5/v6 Closure Runner:
  Part A: Locked 50-case HumanEval+ middle-block infill retest (post `_trim_infill_suffix_overlap` fix)
          reporting separate boundary preservation, AST syntax validity, and `bwrap --clearenv` correctness.
  Part B: Pinned OpenAI `HumanEval-SingleLineInfilling` qualification (n=50 deterministic first-50-task
          cohort, SHA-256 bound, `Qwen2.5-Coder-32B` vs 27-Expert NCM `/v1/ncm/infill`, `bwrap --clearenv`).
  Part C: Single-session matched full-stack footprint & quality comparison (`HumanEval+` n=50:
          `Qwen2.5-Coder-32B` `ctx=8192 q8_0` vs `Falcon-H1R-7B` `ctx=8192 q4_0` + 27-Expert NCM,
          graded inside `bwrap --clearenv`).
"""

from __future__ import annotations

import argparse
import ast
import gzip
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

import evalplus  # noqa: E402
from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash  # noqa: E402
from benchmarks.evalplus_isolated_grader import (  # noqa: E402
    compute_file_sha256,
    export_evalplus_samples_jsonl,
)
from benchmarks.run_closure_v5_footprint_and_infill import (  # noqa: E402
    _call_ncm_infill,
    _extract_infill_middle,
    build_deterministic_infill_splits,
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


def _load_openai_singleline_cohort(limit: int = 50) -> tuple[List[Dict[str, Any]], str]:
    """Load deterministic first-instance-per-HumanEval-task cohort from pinned OpenAI SingleLineInfilling."""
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
        # Format: "SingleLineInfilling/HumanEval/0/L1" -> base task_id "HumanEval/0"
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


def _compute_infill_quality_metrics(
    splits: Sequence[Dict[str, Any]],
    samples: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """Separately measure byte-exact prefix/suffix preservation and AST syntax validity."""
    n = len(splits)
    pref_ok = suf_ok = both_ok = ast_ok = 0
    for sp, sm in zip(splits, samples):
        sol = sm["solution"]
        p_ok = sol.startswith(sp["prefix_code"])
        s_ok = sol.endswith(sp["suffix_code"])
        pref_ok += int(p_ok)
        suf_ok += int(s_ok)
        both_ok += int(p_ok and s_ok)
        try:
            ast.parse(sol)
            ast_ok += 1
        except SyntaxError:
            pass
    return {
        "total": n,
        "prefix_byte_exact_count": pref_ok,
        "prefix_byte_exact_pct": round(pref_ok / max(1, n) * 100.0, 2),
        "suffix_byte_exact_count": suf_ok,
        "suffix_byte_exact_pct": round(suf_ok / max(1, n) * 100.0, 2),
        "both_boundaries_exact_count": both_ok,
        "both_boundaries_exact_pct": round(both_ok / max(1, n) * 100.0, 2),
        "ast_valid_count": ast_ok,
        "ast_valid_pct": round(ast_ok / max(1, n) * 100.0, 2),
        "syntax_error_count": n - ast_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v6 Locked Infill Retest, OpenAI SingleLineInfilling, & Matched Session Footprint.")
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
    locked_splits = build_deterministic_infill_splits(he_all, limit=args.limit)
    openai_sl_splits, openai_sl_sha = _load_openai_singleline_cohort(limit=args.limit)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_proc = None
    llama_proc = None
    ncm_log = open(args.out_dir / "v6_ncm.log", "w", encoding="utf-8")
    try:
        ncm_env = os.environ.copy()
        ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
        ncm_env["NCM_BENCHMARK_MODE"] = "1"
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
        print(f"NCM_READY: vram={sample_gpu_vram()}", flush=True)

        # --- PART A: Locked 50-Case Infill Retest (Post `_trim_infill_suffix_overlap` Fix) ---
        print("\n=== PART A: Locked 50-Case Infill Retest (Post-Fix) ===", flush=True)
        lk_s_samples, lk_v_samples = [], []
        lk_s_lats, lk_v_lats = [], []
        with InFlightTelemetryPoller(interval_s=0.25) as poller_lk:
            for sp in locked_splits:
                tid = sp["task_id"]
                pub_tests = extract_public_doctest_asserts(sp["prompt"], sp["entry_point"])
                r1 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=[], num_candidates=1, temperature=0.0, timeout_s=90.0)
                lk_s_lats.append(float(r1.get("_wall_s", 0.0)))
                lk_s_samples.append({"task_id": tid, "solution": str(r1.get("code", ""))})

                r4 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                lk_v_lats.append(float(r4.get("_wall_s", 0.0)))
                lk_v_samples.append({"task_id": tid, "solution": str(r4.get("code", ""))})
        lk_telemetry = poller_lk.summary()

        p_lk_s = samples_dir / "v6_locked_infill50_ncm_single.jsonl"
        p_lk_v = samples_dir / "v6_locked_infill50_ncm_verifier_public.jsonl"
        m_lk_s = export_evalplus_samples_jsonl(p_lk_s, lk_s_samples)
        m_lk_v = export_evalplus_samples_jsonl(p_lk_v, lk_v_samples)
        g_lk_s = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_lk_s)
        g_lk_v = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_lk_v)
        q_lk_s = _compute_infill_quality_metrics(locked_splits, lk_s_samples)
        q_lk_v = _compute_infill_quality_metrics(locked_splits, lk_v_samples)

        locked_report = {
            "schema_version": 4,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "benchmark": "locked_humaneval_plus_middle_block_infilling_n50_postfix",
            "evaluator": g_lk_s["evaluator"],
            "containment": g_lk_s["containment"],
            "dataset_hash": dhash,
            "runner_sha256": runner_sha,
            "splits_sha256": canonical_sha256([{"task_id": s["task_id"], "prefix": s["prefix_code"], "suffix": s["suffix_code"]} for s in locked_splits]),
            "ncm_registry_sha256": reg_sha,
            "ncm_single": {
                "preservation_and_syntax": q_lk_s,
                "base_passed": g_lk_s["base_passed"],
                "base_pass_pct": g_lk_s["base_pass_pct"],
                "plus_passed": g_lk_s["plus_passed"],
                "plus_pass_pct": g_lk_s["plus_pass_pct"],
                "timeout_count": g_lk_s["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(lk_s_lats),
                "exported_samples": m_lk_s,
                "per_case": g_lk_s["per_case"],
            },
            "ncm_verifier_public": {
                "preservation_and_syntax": q_lk_v,
                "base_passed": g_lk_v["base_passed"],
                "base_pass_pct": g_lk_v["base_pass_pct"],
                "plus_passed": g_lk_v["plus_passed"],
                "plus_pass_pct": g_lk_v["plus_pass_pct"],
                "timeout_count": g_lk_v["timeout_count"],
                "request_to_candidate_latency": summarize_latency_distribution(lk_v_lats),
                "exported_samples": m_lk_v,
                "per_case": g_lk_v["per_case"],
            },
            "in_flight_telemetry": lk_telemetry,
        }
        (args.out_dir / "v6_locked_infill50_postfix_bwrap_live.json").write_text(
            json.dumps(locked_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print("PART A DONE:", json.dumps({
            "single_syntax_ok_pct": q_lk_s["ast_valid_pct"],
            "single_both_exact_pct": q_lk_s["both_boundaries_exact_pct"],
            "single_base_pct": g_lk_s["base_pass_pct"],
            "single_plus_pct": g_lk_s["plus_pass_pct"],
            "ver_syntax_ok_pct": q_lk_v["ast_valid_pct"],
            "ver_both_exact_pct": q_lk_v["both_boundaries_exact_pct"],
            "ver_base_pct": g_lk_v["base_pass_pct"],
            "ver_plus_pct": g_lk_v["plus_pass_pct"],
        }, indent=2), flush=True)

        # --- PART B1: Pinned OpenAI HumanEval-SingleLineInfilling (n=50) — 27-Expert NCM ---
        print("\n=== PART B1: OpenAI SingleLineInfilling (n=50) — 27-Expert NCM ===", flush=True)
        oai_s_samples, oai_v_samples = [], []
        oai_s_lats, oai_v_lats = [], []
        with InFlightTelemetryPoller(interval_s=0.25) as poller_oai_ncm:
            for sp in openai_sl_splits:
                tid = sp["task_id"]
                pub_tests = extract_public_doctest_asserts(sp["prompt"], sp["entry_point"])
                r1 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=[], num_candidates=1, temperature=0.0, timeout_s=90.0)
                oai_s_lats.append(float(r1.get("_wall_s", 0.0)))
                oai_s_samples.append({"task_id": tid, "solution": str(r1.get("code", ""))})

                r4 = _call_ncm_infill("http://127.0.0.1:18765", expert="core", prefix_code=sp["prefix_code"], suffix_code=sp["suffix_code"], unit_tests=pub_tests, num_candidates=4, temperature=None, timeout_s=90.0)
                oai_v_lats.append(float(r4.get("_wall_s", 0.0)))
                oai_v_samples.append({"task_id": tid, "solution": str(r4.get("code", ""))})
        oai_ncm_telemetry = poller_oai_ncm.summary()

        # --- PART C1: Single-Session Matched Full-Stack Falcon-H1R-7B (ctx=8192, q4_0 KV) + NCM ---
        print("\n=== PART C1: Matched Session Arm 1 — Falcon-H1R-7B (ctx=8192, q4_0 KV) + 27-Expert NCM (HE50) ===", flush=True)
        falcon_log = open(args.out_dir / "v6_falcon_ctx8192_q4.log", "w", encoding="utf-8")
        try:
            llama_proc = subprocess.Popen(
                [
                    str(args.llama_exe), "serve",
                    "-m", str(falcon_gguf),
                    "--alias", "Falcon-H1R-7B",
                    "--host", "127.0.0.1",
                    "--port", "19932",
                    "--ctx-size", "8192",
                    "--cache-type-k", "q4_0",
                    "--cache-type-v", "q4_0",
                    "--jinja",
                    "--log-colors", "off",
                ],
                stdout=falcon_log,
                stderr=subprocess.STDOUT,
            )
            _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
            print(f"FALCON q4_0 READY: vram={sample_gpu_vram()}", flush=True)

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
            falcon_log.close()
            time.sleep(3.0)
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(3.0)
        print(f"GPU_BETWEEN_SESSIONS: {sample_gpu_vram()}", flush=True)

    # --- PART B2 + C2: Qwen2.5-Coder-32B (ctx=8192, q8_0 KV) in the EXACT SAME SESSION ---
    print("\n=== PART B2 + C2: Qwen2.5-Coder-32B (ctx=8192, q8_0 KV) — OpenAI SingleLine50 + Matched HE50 ===", flush=True)
    oai_q32_samples, oai_q32_lats = [], []
    he50_q32_samples, he50_q32_lats = [], []
    q32_log = open(args.out_dir / "v6_q32_matched.log", "w", encoding="utf-8")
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
                mid = _extract_infill_middle(res["full_text"])
                oai_q32_samples.append({"task_id": sp["task_id"], "solution": sp["prefix_code"] + mid + sp["suffix_code"]})
        oai_q32_telemetry = poller_oai_q32.summary()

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
        he50_q32_telemetry = poller_he50_q32.summary()
    finally:
        _kill_tree(llama_proc)
        q32_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)

    # --- GRADE ALL EXPORTS INSIDE HARDENED `bwrap --clearenv` ---
    p_oai_q32 = samples_dir / "v6_openai_singleline50_qwen32b.jsonl"
    p_oai_s = samples_dir / "v6_openai_singleline50_ncm_single.jsonl"
    p_oai_v = samples_dir / "v6_openai_singleline50_ncm_verifier_public.jsonl"
    p_fs = samples_dir / "v6_matched_session_fullstack_falcon_q4_he50.jsonl"
    p_ref = samples_dir / "v6_matched_session_qwen32b_he50.jsonl"

    m_oai_q32 = export_evalplus_samples_jsonl(p_oai_q32, oai_q32_samples)
    m_oai_s = export_evalplus_samples_jsonl(p_oai_s, oai_s_samples)
    m_oai_v = export_evalplus_samples_jsonl(p_oai_v, oai_v_samples)
    m_fs = export_evalplus_samples_jsonl(p_fs, fs_samples)
    m_ref = export_evalplus_samples_jsonl(p_ref, he50_q32_samples)

    print("Grading OpenAI SingleLine50 and Matched Session HE50 inside bwrap --clearenv...", flush=True)
    g_oai_q32 = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_oai_q32)
    g_oai_s = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_oai_s)
    g_oai_v = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_oai_v)
    g_fs = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_fs)
    g_ref = grade_samples_sandboxed_bwrap(dataset="humaneval", samples_jsonl=p_ref)

    q_oai_q32 = _compute_infill_quality_metrics(openai_sl_splits, oai_q32_samples)
    q_oai_s = _compute_infill_quality_metrics(openai_sl_splits, oai_s_samples)
    q_oai_v = _compute_infill_quality_metrics(openai_sl_splits, oai_v_samples)

    oai_report = {
        "schema_version": 4,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "openai_humaneval_single_line_infilling_n50",
        "source_dataset_file": "HumanEval-SingleLineInfilling.jsonl.gz",
        "source_dataset_sha256": openai_sl_sha,
        "evaluator": g_oai_q32["evaluator"],
        "containment": g_oai_q32["containment"],
        "runner_sha256": runner_sha,
        "task_count": len(openai_sl_splits),
        "infill_task_ids_sha256": canonical_sha256([s["infill_task_id"] for s in openai_sl_splits]),
        "provenance": {
            "reference_gguf": q32_gguf.name,
            "reference_gguf_sha256": q32_sha,
            "reference_prompt_format": "chat_instruction_single_line_fill",
            "ncm_endpoint": "/v1/ncm/infill",
            "ncm_registry_sha256": reg_sha,
        },
        "reference_arm": {
            "preservation_and_syntax": q_oai_q32,
            "base_passed": g_oai_q32["base_passed"],
            "base_pass_pct": g_oai_q32["base_pass_pct"],
            "plus_passed": g_oai_q32["plus_passed"],
            "plus_pass_pct": g_oai_q32["plus_pass_pct"],
            "request_to_candidate_latency": summarize_latency_distribution(oai_q32_lats),
            "in_flight_telemetry": oai_q32_telemetry,
            "exported_samples": m_oai_q32,
            "per_case": g_oai_q32["per_case"],
        },
        "ncm_arm": {
            "single_attempt": {
                "preservation_and_syntax": q_oai_s,
                "base_passed": g_oai_s["base_passed"],
                "base_pass_pct": g_oai_s["base_pass_pct"],
                "plus_passed": g_oai_s["plus_passed"],
                "plus_pass_pct": g_oai_s["plus_pass_pct"],
                "request_to_candidate_latency": summarize_latency_distribution(oai_s_lats),
                "exported_samples": m_oai_s,
                "per_case": g_oai_s["per_case"],
            },
            "verifier_assisted_public_doctests": {
                "preservation_and_syntax": q_oai_v,
                "base_passed": g_oai_v["base_passed"],
                "base_pass_pct": g_oai_v["base_pass_pct"],
                "plus_passed": g_oai_v["plus_passed"],
                "plus_pass_pct": g_oai_v["plus_pass_pct"],
                "request_to_candidate_latency": summarize_latency_distribution(oai_v_lats),
                "exported_samples": m_oai_v,
                "per_case": g_oai_v["per_case"],
            },
            "in_flight_telemetry": oai_ncm_telemetry,
        },
        "paired_plus_vs_single": compute_paired_breakdown(g_oai_q32["per_case"], g_oai_s["per_case"], "plus_ok"),
        "paired_plus_vs_verifier_assisted": compute_paired_breakdown(g_oai_q32["per_case"], g_oai_v["per_case"], "plus_ok"),
    }
    (args.out_dir / "v6_openai_singleline50_qwen32b_vs_ncm27_bwrap_live.json").write_text(
        json.dumps(oai_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fs_peak = fs_telemetry["in_flight_peak_vram_gib"]
    ref_peak = he50_q32_telemetry["in_flight_peak_vram_gib"]
    matched_ratio = round(fs_peak / ref_peak, 4) if (fs_peak and ref_peak) else None
    matched_report = {
        "schema_version": 4,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "single_session_matched_fullstack_vs_qwen32b_he50",
        "evaluator": g_fs["evaluator"],
        "containment": g_fs["containment"],
        "dataset_hash": dhash,
        "runner_sha256": runner_sha,
        "task_count": len(he50_tasks),
        "task_ids_sha256": canonical_sha256(he50_ids),
        "provenance": {
            "controller_gguf": falcon_gguf.name,
            "controller_gguf_sha256": falcon_sha,
            "controller_ctx_size": 8192,
            "controller_kv_cache": "q4_0",
            "reference_gguf": q32_gguf.name,
            "reference_gguf_sha256": q32_sha,
            "reference_ctx_size": 8192,
            "reference_kv_cache": "q8_0",
            "ncm_registry_sha256": reg_sha,
        },
        "matched_vram_ratio_fullstack_vs_ref": matched_ratio,
        "passes_le_50_pct_vram_target": bool(matched_ratio is not None and matched_ratio <= 0.50),
        "fullstack_arm": {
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
            "in_flight_telemetry": he50_q32_telemetry,
            "exported_samples": m_ref,
            "per_case": g_ref["per_case"],
        },
        "paired_plus_fullstack_vs_ref": compute_paired_breakdown(g_ref["per_case"], g_fs["per_case"], "plus_ok"),
    }
    (args.out_dir / "v6_matched_session_fullstack_vs_qwen32b_he50_bwrap_live.json").write_text(
        json.dumps(matched_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n=== V6_ALL_SUMMARY ===", flush=True)
    print(json.dumps({
        "part_a_locked_infill50": {
            "single_ast_pct": q_lk_s["ast_valid_pct"],
            "single_plus_pct": g_lk_s["plus_pass_pct"],
            "verifier_ast_pct": q_lk_v["ast_valid_pct"],
            "verifier_plus_pct": g_lk_v["plus_pass_pct"],
        },
        "part_b_openai_singleline50": {
            "ref_ast_pct": q_oai_q32["ast_valid_pct"],
            "ref_plus_pct": g_oai_q32["plus_pass_pct"],
            "ncm_single_ast_pct": q_oai_s["ast_valid_pct"],
            "ncm_single_plus_pct": g_oai_s["plus_pass_pct"],
            "ncm_verifier_ast_pct": q_oai_v["ast_valid_pct"],
            "ncm_verifier_plus_pct": g_oai_v["plus_pass_pct"],
        },
        "part_c_matched_session_he50": {
            "fullstack_vram_gib": fs_peak,
            "ref_vram_gib": ref_peak,
            "matched_vram_ratio": matched_ratio,
            "passes_le_50_pct": matched_report["passes_le_50_pct_vram_target"],
            "fullstack_plus_pct": g_fs["plus_pass_pct"],
            "ref_plus_pct": g_ref["plus_pass_pct"],
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
