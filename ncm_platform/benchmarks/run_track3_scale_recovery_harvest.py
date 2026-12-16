"""Track 3B: Scaled Recovery-Trace Harvester (`Qwen3.5-4B` -> High-Signal Recovery SFT Dataset).

Scales verified multi-turn recovery traces (with explicit AST-safe `regression_tests`) by running
the approved `Qwen3.5-4B-Q4_K_M` teacher (`--reasoning-budget 256`, `max_tokens=512`,
`response_format={"type": "json_object"}`) + production `POST /v1/ncm/generate` (`NCM_BWRAP_VERIFY=1`,
27-expert registry) across non-QA local unit-tested Python tasks (`mbpp_test_holdout`,
`eval_specialists_v25`, `eval_v26_new_specialists_60`, `core_verified_replay_clean` — strictly
excluding `qa_holdout_v13.json`).

For each task with >= 2 unit tests:
  - Uses `unit_tests[:1]` as Turn-1 public smoke test and `unit_tests[1:]` to form a realistic
    Turn-2 `AssertionError` recovery prompt.
  - Accepts a recovery trace ONLY if:
      1. `schema_ok == True` and `specialist in ALLOWED_ROSTER`
      2. At least 1 AST-safe literal `regression_tests` assertion is extracted (`len(reg_tests) >= 1`)
      3. Production `POST /v1/ncm/generate` produces a candidate passing ALL `unit_tests` under `bwrap`.
  - Merges newly harvested recovery + Turn-1 traces with existing Track 3A JSONL traces (deduped by
    `(prompt_sha256, turn)`, strict 0% `prompt_sha256` train/val overlap, `QA13` never included).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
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
    MULTI_TURN_HOLDOUT_V10_25_CASES,
    resolve_step2_dispatch,
)
from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap  # noqa: E402
from runtime.distillation.teacher_trace_pipeline import (  # noqa: E402
    DISTILL_SYSTEM_PROMPT,
    VerifiedTeacherTrace,
    build_compressed_sft_dataset,
)
from runtime.engine.recovery_policy import (  # noqa: E402
    extract_safe_regression_tests,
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


def _extract_sig_and_doc(header: str) -> Optional[Tuple[str, str, str]]:
    """Extract (fn_name, signature_without_def, docstring_or_summary) from a Python header."""
    m = re.search(r"def\s+([A-Za-z_]\w*\s*\([^)]*\)\s*(?:->\s*[^:\n]+)?)\s*:", header)
    if not m:
        return None
    sig = m.group(1).strip()
    fn_name = sig.split("(", 1)[0].strip()
    doc_m = re.search(r'"""([\s\S]*?)"""|\'\'\'([\s\S]*?)\'\'\'', header)
    doc = (doc_m.group(1) or doc_m.group(2) or "").strip() if doc_m else f"Implement {sig}."
    doc = " ".join(doc.split())
    return fn_name, sig, doc


def _map_domain(dom: str) -> str:
    d = (dom or "core").strip()
    if d in ALLOWED_ROSTER:
        return d
    return "core"


def _load_recovery_candidates(root_dir: Path, ncm_hold: Path) -> List[Dict[str, Any]]:
    """Load unique non-QA Python tasks that have >= 2 unit tests (for public + recovery split).

    Puts multi-domain non-QA multi-turn tasks first so all 5 specialists (`core`, `data`,
    `security_sast_hardening`, `regex_parsing`, `bugfix_diff_patch`) are strongly represented.
    """
    tasks: List[Dict[str, Any]] = []
    seen_sha: set[str] = set()

    # 1. Multi-domain non-QA multi-turn tasks (strictly excluding qa_holdout_v11..v13)
    mt_all = (
        list(MULTI_TURN_25_CASES)
        + list(MULTI_TURN_FRESH_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V5_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V9_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V10_25_CASES)
    )
    for c in mt_all:
        spec = _map_domain(str(c.get("expected_specialist") or "core"))
        sig = str(c.get("signature") or "").strip()
        if sig.startswith("def "):
            sig = sig[4:].strip()
        if sig.endswith(":"):
            sig = sig[:-1].strip()
        fn_name = sig.split("(", 1)[0].strip()
        instr = str(c.get("instruction") or "")
        doc = instr.split("—", 1)[-1].strip() if "—" in instr else instr
        pub = [t.strip() for t in (c.get("public_tests") or []) if isinstance(t, str) and t.strip()]
        hid = [t.strip() for t in (c.get("hidden_tests") or []) if isinstance(t, str) and t.strip()]
        if not pub or not hid:
            continue
        psha = _sha256_str(sig + "|" + doc)
        if psha in seen_sha:
            continue
        seen_sha.add(psha)
        tasks.append({
            "case_id": str(c["case_id"]),
            "expected_specialist": spec,
            "fn_name": fn_name,
            "signature": sig,
            "instruction": instr,
            "source_contract": doc,
            "public_tests": pub,
            "recovery_target_tests": hid,
            "all_tests": pub + hid,
            "prompt_sha256": psha,
            "source": "multiturn_non_qa",
        })

    # 2. Local non-QA JSONL corpora
    sources = [
        (root_dir / "benchmarks" / "eval_specialists_v25.jsonl", "eval_specialists_v25"),
        (root_dir / "benchmarks" / "eval_v26_new_specialists_60.jsonl", "eval_v26_new_specialists_60"),
        (root_dir / "benchmarks" / "mbpp_test_holdout.jsonl", "mbpp_test_holdout"),
        (ncm_hold / "data" / "clean" / "core_verified_replay_clean.jsonl", "core_verified_replay_clean"),
    ]
    for fp, src_name in sources:
        if not fp.is_file():
            continue
        for idx, ln in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            ut = obj.get("unit_tests") or obj.get("tests") or obj.get("test_list")
            if not isinstance(ut, list):
                continue
            clean_ut = [t.strip() for t in ut if isinstance(t, str) and t.strip().startswith("assert ")]
            if len(clean_ut) < 2:
                continue
            hdr = str(obj.get("header") or "")
            parsed = _extract_sig_and_doc(hdr)
            if parsed is None:
                continue
            fn_name, sig, doc = parsed
            spec = _map_domain(str(obj.get("domain") or "core"))
            psha = _sha256_str(sig + "|" + doc)
            if psha in seen_sha:
                continue
            seen_sha.add(psha)
            cid = str(obj.get("id") or f"{src_name}-{idx:04d}")
            tasks.append({
                "case_id": cid,
                "expected_specialist": spec,
                "fn_name": fn_name,
                "signature": sig,
                "instruction": f"Route to `{spec}` to implement `def {sig}:` — {doc}",
                "source_contract": doc,
                "public_tests": clean_ut[:1],
                "recovery_target_tests": clean_ut[1:],
                "all_tests": clean_ut,
                "prompt_sha256": psha,
                "source": src_name,
            })
    return tasks


def _load_existing_jsonl_traces(paths: List[Path]) -> List[VerifiedTeacherTrace]:
    out: List[VerifiedTeacherTrace] = []
    for p in paths:
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            msgs = r.get("messages") or []
            if not msgs or msgs[-1].get("role") != "assistant":
                continue
            out.append(
                VerifiedTeacherTrace(
                    case_id=str(r["case_id"]),
                    turn=str(r["turn"]),
                    prompt_sha256=str(r["prompt_sha256"]),
                    specialist=str(r["specialist"]),
                    messages=msgs,
                    target_json=str(msgs[-1]["content"]),
                    source_report=str(r.get("source_report") or p.name),
                )
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 3B Scaled Recovery-Trace Harvester.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    parser.add_argument("--reasoning-budget", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=280)
    parser.add_argument("--ncm-port", type=int, default=18769)
    parser.add_argument("--llama-port", type=int, default=19935)
    parser.add_argument("--merge-jsonl", action="append", default=[], help="Existing Track 3A SFT JSONL files to merge.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    q35_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Qwen3.5-4B-GGUF")

    tasks = _load_recovery_candidates(ROOT_DIR, args.ncm_hold)[: args.limit]
    print(f"LOADED_RECOVERY_TASKS: {len(tasks)} non-QA tasks (budget={args.reasoning_budget})", flush=True)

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

    ncm_log = open(args.out_dir / "t3b_ncm.log", "w", encoding="utf-8")
    llama_log = open(args.out_dir / "t3b_llama.log", "w", encoding="utf-8")
    ncm_proc = None
    llama_proc = None

    new_traces: List[VerifiedTeacherTrace] = []
    rec_verified = rec_with_reg = rec_attempted = 0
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
        print("SERVERS_READY: starting scaled recovery harvest", flush=True)

        for idx, task in enumerate(tasks, start=1):
            rec_attempted += 1
            cid = task["case_id"]
            spec = task["expected_specialist"]
            user_t1 = (
                f"CASE_ID: {cid}\n"
                f"TASK: {task['instruction']}\n"
                f"PUBLIC_SMOKE_TESTS: {json.dumps(task['public_tests'])}\n"
                "Respond with a single strict JSON tool call."
            )
            init_asst = json.dumps(
                {
                    "role": "ncm-delivery",
                    "specialist": spec,
                    "tool": "ncm_generate_function",
                    "arguments": {"guidance": " ".join(task["source_contract"].split()[:45])},
                },
                sort_keys=True,
            )
            failing_check = task["recovery_target_tests"][0]
            tb_prompt = (
                f"The previous candidate failed verification with:\n"
                f"AssertionError: edge-case check failed -> {failing_check}\n"
                "Emit an updated strict JSON tool call with a refined docstring/guidance addressing this failure"
                ', plus optional `"regression_tests": ["assert ..."]` (1-2 concise assertions derived from the traceback).'
            )
            try:
                s2 = stream_openai_chat_completion(
                    base_url=llama_url,
                    model="Qwen3.5-4B",
                    messages=[
                        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                        {"role": "user", "content": user_t1},
                        {"role": "assistant", "content": init_asst},
                        {"role": "user", "content": tb_prompt},
                    ],
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    timeout_s=120.0,
                    response_format={"type": "json_object"},
                )
            except Exception:
                continue

            raw_t2 = s2["extracted_output"]
            sc2_ok, parsed2, _ = validate_raw_tool_call_schema(raw_t2)
            dispatch2_ok, resolved_spec2, _ = resolve_step2_dispatch(parsed2, ALLOWED_ROSTER)
            if not (sc2_ok and dispatch2_ok and resolved_spec2 in ALLOWED_ROSTER):
                continue

            args2 = parsed2.get("arguments") if isinstance(parsed2, dict) and isinstance(parsed2.get("arguments"), dict) else {}
            reg_tests, _ = extract_safe_regression_tests(parsed2, target_fn_name=task["fn_name"], max_tests=2)
            if not reg_tests:
                continue
            rec_with_reg += 1
            guidance2 = str(args2.get("guidance") or args2.get("header") or task["source_contract"]).strip()

            try:
                ncm_res = _post_ncm(
                    ncm_url,
                    {
                        "expert": resolved_spec2,
                        "header": guidance2,
                        "source_signature": task["signature"],
                        "source_contract": task["source_contract"],
                        "deterministic_regex_import": True,
                        "public_tests": list(task["public_tests"]),
                        "unit_tests": list(reg_tests),
                        "num_candidates": 4,
                    },
                )
                code2 = str(ncm_res.get("code") or "")
                if not code2:
                    continue
                bwrap_res = verify_python_candidate_bwrap(code2, list(task["all_tests"]))
                if not (bwrap_res.get("ast_valid") and bwrap_res.get("tests_passed")):
                    continue
            except Exception:
                continue

            rec_verified += 1
            clean_t2_json = json.dumps(
                {
                    "role": "ncm-delivery",
                    "specialist": resolved_spec2,
                    "tool": "ncm_generate_function",
                    "arguments": {
                        "guidance": " ".join(guidance2.split()[:45]),
                        "regression_tests": reg_tests[:2],
                    },
                },
                sort_keys=True,
            )
            new_traces.append(
                VerifiedTeacherTrace(
                    case_id=cid,
                    turn="recovery",
                    prompt_sha256=task["prompt_sha256"],
                    specialist=resolved_spec2,
                    messages=[
                        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                        {"role": "user", "content": user_t1},
                        {"role": "assistant", "content": init_asst},
                        {"role": "user", "content": tb_prompt},
                        {"role": "assistant", "content": clean_t2_json},
                    ],
                    target_json=clean_t2_json,
                    source_report=f"track3b_recovery_{task['source']}",
                )
            )

            if idx % 20 == 0 or idx == len(tasks):
                print(
                    f"[{idx:03d}/{len(tasks)}] with_reg={rec_with_reg} verified_recovery={rec_verified} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        merged = _load_existing_jsonl_traces([Path(p) for p in args.merge_jsonl]) + new_traces
        ds = build_compressed_sft_dataset(merged, out_dir=args.out_dir, train_ratio=0.85)
        rec_count_total = sum(1 for t in merged if t.turn == "recovery")
        t1_count_total = sum(1 for t in merged if t.turn == "turn1")

        report = {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "teacher_model": q35_gguf.name,
            "reasoning_budget": args.reasoning_budget,
            "harvest": {
                "tasks_attempted": rec_attempted,
                "teacher_with_safe_reg_tests": rec_with_reg,
                "verified_recovery_traces_added": rec_verified,
                "wall_s": round(time.perf_counter() - t0, 2),
            },
            "merged_counts": {
                "turn1_traces": t1_count_total,
                "recovery_traces": rec_count_total,
            },
            "dataset": ds,
        }
        (args.out_dir / "track3b_recovery_harvest_report.json").write_text(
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
