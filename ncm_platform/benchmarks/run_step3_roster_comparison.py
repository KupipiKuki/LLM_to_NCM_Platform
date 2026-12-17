"""Roadmap Step 3: Controlled Specialist Increment & Explicit-vs-Normal Routing Comparison.

Holds fixed:
  - Backbone (`Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4), serving controls (`NCM_BWRAP_VERIFY=1`,
    `benchmark_mode=false`, `num_candidates=4`, authoritative header, `deterministic_regex_import=True`),
    and held-out benchmark (`qa_holdout_v13.json`, 25 tasks across 5 domains).

Measures:
  - Arm 1: Baseline `27`-expert registry (`regex_parsing` v1), **Explicit Intended Specialist**
  - Arm 2: Staged Step-3 Increment (`regex_parsing_v2`, 0 extra resident VRAM), **Explicit Intended Specialist**
  - Compares both directly against archived Normal Routing (`Qwen3.5-4B`, `serving_promotion_e2e_qa13_live.json`)
    to separate routing errors from true specialist capability gaps.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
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

from benchmarks.telemetry_poller import sample_gpu_vram  # noqa: E402
from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap  # noqa: E402
from runtime.engine.recovery_policy import extract_source_contract  # noqa: E402
from scripts.start_ncm_serving_stack import (  # noqa: E402
    _kill_tree,
    _opener,
    _wait_http,
    build_ncm_command,
)


def _post_ncm(ncm_url: str, payload: Dict[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{ncm_url.rstrip('/')}/v1/ncm/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    with _opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _build_staged_registry(base_registry_path: Path, ncm_hold: Path, regex_v2_adapter_dir: Path, out_path: Path) -> Path:
    data = json.loads(base_registry_path.read_text(encoding="utf-8"))
    for pool in (data.get("pools") or {}).values():
        bm = pool.get("base_model")
        if bm and not Path(bm).is_absolute():
            pool["base_model"] = str((ncm_hold / bm).resolve())
    for exp in (data.get("experts") or {}).values():
        ap = exp.get("adapter_path")
        if ap and not Path(ap).is_absolute():
            exp["adapter_path"] = str((ncm_hold / ap).resolve())
    data["experts"]["regex_parsing"]["adapter_path"] = str(regex_v2_adapter_dir.resolve())
    data["experts"]["regex_parsing"]["description"] = (
        "Step-3 hardened Python regex parsing & validation specialist (regex_parsing_v2, zero QA overlap)."
    )
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out_path


def _run_explicit_arm(
    *,
    arm_name: str,
    registry_path: Path,
    cases: List[Dict[str, Any]],
    venv_py: Path,
    ncm_hold: Path,
    port: int,
    log_path: Path,
) -> Dict[str, Any]:
    ncm_cmd, ncm_env = build_ncm_command(
        venv_python=venv_py,
        app_dir=ROOT_DIR,
        registry_path=registry_path,
        host="127.0.0.1",
        port=port,
    )
    ncm_url = f"http://127.0.0.1:{port}"
    log_fh = open(log_path, "w", encoding="utf-8")
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(ncm_cmd, cwd=str(ncm_hold), env=ncm_env, stdout=log_fh, stderr=subprocess.STDOUT)
        health = _wait_http(f"{ncm_url}/health", timeout_s=180.0)
        vram_ready = sample_gpu_vram()
        by_spec = defaultdict(lambda: {"total": 0, "pass": 0})
        rows = []
        tot_pass = 0
        for idx, case in enumerate(cases, start=1):
            spec = str(case["expected_specialist"])
            src_contract = extract_source_contract(str(case.get("instruction") or ""))
            res = _post_ncm(
                ncm_url,
                {
                    "expert": spec,
                    "header": src_contract,
                    "source_signature": case["signature"],
                    "source_contract": src_contract,
                    "deterministic_regex_import": True,
                    "unit_tests": list(case["public_tests"]),
                    "num_candidates": 4,
                    "enable_branching": False,
                },
            )
            code = str(res.get("code") or "")
            bwrap_r = verify_python_candidate_bwrap(code, list(case["hidden_tests"])) if code else {"ast_valid": False, "tests_passed": False, "error": "empty_code"}
            ok = bool(bwrap_r.get("ast_valid") and bwrap_r.get("tests_passed"))
            by_spec[spec]["total"] += 1
            if ok:
                by_spec[spec]["pass"] += 1
                tot_pass += 1
            rows.append({
                "case_id": case["case_id"],
                "specialist": spec,
                "executed_expert": res.get("executed_expert"),
                "hidden_tests_passed": ok,
                "hidden_error": None if ok else str(bwrap_r.get("error") or "")[:200],
            })
        print(
            f"[{arm_name}] overall={tot_pass}/{len(cases)} | regex_parsing={by_spec['regex_parsing']['pass']}/{by_spec['regex_parsing']['total']} | vram={vram_ready.used_gib if vram_ready else None}GiB",
            flush=True,
        )
        return {
            "arm": arm_name,
            "registry_path": str(registry_path),
            "loaded_experts_count": len(health.get("loaded_experts") or []),
            "vram_ready_gib": vram_ready.used_gib if vram_ready else None,
            "overall_pass": tot_pass,
            "overall_total": len(cases),
            "overall_pass_pct": round(100.0 * tot_pass / max(1, len(cases)), 2),
            "by_specialist": {k: dict(v) for k, v in sorted(by_spec.items())},
            "per_case": rows,
        }
    finally:
        _kill_tree(proc)
        log_fh.close()
        time.sleep(2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Roadmap Step 3 Controlled Specialist Increment Benchmark.")
    parser.add_argument("--regex-v2-adapter", type=Path, required=True)
    parser.add_argument("--cases-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument(
        "--normal-routing-baseline",
        type=Path,
        default=Path(r"C:\Users\jmc53\OneDrive\Documents\ChatGPT\LLM_to_NCM_Platform\serving-promotion-handoff\serving_promotion_e2e_qa13_live.json"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    base_reg = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    staged_reg = _build_staged_registry(base_reg, args.ncm_hold, args.regex_v2_adapter, args.out_dir / "registry_v33_step3_staged.json")

    raw_cases = json.loads(args.cases_json.read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = raw_cases["cases"] if isinstance(raw_cases, dict) and "cases" in raw_cases else raw_cases

    arm1 = _run_explicit_arm(
        arm_name="baseline_27experts_explicit",
        registry_path=base_reg,
        cases=cases,
        venv_py=venv_py,
        ncm_hold=args.ncm_hold,
        port=18771,
        log_path=args.out_dir / "step3_arm1_baseline.log",
    )
    arm2 = _run_explicit_arm(
        arm_name="staged_regex_v2_explicit",
        registry_path=staged_reg,
        cases=cases,
        venv_py=venv_py,
        ncm_hold=args.ncm_hold,
        port=18772,
        log_path=args.out_dir / "step3_arm2_staged.log",
    )

    normal_ref: Dict[str, Any] = {}
    if args.normal_routing_baseline.is_file():
        nb = json.loads(args.normal_routing_baseline.read_text(encoding="utf-8"))
        normal_ref = {
            "source": args.normal_routing_baseline.name,
            "turn1_hidden_pass": nb["summary"]["turn1_hidden_pass"],
            "turn1_total": 25,
            "routing_ok_turns": nb["summary"]["routing_ok_turns"],
            "total_turns": nb["summary"]["total_turns"],
        }

    report = {
        "schema_version": 1,
        "benchmark": "roadmap_step3_regex_v2_increment_explicit_vs_normal",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fixture_sha256": hashlib.sha256(args.cases_json.read_bytes()).hexdigest(),
        "normal_routing_v1_1_reference": normal_ref,
        "arm1_baseline_explicit": arm1,
        "arm2_staged_regex_v2_explicit": arm2,
        "delta": {
            "overall_pass_delta": arm2["overall_pass"] - arm1["overall_pass"],
            "regex_parsing_pass_delta": (
                arm2["by_specialist"]["regex_parsing"]["pass"] - arm1["by_specialist"]["regex_parsing"]["pass"]
            ),
        },
    }
    out_json = args.out_dir / "step3_roster_comparison_qa13_live.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"delta": report["delta"], "arm1": arm1["by_specialist"], "arm2": arm2["by_specialist"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
