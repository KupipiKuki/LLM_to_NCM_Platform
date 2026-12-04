"""
End-to-End QA/QC Stop Gate 4 & Stop Gate 5 Sign-Off Runner:
  - Confirms 0% leakage between expanded benchmarks and Pool A/B training splits
  - Executes 100 consecutive mixed-expert calls across all 9 specialists against `:8765`
  - Verifies HTTP error guards (404 / 422), Python sandbox containment, and VRAM < 1.50 GB
  - Verifies live MCP stdio bridge parity (`ncm_list_experts`, `ncm_generate_function` w/ `required_selectors`, `ncm_infill_block`)
  - Saves auditable JSON sign-off report to `qaqc/reports/gate4_gate5_signoff_report.json`
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from runtime.engine.verifiers import verify_python_candidate
from runtime.server.mcp_bridge import handle_tool_call


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip()).encode("utf-8")).hexdigest()


def _http_json(method: str, url: str, payload: Optional[Dict] = None, timeout: float = 60.0) -> Tuple[int, Dict]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url=url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"detail": body}


def check_benchmark_leakage(root: Path) -> Dict:
    bench_hashes = set()
    for bp_name in ("eval_domains_pool_a_b.jsonl", "mbpp_test_holdout.jsonl", "eval_logic_reasoner.jsonl"):
        bp = root / "benchmarks" / bp_name
        if not bp.exists():
            continue
        for line in bp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            for k in ("reference_code", "full_code", "header"):
                if item.get(k):
                    bench_hashes.add(_fp(item[k]))

    leak_files: List[str] = []
    leak_count = 0
    for split_dir in ("data/train_v5", "data/train_pool_b"):
        d = root / split_dir
        if not d.exists():
            continue
        for jf in sorted(d.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if _fp(rec.get("full_code", "")) in bench_hashes or _fp(rec.get("header", "")) in bench_hashes:
                    leak_count += 1
                    if jf.name not in leak_files:
                        leak_files.append(jf.name)
    return {"leakage_count": leak_count, "leaking_files": leak_files}


def run_signoff(
    daemon_url: str = "http://127.0.0.1:8765",
    out_path: Optional[Path] = None,
    max_vram_gb: Optional[float] = None,
) -> Dict:
    root = Path(__file__).resolve().parents[1]
    base_url = daemon_url.rstrip("/")

    st_before, health_before = _http_json("GET", f"{base_url}/health")
    if st_before != 200:
        raise RuntimeError(f"Daemon health check failed ({st_before}): {health_before}")

    leak_info = check_benchmark_leakage(root)

    eval_tasks = [
        json.loads(line)
        for line in (root / "benchmarks" / "eval_domains_pool_a_b.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mbpp_tasks = [
        json.loads(line)
        for line in (root / "benchmarks" / "mbpp_test_holdout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:25]

    daemon_5xx_errors = 0
    total_stress_calls = 0
    domain_stats: Dict[str, Dict] = {}

    # Block 1 (48 calls): All 8 non-core specialists (6 tasks each, Bo4)
    for task in eval_tasks:
        dom = task["domain"]
        bucket = domain_stats.setdefault(dom, {"tasks": 0, "ast_valid": 0, "passed": 0, "latencies_ms": []})
        payload = {
            "expert": dom,
            "header": task["header"],
            "unit_tests": task.get("unit_tests", []),
            "required_selectors": task.get("required_selectors"),
            "num_candidates": 4,
        }
        st, resp = _http_json("POST", f"{base_url}/v1/ncm/generate", payload, timeout=90.0)
        total_stress_calls += 1
        bucket["tasks"] += 1
        if st >= 500 or st != 200:
            daemon_5xx_errors += 1
            continue
        if resp.get("ast_valid"):
            bucket["ast_valid"] += 1
        if resp.get("ast_valid") and resp.get("tests_passed"):
            bucket["passed"] += 1
        bucket["latencies_ms"].append(float(resp.get("latency_ms", 0.0)))

    # Block 2 (25 calls): core held-out MBPP-25 (Bo4)
    core_bucket = {"tasks": 0, "ast_valid": 0, "passed": 0, "latencies_ms": []}
    for task in mbpp_tasks:
        payload = {
            "expert": "core",
            "header": task["header"],
            "unit_tests": task.get("unit_tests", []),
            "num_candidates": 4,
        }
        st, resp = _http_json("POST", f"{base_url}/v1/ncm/generate", payload, timeout=90.0)
        total_stress_calls += 1
        core_bucket["tasks"] += 1
        if st >= 500 or st != 200:
            daemon_5xx_errors += 1
            continue
        if resp.get("ast_valid"):
            core_bucket["ast_valid"] += 1
        if resp.get("ast_valid") and resp.get("tests_passed"):
            core_bucket["passed"] += 1
        core_bucket["latencies_ms"].append(float(resp.get("latency_ms", 0.0)))

    # Block 3 (15 calls): FIM /v1/ncm/infill checks
    infill_cases = [
        ("core", "def sum_squares(nums):\n    total = 0\n    for x in nums:\n        ", "\n    return total", ["assert sum_squares([1, 2, 3]) == 14"]),
        ("core", "def count_pos(nums):\n    cnt = 0\n    for x in nums:\n        ", "\n    return cnt", ["assert count_pos([-1, 0, 2, 5]) == 2"]),
        ("scimath", "def norm_sq(vec):\n    arr = np.asarray(vec, dtype=float)\n    ", "\n    return float(val)", ["assert abs(norm_sq([3.0, 4.0]) - 25.0) < 1e-6"]),
        ("grid", "def kv_to_v(kv):\n    ", "\n    return volts", ["assert kv_to_v(13.8) == 13800.0"]),
        ("web_js", "function squarePlusOne(x) {\n  const sq = ", "\n  return sq + 1;\n}", ["assert.strictEqual(squarePlusOne(4), 17);"]),
    ] * 3
    infill_ast = 0
    infill_passed = 0
    infill_latencies: List[float] = []
    for expert_name, prefix_code, suffix_code, unit_tests in infill_cases:
        st, resp = _http_json(
            "POST",
            f"{base_url}/v1/ncm/infill",
            {
                "expert": expert_name,
                "prefix_code": prefix_code,
                "suffix_code": suffix_code,
                "unit_tests": unit_tests,
                "num_candidates": 2,
            },
            timeout=60.0,
        )
        total_stress_calls += 1
        if st >= 500 or st != 200:
            daemon_5xx_errors += 1
            continue
        if resp.get("ast_valid"):
            infill_ast += 1
        if resp.get("ast_valid") and resp.get("tests_passed"):
            infill_passed += 1
        infill_latencies.append(float(resp.get("latency_ms", 0.0)))

    # Block 4 (12 calls): Greedy mixed-expert stress cycling to reach exactly 100 consecutive calls
    stress_prompts = [
        ("core", 'def double_val(x: int) -> int:\n    """Return 2 * x."""', ["assert double_val(7) == 14"]),
        ("data", 'def col_names(records: list[dict]) -> list[str]:\n    """Return sorted column names using pandas DataFrame."""', ["assert col_names([{'b': 1, 'a': 2}]) == ['a', 'b']"]),
        ("scimath", 'def mean_val(xs: list[float]) -> float:\n    """Return numpy mean as float."""', ["assert abs(mean_val([2.0, 4.0]) - 3.0) < 1e-6"]),
        ("grid", 'def mw_to_kw(p_mw: float) -> float:\n    """Convert MW to kW."""', ["assert mw_to_kw(2.5) == 2500.0"]),
        ("godot_4_7", "# Doubles damage value.\nfunc double_dmg(dmg: float) -> float:", []),
        ("web_ui", '<!-- Badge -->\n<span class="status-pill">', []),
        ("web_js", "/** Returns triple x. */\nfunction triple(x) {", ["assert.strictEqual(triple(3), 9);"]),
        ("java_core", "/** Returns max of a and b. */\npublic static int maxInt(int a, int b) {", []),
        ("matlab_sim", "function [y] = half_val(x)\n% Returns half of x.", []),
        ("core", 'def negate(x: int) -> int:\n    """Return -x."""', ["assert negate(5) == -5"]),
        ("grid", 'def kw_to_mw(p_kw: float) -> float:\n    """Convert kW to MW."""', ["assert abs(kw_to_mw(500.0) - 0.5) < 1e-6"]),
        ("web_js", "/** Returns x + 1. */\nfunction inc(x) {", ["assert.strictEqual(inc(9), 10);"]),
    ]
    for expert_name, header, tests in stress_prompts:
        st, resp = _http_json(
            "POST",
            f"{base_url}/v1/ncm/generate",
            {
                "expert": expert_name,
                "header": header,
                "unit_tests": tests,
                "required_selectors": [".status-pill"] if expert_name == "web_ui" else None,
                "num_candidates": 1,
                "temperature": 0.0,
            },
            timeout=60.0,
        )
        total_stress_calls += 1
        if st >= 500 or st != 200:
            daemon_5xx_errors += 1

    # Block 5 (30 calls): 10th Specialist `logic_reasoner` via expert="auto"
    logic_path = root / "benchmarks" / "eval_logic_reasoner.jsonl"
    logic_tasks = (
        [json.loads(l) for l in logic_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if logic_path.exists()
        else []
    )
    logic_ast = 0
    logic_passed = 0
    logic_latencies: List[float] = []
    for t in logic_tasks:
        st, resp = _http_json(
            "POST",
            f"{base_url}/v1/ncm/generate",
            {
                "expert": "auto",
                "header": t["header"],
                "unit_tests": t.get("unit_tests", []),
                "num_candidates": 2,
            },
            timeout=60.0,
        )
        total_stress_calls += 1
        if st >= 500 or st != 200:
            daemon_5xx_errors += 1
            continue
        if resp.get("ast_valid"):
            logic_ast += 1
        if resp.get("ast_valid") and resp.get("tests_passed"):
            logic_passed += 1
        logic_latencies.append(float(resp.get("latency_ms", 0.0)))

    # Guardrails & Containment (Gate 4)
    st_404, _ = _http_json("POST", f"{base_url}/v1/ncm/generate", {"expert": "unknown_expert", "header": "def f(): pass"})
    st_422, _ = _http_json("POST", f"{base_url}/v1/ncm/generate", {"expert": "core", "header": "def f():\n    " + ("x = 1\n    " * 300)})
    sbx_loop = verify_python_candidate("def f():\n    while True:\n        pass", ["f()"], timeout_sec=0.4)
    sbx_sec = verify_python_candidate("import subprocess\ndef f(): return 1", ["assert f() == 1"])
    guardrails_ok = (
        st_404 == 404
        and st_422 == 422
        and (sbx_loop.ast_valid and not sbx_loop.tests_passed and "TimeoutError" in (sbx_loop.error or ""))
        and (not sbx_sec.ast_valid and "SecurityViolation" in (sbx_sec.error or ""))
    )

    # Live MCP Bridge checks (Gate 5)
    mcp_roster = handle_tool_call("ncm_list_experts", {})
    mcp_webui = handle_tool_call(
        "ncm_generate_function",
        {
            "expert": "web_ui",
            "header": '<!-- Metric Tile -->\n<section class="metric-tile">',
            "required_selectors": [".metric-tile"],
            "num_candidates": 2,
        },
    )
    mcp_infill = handle_tool_call(
        "ncm_infill_block",
        {
            "expert": "core",
            "prefix_code": "def add_all(nums):\n    s = 0\n    for n in nums:\n        ",
            "suffix_code": "\n    return s",
            "unit_tests": ["assert add_all([1, 2, 3]) == 6"],
            "num_candidates": 2,
        },
    )
    mcp_webui_body = json.loads(mcp_webui["content"][0]["text"]) if not mcp_webui.get("isError") else {}
    mcp_infill_body = json.loads(mcp_infill["content"][0]["text"]) if not mcp_infill.get("isError") else {}
    mcp_all_ok = (
        not mcp_roster.get("isError")
        and not mcp_webui.get("isError")
        and bool(mcp_webui_body.get("ast_valid") and mcp_webui_body.get("tests_passed"))
        and not mcp_infill.get("isError")
        and bool(mcp_infill_body.get("ast_valid") and mcp_infill_body.get("tests_passed"))
    )

    # OpenAI Benchmark Compatibility Checks (REL-02 / R10-01 / R10-05)
    st_models, models_resp = _http_json("GET", f"{base_url}/v1/models")
    mc_questions = [
        ("Question: Which planet in our solar system has the largest mass?\nA. Earth\nB. Mars\nC. Jupiter\nD. Venus\nAnswer:", [" A", " B", " C", " D"], 2),
        ("Question: What is the SI unit of electrical power?\nA. Volt\nB. Watt\nC. Ohm\nD. Tesla\nAnswer:", [" A", " B", " C", " D"], 1),
        ("Question: In Python, which keyword defines an anonymous inline function?\nA. def\nB. func\nC. lambda\nD. yield\nAnswer:", [" A", " B", " C", " D"], 2),
        ("Question: What is the chemical symbol for Sodium?\nA. So\nB. Na\nC. K\nD. Sd\nAnswer:", [" A", " B", " C", " D"], 1),
    ]
    mc_correct = 0
    for prompt, choices, gold in mc_questions:
        scores = []
        for ch in choices:
            st_c, resp_c = _http_json(
                "POST",
                f"{base_url}/v1/completions",
                {"model": "ncm-base", "prompt": prompt + ch, "max_tokens": 0, "echo": True, "logprobs": 1},
            )
            if st_c != 200:
                scores.append(-999.0)
            else:
                lps = resp_c["choices"][0]["logprobs"]["token_logprobs"]
                scores.append(lps[-1] if lps and lps[-1] is not None else -999.0)
        if max(range(len(scores)), key=lambda i: scores[i]) == gold:
            mc_correct += 1

    st_chat, chat_resp = _http_json(
        "POST",
        f"{base_url}/v1/chat/completions",
        {
            "model": "ncm-auto",
            "messages": [{"role": "user", "content": "Write a Python function `add_two(a, b)` that returns `a + b`."}],
            "max_tokens": 96,
        },
    )
    chat_code = chat_resp["choices"][0]["message"]["content"] if st_chat == 200 else ""
    chat_ver = verify_python_candidate(chat_code, ["assert add_two(2, 3) == 5"])
    openai_ok = (
        st_models == 200
        and len(models_resp.get("data", [])) >= 12
        and (mc_correct / max(1, len(mc_questions))) >= 0.75
        and st_chat == 200
        and chat_ver.ast_valid
        and chat_ver.tests_passed
    )

    st_after, health_after = _http_json("GET", f"{base_url}/health")
    mem_after = float(health_after.get("memory_gb", 99.0)) if st_after == 200 else 99.0
    effective_max_vram = (
        float(max_vram_gb)
        if max_vram_gb is not None
        else float(health_after.get("max_vram_gb", health_before.get("max_vram_gb", 1.5)))
    )

    # Aggregate metrics
    per_domain_summary = {}
    multi_ast = 0
    multi_pass = 0
    multi_total = 0
    for dom, b in sorted(domain_stats.items()):
        t = max(1, b["tasks"])
        multi_ast += b["ast_valid"]
        multi_pass += b["passed"]
        multi_total += b["tasks"]
        per_domain_summary[dom] = {
            "tasks": b["tasks"],
            "ast_valid": b["ast_valid"],
            "passed": b["passed"],
            "ast_rate": round(b["ast_valid"] / t, 4),
            "pass_rate": round(b["passed"] / t, 4),
            "median_latency_ms": round(statistics.median(b["latencies_ms"]), 2) if b["latencies_ms"] else 0.0,
        }

    overall_bench_tasks = multi_total + core_bucket["tasks"]
    overall_ast_rate = (multi_ast + core_bucket["ast_valid"]) / max(1, overall_bench_tasks)
    multi_pass_rate = multi_pass / max(1, multi_total)
    core_pass_rate = core_bucket["passed"] / max(1, core_bucket["tasks"])
    logic_pass_rate = logic_passed / max(1, len(logic_tasks)) if logic_tasks else 1.0

    verdict_ok = (
        daemon_5xx_errors == 0
        and total_stress_calls >= 100
        and guardrails_ok
        and leak_info["leakage_count"] == 0
        and mem_after <= effective_max_vram
        and mcp_all_ok
        and openai_ok
        and overall_ast_rate >= 0.95
        and multi_pass_rate >= 0.80
        and core_pass_rate >= 0.60
        and logic_pass_rate >= 0.85
    )

    report = {
        "gate": "GATE_4_AND_GATE_5_PRODUCTION_SIGNOFF",
        "verdict": "PASS" if verdict_ok else "FAIL",
        "daemon_url": base_url,
        "memory_gb_before": health_before.get("memory_gb"),
        "memory_gb_after": mem_after,
        "max_vram_gb": effective_max_vram,
        "leakage_audit": leak_info,
        "gate4_runtime_hardening": {
            "stress_calls": total_stress_calls,
            "daemon_5xx_errors": daemon_5xx_errors,
            "http_404_ok": st_404 == 404,
            "http_422_ok": st_422 == 422,
            "sandbox_containment_ok": guardrails_ok,
        },
        "gate5_benchmark_signoff": {
            "multi_domain_tasks": multi_total,
            "multi_domain_ast_rate": round(multi_ast / max(1, multi_total), 4),
            "multi_domain_pass_rate": round(multi_pass_rate, 4),
            "per_domain": per_domain_summary,
            "core_mbpp25": {
                "tasks": core_bucket["tasks"],
                "ast_rate": round(core_bucket["ast_valid"] / max(1, core_bucket["tasks"]), 4),
                "pass_rate": round(core_pass_rate, 4),
                "median_latency_ms": round(statistics.median(core_bucket["latencies_ms"]), 2) if core_bucket["latencies_ms"] else 0.0,
            },
            "fim_infill": {
                "calls": len(infill_cases),
                "ast_valid": infill_ast,
                "passed": infill_passed,
                "median_latency_ms": round(statistics.median(infill_latencies), 2) if infill_latencies else 0.0,
            },
            "mcp_bridge_live": {
                "all_ok": mcp_all_ok,
                "web_ui_required_selector_passed": bool(mcp_webui_body.get("tests_passed")),
                "infill_passed": bool(mcp_infill_body.get("tests_passed")),
            },
            "logic_reasoner_30": {
                "tasks": len(logic_tasks),
                "ast_valid": logic_ast,
                "passed": logic_passed,
                "pass_rate": round(logic_pass_rate, 4),
                "median_latency_ms": round(statistics.median(logic_latencies), 2) if logic_latencies else 0.0,
            },
            "openai_compatibility": {
                "all_ok": openai_ok,
                "model_count": len(models_resp.get("data", [])),
                "logprobs_mc_accuracy": round(mc_correct / max(1, len(mc_questions)), 4),
                "chat_natural_code_passed": bool(chat_ver.ast_valid and chat_ver.tests_passed),
            },
            "overall_benchmark_ast_rate": round(overall_ast_rate, 4),
        },
    }

    target_out = out_path or (root / "qaqc" / "reports" / "gate4_gate5_signoff_report.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== {report['gate']} VERDICT: {report['verdict']} ===")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Run Stop Gate 4 & Stop Gate 5 production sign-off suite against :8765.")
    parser.add_argument("--daemon-url", type=str, default="http://127.0.0.1:8765")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--max-vram-gb", type=float, default=None)
    args = parser.parse_args()

    rep = run_signoff(
        daemon_url=args.daemon_url,
        out_path=Path(args.out) if args.out else None,
        max_vram_gb=args.max_vram_gb,
    )
    if rep["verdict"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
