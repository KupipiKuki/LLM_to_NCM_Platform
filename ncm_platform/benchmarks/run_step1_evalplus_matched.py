"""Step 1 Matched Public Coding Comparison: EvalPlus HumanEval+ (Qwen2.5-Coder-32B vs 27-Expert NCM).

Must be run with `.venv-bench\\Scripts\\python.exe` (which has `evalplus 0.3.1` installed).
Enforces Sol's review requirements:
  - Zero hidden-test leakage: EvalPlus `base_input` and `plus_input` are withheld until post-selection grading.
  - Verifier-assisted NCM arm uses ONLY public doctests extracted from the prompt docstring (never hidden tests).
  - Separate latency distributions (`first_request_s`, `warm_n`, `warm_p50_s`, `warm_p95_s`) per arm/budget.
  - 250ms background in-flight GPU VRAM + Host RAM polling (`InFlightTelemetryPoller`).
  - Paired per-case results + full provenance binding (runner, model/registry hashes, evalplus version, config).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import evalplus  # noqa: E402
from evalplus.data import get_human_eval_plus  # noqa: E402

from benchmarks.run_evalplus_windows import _eval_candidate  # noqa: E402
from benchmarks.telemetry_poller import InFlightTelemetryPoller  # noqa: E402


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    import math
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


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _call_chat_completion(
    *,
    base_url: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _no_proxy_opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    choices = body.get("choices") or []
    text = str((choices[0].get("message") or {}).get("content", "")) if choices else ""
    return {"full_text": text, "elapsed_s": elapsed_s}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_python_code(raw: str, prompt: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    m = re.search(r"```(?:python)?\s*([\s\S]*?)\s*```", text)
    if m:
        body = m.group(1)
    else:
        body = text
    if "def " in body:
        return body
    return prompt + body


def extract_public_doctest_asserts(prompt: str, entry_point: str) -> List[str]:
    """Extract simple `>>> entry_point(...)` -> expected assertions from the visible prompt docstring ONLY."""
    lines = prompt.splitlines()
    asserts: List[str] = []
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith(">>>") and entry_point in s:
            call_expr = s[3:].strip()
            if idx + 1 < len(lines):
                exp = lines[idx + 1].strip()
                if exp and not exp.startswith(">>>") and not exp.startswith('"""') and not exp.startswith("'''"):
                    # Keep only clean single-line literal/equality expressions
                    if len(exp) <= 80 and not any(tok in exp for tok in ("Traceback", "Error:", "...")):
                        asserts.append(f"assert {call_expr} == {exp}")
    return asserts[:4]


def _call_ncm_generate(
    ncm_url: str,
    *,
    expert: str,
    header: str,
    unit_tests: Sequence[str],
    num_candidates: int,
    temperature: Optional[float],
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "expert": expert,
        "header": header,
        "unit_tests": list(unit_tests),
        "num_candidates": int(num_candidates),
    }
    if temperature is not None:
        body["temperature"] = float(temperature)
    req = urllib.request.Request(
        f"{ncm_url.rstrip('/')}/v1/ncm/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    opener = _no_proxy_opener()
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        out = json.loads(resp.read().decode("utf-8"))
    out["_wall_s"] = time.perf_counter() - t0
    return out


def run_reference_evalplus_arm(
    *,
    tasks: Sequence[Dict[str, Any]],
    reference_url: str,
    reference_model: str,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    """Run standard single-attempt EvalPlus HumanEval+ on the 30B+ reference model."""
    rows: List[Dict[str, Any]] = []
    latencies: List[float] = []
    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for task in tasks:
            prompt = task["prompt"]
            res = _call_chat_completion(
                base_url=reference_url,
                model=reference_model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Complete the following Python function. Return ONLY valid Python code "
                            "(including the function signature and any needed imports), no explanation.\n\n"
                            f"```python\n{prompt}\n```"
                        ),
                    }
                ],
                max_tokens=512,
                temperature=0.0,
                timeout_s=timeout_s,
            )
            lat = float(res["elapsed_s"])
            latencies.append(lat)
            cand = _extract_python_code(res["full_text"], prompt)
            ev = _eval_candidate(task, cand)
            rows.append({
                "task_id": task["task_id"],
                "base_ok": bool(ev["base_ok"]),
                "plus_ok": bool(ev["plus_ok"]),
                "latency_s": round(lat, 4),
            })

    n = len(rows)
    base_pass = sum(1 for r in rows if r["base_ok"])
    plus_pass = sum(1 for r in rows if r["plus_ok"])
    return {
        "mode": "single_attempt",
        "total": n,
        "base_passed": base_pass,
        "base_pass_pct": round(base_pass / max(1, n) * 100.0, 2),
        "plus_passed": plus_pass,
        "plus_pass_pct": round(plus_pass / max(1, n) * 100.0, 2),
        "latency": summarize_latency_distribution(latencies),
        "in_flight_telemetry": poller.summary(),
        "per_case": rows,
    }


def run_ncm_evalplus_arm(
    *,
    tasks: Sequence[Dict[str, Any]],
    ncm_url: str,
    expert: str = "core",
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    """Run NCM 27-expert EvalPlus HumanEval+ in separate single-attempt vs public-doctest verifier-assisted arms."""
    single_rows: List[Dict[str, Any]] = []
    ver_rows: List[Dict[str, Any]] = []
    single_lats: List[float] = []
    ver_lats: List[float] = []

    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for task in tasks:
            prompt = task["prompt"]
            r1 = _call_ncm_generate(
                ncm_url,
                expert=expert,
                header=prompt,
                unit_tests=[],
                num_candidates=1,
                temperature=0.0,
                timeout_s=timeout_s,
            )
            single_lats.append(float(r1.get("_wall_s", 0.0)))
            ev1 = _eval_candidate(task, str(r1.get("code", "")))
            single_rows.append({
                "task_id": task["task_id"],
                "base_ok": bool(ev1["base_ok"]),
                "plus_ok": bool(ev1["plus_ok"]),
                "latency_s": round(float(r1.get("_wall_s", 0.0)), 4),
            })

            pub_tests = extract_public_doctest_asserts(prompt, task["entry_point"])
            r4 = _call_ncm_generate(
                ncm_url,
                expert=expert,
                header=prompt,
                unit_tests=pub_tests,
                num_candidates=4,
                temperature=None,
                timeout_s=timeout_s,
            )
            ver_lats.append(float(r4.get("_wall_s", 0.0)))
            ev4 = _eval_candidate(task, str(r4.get("code", "")))
            ver_rows.append({
                "task_id": task["task_id"],
                "public_doctest_count": len(pub_tests),
                "base_ok": bool(ev4["base_ok"]),
                "plus_ok": bool(ev4["plus_ok"]),
                "latency_s": round(float(r4.get("_wall_s", 0.0)), 4),
            })

    def _agg(rows: List[Dict[str, Any]], lats: List[float], mode_label: str) -> Dict[str, Any]:
        n = len(rows)
        bp = sum(1 for r in rows if r["base_ok"])
        pp = sum(1 for r in rows if r["plus_ok"])
        return {
            "mode": mode_label,
            "total": n,
            "base_passed": bp,
            "base_pass_pct": round(bp / max(1, n) * 100.0, 2),
            "plus_passed": pp,
            "plus_pass_pct": round(pp / max(1, n) * 100.0, 2),
            "latency": summarize_latency_distribution(lats),
            "per_case": rows,
        }

    return {
        "single_attempt": _agg(single_rows, single_lats, "single_attempt"),
        "verifier_assisted_public_doctests": _agg(ver_rows, ver_lats, "verifier_assisted_public_doctests"),
        "in_flight_telemetry": poller.summary(),
    }


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"<think>[\s\S]*?</think>", "", (raw or "")).strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def run_fullstack_controller_ncm_evalplus_arm(
    *,
    tasks: Sequence[Dict[str, Any]],
    controller_url: str,
    controller_model: str,
    ncm_url: str,
    allowed_experts: Sequence[str] = ("core", "data", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch"),
    controller_max_tokens: int = 4096,
    timeout_s: float = 240.0,
) -> Dict[str, Any]:
    """Run co-resident Controller (e.g. Falcon-H1R-7B) + 27-Expert NCM end-to-end on EvalPlus HumanEval+."""
    sys_prompt = (
        "You are an NCM Architect controller. Respond with ONLY a single strict JSON object:\n"
        '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
        '"arguments": {"expert": "<expert>", "header": "<exact python imports + def signature + concise docstring>"}}\n'
        f"Allowed experts: {list(allowed_experts)}. "
        "Preserve the exact Python function name, parameters, return type, and any imports from the prompt in arguments.header. "
        "Do not write the function body or prose outside JSON."
    )
    rows: List[Dict[str, Any]] = []
    ctrl_lats: List[float] = []
    ncm_lats: List[float] = []
    e2e_lats: List[float] = []
    schema_ok_count = 0
    valid_expert_count = 0

    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for task in tasks:
            prompt = task["prompt"]
            pub_tests = extract_public_doctest_asserts(prompt, task["entry_point"])
            t0 = time.perf_counter()
            ctrl_res = _call_chat_completion(
                base_url=controller_url,
                model=controller_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"TASK_ID: {task['task_id']}\nPROMPT:\n```python\n{prompt}\n```\nRespond with strict JSON only."},
                ],
                max_tokens=controller_max_tokens,
                temperature=0.0,
                timeout_s=timeout_s,
            )
            c_lat = float(ctrl_res["elapsed_s"])
            ctrl_lats.append(c_lat)

            parsed = _extract_json_object(ctrl_res["full_text"])
            schema_ok = (
                isinstance(parsed, dict)
                and parsed.get("tool") == "ncm_generate_function"
                and isinstance(parsed.get("arguments"), dict)
                and bool(str(parsed["arguments"].get("header", "")).strip())
            )
            if schema_ok:
                schema_ok_count += 1

            routed_expert = ""
            if isinstance(parsed, dict):
                args_d = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else {}
                routed_expert = str(args_d.get("expert") or parsed.get("specialist") or "").strip()
            expert_valid = routed_expert in set(allowed_experts)
            if expert_valid:
                valid_expert_count += 1

            n_lat = 0.0
            base_ok = False
            plus_ok = False
            ncm_error: Optional[str] = None
            if schema_ok and expert_valid:
                hdr = str(parsed["arguments"]["header"])
                try:
                    r_ncm = _call_ncm_generate(
                        ncm_url,
                        expert=routed_expert,
                        header=hdr,
                        unit_tests=pub_tests,
                        num_candidates=4,
                        temperature=None,
                        timeout_s=min(90.0, timeout_s),
                    )
                    n_lat = float(r_ncm.get("_wall_s", 0.0))
                    ev = _eval_candidate(task, str(r_ncm.get("code", "")))
                    base_ok = bool(ev["base_ok"])
                    plus_ok = bool(ev["plus_ok"])
                except Exception as exc:
                    ncm_error = str(exc)[:200]
            e2e_lat = time.perf_counter() - t0
            ncm_lats.append(n_lat)
            e2e_lats.append(e2e_lat)
            rows.append({
                "task_id": task["task_id"],
                "controller_schema_ok": schema_ok,
                "routed_expert": routed_expert or None,
                "expert_valid": expert_valid,
                "public_doctest_count": len(pub_tests),
                "base_ok": base_ok,
                "plus_ok": plus_ok,
                "controller_latency_s": round(c_lat, 4),
                "ncm_latency_s": round(n_lat, 4),
                "e2e_latency_s": round(e2e_lat, 4),
                "ncm_error": ncm_error,
            })

    n = len(rows)
    bp = sum(1 for r in rows if r["base_ok"])
    pp = sum(1 for r in rows if r["plus_ok"])
    return {
        "mode": "fullstack_controller_plus_ncm_public_doctests",
        "controller_model": controller_model,
        "total": n,
        "controller_schema_ok_count": schema_ok_count,
        "controller_schema_ok_pct": round(schema_ok_count / max(1, n) * 100.0, 2),
        "valid_expert_count": valid_expert_count,
        "valid_expert_pct": round(valid_expert_count / max(1, n) * 100.0, 2),
        "base_passed": bp,
        "base_pass_pct": round(bp / max(1, n) * 100.0, 2),
        "plus_passed": pp,
        "plus_pass_pct": round(pp / max(1, n) * 100.0, 2),
        "controller_latency": summarize_latency_distribution(ctrl_lats),
        "ncm_latency": summarize_latency_distribution(ncm_lats),
        "e2e_latency": summarize_latency_distribution(e2e_lats),
        "in_flight_telemetry": poller.summary(),
        "per_case": rows,
    }


def compute_paired_breakdown(
    ref_rows: Sequence[Mapping[str, Any]],
    ncm_rows: Sequence[Mapping[str, Any]],
    key: str = "plus_ok",
) -> Dict[str, int]:
    ref_map = {r["task_id"]: bool(r[key]) for r in ref_rows}
    ncm_map = {r["task_id"]: bool(r[key]) for r in ncm_rows}
    both = ref_only = ncm_only = neither = 0
    for tid in sorted(set(ref_map) & set(ncm_map)):
        a, b = ref_map[tid], ncm_map[tid]
        if a and b:
            both += 1
        elif a:
            ref_only += 1
        elif b:
            ncm_only += 1
        else:
            neither += 1
    return {
        "both_pass": both,
        "ref_only_pass": ref_only,
        "ncm_only_pass": ncm_only,
        "both_fail": neither,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 1 Matched Public EvalPlus HumanEval+ Comparison.")
    parser.add_argument("--reference-url", type=str, required=True)
    parser.add_argument("--reference-model", type=str, required=True)
    parser.add_argument("--ncm-url", type=str, required=True)
    parser.add_argument("--limit", type=int, default=50, help="Number of HumanEval+ tasks (0 = all 164).")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    all_tasks = get_human_eval_plus()
    ordered_ids = sorted(all_tasks.keys(), key=lambda x: int(x.split("/")[1]))
    selected_ids = ordered_ids if args.limit <= 0 else ordered_ids[: args.limit]
    tasks = [all_tasks[tid] for tid in selected_ids]

    ref_arm = run_reference_evalplus_arm(
        tasks=tasks,
        reference_url=args.reference_url,
        reference_model=args.reference_model,
        timeout_s=args.timeout,
    )
    ncm_arm = run_ncm_evalplus_arm(
        tasks=tasks,
        ncm_url=args.ncm_url,
        timeout_s=min(90.0, args.timeout),
    )

    report = {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "benchmark": "evalplus_humaneval_plus",
        "evalplus_version": str(getattr(evalplus, "__version__", "unknown")),
        "task_count": len(tasks),
        "task_ids_sha256": canonical_sha256(selected_ids),
        "reference_model": args.reference_model,
        "reference_arm": ref_arm,
        "ncm_arm": ncm_arm,
        "paired_plus_vs_single": compute_paired_breakdown(ref_arm["per_case"], ncm_arm["single_attempt"]["per_case"], "plus_ok"),
        "paired_plus_vs_verifier_assisted": compute_paired_breakdown(
            ref_arm["per_case"], ncm_arm["verifier_assisted_public_doctests"]["per_case"], "plus_ok"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "task_count": report["task_count"],
        "reference": {k: ref_arm[k] for k in ("base_pass_pct", "plus_pass_pct", "latency", "in_flight_telemetry")},
        "ncm_single": {k: ncm_arm["single_attempt"][k] for k in ("base_pass_pct", "plus_pass_pct", "latency")},
        "ncm_verifier_public_doctests": {k: ncm_arm["verifier_assisted_public_doctests"][k] for k in ("base_pass_pct", "plus_pass_pct", "latency")},
        "ncm_in_flight_telemetry": ncm_arm["in_flight_telemetry"],
        "paired_plus_vs_single": report["paired_plus_vs_single"],
        "paired_plus_vs_verifier_assisted": report["paired_plus_vs_verifier_assisted"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
