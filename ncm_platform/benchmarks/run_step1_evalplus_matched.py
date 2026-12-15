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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import evalplus  # noqa: E402
from evalplus.data import get_human_eval_plus, get_mbpp_plus  # noqa: E402

from benchmarks.evalplus_isolated_grader import (  # noqa: E402
    compute_file_sha256,
    export_evalplus_samples_jsonl,
    grade_candidate_isolated,
    load_official_groundtruth,
)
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
    response_format: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if response_format is not None:
        payload["response_format"] = dict(response_format)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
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
    expected_output: Mapping[str, Any],
    reference_url: str,
    reference_model: str,
    timeout_s: float = 180.0,
    samples_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run standard single-attempt EvalPlus on the 30B+ reference model with isolated grading & aligned timing."""
    rows: List[Dict[str, Any]] = []
    req_latencies: List[float] = []
    grade_latencies: List[float] = []
    exported_samples: List[Dict[str, str]] = []
    failure_count = 0
    timeout_count = 0
    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for task in tasks:
            prompt = task["prompt"]
            cand = ""
            req_err: Optional[str] = None
            t0 = time.perf_counter()
            try:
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
                cand = _extract_python_code(res["full_text"], prompt)
            except Exception as exc:
                lat = time.perf_counter() - t0
                req_err = f"{type(exc).__name__}:{exc}"[:180]
                failure_count += 1
                if "timed out" in req_err.lower() or "timeout" in req_err.lower():
                    timeout_count += 1
            req_latencies.append(lat)
            exported_samples.append({"task_id": task["task_id"], "solution": cand})
            ev = grade_candidate_isolated(
                task=task,
                cand_code=cand,
                expected_entry=expected_output[task["task_id"]],
            )
            grade_latencies.append(float(ev["grading_s"]))
            if ev["status"] == "timeout":
                timeout_count += 1
            rows.append({
                "task_id": task["task_id"],
                "base_ok": bool(ev["base_ok"]),
                "plus_ok": bool(ev["plus_ok"]),
                "status": ev["status"],
                "error": req_err or ev["error"],
                "request_to_candidate_s": round(lat, 4),
                "grading_s": round(float(ev["grading_s"]), 4),
            })

    samples_meta = export_evalplus_samples_jsonl(samples_out, exported_samples) if samples_out else None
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
        "failure_count": failure_count,
        "timeout_count": timeout_count,
        "latency": summarize_latency_distribution(req_latencies),
        "request_to_candidate_latency": summarize_latency_distribution(req_latencies),
        "grading_latency": summarize_latency_distribution(grade_latencies),
        "in_flight_telemetry": poller.summary(),
        "exported_samples": samples_meta,
        "per_case": rows,
    }


def run_ncm_evalplus_arm(
    *,
    tasks: Sequence[Dict[str, Any]],
    expected_output: Mapping[str, Any],
    ncm_url: str,
    expert: str = "core",
    timeout_s: float = 90.0,
    single_samples_out: Optional[Path] = None,
    verifier_samples_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run NCM 27-expert EvalPlus in separate single-attempt vs public-doctest verifier-assisted arms."""
    single_rows: List[Dict[str, Any]] = []
    ver_rows: List[Dict[str, Any]] = []
    single_lats: List[float] = []
    ver_lats: List[float] = []
    single_grade_lats: List[float] = []
    ver_grade_lats: List[float] = []
    single_samples: List[Dict[str, str]] = []
    ver_samples: List[Dict[str, str]] = []
    single_fail = single_to = ver_fail = ver_to = 0

    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for task in tasks:
            prompt = task["prompt"]
            tid = task["task_id"]
            # Single-attempt (N=1, blind)
            code1 = ""
            err1: Optional[str] = None
            t0 = time.perf_counter()
            try:
                r1 = _call_ncm_generate(
                    ncm_url,
                    expert=expert,
                    header=prompt,
                    unit_tests=[],
                    num_candidates=1,
                    temperature=0.0,
                    timeout_s=timeout_s,
                )
                lat1 = float(r1.get("_wall_s", 0.0))
                code1 = str(r1.get("code", ""))
            except Exception as exc:
                lat1 = time.perf_counter() - t0
                err1 = f"{type(exc).__name__}:{exc}"[:180]
                single_fail += 1
                if "timeout" in err1.lower() or "timed out" in err1.lower():
                    single_to += 1
            single_lats.append(lat1)
            single_samples.append({"task_id": tid, "solution": code1})
            ev1 = grade_candidate_isolated(task=task, cand_code=code1, expected_entry=expected_output[tid])
            single_grade_lats.append(float(ev1["grading_s"]))
            if ev1["status"] == "timeout":
                single_to += 1
            single_rows.append({
                "task_id": tid,
                "base_ok": bool(ev1["base_ok"]),
                "plus_ok": bool(ev1["plus_ok"]),
                "status": ev1["status"],
                "error": err1 or ev1["error"],
                "request_to_candidate_s": round(lat1, 4),
                "grading_s": round(float(ev1["grading_s"]), 4),
            })

            # Verifier-assisted (N=4, public doctests ONLY)
            pub_tests = extract_public_doctest_asserts(prompt, task["entry_point"])
            code4 = ""
            err4: Optional[str] = None
            t1 = time.perf_counter()
            try:
                r4 = _call_ncm_generate(
                    ncm_url,
                    expert=expert,
                    header=prompt,
                    unit_tests=pub_tests,
                    num_candidates=4,
                    temperature=None,
                    timeout_s=timeout_s,
                )
                lat4 = float(r4.get("_wall_s", 0.0))
                code4 = str(r4.get("code", ""))
            except Exception as exc:
                lat4 = time.perf_counter() - t1
                err4 = f"{type(exc).__name__}:{exc}"[:180]
                ver_fail += 1
                if "timeout" in err4.lower() or "timed out" in err4.lower():
                    ver_to += 1
            ver_lats.append(lat4)
            ver_samples.append({"task_id": tid, "solution": code4})
            ev4 = grade_candidate_isolated(task=task, cand_code=code4, expected_entry=expected_output[tid])
            ver_grade_lats.append(float(ev4["grading_s"]))
            if ev4["status"] == "timeout":
                ver_to += 1
            ver_rows.append({
                "task_id": tid,
                "public_doctest_count": len(pub_tests),
                "base_ok": bool(ev4["base_ok"]),
                "plus_ok": bool(ev4["plus_ok"]),
                "status": ev4["status"],
                "error": err4 or ev4["error"],
                "request_to_candidate_s": round(lat4, 4),
                "grading_s": round(float(ev4["grading_s"]), 4),
            })

    def _agg(
        rows: List[Dict[str, Any]],
        lats: List[float],
        glats: List[float],
        mode_label: str,
        fails: int,
        tos: int,
        samples_meta: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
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
            "failure_count": fails,
            "timeout_count": tos,
            "latency": summarize_latency_distribution(lats),
            "request_to_candidate_latency": summarize_latency_distribution(lats),
            "grading_latency": summarize_latency_distribution(glats),
            "exported_samples": samples_meta,
            "per_case": rows,
        }

    s_meta = export_evalplus_samples_jsonl(single_samples_out, single_samples) if single_samples_out else None
    v_meta = export_evalplus_samples_jsonl(verifier_samples_out, ver_samples) if verifier_samples_out else None
    return {
        "single_attempt": _agg(single_rows, single_lats, single_grade_lats, "single_attempt", single_fail, single_to, s_meta),
        "verifier_assisted_public_doctests": _agg(
            ver_rows, ver_lats, ver_grade_lats, "verifier_assisted_public_doctests", ver_fail, ver_to, v_meta
        ),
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


def resolve_authoritative_specialist(
    parsed: Optional[Mapping[str, Any]],
    allowed_experts: Sequence[str],
) -> Tuple[bool, Optional[str], str]:
    """Enforce single authoritative `specialist` field; reject explicit conflicts with `arguments.expert`."""
    if not isinstance(parsed, Mapping):
        return False, None, "invalid_json"
    top_spec = str(parsed.get("specialist") or "").strip()
    args_d = parsed.get("arguments") if isinstance(parsed.get("arguments"), Mapping) else {}
    arg_exp = str(args_d.get("expert") or "").strip()
    if top_spec and arg_exp and top_spec != arg_exp:
        return False, None, f"conflict_specialist_vs_expert:{top_spec}!={arg_exp}"
    chosen = top_spec or arg_exp
    if not chosen:
        return False, None, "missing_specialist"
    if chosen not in set(allowed_experts):
        return False, chosen, f"unregistered_specialist:{chosen}"
    return True, chosen, "ok"


def run_fullstack_controller_ncm_evalplus_arm(
    *,
    tasks: Sequence[Dict[str, Any]],
    expected_output: Mapping[str, Any],
    controller_url: str,
    controller_model: str,
    ncm_url: str,
    allowed_experts: Sequence[str] = ("core", "algo_competitive", "data", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch"),
    contract_mode: str = "authoritative_specialist_immutable_signature",
    controller_max_tokens: int = 4096,
    timeout_s: float = 240.0,
    samples_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run co-resident Controller + 27-Expert NCM end-to-end on EvalPlus with aligned timing & isolated grading."""
    if contract_mode == "authoritative_specialist_immutable_signature":
        sys_prompt = (
            "You are an NCM Architect controller. Respond with ONLY a single strict JSON object:\n"
            '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
            '"arguments": {"guidance": "<concise 1-sentence implementation hint under 40 words>"}}\n'
            f"Allowed specialists: {list(allowed_experts)}. "
            "Do NOT rewrite the function signature or imports (the runtime preserves them verbatim). "
            "Do NOT emit prose outside JSON."
        )
    else:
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
    ncm_dispatched_lats: List[float] = []
    e2e_req_lats: List[float] = []
    grade_lats: List[float] = []
    exported_samples: List[Dict[str, str]] = []

    schema_ok_count = 0
    valid_expert_count = 0
    conflict_rejected_count = 0
    dispatched_count = 0
    undispatched_count = 0
    failure_count = 0
    timeout_count = 0

    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for task in tasks:
            tid = task["task_id"]
            prompt = task["prompt"]
            pub_tests = extract_public_doctest_asserts(prompt, task["entry_point"])

            t_ctrl0 = time.perf_counter()
            ctrl_err: Optional[str] = None
            raw_ctrl_text = ""
            try:
                ctrl_res = _call_chat_completion(
                    base_url=controller_url,
                    model=controller_model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"TASK_ID: {tid}\nPROMPT:\n```python\n{prompt}\n```\nRespond with strict JSON only."},
                    ],
                    max_tokens=controller_max_tokens,
                    temperature=0.0,
                    timeout_s=timeout_s,
                )
                c_lat = float(ctrl_res["elapsed_s"])
                raw_ctrl_text = ctrl_res["full_text"]
            except Exception as exc:
                c_lat = time.perf_counter() - t_ctrl0
                ctrl_err = f"{type(exc).__name__}:{exc}"[:180]
                failure_count += 1
                if "timeout" in ctrl_err.lower() or "timed out" in ctrl_err.lower():
                    timeout_count += 1
            ctrl_lats.append(c_lat)

            parsed = _extract_json_object(raw_ctrl_text)
            if contract_mode == "authoritative_specialist_immutable_signature":
                schema_ok = (
                    isinstance(parsed, dict)
                    and parsed.get("tool") == "ncm_generate_function"
                    and isinstance(parsed.get("arguments"), dict)
                )
            else:
                schema_ok = (
                    isinstance(parsed, dict)
                    and parsed.get("tool") == "ncm_generate_function"
                    and isinstance(parsed.get("arguments"), dict)
                    and bool(str(parsed["arguments"].get("header", "")).strip())
                )
            if schema_ok:
                schema_ok_count += 1

            expert_valid, routed_expert, dispatch_reason = resolve_authoritative_specialist(parsed, allowed_experts)
            if dispatch_reason.startswith("conflict_specialist_vs_expert"):
                conflict_rejected_count += 1
            if expert_valid:
                valid_expert_count += 1

            dispatched = False
            n_lat: Optional[float] = None
            cand_code = ""
            ncm_error: Optional[str] = None
            if schema_ok and expert_valid and routed_expert:
                dispatched = True
                dispatched_count += 1
                if contract_mode == "authoritative_specialist_immutable_signature":
                    # Preserve verbatim prompt (imports + signature + docstring); append optional guidance comment safely
                    guidance = str((parsed or {}).get("arguments", {}).get("guidance") or "").strip().replace("\n", " ")[:200]
                    hdr = f"{prompt.rstrip()}\n    # Guidance: {guidance}\n" if guidance else prompt
                else:
                    hdr = str(parsed["arguments"]["header"])
                t_ncm0 = time.perf_counter()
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
                    n_lat = float(r_ncm.get("_wall_s", time.perf_counter() - t_ncm0))
                    cand_code = str(r_ncm.get("code", ""))
                except Exception as exc:
                    n_lat = time.perf_counter() - t_ncm0
                    ncm_error = f"{type(exc).__name__}:{exc}"[:180]
                    failure_count += 1
                    if "timeout" in ncm_error.lower() or "timed out" in ncm_error.lower():
                        timeout_count += 1
                ncm_dispatched_lats.append(n_lat)
            else:
                undispatched_count += 1

            # Request-to-candidate latency EXCLUDES offline grading
            e2e_req_s = c_lat + (n_lat if n_lat is not None else 0.0)
            e2e_req_lats.append(e2e_req_s)
            exported_samples.append({"task_id": tid, "solution": cand_code})

            if dispatched and cand_code:
                ev = grade_candidate_isolated(task=task, cand_code=cand_code, expected_entry=expected_output[tid])
                g_lat = float(ev["grading_s"])
                if ev["status"] == "timeout":
                    timeout_count += 1
                base_ok = bool(ev["base_ok"])
                plus_ok = bool(ev["plus_ok"])
                status = ev["status"]
                grade_err = ev["error"]
            else:
                g_lat = 0.0
                base_ok = False
                plus_ok = False
                status = "undispatched" if not dispatched else "fail"
                grade_err = dispatch_reason if not dispatched else (ncm_error or "empty_candidate")
            grade_lats.append(g_lat)

            rows.append({
                "task_id": tid,
                "controller_schema_ok": schema_ok,
                "routed_expert": routed_expert,
                "expert_valid": expert_valid,
                "dispatch_reason": dispatch_reason,
                "dispatched": dispatched,
                "public_doctest_count": len(pub_tests),
                "base_ok": base_ok,
                "plus_ok": plus_ok,
                "status": status,
                "error": ctrl_err or ncm_error or grade_err,
                "controller_latency_s": round(c_lat, 4),
                "ncm_latency_s": round(n_lat, 4) if n_lat is not None else None,
                "e2e_request_to_candidate_s": round(e2e_req_s, 4),
                "grading_s": round(g_lat, 4),
            })

    samples_meta = export_evalplus_samples_jsonl(samples_out, exported_samples) if samples_out else None
    n = len(rows)
    bp = sum(1 for r in rows if r["base_ok"])
    pp = sum(1 for r in rows if r["plus_ok"])
    return {
        "mode": f"fullstack_{contract_mode}",
        "contract_mode": contract_mode,
        "controller_model": controller_model,
        "controller_max_tokens": controller_max_tokens,
        "total": n,
        "controller_schema_ok_count": schema_ok_count,
        "controller_schema_ok_pct": round(schema_ok_count / max(1, n) * 100.0, 2),
        "valid_expert_count": valid_expert_count,
        "valid_expert_pct": round(valid_expert_count / max(1, n) * 100.0, 2),
        "conflict_rejected_count": conflict_rejected_count,
        "dispatched_count": dispatched_count,
        "undispatched_count": undispatched_count,
        "failure_count": failure_count,
        "timeout_count": timeout_count,
        "base_passed": bp,
        "base_pass_pct": round(bp / max(1, n) * 100.0, 2),
        "plus_passed": pp,
        "plus_pass_pct": round(pp / max(1, n) * 100.0, 2),
        "controller_latency": summarize_latency_distribution(ctrl_lats),
        "ncm_latency_dispatched_only": summarize_latency_distribution(ncm_dispatched_lats),
        "e2e_request_to_candidate_latency": summarize_latency_distribution(e2e_req_lats),
        "grading_latency": summarize_latency_distribution(grade_lats),
        "in_flight_telemetry": poller.summary(),
        "exported_samples": samples_meta,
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
    parser = argparse.ArgumentParser(description="Step 1 Matched Public EvalPlus Comparison (HumanEval+ / MBPP+).")
    parser.add_argument("--dataset", choices=("humaneval", "mbpp"), default="humaneval")
    parser.add_argument("--reference-url", type=str, required=True)
    parser.add_argument("--reference-model", type=str, required=True)
    parser.add_argument("--ncm-url", type=str, required=True)
    parser.add_argument("--limit", type=int, default=50, help="Number of tasks (0 = all).")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    all_tasks = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
    gt_bundle = load_official_groundtruth(args.dataset, all_tasks)
    ordered_ids = sorted(all_tasks.keys(), key=lambda x: int(x.split("/")[1]))
    selected_ids = ordered_ids if args.limit <= 0 else ordered_ids[: args.limit]
    tasks = [all_tasks[tid] for tid in selected_ids]

    samples_dir = args.out.parent / f"{args.out.stem}_samples"
    ref_arm = run_reference_evalplus_arm(
        tasks=tasks,
        expected_output=gt_bundle["expected_output"],
        reference_url=args.reference_url,
        reference_model=args.reference_model,
        timeout_s=args.timeout,
        samples_out=samples_dir / "reference.jsonl",
    )
    ncm_arm = run_ncm_evalplus_arm(
        tasks=tasks,
        expected_output=gt_bundle["expected_output"],
        ncm_url=args.ncm_url,
        timeout_s=min(90.0, args.timeout),
        single_samples_out=samples_dir / "ncm_single.jsonl",
        verifier_samples_out=samples_dir / "ncm_verifier_public.jsonl",
    )

    report = {
        "schema_version": 2,
        "generated_at": _utc_now(),
        "benchmark": f"evalplus_{args.dataset}_plus",
        "evalplus_version": str(getattr(evalplus, "__version__", "unknown")),
        "dataset_hash": gt_bundle["dataset_hash"],
        "runner_sha256": compute_file_sha256(Path(__file__)),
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
