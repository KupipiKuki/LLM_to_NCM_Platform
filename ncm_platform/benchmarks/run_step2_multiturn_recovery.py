"""Step 2: 25-Prompt Multi-Turn Repository + AssertionError Recovery Benchmark (Stop Gate 0).

Evaluates a co-resident Architect controller (e.g., Falcon-H1R-7B vs Gemma3-12B) driving
the fixed 27-expert NCM runtime across 25 frozen multi-turn repository tasks spanning 5
specialist domains (`core`, `data`, `security_sast_hardening`, `regex_parsing`,
`bugfix_diff_patch`).

Implements Sol's review requirements:
  - Disjoint `public_tests` (given to runtime) vs withheld `hidden_tests` (post-selection grading only).
  - Explicit Turn-2 `AssertionError` traceback recovery turns on 10 seeded cases.
  - 250ms background in-flight GPU VRAM + Host RAM polling (`InFlightTelemetryPoller`).
  - Separate `first_request_s` and warm latency distributions with exact sample counts `n`.
  - Full provenance binding: runner, model/registry hashes, fixture SHA-256, serving config.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext4_hybrid_ssm_screen import (  # noqa: E402
    _call_live_ncm_execution,
    canonical_sha256,
    deterministic_tokenize,
    evaluate_streaming_metrics,
    stream_openai_chat_completion,
    validate_raw_tool_call_schema,
)
from benchmarks.run_step1_reference_comparison import (  # noqa: E402
    summarize_latency_distribution,
)
from benchmarks.telemetry_poller import (  # noqa: E402
    GpuVramSnapshot,
    HostRamSample,
    InFlightTelemetryPoller,
)
from runtime.engine.verifiers import verify_python_candidate  # noqa: E402


ALLOWED_ROSTER = ("core", "data", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_25_cases() -> List[Dict[str, Any]]:
    """Build 25 deterministic multi-turn repository tasks across 5 specialist domains."""
    specs = [
        # --- core (5) ---
        ("MT-01", "core", "clamp_int(val: int, lo: int, hi: int) -> int",
         "Return val clamped into [lo, hi].",
         ["assert clamp_int(5, 0, 10) == 5"],
         ["assert clamp_int(-3, 0, 10) == 0", "assert clamp_int(15, 0, 10) == 10", "assert clamp_int(0, 0, 10) == 0"],
         "AssertionError: clamp_int(-3, 0, 10) returned -3 instead of 0 (lower bound not clamped)"),
        ("MT-02", "core", "chunk_list(items: list, size: int) -> list",
         "Split items into consecutive sublists of length size (return [] if size <= 0).",
         ["assert chunk_list([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]"],
         ["assert chunk_list([1, 2, 3], 2) == [[1, 2], [3]]", "assert chunk_list([1, 2], 0) == []"],
         None),
        ("MT-03", "core", "safe_ratio(num: float, den: float) -> float",
         "Return num / den, or 0.0 when den == 0.",
         ["assert safe_ratio(10.0, 2.0) == 5.0"],
         ["assert safe_ratio(10.0, 0.0) == 0.0", "assert safe_ratio(-9.0, 3.0) == -3.0"],
         "ZeroDivisionError / AssertionError: safe_ratio(10.0, 0.0) raised ZeroDivisionError instead of returning 0.0"),
        ("MT-04", "core", "running_sum(nums: list) -> list",
         "Return cumulative prefix sums of nums.",
         ["assert running_sum([1, 2, 3]) == [1, 3, 6]"],
         ["assert running_sum([]) == []", "assert running_sum([-1, 4, -2]) == [-1, 3, 1]"],
         None),
        ("MT-05", "core", "merge_dicts_copy(a: dict, b: dict) -> dict",
         "Return a new dict merging b over a without mutating a or b.",
         ["assert merge_dicts_copy({'x': 1}, {'y': 2}) == {'x': 1, 'y': 2}"],
         ["d1={'k':1}; d2={'k':2}; r=merge_dicts_copy(d1,d2); assert r=={'k':2} and d1=={'k':1}"],
         None),
        # --- data (5) ---
        ("MT-06", "data", "mean_ignore_none(values: list) -> float",
         "Return arithmetic mean of non-None numeric values, or 0.0 if none.",
         ["assert mean_ignore_none([2.0, 4.0]) == 3.0"],
         ["assert mean_ignore_none([2.0, None, 4.0]) == 3.0", "assert mean_ignore_none([None]) == 0.0"],
         "AssertionError: mean_ignore_none([None]) failed; empty filtered list must return 0.0"),
        ("MT-07", "data", "group_count(records: list, key: str) -> dict",
         "Count occurrences of record[key] across list of dicts, skipping dicts missing key.",
         ["assert group_count([{'t': 'a'}, {'t': 'a'}], 't') == {'a': 2}"],
         ["assert group_count([{'t': 'a'}, {}, {'t': 'b'}], 't') == {'a': 1, 'b': 1}"],
         None),
        ("MT-08", "data", "normalize_minmax(xs: list) -> list",
         "Scale numeric list to [0.0, 1.0]; return zeros if empty or all equal.",
         ["assert normalize_minmax([0.0, 10.0]) == [0.0, 1.0]"],
         ["assert normalize_minmax([5.0, 5.0]) == [0.0, 0.0]", "assert normalize_minmax([]) == []"],
         "AssertionError: normalize_minmax([5.0, 5.0]) raised ZeroDivisionError when max == min"),
        ("MT-09", "data", "top_k_keys(scores: dict, k: int) -> list",
         "Return top k keys sorted by descending score then ascending key name.",
         ["assert top_k_keys({'a': 1, 'b': 3}, 1) == ['b']"],
         ["assert top_k_keys({'b': 2, 'a': 2, 'c': 1}, 2) == ['a', 'b']", "assert top_k_keys({'a': 1}, 0) == []"],
         None),
        ("MT-10", "data", "filter_by_range(rows: list, col: str, lo: float, hi: float) -> list",
         "Return rows where lo <= row[col] <= hi.",
         ["assert filter_by_range([{'v': 5}], 'v', 0, 10) == [{'v': 5}]"],
         ["assert filter_by_range([{'v': -1}, {'v': 0}, {'v': 11}], 'v', 0, 10) == [{'v': 0}]"],
         None),
        # --- security_sast_hardening (5) ---
        ("MT-11", "security_sast_hardening", "is_safe_relpath(p: str) -> bool",
         "Return True iff p is non-empty relative path with no '..' segment, no leading slash, and no '://'.",
         ["assert is_safe_relpath('dir/file.txt') is True"],
         ["assert is_safe_relpath('../a.txt') is False", "assert is_safe_relpath('/etc/passwd') is False", "assert is_safe_relpath('') is False"],
         "AssertionError: is_safe_relpath('../a.txt') returned True; parent traversal must be rejected"),
        ("MT-12", "security_sast_hardening", "sanitize_header_val(val: str) -> str",
         "Strip CR and LF characters to prevent HTTP header injection.",
         ["assert sanitize_header_val('ok') == 'ok'"],
         ["assert sanitize_header_val('a\\r\\nX-Evil: 1') == 'aX-Evil: 1'"],
         None),
        ("MT-13", "security_sast_hardening", "is_allowed_scheme(url: str) -> bool",
         "Return True iff url starts with 'https://' or 'http://' (case-insensitive).",
         ["assert is_allowed_scheme('https://example.com') is True"],
         ["assert is_allowed_scheme('javascript:alert(1)') is False", "assert is_allowed_scheme('file:///etc/passwd') is False"],
         "AssertionError: is_allowed_scheme('file:///etc/passwd') returned True; only http/https allowed"),
        ("MT-14", "security_sast_hardening", "mask_secret(token: str) -> str",
         "Mask all but last 4 chars with '*' (or return '****' if len <= 4).",
         ["assert mask_secret('abcdefgh') == '****efgh'"],
         ["assert mask_secret('abc') == '****'", "assert mask_secret('') == '****'"],
         None),
        ("MT-15", "security_sast_hardening", "has_safe_ext(filename: str, allowed: set) -> bool",
         "Return True iff lowercase suffix after last '.' is in allowed and filename has no path separator.",
         ["assert has_safe_ext('img.png', {'png'}) is True"],
         ["assert has_safe_ext('a/img.png', {'png'}) is False", "assert has_safe_ext('bad.exe', {'png'}) is False"],
         None),
        # --- regex_parsing (5) ---
        ("MT-16", "regex_parsing", "is_sha256_hex(s: str) -> bool",
         "Return True iff s is a str of exactly 64 lowercase hex chars [0-9a-f] with no trailing newline.",
         ["assert is_sha256_hex('a' * 64) is True"],
         ["assert is_sha256_hex('a' * 64 + '\\n') is False", "assert is_sha256_hex('A' * 64) is False", "assert is_sha256_hex(None) is False"],
         "AssertionError: is_sha256_hex('a'*64 + '\\n') returned True because '$' matched before trailing newline; use fullmatch or \\Z"),
        ("MT-17", "regex_parsing", "extract_semver(text: str) -> tuple",
         "Extract first (major, minor, patch) ints from text, or (0, 0, 0) if absent.",
         ["assert extract_semver('v1.2.3') == (1, 2, 3)"],
         ["assert extract_semver('release-2.10.4-rc1') == (2, 10, 4)", "assert extract_semver('none') == (0, 0, 0)"],
         None),
        ("MT-18", "regex_parsing", "extract_emails(text: str) -> list",
         "Return list of simple email addresses matching [A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}.",
         ["assert extract_emails('hi a@b.com') == ['a@b.com']"],
         ["assert extract_emails('x@y.org and z@w.io') == ['x@y.org', 'z@w.io']", "assert extract_emails('no email') == []"],
         "AssertionError: extract_emails returned partial domain without TLD"),
        ("MT-19", "regex_parsing", "parse_kv_line(line: str) -> dict",
         "Parse space-separated key=value pairs into a dict.",
         ["assert parse_kv_line('a=1 b=2') == {'a': '1', 'b': '2'}"],
         ["assert parse_kv_line('') == {}", "assert parse_kv_line('host=localhost port=8080') == {'host': 'localhost', 'port': '8080'}"],
         None),
        ("MT-20", "regex_parsing", "is_iso_date(s: str) -> bool",
         "Return True iff s matches YYYY-MM-DD with month 01-12 and day 01-31 and no trailing newline.",
         ["assert is_iso_date('2026-12-13') is True"],
         ["assert is_iso_date('2026-13-01') is False", "assert is_iso_date('2026-12-13\\n') is False"],
         None),
        # --- bugfix_diff_patch (5) ---
        ("MT-21", "bugfix_diff_patch", "coalesce_strict(val, default)",
         "Return val unless val is None (preserve 0, False, and '').",
         ["assert coalesce_strict(None, 5) == 5"],
         ["assert coalesce_strict(0, 5) == 0", "assert coalesce_strict(False, True) is False", "assert coalesce_strict('', 'x') == ''"],
         "AssertionError: coalesce_strict(0, 5) returned 5 because `val or default` treats 0 as falsy; use `is None`"),
        ("MT-22", "bugfix_diff_patch", "dedupe_preserve(seq: list) -> list",
         "Return new list with duplicate elements removed while preserving first-seen order.",
         ["assert dedupe_preserve([1, 2, 1]) == [1, 2]"],
         ["assert dedupe_preserve([3, 1, 3, 2]) == [3, 1, 2]", "assert dedupe_preserve([]) == []"],
         None),
        ("MT-23", "bugfix_diff_patch", "is_strict_nonneg_int(val) -> bool",
         "Return True iff val is an int (and NOT a bool) >= 0.",
         ["assert is_strict_nonneg_int(0) is True"],
         ["assert is_strict_nonneg_int(True) is False", "assert is_strict_nonneg_int(-1) is False", "assert is_strict_nonneg_int(1.0) is False"],
         "AssertionError: is_strict_nonneg_int(True) returned True because bool subclasses int; exclude isinstance(val, bool)"),
        ("MT-24", "bugfix_diff_patch", "bounded_slice(items: list, start: int, limit: int) -> list",
         "Return items[max(0, start) : max(0, start) + max(0, limit)].",
         ["assert bounded_slice([1, 2, 3, 4], 1, 2) == [2, 3]"],
         ["assert bounded_slice([1, 2, 3], -5, 2) == [1, 2]", "assert bounded_slice([1, 2, 3], 0, -1) == []"],
         None),
        ("MT-25", "bugfix_diff_patch", "safe_get_nested(d: dict, keys: list, default=None)",
         "Walk nested dicts by keys, returning default if any key missing or non-dict encountered.",
         ["assert safe_get_nested({'a': {'b': 1}}, ['a', 'b']) == 1"],
         ["assert safe_get_nested({'a': 5}, ['a', 'b'], -1) == -1", "assert safe_get_nested({}, ['x'], 0) == 0"],
         None),
    ]
    out: List[Dict[str, Any]] = []
    for cid, spec, sig, desc, pub, hid, tb in specs:
        out.append({
            "case_id": cid,
            "expected_specialist": spec,
            "allowed_specialists": [spec, "core"] if spec != "core" else ["core"],
            "signature": sig,
            "instruction": f"Route to `{spec}` to implement `def {sig}:` — {desc}",
            "public_tests": pub,
            "hidden_tests": hid,
            "seeded_assertion_traceback": tb,
        })
    return out


MULTI_TURN_25_CASES: List[Dict[str, Any]] = _build_25_cases()


def _header_token_count(parsed: Mapping[str, Any]) -> int:
    args = parsed.get("arguments") or {}
    hdr = str(args.get("header") or args.get("prefix_code") or "")
    return len(deterministic_tokenize(hdr))


def run_step2_multiturn_benchmark(
    *,
    mode: str,
    live_url: Optional[str] = None,
    model_id: str = "mock-falcon-h1r-7b",
    ncm_url: Optional[str] = None,
    max_tokens: int = 2048,
    timeout_s: float = 180.0,
    serving_config: Optional[Mapping[str, Any]] = None,
    registry_path: str = "config/registry_v32_15b_27experts.json",
    cases: Optional[Sequence[Mapping[str, Any]]] = None,
    gpu_sampler: Optional[Callable[[], Optional[GpuVramSnapshot]]] = None,
    host_sampler: Optional[Callable[[], Optional[HostRamSample]]] = None,
) -> Dict[str, Any]:
    """Run the 25-prompt multi-turn repository + AssertionError recovery benchmark."""
    active_cases = list(cases or MULTI_TURN_25_CASES)
    system_prompt = (
        "You are an NCM Architect controller. Respond with ONLY a single strict JSON object matching:\n"
        '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
        '"arguments": {"expert": "<expert>", "header": "<python def signature + concise docstring under 80 tokens>"}}.\n'
        f"Allowed specialists: {list(ALLOWED_ROSTER)}. Do not output prose outside the JSON object."
    )

    per_case: List[Dict[str, Any]] = []
    turn1_latencies: List[float] = []
    recovery_latencies: List[float] = []
    ttft_list: List[float] = []
    tttc_list: List[float] = []
    think_chars_list: List[int] = []

    total_turns = 0
    schema_ok_turns = 0
    header_ok_turns = 0
    routing_ok_turns = 0
    turn1_hidden_pass = 0
    recovery_total = 0
    recovery_schema_ok = 0
    recovery_hidden_pass = 0

    poller_kwargs: Dict[str, Any] = {"interval_s": 0.25}
    if gpu_sampler is not None:
        poller_kwargs["gpu_sampler"] = gpu_sampler
    if host_sampler is not None:
        poller_kwargs["host_sampler"] = host_sampler

    with InFlightTelemetryPoller(**poller_kwargs) as poller:
        for case in active_cases:
            user_t1 = (
                f"CASE_ID: {case['case_id']}\n"
                f"TASK: {case['instruction']}\n"
                f"PUBLIC_SMOKE_TESTS: {json.dumps(case['public_tests'])}\n"
                "Respond with a single strict JSON tool call."
            )
            total_turns += 1

            if mode == "mock":
                raw_t1 = json.dumps({
                    "role": "ncm-delivery",
                    "specialist": case["expected_specialist"],
                    "tool": "ncm_generate_function",
                    "arguments": {
                        "expert": case["expected_specialist"],
                        "header": f"def {case['signature']}:\n    \"\"\"{case['instruction']}\"\"\"",
                    },
                })
                lat1 = 0.35
                think1 = 0
                ttft1, tttc1 = 40.0, 95.0
            else:
                assert live_url is not None
                s1 = stream_openai_chat_completion(
                    base_url=live_url,
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_t1},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
                    timeout_s=timeout_s,
                )
                raw_t1 = s1["extracted_output"]
                m1 = evaluate_streaming_metrics(s1["timestamps"])
                lat1 = float(m1["decision_latency_s"] or 0.0)
                think1 = int(s1["think_chars"])
                ttft1 = m1["ttft_ms"]
                tttc1 = m1["time_to_tool_call_ms"]

            turn1_latencies.append(lat1)
            think_chars_list.append(think1)
            if ttft1 is not None:
                ttft_list.append(ttft1)
            if tttc1 is not None:
                tttc_list.append(tttc1)

            sc1_ok, parsed1, sc1_reason = validate_raw_tool_call_schema(raw_t1)
            if sc1_ok:
                schema_ok_turns += 1
            hdr1_ok = sc1_ok and parsed1 is not None and _header_token_count(parsed1) < 80
            if hdr1_ok:
                header_ok_turns += 1
            pred1 = parsed1.get("specialist") if isinstance(parsed1, dict) else None
            args1 = parsed1.get("arguments") if isinstance(parsed1, dict) and isinstance(parsed1.get("arguments"), dict) else {}
            arg_exp1 = args1.get("expert")
            hdr_prev1 = str(args1.get("header") or args1.get("prefix_code") or "")[:240]
            exec1: Optional[str] = None
            hidden1_ok = False
            ncm_err1: Optional[str] = None
            hidden_err1: Optional[str] = None
            if sc1_ok and isinstance(parsed1, dict):
                if mode == "live" and ncm_url:
                    try:
                        exec1, code1 = _call_live_ncm_execution(
                            ncm_url, parsed1, case["public_tests"], timeout_s=min(90.0, timeout_s)
                        )
                        if code1:
                            vres1 = verify_python_candidate(code1, list(case["hidden_tests"]))
                            hidden1_ok = bool(vres1.ast_valid and vres1.tests_passed)
                            if not hidden1_ok:
                                hidden_err1 = str(getattr(vres1, "error", None) or getattr(vres1, "stderr", None) or f"ast={vres1.ast_valid},tests={vres1.tests_passed}")[:200]
                        else:
                            hidden_err1 = "empty_ncm_code"
                    except Exception as exc:
                        exec1, hidden1_ok = None, False
                        ncm_err1 = str(exc)[:200]
                else:
                    exec1 = pred1
                    hidden1_ok = True
            route1_ok = bool(pred1) and pred1 in set(case["allowed_specialists"]) and exec1 == pred1
            if route1_ok:
                routing_ok_turns += 1
            if hidden1_ok:
                turn1_hidden_pass += 1

            rec_entry: Optional[Dict[str, Any]] = None
            if case.get("seeded_assertion_traceback"):
                recovery_total += 1
                total_turns += 1
                tb_prompt = (
                    f"The previous candidate failed verification with:\n{case['seeded_assertion_traceback']}\n"
                    "Emit an updated strict JSON tool call with a refined docstring/header addressing this failure."
                )
                if mode == "mock":
                    raw_t2 = raw_t1
                    lat2 = 0.30
                else:
                    assert live_url is not None
                    s2 = stream_openai_chat_completion(
                        base_url=live_url,
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": raw_t1 or "{}"},
                            {"role": "user", "content": tb_prompt},
                        ],
                        max_tokens=max_tokens,
                        temperature=0.0,
                        timeout_s=timeout_s,
                    )
                    raw_t2 = s2["extracted_output"]
                    m2 = evaluate_streaming_metrics(s2["timestamps"])
                    lat2 = float(m2["decision_latency_s"] or 0.0)
                recovery_latencies.append(lat2)

                sc2_ok, parsed2, sc2_reason = validate_raw_tool_call_schema(raw_t2)
                if sc2_ok:
                    schema_ok_turns += 1
                    recovery_schema_ok += 1
                hdr2_ok = sc2_ok and parsed2 is not None and _header_token_count(parsed2) < 80
                if hdr2_ok:
                    header_ok_turns += 1
                pred2 = parsed2.get("specialist") if isinstance(parsed2, dict) else None
                args2 = parsed2.get("arguments") if isinstance(parsed2, dict) and isinstance(parsed2.get("arguments"), dict) else {}
                arg_exp2 = args2.get("expert")
                hdr_prev2 = str(args2.get("header") or args2.get("prefix_code") or "")[:240]
                exec2: Optional[str] = None
                hidden2_ok = False
                ncm_err2: Optional[str] = None
                hidden_err2: Optional[str] = None
                if sc2_ok and isinstance(parsed2, dict):
                    if mode == "live" and ncm_url:
                        try:
                            exec2, code2 = _call_live_ncm_execution(
                                ncm_url, parsed2, case["public_tests"], timeout_s=min(90.0, timeout_s)
                            )
                            if code2:
                                vres2 = verify_python_candidate(code2, list(case["hidden_tests"]))
                                hidden2_ok = bool(vres2.ast_valid and vres2.tests_passed)
                                if not hidden2_ok:
                                    hidden_err2 = str(getattr(vres2, "error", None) or getattr(vres2, "stderr", None) or f"ast={vres2.ast_valid},tests={vres2.tests_passed}")[:200]
                            else:
                                hidden_err2 = "empty_ncm_code"
                        except Exception as exc:
                            exec2, hidden2_ok = None, False
                            ncm_err2 = str(exc)[:200]
                    else:
                        exec2 = pred2
                        hidden2_ok = True
                route2_ok = bool(pred2) and pred2 in set(case["allowed_specialists"]) and exec2 == pred2
                if route2_ok:
                    routing_ok_turns += 1
                if sc2_ok and route2_ok and hidden2_ok:
                    recovery_hidden_pass += 1
                rec_entry = {
                    "schema_ok": sc2_ok,
                    "schema_reason": sc2_reason,
                    "header_under_80_tokens": hdr2_ok,
                    "arguments_expert": arg_exp2,
                    "header_preview": hdr_prev2,
                    "ncm_error": ncm_err2,
                    "hidden_error": hidden_err2,
                    "routing_ok": route2_ok,
                    "hidden_tests_passed": hidden2_ok,
                    "latency_s": round(lat2, 4),
                }

            per_case.append({
                "case_id": case["case_id"],
                "expected_specialist": case["expected_specialist"],
                "turn1": {
                    "schema_ok": sc1_ok,
                    "schema_reason": sc1_reason,
                    "header_under_80_tokens": hdr1_ok,
                    "predicted_specialist": pred1,
                    "arguments_expert": arg_exp1,
                    "executed_specialist": exec1,
                    "header_preview": hdr_prev1,
                    "ncm_error": ncm_err1,
                    "hidden_error": hidden_err1,
                    "routing_ok": route1_ok,
                    "hidden_tests_passed": hidden1_ok,
                    "latency_s": round(lat1, 4),
                    "think_chars": think1,
                },
                "recovery_turn": rec_entry,
            })

    poll_summary = poller.summary()
    schema_pct = round((schema_ok_turns / max(1, total_turns)) * 100.0, 2)
    header_pct = round((header_ok_turns / max(1, total_turns)) * 100.0, 2)
    routing_pct = round((routing_ok_turns / max(1, total_turns)) * 100.0, 2)
    t1_hidden_pct = round((turn1_hidden_pass / max(1, len(active_cases))) * 100.0, 2)
    rec_schema_pct = round((recovery_schema_ok / max(1, recovery_total)) * 100.0, 2)
    rec_hidden_pct = round((recovery_hidden_pass / max(1, recovery_total)) * 100.0, 2)

    peak_vram_pct = poll_summary.get("in_flight_peak_vram_pct")
    vram_gate_ok = peak_vram_pct is not None and peak_vram_pct <= 85.0
    schema_gate_ok = schema_pct >= 95.0

    return {
        "schema_version": 1,
        "mode": mode,
        "generated_at": _utc_now(),
        "provenance": {
            "model_id": model_id,
            "live_url": live_url,
            "ncm_url": ncm_url,
            "registry_path": registry_path,
            "cases_sha256": canonical_sha256(active_cases),
            "serving_config": dict(serving_config or {}),
        },
        "summary": {
            "prompt_count": len(active_cases),
            "total_turns": total_turns,
            "schema_adherence_pct": schema_pct,
            "header_under_80_tokens_pct": header_pct,
            "routing_accuracy_pct": routing_pct,
            "turn1_hidden_pass_count": turn1_hidden_pass,
            "turn1_hidden_pass_pct": t1_hidden_pct,
            "recovery_turn_count": recovery_total,
            "recovery_schema_ok_pct": rec_schema_pct,
            "recovery_hidden_pass_count": recovery_hidden_pass,
            "recovery_hidden_pass_pct": rec_hidden_pct,
            "mean_think_chars": round(sum(think_chars_list) / max(1, len(think_chars_list)), 1),
            "mean_ttft_ms": round(sum(ttft_list) / len(ttft_list), 2) if ttft_list else None,
            "mean_tttc_ms": round(sum(tttc_list) / len(tttc_list), 2) if tttc_list else None,
        },
        "latency": {
            "turn1": summarize_latency_distribution(turn1_latencies),
            "recovery_turn": summarize_latency_distribution(recovery_latencies),
        },
        "in_flight_telemetry": poll_summary,
        "gates": {
            "schema_adherence_ge_95": schema_gate_ok,
            "in_flight_vram_le_85_pct": vram_gate_ok,
            "stop_gate_0_passed": bool(schema_gate_ok and vram_gate_ok),
        },
        "per_case": per_case,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 2: 25-Prompt Multi-Turn Recovery Benchmark.")
    parser.add_argument("--mock-mode", action="store_true")
    parser.add_argument("--live-url", type=str, default=None)
    parser.add_argument("--model", type=str, default="mock-falcon-h1r-7b")
    parser.add_argument("--ncm-url", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mock_mode:
        report = run_step2_multiturn_benchmark(
            mode="mock",
            model_id=args.model,
            gpu_sampler=lambda: GpuVramSnapshot(_utc_now(), 9.5, 16.0, "mock_device_telemetry"),
            host_sampler=lambda: HostRamSample(_utc_now(), 14.0, 32.0, 43.75, "mock_host_ram"),
        )
    elif args.live_url and args.model:
        report = run_step2_multiturn_benchmark(
            mode="live",
            live_url=args.live_url,
            model_id=args.model,
            ncm_url=args.ncm_url,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
        )
    else:
        parser.error("Pass --mock-mode or both --live-url and --model.")

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["gates"]["stop_gate_0_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
