"""Offline unit tests for InFlightTelemetryPoller, Sol latency stats, and Step 2 25-prompt recovery benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time

from benchmarks.run_step1_reference_comparison import (
    FROZEN_INFILL_SMOKE_CASES,
    summarize_latency_distribution,
)
from benchmarks.run_step2_multiturn_recovery import (
    MULTI_TURN_25_CASES,
    MULTI_TURN_FRESH_25_CASES,
    MULTI_TURN_HOLDOUT_V5_25_CASES,
    assemble_deterministic_header,
    extract_safe_regression_tests,
    main as step2_main,
    resolve_step2_dispatch,
    run_step2_multiturn_benchmark,
)
from benchmarks.telemetry_poller import (
    GpuVramSnapshot,
    HostRamSample,
    InFlightTelemetryPoller,
    sample_host_ram,
)


def test_inflight_telemetry_poller_captures_peak_gpu_and_host_ram() -> None:
    gpu_vals = iter([6.0, 9.8, 10.4, 8.2, 7.5])
    host_vals = iter([12.0, 13.5, 14.2, 13.8, 12.5])

    def _g() -> GpuVramSnapshot:
        v = next(gpu_vals, 7.5)
        return GpuVramSnapshot("2026-12-13T12:00:00Z", v, 16.0, "mock_gpu")

    def _h() -> HostRamSample:
        v = next(host_vals, 12.5)
        return HostRamSample("2026-12-13T12:00:00Z", v, 32.0, round(v / 32.0 * 100.0, 2), "mock_host")

    with InFlightTelemetryPoller(interval_s=0.05, gpu_sampler=_g, host_sampler=_h) as poller:
        time.sleep(0.18)

    s = poller.summary()
    assert s["gpu_sample_count"] >= 3
    assert s["in_flight_peak_vram_gib"] == 10.4
    assert s["in_flight_peak_vram_pct"] == 65.0
    assert s["in_flight_peak_host_ram_gib"] == 14.2
    assert s["in_flight_delta_host_ram_gib"] == 2.2

    # Real host RAM sampler works on Windows/Linux
    real_host = sample_host_ram()
    assert real_host is not None
    assert real_host.total_gib > 0.0


def test_latency_distribution_separates_first_request_and_requires_n_ge_2_for_p95() -> None:
    d1 = summarize_latency_distribution([5.0])
    assert d1["n"] == 1
    assert d1["first_request_s"] == 5.0
    assert d1["warm_n"] == 0
    assert d1["warm_p95_s"] is None

    d2 = summarize_latency_distribution([5.0, 2.0])
    assert d2["warm_n"] == 1
    assert d2["warm_observation_s"] == 2.0
    assert d2["warm_p95_s"] is None

    d5 = summarize_latency_distribution([10.0, 1.0, 2.0, 3.0, 4.0])
    assert d5["warm_n"] == 4
    assert d5["warm_p50_s"] == 2.5
    assert d5["warm_p95_s"] is not None


def test_step1_infill_cases_have_disjoint_public_and_hidden_tests() -> None:
    for case in FROZEN_INFILL_SMOKE_CASES:
        assert case["public_tests"]
        assert case["hidden_tests"]
        assert len(case["hidden_tests"]) > len(case["public_tests"])


def test_step2_25_prompt_multiturn_recovery_mock_and_cli(tmp_path: Path) -> None:
    assert len(MULTI_TURN_25_CASES) == 25
    seeded = [c for c in MULTI_TURN_25_CASES if c["seeded_assertion_traceback"]]
    assert len(seeded) == 10

    report = run_step2_multiturn_benchmark(
        mode="mock",
        gpu_sampler=lambda: GpuVramSnapshot("2026-12-13T12:00:00Z", 9.6, 16.0, "mock_gpu"),
        host_sampler=lambda: HostRamSample("2026-12-13T12:00:00Z", 15.0, 32.0, 46.88, "mock_host"),
    )
    assert report["summary"]["prompt_count"] == 25
    assert report["summary"]["total_turns"] == 35
    assert report["summary"]["schema_adherence_pct"] == 100.0
    assert report["summary"]["recovery_turn_count"] == 10
    assert report["summary"]["recovery_hidden_pass_pct"] == 100.0
    assert report["gates"]["stop_gate_0_passed"] is True
    assert report["latency"]["turn1"]["warm_n"] == 24
    assert report["latency"]["recovery_turn"]["warm_n"] == 9

    out_file = tmp_path / "step2_mock.json"
    assert step2_main(["--mock-mode", "--out", str(out_file)]) == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["gates"]["stop_gate_0_passed"] is True


def test_closure3_dispatch_contract_fresh_suite_and_tightened_gate() -> None:
    # 1. Single authoritative specialist rejects explicit conflict with arguments.expert
    ok_clean, spec_clean, reason_clean = resolve_step2_dispatch({
        "specialist": "core",
        "arguments": {"guidance": "Clamp val into [lo, hi]."},
    })
    assert ok_clean is True and spec_clean == "core" and reason_clean == "ok"

    ok_conflict, _, reason_conflict = resolve_step2_dispatch({
        "specialist": "core",
        "arguments": {"expert": "core_expert", "guidance": "Clamp val."},
    })
    assert ok_conflict is False and reason_conflict.startswith("conflict_specialist_vs_expert")

    # 2. Deterministic header assembly always produces valid multi-line Python
    hdr = assemble_deterministic_header("clamp_int(val: int, lo: int, hi: int) -> int", 'Clamp into """bounds"""\nnow')
    assert hdr.startswith("def clamp_int(val: int, lo: int, hi: int) -> int:\n    \"\"\"")
    compile(hdr + "\n    return val\n", "<test>", "exec")

    # 3. Fresh 25-prompt recovery suite is disjoint from MULTI_TURN_25_CASES
    assert len(MULTI_TURN_FRESH_25_CASES) == 25
    assert len([c for c in MULTI_TURN_FRESH_25_CASES if c["seeded_assertion_traceback"]]) == 10
    old_ids = {c["case_id"] for c in MULTI_TURN_25_CASES}
    fresh_ids = {c["case_id"] for c in MULTI_TURN_FRESH_25_CASES}
    assert old_ids.isdisjoint(fresh_ids)
    old_sigs = {c["signature"].split("(")[0] for c in MULTI_TURN_25_CASES}
    fresh_sigs = {c["signature"].split("(")[0] for c in MULTI_TURN_FRESH_25_CASES}
    assert old_sigs.isdisjoint(fresh_sigs)

    # 4. Tightened gate rejects single-context run when matched_context_slope_ok=False
    report_no_slope = run_step2_multiturn_benchmark(
        mode="mock",
        contract_mode="authoritative_specialist_immutable_signature",
        matched_context_slope_ok=False,
        cases=MULTI_TURN_FRESH_25_CASES,
        gpu_sampler=lambda: GpuVramSnapshot("2026-12-13T12:00:00Z", 9.0, 16.0, "mock_gpu"),
        host_sampler=lambda: HostRamSample("2026-12-13T12:00:00Z", 15.0, 32.0, 46.88, "mock_host"),
    )
    assert report_no_slope["gates"]["matched_context_slope_ok"] is False
    assert report_no_slope["gates"]["stop_gate_0_passed"] is False


def test_closure1_isolated_grader_and_samples_export(tmp_path: Path) -> None:
    from benchmarks.evalplus_isolated_grader import (
        export_evalplus_samples_jsonl,
        grade_candidate_isolated,
    )

    task = {
        "task_id": "Unit/0",
        "entry_point": "add_one",
        "base_input": [[1], [0]],
        "plus_input": [[-5], [99]],
        "atol": 0.0,
    }
    expected = {"base": [2, 1], "plus": [-4, 100]}
    ok_res = grade_candidate_isolated(
        task=task,
        cand_code="def add_one(x: int) -> int:\n    return x + 1\n",
        expected_entry=expected,
    )
    assert ok_res["base_ok"] is True and ok_res["plus_ok"] is True and ok_res["status"] == "pass"

    bad_res = grade_candidate_isolated(
        task=task,
        cand_code="def add_one(x: int) -> int:\n    return x + 2\n",
        expected_entry=expected,
    )
    assert bad_res["base_ok"] is False and bad_res["plus_ok"] is False and bad_res["status"] == "fail"

    meta = export_evalplus_samples_jsonl(
        tmp_path / "samples.jsonl",
        [{"task_id": "Unit/0", "solution": "def add_one(x): return x + 1"}],
    )
    assert meta["count"] == 1 and len(meta["sha256"]) == 64


def test_v5_holdout_disjoint_and_regression_test_extractor() -> None:
    assert len(MULTI_TURN_HOLDOUT_V5_25_CASES) == 25
    assert len([c for c in MULTI_TURN_HOLDOUT_V5_25_CASES if c["seeded_assertion_traceback"]]) == 10
    old_ids = {c["case_id"] for c in MULTI_TURN_25_CASES} | {c["case_id"] for c in MULTI_TURN_FRESH_25_CASES}
    v5_ids = {c["case_id"] for c in MULTI_TURN_HOLDOUT_V5_25_CASES}
    assert old_ids.isdisjoint(v5_ids)
    old_fns = {c["signature"].split("(")[0] for c in MULTI_TURN_25_CASES} | {c["signature"].split("(")[0] for c in MULTI_TURN_FRESH_25_CASES}
    v5_fns = {c["signature"].split("(")[0] for c in MULTI_TURN_HOLDOUT_V5_25_CASES}
    assert old_fns.isdisjoint(v5_fns)

    extracted, proposed = extract_safe_regression_tests({
        "arguments": {
            "regression_tests": [
                "assert f(1) == 2",
                "import os; os.system('bad')",
                "assert f(0) == 1",
                "assert other_fn(1) == 2",
                "assert f(os.getcwd()) == 'x'",
                "assert f(3) == 4, 'sneaky msg'",
                "assert f(2) == 3",
            ]
        }
    }, target_fn_name="f", max_tests=2)
    assert proposed == 7
    assert extracted == ["assert f(1) == 2", "assert f(0) == 1"]

    # Missing target_fn_name must reject all
    extracted_none, prop_none = extract_safe_regression_tests(
        {"arguments": {"regression_tests": ["assert f(1) == 2"]}},
        target_fn_name=None,
    )
    assert prop_none == 1 and extracted_none == []


def test_v6_infill_assembly_preserves_boundaries_and_newlines() -> None:
    import ast
    from runtime.engine.inference import NCMInferenceEngine

    prefix = "def add_all(xs):\n    total = 0\n"
    comp = "    for x in xs:\n        total += x\n"
    suffix = "    return total\n"
    mid = NCMInferenceEngine._trim_infill_suffix_overlap(comp, suffix, prefix)
    assembled = prefix + mid + suffix
    assert assembled.startswith(prefix)
    assert assembled.endswith(suffix)
    ast.parse(assembled)

    # Line-aligned completion duplicating suffix opening line and omitting trailing newline
    comp_dup = "    for x in xs:\n        total += x\n    return total"
    mid2 = NCMInferenceEngine._trim_infill_suffix_overlap(comp_dup, suffix, prefix)
    assembled2 = prefix + mid2 + suffix
    assert assembled2.startswith(prefix) and assembled2.endswith(suffix)
    ast.parse(assembled2)

    # FIM stop token `<|file_sep|>` stripped cleanly
    comp_sep = "    for x in xs:\n        total += x\n<|file_sep|>extra garbage"
    mid3 = NCMInferenceEngine._trim_infill_suffix_overlap(comp_sep, suffix, prefix)
    assembled3 = prefix + mid3 + suffix
    assert "<|file_sep|>" not in assembled3
    assert assembled3.startswith(prefix) and assembled3.endswith(suffix)
    ast.parse(assembled3)

    # Inline-join edge case (Sol v6 finding): prefix ends with \n, middle + inline suffix form ONE expression
    inline_prefix = "def inc(x: int) -> int:\n"
    inline_mid = "    return x +"
    inline_suffix = " 1\n"
    mid4 = NCMInferenceEngine._trim_infill_suffix_overlap(inline_mid, inline_suffix, inline_prefix)
    assembled4 = inline_prefix + mid4 + inline_suffix
    assert mid4 == inline_mid  # MUST NOT insert a newline before ` 1\n`!
    assert assembled4 == "def inc(x: int) -> int:\n    return x + 1\n"
    ast.parse(assembled4)

    # Trailing-comment edge case (Sol v7 finding): direct join parses ONLY because suffix gets swallowed in `# comment`!
    comment_prefix = "def f(x: int) -> int:\n"
    comment_mid = "    y = x + 1  # compute next"
    comment_suffix = "    return y\n"
    mid5 = NCMInferenceEngine._trim_infill_suffix_overlap(comment_mid, comment_suffix, comment_prefix)
    assembled5 = comment_prefix + mid5 + comment_suffix
    assert mid5.endswith("\n")
    tree5 = ast.parse(assembled5)
    assert len(tree5.body[0].body) == 2  # Both `y = x + 1` AND `return y` preserved!

    # Malformed-indentation edge case (Sol v8 finding): must NOT raise IndentationError in tokenizer!
    bad_indent_prefix = "def g(x: int) -> int:\n    if x > 0:\n        y = 1\n"
    bad_indent_mid = "      y = 2"  # unindent does not match any outer indentation level
    bad_indent_suffix = "    return y\n"
    mid6 = NCMInferenceEngine._trim_infill_suffix_overlap(bad_indent_mid, bad_indent_suffix, bad_indent_prefix)
    assert isinstance(mid6, str)


def test_openai_infilling_pipe_payload_validation() -> None:
    """Sol v8 robustness check: non-pickle JSON pipe validates payload shape and status values."""
    import importlib.util
    runner_path = Path(__file__).resolve().parents[1] / "benchmarks" / "wsl_openai_infilling_runner.py"
    spec = importlib.util.spec_from_file_location("wsl_openai_infilling_runner_test", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._parse_and_validate_child_payload(b'{"status":"pass","error":null}', 0) == ("pass", None)
    assert mod._parse_and_validate_child_payload(b'{"status":"fail","error":"AssertionError"}', 0) == ("fail", "AssertionError")
    st1, err1 = mod._parse_and_validate_child_payload(b'["not","a","dict"]', 0)
    assert st1 == "fail" and "invalid_payload_type" in (err1 or "")
    st2, err2 = mod._parse_and_validate_child_payload(b'{"status":"bogus","error":null}', 0)
    assert st2 == "fail" and "invalid_status_value" in (err2 or "")
    st3, err3 = mod._parse_and_validate_child_payload(b"", 137)
    assert st3 == "fail" and "empty_pipe_status" in (err3 or "")


def test_source_contract_and_allowlisted_imports_header_assembly() -> None:
    """Sol v11 ablation check: source contract preservation and allowlisted stdlib imports are orthogonal and safe."""
    from benchmarks.run_step2_multiturn_recovery import (
        assemble_deterministic_header,
        extract_source_contract,
        resolve_allowlisted_imports,
    )

    instr = "Route to `data` to implement `def latest_sensor_values(rows: list) -> dict:` — Rows are (sensor, timestamp, value) tuples."
    contract = extract_source_contract(instr)
    assert contract == "Rows are (sensor, timestamp, value) tuples."

    # Forbidden modules (os, subprocess, sys) are strictly rejected; allowlisted modules pass
    mods = resolve_allowlisted_imports(
        {"arguments": {"imports": ["re", "os", "subprocess", "sys", "import math"]}},
        specialist="regex_parsing",
        source_contract="Serialize to compact JSON",
    )
    assert mods == ["json", "math", "re"]

    hdr = assemble_deterministic_header(
        "latest_sensor_values(rows: list) -> dict",
        guidance="Keep later row on tied timestamp.",
        imports="import re",
        source_contract=contract,
    )
    assert hdr.startswith("import re\n\ndef latest_sensor_values(rows: list) -> dict:")
    assert "Rows are (sensor, timestamp, value) tuples." in hdr
    assert "Guidance: Keep later row on tied timestamp." in hdr


def test_incumbent_candidate_retention_policy() -> None:
    """Sol v12 check: incumbent is retained only when route-qualified and passing public + accepted regression checks."""
    from benchmarks.run_step2_multiturn_recovery import select_recovery_candidate

    def fake_verify(code: str, checks: list[str]) -> tuple[bool, str | None]:
        return ("GOOD" in code, None if "GOOD" in code else "AssertionError")

    # Eligible route-qualified incumbent is retained even if new candidate also passes
    r1 = select_recovery_candidate(
        incumbent_code="def f(): return 'GOOD_1'",
        incumbent_route_ok=True,
        new_code="def f(): return 'GOOD_2'",
        available_checks=["assert f()"],
        verifier_fn=fake_verify,
    )
    assert r1["incumbent_eligible"] is True
    assert r1["selected_candidate"] == "incumbent"
    assert r1["selected_code"] == "def f(): return 'GOOD_1'"

    # Failing incumbent is replaced by new recovery candidate
    r2 = select_recovery_candidate(
        incumbent_code="def f(): return 'BAD_1'",
        incumbent_route_ok=True,
        new_code="def f(): return 'GOOD_2'",
        available_checks=["assert f()"],
        verifier_fn=fake_verify,
    )
    assert r2["incumbent_eligible"] is False
    assert r2["selected_candidate"] == "new_recovery_candidate"
    assert r2["selected_code"] == "def f(): return 'GOOD_2'"

    # Non-route-qualified incumbent is NOT eligible even if code passes checks
    r3 = select_recovery_candidate(
        incumbent_code="def f(): return 'GOOD_1'",
        incumbent_route_ok=False,
        new_code="def f(): return 'BAD_2'",
        available_checks=["assert f()"],
        verifier_fn=fake_verify,
    )
    assert r3["incumbent_eligible"] is False
    assert r3["selected_candidate"] == "new_recovery_candidate"

    # Sol v14 ranked fallback regression (QA12-01): AST-valid public-passing incumbent MUST NOT
    # be displaced by a SyntaxError or public-failing new candidate even when incumbent fails recovery reg asserts!
    def split_verify(code: str, checks: list[str]) -> tuple[bool, str | None]:
        if "REC_CHECK" in checks:
            return ("PASS_ALL" in code, None if "PASS_ALL" in code else "AssertionError")
        return ("PASS_PUB" in code or "PASS_ALL" in code, None)

    r4 = select_recovery_candidate(
        incumbent_code="def f(): return 'PASS_PUB'",
        incumbent_route_ok=True,
        new_code="def f(): return [1, 2",  # SyntaxError!
        public_tests=["PUB_CHECK"],
        available_checks=["PUB_CHECK", "REC_CHECK"],
        verifier_fn=split_verify,
    )
    assert r4["incumbent_eligible"] is False
    assert r4["incumbent_rank"] == [1, 1, 0]
    assert r4["new_candidate_rank"] == [0, 0, 0]
    assert r4["selected_candidate"] == "incumbent"
    assert r4["selected_passed_recovery_assertions"] is False

    # Conversely, a new candidate that passes BOTH public AND recovery checks DOES displace incumbent
    r5 = select_recovery_candidate(
        incumbent_code="def f(): return 'PASS_PUB'",
        incumbent_route_ok=True,
        new_code="def f(): return 'PASS_ALL'",
        public_tests=["PUB_CHECK"],
        available_checks=["PUB_CHECK", "REC_CHECK"],
        verifier_fn=split_verify,
    )
    assert r5["incumbent_rank"] == [1, 1, 0]
    assert r5["new_candidate_rank"] == [1, 1, 1]
    assert r5["selected_candidate"] == "new_recovery_candidate"
    assert r5["selected_passed_recovery_assertions"] is True
