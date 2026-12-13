"""Offline unit and containment tests for Option C: Hybrid SSM Architect P2 Development Screen."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.run_ext4_hybrid_ssm_screen import (
    PRIMARY_CONTEXT_BUCKETS,
    SUPPLEMENTAL_CONTEXT_BUCKETS,
    HybridChallengerSpec,
    RunnerCapabilities,
    StreamingTimestamps,
    VramSample,
    build_tokenizer_measured_prompt,
    check_challenger_admission,
    evaluate_resource_gate,
    evaluate_streaming_metrics,
    main,
    run_mock_hybrid_screen,
    score_architect_case,
)


def test_challenger_admission_requires_supported_architecture_and_template() -> None:
    challenger = HybridChallengerSpec(
        model_id="unsloth/Hybrid-SSM-2B-GGUF:Q4_K_M",
        pinned_revision="rev-1",
        architecture="hybrid_ssm_mamba_attn",
        chat_template="chatml_tools_v1",
    )
    good_runner = RunnerCapabilities(
        runner_name="llama.cpp",
        runner_version="b5200",
        supported_architectures=("hybrid_ssm_mamba_attn",),
        supported_templates=("chatml_tools_v1",),
    )
    assert check_challenger_admission(challenger, good_runner)["admitted"] is True

    bad_runner = RunnerCapabilities(
        runner_name="llama.cpp",
        runner_version="b3000",
        supported_architectures=("qwen2",),
        supported_templates=("chatml_tools_v1",),
    )
    rej = check_challenger_admission(challenger, bad_runner)
    assert rej["admitted"] is False
    assert any("unsupported_architecture" in r for r in rej["reasons"])


def test_tokenizer_measured_context_buckets_and_supplemental_flag() -> None:
    for bucket in PRIMARY_CONTEXT_BUCKETS:
        built = build_tokenizer_measured_prompt(
            case_id=f"T-{bucket}",
            instruction="Route to core.",
            target_tokens=bucket,
            fixed_artifact_text="spec rule gate check context token",
        )
        assert built["within_tolerance"] is True
        assert built["measured_tokens"] == bucket
        assert built["supplemental_characterization"] is False

    for bucket in SUPPLEMENTAL_CONTEXT_BUCKETS:
        built = build_tokenizer_measured_prompt(
            case_id=f"T-{bucket}",
            instruction="Route to core.",
            target_tokens=bucket,
            fixed_artifact_text="spec rule gate check context token",
        )
        assert built["within_tolerance"] is True
        assert built["measured_tokens"] == bucket
        assert built["supplemental_characterization"] is True


def test_independent_three_axis_scoring_and_negative_fixtures() -> None:
    base_case = {
        "case_id": "C-1",
        "context_bucket": 4096,
        "task_type": "infill",
        "expected_specialist": "core",
        "allowed_specialists": ["core"],
        "unit_tests": ["assert f(2) == 4"],
    }
    good_code = "def f(x: int) -> int:\n    return x * 2\n"
    ts_ok = StreamingTimestamps(True, 10.0, 10.05, 10.12, 10.8)
    vram_ok = [VramSample("2026-12-13T00:00:00Z", 4.0, 4.5, 12.0, "mock_device_telemetry")]

    # 1. Wrong routing: raw schema & execution pass, specialist identity FAILS -> overall FAILS
    wrong_route_json = json.dumps({
        "role": "ncm-delivery",
        "specialist": "web_ui",
        "tool": "ncm_infill_block",
        "arguments": {"expert": "web_ui"},
    })
    r_wrong = score_architect_case(
        case=base_case,
        raw_output_text=wrong_route_json,
        executed_specialist="web_ui",
        candidate_code=good_code,
        streaming_timestamps=ts_ok,
        vram_samples=vram_ok,
    )
    assert r_wrong["raw_schema_valid"] is True
    assert r_wrong["verified_execution_ok"] is True
    assert r_wrong["specialist_identity_ok"] is False
    assert r_wrong["passed"] is False

    # 2. Malformed call: raw schema FAILS -> overall FAILS
    r_mal = score_architect_case(
        case=base_case,
        raw_output_text="{not valid json",
        executed_specialist=None,
        candidate_code=good_code,
        streaming_timestamps=ts_ok,
        vram_samples=vram_ok,
    )
    assert r_mal["raw_schema_valid"] is False
    assert r_mal["passed"] is False

    # 3. Missing infill tests: schema & routing pass, verified execution FAILS -> overall FAILS
    good_json = json.dumps({
        "role": "ncm-delivery",
        "specialist": "core",
        "tool": "ncm_infill_block",
        "arguments": {"expert": "core"},
    })
    r_no_tests = score_architect_case(
        case={**base_case, "unit_tests": []},
        raw_output_text=good_json,
        executed_specialist="core",
        candidate_code=good_code,
        streaming_timestamps=ts_ok,
        vram_samples=vram_ok,
    )
    assert r_no_tests["raw_schema_valid"] is True
    assert r_no_tests["specialist_identity_ok"] is True
    assert r_no_tests["verified_execution_ok"] is False
    assert r_no_tests["execution_reason"] == "missing_infill_tests"
    assert r_no_tests["passed"] is False

    # 4. Missing VRAM telemetry -> overall FAILS
    r_no_vram = score_architect_case(
        case=base_case,
        raw_output_text=good_json,
        executed_specialist="core",
        candidate_code=good_code,
        streaming_timestamps=ts_ok,
        vram_samples=[],
    )
    assert r_no_vram["has_vram_sample"] is False
    assert r_no_vram["passed"] is False


def test_streaming_timestamps_and_resource_gate_enforcement() -> None:
    # Non-streaming cannot claim TTFT or time-to-tool-call
    non_stream = evaluate_streaming_metrics(StreamingTimestamps(False, 10.0, 10.05, 10.10, 11.0))
    assert non_stream["streaming_claim_allowed"] is False
    assert non_stream["ttft_ms"] is None
    assert non_stream["time_to_tool_call_ms"] is None

    # Valid monotonic streaming timestamps allow TTFT and time-to-tool-call
    stream_ok = evaluate_streaming_metrics(StreamingTimestamps(True, 10.0, 10.05, 10.15, 11.0))
    assert stream_ok["streaming_claim_allowed"] is True
    assert stream_ok["ttft_ms"] == 50.0
    assert stream_ok["time_to_tool_call_ms"] == 150.0

    # Non-monotonic streaming timestamps must reject TTFT / tool-call claims
    bad_mono = evaluate_streaming_metrics(StreamingTimestamps(True, 10.0, 9.95, 10.10, 11.0))
    assert bad_mono["streaming_claim_allowed"] is False
    assert bad_mono["reason"] == "non_monotonic_streaming_timestamps"
    bad_tool_ts = evaluate_streaming_metrics(StreamingTimestamps(True, 10.0, 10.10, 10.05, 11.0))
    assert bad_tool_ts["streaming_claim_allowed"] is False
    assert bad_tool_ts["reason"] == "non_monotonic_tool_call_timestamp"

    # Resource gate rejects missing VRAM samples
    no_vram = evaluate_resource_gate([], {8192: [1.2]})
    assert no_vram["passed"] is False
    assert "missing_vram_telemetry" in no_vram["reasons"]

    # Resource gate rejects missing 8K latency samples
    no_8k = evaluate_resource_gate(
        [VramSample("2026-12-13T00:00:00Z", 4.0, 4.5, 12.0, "nvidia-smi")],
        {4096: [1.0]},
    )
    assert no_8k["passed"] is False
    assert "missing_8k_latency_samples" in no_8k["reasons"]

    # Resource gate rejects occupancy > 85% and p95_8k > 60s
    high_vram = evaluate_resource_gate(
        [VramSample("2026-12-13T00:00:00Z", 10.8, 11.0, 12.0, "nvidia-smi")],
        {8192: [65.0]},
    )
    assert high_vram["passed"] is False
    assert any("co_resident_occupancy_exceeded" in r for r in high_vram["reasons"])
    assert any("p95_8k_latency_exceeded" in r for r in high_vram["reasons"])


def test_mock_hybrid_screen_e2e_and_cli(tmp_path: Path) -> None:
    report = run_mock_hybrid_screen(include_supplemental=True)
    assert report["verdict"] == "PASS"
    assert report["primary_summary"]["total"] == 3
    assert report["primary_summary"]["passed_count"] == 3
    assert report["negative_fixtures_summary"]["total"] == 4
    assert report["negative_fixtures_summary"]["all_rejected"] is True
    assert report["resource_gate"]["passed"] is True
    assert len(report["supplemental_characterization"]["results"]) == 2

    out_file = tmp_path / "hybrid_screen_report.json"
    rc = main(["--mock-mode", "--out", str(out_file)])
    assert rc == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["verdict"] == "PASS"
