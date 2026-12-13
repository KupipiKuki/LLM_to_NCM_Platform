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
    main as step2_main,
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
