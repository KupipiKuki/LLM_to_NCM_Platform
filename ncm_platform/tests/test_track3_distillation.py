"""Focused Unit Tests for Track 3: Custom Orchestrator Distillation Pipeline & Stop Gate S1."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.distillation.teacher_trace_pipeline import (  # noqa: E402
    build_compressed_sft_dataset,
    evaluate_distillation_stop_gate_s1,
    filter_verified_teacher_traces,
    strip_and_compress_reasoning,
)


def test_strip_and_compress_reasoning_removes_think_and_fences() -> None:
    raw = '<think>long reasoning chain</think>\n```json\n{"role":"ncm-delivery"}\n```'
    assert strip_and_compress_reasoning(raw) == '{"role":"ncm-delivery"}'


def test_filter_verified_teacher_traces_zero_leakage_and_strict_gating(tmp_path: Path) -> None:
    cases_by_id = {
        "C1": {
            "case_id": "C1",
            "signature": "add_one(x: int) -> int",
            "instruction": "Route to `core` — Return x + 1.",
            "public_tests": ["assert add_one(1) == 2"],
            "hidden_tests": ["assert add_one(999) == 1000  # SECRET_HIDDEN_MARKER"],
            "seeded_assertion_traceback": "AssertionError: add_one(-1) returned 0",
        },
        "C2": {
            "case_id": "C2",
            "signature": "bad_fn(x: int) -> int",
            "instruction": "Route to `core` — Return x * 2.",
            "public_tests": ["assert bad_fn(2) == 4"],
            "hidden_tests": ["assert bad_fn(3) == 6"],
            "seeded_assertion_traceback": None,
        },
    }
    report = {
        "per_case": [
            {
                "case_id": "C1",
                "turn1": {
                    "schema_ok": True,
                    "routing_ok": True,
                    "hidden_tests_passed": True,
                    "predicted_specialist": "core",
                },
                "recovery": {
                    "schema_ok": True,
                    "routing_ok": True,
                    "recovery_passed": True,
                    "predicted_specialist": "core",
                    "regression_tests_accepted": ["assert add_one(-1) == 0"],
                },
            },
            {
                "case_id": "C2",
                "turn1": {
                    "schema_ok": True,
                    "routing_ok": False,  # route-failed -> must be rejected!
                    "hidden_tests_passed": True,
                    "predicted_specialist": "core",
                },
                "recovery": None,
            },
        ]
    }
    traces, stats = filter_verified_teacher_traces(report, cases_by_id=cases_by_id, source_name="unit_test")
    assert stats["turn1_accepted"] == 1
    assert stats["turn1_rejected"] == 1
    assert stats["recovery_accepted"] == 1
    assert len(traces) == 2
    # Zero hidden-test leakage invariant
    for tr in traces:
        blob = json.dumps(tr.messages)
        assert "SECRET_HIDDEN_MARKER" not in blob
        assert "999" not in blob
        parsed_target = json.loads(tr.target_json)
        assert parsed_target["role"] == "ncm-delivery"
        assert parsed_target["specialist"] == "core"

    ds = build_compressed_sft_dataset(traces, out_dir=tmp_path, train_ratio=0.80)
    assert ds["prompt_overlap_count"] == 0
    assert ds["total_traces"] == 2
    assert Path(ds["train_jsonl"]).is_file()


def test_evaluate_distillation_stop_gate_s1_boundaries() -> None:
    # Passing student: 98% schema, 96% of teacher recovery, 45% VRAM, 2.0x faster TTTC
    res_pass = evaluate_distillation_stop_gate_s1(
        teacher_schema_rate=1.0,
        student_schema_rate=0.98,
        teacher_recovery_rate=0.70,
        student_recovery_rate=0.68,
        teacher_vram_32k_gib=8.0,
        student_vram_32k_gib=3.6,
        teacher_tttc_ms=10000.0,
        student_tttc_ms=5000.0,
    )
    assert res_pass["stop_gate_s1_passed"] is True
    assert all(res_pass["checks"].values())

    # Failing student: VRAM 55% of teacher (> 50% cap) and speedup 1.2x (< 1.5x)
    res_fail = evaluate_distillation_stop_gate_s1(
        teacher_schema_rate=1.0,
        student_schema_rate=1.0,
        teacher_recovery_rate=0.70,
        student_recovery_rate=0.70,
        teacher_vram_32k_gib=8.0,
        student_vram_32k_gib=4.4,
        teacher_tttc_ms=10000.0,
        student_tttc_ms=8333.0,
    )
    assert res_fail["stop_gate_s1_passed"] is False
    assert res_fail["checks"]["vram_32k_le_50pct_teacher"] is False
    assert res_fail["checks"]["tttc_speedup_ge_1_5x"] is False
