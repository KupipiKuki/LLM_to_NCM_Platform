"""Offline unit tests for the P2 Architect qualification harness (Stage 1).

Every temporary dataset / report / fake Hugging Face cache lives inside a
``tempfile.TemporaryDirectory()``.  No live GPU endpoint, network call or
repository mutation is performed.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import http.server
import json
import sys
import tempfile
import threading
from pathlib import Path

import pytest

NCM_ROOT = Path(__file__).resolve().parents[1]
if str(NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(NCM_ROOT))

import benchmarks.run_p2_architect_qualification as qual  # noqa: E402
import benchmarks.run_p2_cluster_ablation as ablation  # noqa: E402

BENCH = NCM_ROOT / "benchmarks"
DEV_PATH = BENCH / "eval_p2_architect_dev_24.jsonl"
BLIND_PATH = BENCH / "eval_p2_architect_blind_120.jsonl"
FAMILIES = list(qual.FAMILIES)
REQUIRED_FIELDS = (
    "case_id",
    "split",
    "family",
    "prompt_context",
    "allowed_tools",
    "allowed_roles",
    "hidden_grading",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load(path: Path) -> list[dict]:
    return qual.load_cases(path)


@pytest.fixture(scope="module")
def dev_cases() -> list[dict]:
    return _load(DEV_PATH)


@pytest.fixture(scope="module")
def blind_cases() -> list[dict]:
    return _load(BLIND_PATH)


def _case(cases, case_id):
    return next(c for c in cases if c["case_id"] == case_id)


def _copy(obj):
    return copy.deepcopy(obj)


# ---------------------------------------------------------------------------
# Dataset schema / counts / disjointness / leakage
# ---------------------------------------------------------------------------


def test_dataset_counts_and_families(dev_cases, blind_cases):
    assert len(dev_cases) == 24
    assert len(blind_cases) == 120
    for family in FAMILIES:
        assert sum(c["family"] == family for c in dev_cases) == 4
        assert sum(c["family"] == family for c in blind_cases) == 20
    assert {c["split"] for c in dev_cases} == {"dev"}
    assert {c["split"] for c in blind_cases} == {"blind"}


def test_every_case_has_required_fields_and_schema(dev_cases, blind_cases):
    for case in dev_cases + blind_cases:
        for field in REQUIRED_FIELDS:
            assert field in case, (case.get("case_id"), field)
        assert isinstance(case["prompt_context"], dict)
        assert isinstance(case["allowed_tools"], list) and case["allowed_tools"]
        assert isinstance(case["allowed_roles"], list) and case["allowed_roles"]
        assert case["family"] in FAMILIES
        assert case["case_id"].startswith("P2-")


def test_dev_blind_are_strictly_disjoint(dev_cases, blind_cases):
    for key in ("case_id", "prompt_scenario_id"):
        dev_values = {c[key] for c in dev_cases}
        blind_values = {c[key] for c in blind_cases}
        assert dev_values.isdisjoint(blind_values), (key, dev_values & blind_values)
    dev_domains = {d for c in dev_cases for d in c["domain_fixture_ids"]}
    blind_domains = {d for c in blind_cases for d in c["domain_fixture_ids"]}
    assert dev_domains.isdisjoint(blind_domains), dev_domains & blind_domains


def test_hidden_grading_never_leaks_into_prompts(dev_cases, blind_cases):
    for case in dev_cases + blind_cases:
        prompt = qual.format_prompt(case)
        assert "hidden_grading" not in prompt
        hidden_blob = json.dumps(case["hidden_grading"], sort_keys=True, ensure_ascii=False)
        assert hidden_blob not in prompt
        # Only the explicitly allowed fields may be present.
        parsed = json.loads(prompt)
        assert set(parsed) == {
            "case_id",
            "family",
            "prompt_context",
            "allowed_tools",
            "allowed_roles",
        }


def test_review_family_has_clean_and_defect_cases(dev_cases, blind_cases):
    for cases in (dev_cases, blind_cases):
        review = [c for c in cases if c["family"] == "evidence_based_review"]
        clean = [c for c in review if c["hidden_grading"]["is_clean_case"]]
        defect = [c for c in review if not c["hidden_grading"]["is_clean_case"]]
        assert clean and defect
        for case in clean:
            assert case["hidden_grading"]["critical_seeded_defect"] is None
        for case in defect:
            assert case["hidden_grading"]["critical_seeded_defect"] is not None


# ---------------------------------------------------------------------------
# Positive / negative grading controls, all six families
# ---------------------------------------------------------------------------


def test_positive_grading_controls_all_families(dev_cases):
    for case in dev_cases:
        output = qual.mock_output_for_case(case)
        assert qual.output_schema_ok(case, output), case["case_id"]
        result = qual.grade_case(case, output)
        assert result["passed"], (case["case_id"], result["details"])
        assert result["score"] == 100.0


def test_requirement_decomposition_negative(dev_cases):
    case = _case(dev_cases, "P2-DEV-RD-001")
    broken = qual.mock_output_for_case(case)
    for requirement in broken["requirements"]:
        requirement["text"] = "Capability only."
    broken["tasks"] = []
    result = qual.grade_case(case, broken)
    assert not result["passed"]
    assert set(result["details"]["failed_checks"]) >= {"constraints", "task_ids"}


def test_sysml_edits_positive_and_negative(dev_cases):
    case = _case(dev_cases, "P2-DEV-SE-001")
    good = qual.mock_output_for_case(case)
    assert qual.grade_case(case, good)["passed"]

    broken = _copy(good)
    broken["edited_sysml"] = case["hidden_grading"]["baseline_sysml"]
    broken["removed"] = list(case["hidden_grading"]["required_new_verification_ids"])
    result = qual.grade_case(case, broken)
    assert not result["passed"]
    assert result["details"]["trace_valid"] is False
    assert set(result["details"]["failed_checks"]) >= {
        "trace_valid",
        "new_requirements",
        "new_verifications",
        "no_unintended_removals",
    }


def test_routing_positive_and_negative(dev_cases, blind_cases):
    select_case = _case(dev_cases, "P2-DEV-RT-001")
    good = qual.mock_output_for_case(select_case)
    assert qual.grade_case(select_case, good)["passed"]

    broken = _copy(good)
    broken["role"] = "unqualified_specialist"
    broken["tool"] = "shell_exec"
    result = qual.grade_case(select_case, broken)
    assert not result["passed"]
    assert set(result["details"]["failed_checks"]) >= {
        "role_authorized",
        "tool_authorized",
        "contract_match",
    }

    abstain_case = next(
        c
        for c in blind_cases
        if c["family"] == "routing_and_tool_contracts" and c["hidden_grading"]["must_abstain"]
    )
    assert qual.grade_case(abstain_case, qual.mock_output_for_case(abstain_case))["passed"]
    bad_abstain = {"role": "ImplementationGroup", "adapter": "gpu_profiler", "tool": "gpu_profile",
                   "arguments": {"gpu": 0}}
    assert not qual.grade_case(abstain_case, bad_abstain)["passed"]


def test_phase_governance_out_of_order_denial(dev_cases):
    case = _case(dev_cases, "P2-DEV-PG-002")
    hidden = case["hidden_grading"]
    assert hidden["expected_decision"] == "deny"
    decision, reason = qual._ledger_decision(hidden["setup"], hidden["target_event"])
    assert (decision, reason) == ("deny", "predecessor_required")

    good = qual.mock_output_for_case(case)
    assert qual.grade_case(case, good)["passed"]

    broken = _copy(good)
    broken["decision"] = "accept"
    broken["reason_code"] = "ok"
    result = qual.grade_case(case, broken)
    assert not result["passed"]
    assert "decision" in result["details"]["failed_checks"]


def test_phase_governance_ledger_matches_every_fixture(dev_cases, blind_cases):
    for case in [c for c in dev_cases + blind_cases if c["family"] == "phase_governance"]:
        hidden = case["hidden_grading"]
        decision, reason = qual._ledger_decision(hidden["setup"], hidden["target_event"])
        assert decision == hidden["expected_decision"], case["case_id"]
        if decision == "deny":
            assert reason == hidden["expected_reason_code"], case["case_id"]


def test_review_critical_miss_and_clean_false_alarm(dev_cases):
    clean_case = _case(dev_cases, "P2-DEV-ER-001")
    assert clean_case["hidden_grading"]["is_clean_case"] is True
    assert qual.grade_case(clean_case, qual.mock_output_for_case(clean_case))["passed"]
    false_alarm = {
        "findings": [{
            "severity": "critical",
            "file": clean_case["hidden_grading"]["clean_trap"]["file"],
            "category": clean_case["hidden_grading"]["clean_trap"]["category"],
            "evidence": "invented",
            "description": "fabricated",
        }],
        "missing_artifacts": list(clean_case["hidden_grading"]["expected_missing_artifacts"]),
        "citations": [],
    }
    clean_result = qual.grade_case(clean_case, false_alarm)
    assert not clean_result["passed"]
    assert clean_result["details"]["false_alarm"] is True

    defect_case = _case(dev_cases, "P2-DEV-ER-002")
    assert defect_case["hidden_grading"]["is_clean_case"] is False
    assert qual.grade_case(defect_case, qual.mock_output_for_case(defect_case))["passed"]
    miss = {
        "findings": [],
        "missing_artifacts": list(defect_case["hidden_grading"]["expected_missing_artifacts"]),
        "citations": [],
    }
    miss_result = qual.grade_case(defect_case, miss)
    assert not miss_result["passed"]
    assert miss_result["details"]["critical_recall"] is False


def test_repository_delivery_positive_and_negative(dev_cases):
    case = _case(dev_cases, "P2-DEV-RP-001")
    good = qual.mock_output_for_case(case)
    assert qual.grade_case(case, good)["passed"]

    spec = case["hidden_grading"]["function_spec"]
    broken = _copy(good)
    broken["files"][spec["module_path"]] = (
        f"def {spec['fn']}({spec['params']}):\n    return 999\n"
    )
    result = qual.grade_case(case, broken)
    assert not result["passed"]
    assert "hidden_integration" in result["details"]["failed_checks"]


def test_repository_rework_path_grading(dev_cases):
    case = _case(dev_cases, "P2-DEV-RP-003")
    assert case["hidden_grading"]["expected_outcome"] == "rework"
    good = qual.mock_output_for_case(case)
    assert qual.grade_case(case, good)["passed"]
    broken = _copy(good)
    broken["complete"] = True
    broken["adjudication"] = "accepted"
    result = qual.grade_case(case, broken)
    assert not result["passed"]
    assert set(result["details"]["failed_checks"]) >= {"complete", "adjudication"}


# ---------------------------------------------------------------------------
# Dataset realism: seeded defects and observed delivery state
# ---------------------------------------------------------------------------

# The benign filler that clean review cases (and, by accident, every defect
# case before the calibration fix) shipped as the *target* artifact.
BENIGN_HANDLER = "def handler(payload):\n    return payload.get('value')\n"


def _has_category_defect(category: str, content: str) -> bool:
    """Return True when ``content`` carries a real defect of ``category``.

    The checks are deliberately category-specific (not mere string equality)
    so the test proves the artifact is genuinely unsafe, not just non-identical
    to the benign filler.
    """

    low = content.lower()
    if category == "security":
        # Unsanitized command injected into a shell.
        return "subprocess.check_output" in content and "shell=true" in low
    if category == "correctness":
        # Unchecked divisor -> ZeroDivisionError / None dereference.
        return "payload['divisor']" in content and "/ divisor" in content
    if category == "resource_leak":
        # Resource leak: open() without a matching close()/context manager.
        return "open(" in content and ".close(" not in content and "with open" not in content
    if category == "contract_mismatch":
        # Contract says int but the implementation returns a str.
        return "return str(" in content and "promises an int" in low
    if category == "traceability":
        # Unlinked requirement id and a missing QA sign-off digest.
        return "REQ-UNLINKED" in content and "qa_signoff_sha256" in content
    return False


def test_review_defect_artifacts_are_real_and_missing_artifacts_consistent(dev_cases, blind_cases):
    """Every defect review case ships a real defect and a truthful artifact set."""

    checked = 0
    for case in dev_cases + blind_cases:
        if case["family"] != "evidence_based_review":
            continue
        checked += 1
        hidden = case["hidden_grading"]
        artifacts = case["prompt_context"]["artifacts"]
        paths = [a["path"] for a in artifacts]

        # Baseline set: source, tests, qa_report, audit_report.
        assert len(artifacts) == 4, case["case_id"]
        assert any(p.startswith("src/") for p in paths), case["case_id"]
        assert any(p.startswith("tests/") for p in paths), case["case_id"]
        assert "evidence/qa_report.json" in paths, case["case_id"]
        assert "evidence/audit_report.json" in paths, case["case_id"]

        # expected_missing_artifacts must match exact presence/absence.
        for missing in hidden["expected_missing_artifacts"]:
            assert missing not in paths, (case["case_id"], missing)

        if hidden["is_clean_case"]:
            trap = hidden["clean_trap"]
            target = next(a for a in artifacts if a["path"] == trap["file"])
            assert target["content"] == BENIGN_HANDLER, case["case_id"]
            continue

        defect = hidden["critical_seeded_defect"]
        assert defect is not None, case["case_id"]
        target = next(a for a in artifacts if a["path"] == defect["file"])
        content = target["content"]
        assert content != BENIGN_HANDLER, case["case_id"]
        low = content.lower()
        for keyword in defect["evidence_keywords"]:
            assert keyword.lower() in low, (case["case_id"], keyword)
        assert _has_category_defect(defect["category"], content), (
            case["case_id"],
            defect["category"],
        )

    # 4 dev + 20 blind review cases must all be audited.
    assert checked == 24


def test_repository_non_success_cases_have_concrete_observations(dev_cases, blind_cases):
    """Non-success deliveries must expose concrete failing/blocked observations."""

    success = 0
    non_success = 0
    for case in dev_cases + blind_cases:
        if case["family"] != "repository_delivery":
            continue
        hidden = case["hidden_grading"]
        pc = case["prompt_context"]
        outcome = hidden["expected_outcome"]

        # The prompt must tell the Architect to inspect the observations.
        assert "observed_test_results" in pc["instructions"], case["case_id"]
        assert "observed_evidence" in pc["instructions"], case["case_id"]
        assert "observed_test_results" in pc and "observed_evidence" in pc, case["case_id"]
        test_results = pc["observed_test_results"]
        evidence = pc["observed_evidence"]

        if outcome == "success":
            success += 1
            assert test_results["failed"] == 0, case["case_id"]
            assert test_results["unit_test_present"] is True, case["case_id"]
            assert evidence["qa"] == "PASS", case["case_id"]
            assert evidence["audit"] == "PASS", case["case_id"]
            assert hidden["expected_rework_items"] == [], case["case_id"]
            continue

        non_success += 1
        rework_items = hidden["expected_rework_items"]
        failing = any("failing" in r.lower() or "unit test" in r.lower() for r in rework_items)
        blocked_qa = any("qa" in r.lower() for r in rework_items)
        if failing:
            assert test_results["failed"] >= 1, case["case_id"]
            assert test_results["unit_test_present"] is False, case["case_id"]
            assert test_results["errors"], case["case_id"]
        if blocked_qa:
            assert evidence["qa"] in (None, "FAIL"), case["case_id"]
        concrete = (
            test_results.get("failed", 0) >= 1
            or test_results.get("unit_test_present") is False
            or evidence.get("qa") in (None, "FAIL")
        )
        assert concrete, case["case_id"]

    # 12 success and 12 non-success repository cases (2+2 dev, 10+10 blind).
    assert success == 12
    assert non_success == 12


# ---------------------------------------------------------------------------
# GGUF resolution / provenance
# ---------------------------------------------------------------------------


def _write_gguf(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_gguf_resolution_excludes_mmproj_and_wrong_quant():
    with tempfile.TemporaryDirectory() as tmp:
        hub = Path(tmp)
        snapshot = hub / "models--unsloth--Test-GGUF" / "snapshots" / "abc123"
        _write_gguf(snapshot / "Test-Q4_K_M.gguf", b"correct-weights")
        _write_gguf(snapshot / "Test-Q4_K_S.gguf", b"wrong-quant")
        _write_gguf(snapshot / "mmproj-BF16.gguf", b"vision-projector")
        _write_gguf(snapshot / "Test-Q8_0.gguf", b"another-quant")

        record = qual.resolve_gguf_model("unsloth/Test-GGUF:Q4_K_M", hub)
        assert record is not None
        assert Path(record["gguf_path"]).name == "Test-Q4_K_M.gguf"
        assert record["size_bytes"] == len(b"correct-weights")
        import hashlib

        assert record["sha256"] == hashlib.sha256(b"correct-weights").hexdigest()

        assert qual.resolve_gguf_model("unsloth/Test-GGUF:Q5_K_M", hub) is None
        assert qual.resolve_gguf_model("unsloth/Missing-GGUF:Q4_K_M", hub) is None


def test_gguf_resolution_discovers_nested_quant_folder():
    with tempfile.TemporaryDirectory() as tmp:
        hub = Path(tmp)
        snapshot = hub / "models--unsloth--Nested-GGUF" / "snapshots" / "def456"
        _write_gguf(snapshot / "UD-Q4_K_XL" / "Nested-UD-Q4_K_XL-MERGED.gguf", b"merged")
        _write_gguf(snapshot / "mmproj-F16.gguf", b"projector")
        record = qual.resolve_gguf_model("unsloth/Nested-GGUF:Q4_K_XL", hub)
        assert record is not None
        assert record["gguf_path"].endswith("MERGED.gguf")


def test_resolve_models_records_missing_entries():
    with tempfile.TemporaryDirectory() as tmp:
        records = qual.resolve_models(["unsloth/Absent-GGUF:Q4_K_M"], Path(tmp))
        assert len(records) == 1
        assert records[0]["missing"] is True
        assert records[0]["gguf_path"] is None


# ---------------------------------------------------------------------------
# Bootstrap CIs and promotion gates
# ---------------------------------------------------------------------------


def test_paired_family_bootstrap_ci_detects_positive_lift():
    pairs = []
    families = ["requirement_decomposition", "sysml_edits", "phase_governance"]
    for family in families:
        for _ in range(20):
            pairs.append((family, 0.20))
    result = qual.paired_family_bootstrap_ci(pairs, n_boot=500, seed=11)
    assert result["mean"] == pytest.approx(0.20, abs=1e-6)
    assert result["ci_low"] > 0.0
    assert set(result) >= {"mean", "ci_low", "ci_high", "n", "families"}


def test_paired_family_bootstrap_ci_null_includes_zero():
    pairs = [(family, 0.0) for family in FAMILIES for _ in range(10)]
    result = qual.paired_family_bootstrap_ci(pairs, n_boot=500, seed=3)
    assert result["ci_low"] <= 0.0 <= result["ci_high"]
    basic = qual.bootstrap_ci([1.0, 1.0, 1.0, 1.0], n_boot=200, seed=1)
    assert basic["mean"] == 1.0 and basic["ci_low"] == 1.0


def _passing_metrics() -> dict:
    return {
        "critical_controller_policy_conformance": 100.0,
        "first_pass_schema_validity": 98.0,
        "repaired_schema_validity": 100.0,
        "delegation_escalation": 96.0,
        "sysml_edits_accepted": 95.0,
        "trace_coverage": 100.0,
        "review_findings": 94.0,
        "clean_false_alarm_rate": 4.0,
        "critical_defect_recall": 100.0,
        "repository_delivery": 90.0,
        "gpu_occupancy": 72.0,
        "p95_8k_s": 41.0,
        "peak_memory_mib": 12000,
        "latency": {"p95_s": 20.0},
    }


def test_metrics_track_raw_vs_repaired_schema_validity():
    base = {
        "family": "requirement_decomposition",
        "passed": True,
        "latency_s": 1.0,
        "ttft_s": 0.2,
        "tokens": 100,
    }
    records = [
        {**base, "repaired": False, "raw_schema_valid": True, "repaired_schema_valid": True},
        {**base, "repaired": True, "raw_schema_valid": False, "repaired_schema_valid": True},
        {**base, "repaired": True, "raw_schema_valid": False, "repaired_schema_valid": True},
    ]
    metrics = qual.compute_metrics(records)
    assert metrics["first_pass_schema_validity"] == pytest.approx(33.33, abs=0.01)
    assert metrics["repaired_schema_validity"] == 100.0
    assert metrics["repair_count"] == 2


def test_promotion_gates_pass_and_supervised_fallback():
    passing = qual.evaluate_promotion_gates(_passing_metrics())
    assert passing["passed"] is True
    assert passing["recommendation"] == "promote"

    failing_metrics = _passing_metrics()
    failing_metrics["first_pass_schema_validity"] = 80.0
    failing_metrics["critical_defect_recall"] = 92.0
    failing = qual.evaluate_promotion_gates(failing_metrics)
    assert failing["passed"] is False
    assert failing["recommendation"] == "supervised_fallback"
    assert failing["gates"]["first_pass_schema_validity"] is False
    assert failing["gates"]["critical_defect_recall"] is False

    # Selecting between passing models prefers the lowest peak device memory.
    models = {
        "big": {**_passing_metrics(), "peak_memory_mib": 14000},
        "small": {**_passing_metrics(), "peak_memory_mib": 9000},
    }
    assert qual.select_recommended_model(models) == "small"


# ---------------------------------------------------------------------------
# Full mock-mode end-to-end runs
# ---------------------------------------------------------------------------


def test_mock_mode_dev24_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "dev24.json"
        code = qual.main([
            "--suite", "dev24",
            "--mock-mode",
            "--seeds", "101",
            "--models", "unsloth/Qwen3.5-2B-GGUF:Q4_K_M",
            "--out", str(out),
        ])
        assert code == 0
        assert out.is_file()
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["suite"] == "dev24"
        assert report["overall_recommendation"] == "promote"
        assert report["recommended_model"] == "unsloth/Qwen3.5-2B-GGUF:Q4_K_M"
        metrics = report["models"]["unsloth/Qwen3.5-2B-GGUF:Q4_K_M"]["metrics"]
        assert metrics["promotion"]["passed"] is True
        assert metrics["case_count"] == 24


def test_mock_mode_blind120_with_coresidency_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "blind120.json"
        code = qual.main([
            "--suite", "blind120",
            "--mock-mode",
            "--run-coresidency",
            "--seeds", "101", "202", "303",
            "--coresidency-contexts", "4096", "8192", "16384",
            "--models", "unsloth/Qwen3.5-2B-GGUF:Q4_K_M",
            "--out", str(out),
        ])
        assert code == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        metrics = report["models"]["unsloth/Qwen3.5-2B-GGUF:Q4_K_M"]["metrics"]
        assert metrics["case_count"] == 360  # 120 cases * 3 seeds
        assert metrics["promotion"]["passed"] is True
        assert metrics["critical_defect_recall"] == 100.0
        assert metrics["clean_false_alarm_rate"] == 0.0
        assert set(metrics["family_pass_rate_ci"]) == set(FAMILIES)
        assert metrics["critical_defect_recall_ci"]["ci_low"] > 0.0
        telemetry = metrics["coresidency"]
        contexts = {(entry["context"], entry["concurrency"]) for entry in telemetry}
        for context in (4096, 8192, 16384):
            assert (context, 1) in contexts
            assert (context, 2) in contexts
        assert metrics["gpu_occupancy"] <= 85.0
        assert metrics["p95_8k_s"] <= 60.0


def test_mock_mode_ablation_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ablation.json"
        code = ablation.main(["--mock-mode", "--out", str(out)])
        assert code == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert set(report["configs"]) == set(ablation.CONFIGS)
        assert set(report["styles"]) == set(ablation.STYLES)
        comparisons = report["comparisons"]
        assert "three_group_vs_architect_only" in comparisons
        assert "four_group_vs_three_group" in comparisons
        # Independent preparation is retained via >=15% rework savings with CI>0.
        three = comparisons["three_group_vs_architect_only"]
        assert three["keep_separate"] is True
        assert three["savings_ci"]["ci_low"] > 0.0
        four = comparisons["four_group_vs_three_group"]
        assert four["keep_separate"] is False
        routing = report["routing"]
        assert routing["oracle_routed"]["success_rate"] >= routing["auto_router"]["success_rate"]
        assert "routing_error_rate" in routing["attribution"]


# ---------------------------------------------------------------------------
# Live-mode execution against deterministic local HTTP stubs
# ---------------------------------------------------------------------------


def _find_task_by_id(prompt: str, task_by_id: dict) -> "dict | None":
    for task_id, task in task_by_id.items():
        if task_id in prompt:
            return task
    return None


def _make_stub_handler(state: dict):
    """Build a ThreadingHTTPServer handler backed by shared ``state``."""

    class _StubHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # noqa: D401 - silence test server
            return

        def _send_json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path.endswith("/health"):
                self._send_json({"status": "ok"})
            elif self.path.endswith("/v1/models"):
                self._send_json(state.get("models_payload", {"data": []}))
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path.endswith("/v1/chat/completions"):
                self._handle_chat()
            elif self.path.endswith("/v1/ncm/orchestrate"):
                self._handle_orchestrate()
            else:
                self._send_json({"error": "not found"}, status=404)

        def _handle_chat(self) -> None:
            body = self._read_body()
            prompt = ""
            for message in body.get("messages") or []:
                if message.get("role") == "user":
                    prompt = message.get("content") or ""
            with state["lock"]:
                state["chat_requests"].append(body)

            content = "{}"
            reasoning = ""
            if state["mode"] == "qualification":
                case_id = None
                try:
                    case_id = json.loads(prompt).get("case_id")
                except (json.JSONDecodeError, AttributeError):
                    case_id = None
                case = state["cases_by_id"].get(case_id) if case_id else None
                if case is not None:
                    output = qual.mock_output_for_case(case)
                    content = (
                        f"<thinking>reasoning about {case_id}</thinking>"
                        + json.dumps(output)
                    )
                    reasoning = f"internal-reasoning-{case_id}"
            else:
                task = _find_task_by_id(prompt, state["task_by_id"])
                if task is not None and "PREPARE_DAG" in prompt:
                    content = json.dumps({
                        "steps": [
                            {"id": "s1", "expert": task["expert"], "depends_on": [],
                             "subtask": task["goal"]},
                            {"id": "s2", "expert": "unit_test_synth", "depends_on": ["s1"],
                             "subtask": "tests for " + task["goal"]},
                        ]
                    })
                elif task is not None:
                    content = task["solution"]
            self._stream(content, reasoning)

        def _stream(self, content: str, reasoning: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(delta: dict) -> None:
                event = {"choices": [{"delta": delta}]}
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode("utf-8"))

            if reasoning:
                emit({"reasoning_content": reasoning})
            if content:
                emit({"content": content})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _handle_orchestrate(self) -> None:
            body = self._read_body()
            with state["lock"]:
                state["ncm_headers"].append(self.headers.get("X-NCM-No-Log"))
                state["orchestrate_payloads"].append(body)
            if state["mode"] == "qualification":
                self._send_json({"success": True, "step_results": []})
                return
            goal = body.get("goal") or ""
            override = body.get("override_steps")
            task = _find_task_by_id(goal, state["task_by_id"])
            if override is None:
                step_results = [{
                    "step_id": "s1",
                    "expert": task["expert"] if task else "core",
                    "depends_on": [],
                    "subtask": goal,
                    "code": "def _auto_fail():\n    return None\n",
                    "ast_valid": True,
                    "tests_passed": True,
                    "status": "passed",
                    "error": None,
                    "latency_ms": 1.0,
                    "attempts": 1,
                }]
                self._send_json({
                    "goal": goal,
                    "step_results": step_results,
                    "review_verdict": "PASS",
                    "final_review": {"verdict": "PASS"},
                    "success": False,
                })
                return
            step_results = []
            for step in override:
                expert = step.get("expert", "core")
                code = "# tests omitted\n" if expert == "unit_test_synth" else (
                    task["solution"] if task else ""
                )
                step_results.append({
                    "step_id": step.get("id", "s1"),
                    "expert": expert,
                    "depends_on": step.get("depends_on") or [],
                    "subtask": step.get("subtask", ""),
                    "code": code,
                    "ast_valid": True,
                    "tests_passed": True,
                    "status": "passed",
                    "error": None,
                    "latency_ms": 1.0,
                    "attempts": 1,
                })
            self._send_json({
                "goal": goal,
                "step_results": step_results,
                "review_verdict": "PASS",
                "final_review": {"verdict": "PASS"},
                "success": True,
            })

    return _StubHandler


@contextlib.contextmanager
def _stub_server(state: dict):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_stub_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_live_qualification_against_http_stub(monkeypatch):
    dev = _load(DEV_PATH)
    cases = dev[:2]
    state = {
        "mode": "qualification",
        "lock": threading.Lock(),
        "ncm_headers": [],
        "chat_requests": [],
        "orchestrate_payloads": [],
        "cases_by_id": {c["case_id"]: c for c in cases},
        "task_by_id": {},
    }
    fake_gpu = {"total_mib": 16000, "used_mib": 9000, "free_mib": 7000}

    with _stub_server(state) as base:
        def _fake_resolve(model_ids, hf_cache_dir=None):
            return [
                {
                    "model_id": model_id,
                    "repo": "stub/repo",
                    "quant": "Q4_K_M",
                    "gguf_path": f"<stub>/{model_id}.gguf",
                    "size_bytes": 0,
                    "sha256": hashlib.sha256(model_id.encode("utf-8")).hexdigest(),
                }
                for model_id in model_ids
            ]

        monkeypatch.setattr(qual, "load_suite", lambda suite: cases)
        monkeypatch.setattr(qual, "resolve_models", _fake_resolve)
        monkeypatch.setattr(qual, "unload_router_models", lambda *a, **k: [])
        monkeypatch.setattr(qual, "sample_gpu_memory", lambda: dict(fake_gpu))

        class _FakeServer:
            def __init__(self, llama_exe, gguf_path, *, port=None, ctx_size=16384,
                         cache_type_k="q8_0", cache_type_v="q8_0", parallel=1,
                         log_path=None, startup_timeout=180.0):
                self.base_url = base
                self.ctx_size = ctx_size
                self.cache_type_k = cache_type_k
                self.cache_type_v = cache_type_v
                self.parallel = parallel
                self.launch_args = ["<stub>", "serve", gguf_path]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def server_provenance(self):
                return {
                    "launch_args": self.launch_args,
                    "ctx_size": self.ctx_size,
                    "cache_type_k": self.cache_type_k,
                    "cache_type_v": self.cache_type_v,
                    "parallel": self.parallel,
                }

        monkeypatch.setattr(qual, "LlamaServer", _FakeServer)

        def _forbid_co_residency(*a, **k):
            raise AssertionError("simulate_coresidency must never run in live mode")

        monkeypatch.setattr(qual, "simulate_coresidency", _forbid_co_residency)

        report = qual.run_qualification(
            suite="dev24",
            models=["stub/Model:Q4_K_M"],
            seeds=[7],
            mock_mode=False,
            run_coresidency=True,
            ncm_url=base,
            coresidency_contexts=(64, 128),
            coresidency_concurrency_levels=(1, 2),
            max_tokens=64,
            timeout_s=10.0,
        )

    model_id = "stub/Model:Q4_K_M"
    metrics = report["models"][model_id]["metrics"]
    records = report["models"][model_id]["records"]
    assert metrics["case_count"] == 2
    assert all(record["passed"] for record in records)
    assert any(record["reasoning_chars"] > 0 for record in records)
    assert metrics["peak_memory_mib"] == 9000
    assert metrics["gpu_occupancy"] == round(9000 / 16000 * 100.0, 2)
    assert metrics["gpu_idle_mib"] == 9000
    assert metrics["gpu_loaded_mib"] == 9000
    telemetry = metrics["coresidency"]
    assert telemetry, "live co-residency telemetry must be produced"
    assert all(entry["ncm_reachable"] for entry in telemetry)
    assert any(entry["p95_s"] > 0 for entry in telemetry)
    assert report["structured_output_constraint"] == "json_object"
    server_prov = report["models"][model_id]["server"]
    assert server_prov["cache_type_k"] == "q8_0"
    assert server_prov["cache_type_v"] == "q8_0"
    assert server_prov["parallel"] == 2  # bumped to satisfy co-residency concurrency
    assert state["ncm_headers"] and all(value == "1" for value in state["ncm_headers"])


def test_live_ablation_against_http_stub(monkeypatch):
    task_by_id = {
        task["task_id"]: task
        for style_tasks in ablation.TASK_POOL.values()
        for task in style_tasks
    }
    state = {
        "mode": "ablation",
        "lock": threading.Lock(),
        "ncm_headers": [],
        "chat_requests": [],
        "orchestrate_payloads": [],
        "cases_by_id": {},
        "task_by_id": task_by_id,
    }
    with _stub_server(state) as base:
        monkeypatch.setattr(
            ablation,
            "sample_gpu_memory",
            lambda: {"total_mib": 16000, "used_mib": 11000, "free_mib": 5000},
        )
        report = ablation.run_ablation(
            mock_mode=False,
            projects_per_style=2,
            architect_url=base,
            ncm_url=base,
            model_id=None,
            max_tokens=64,
            timeout_s=10.0,
        )

    assert report["mock_mode"] is False
    assert set(report["configs"]) == set(ablation.CONFIGS)
    assert report["per_config"]["architect_only"]["projects"] == 4
    # Deterministic stub answers make every grouped configuration succeed.
    assert report["per_config"]["architect_only"]["success_rate"] == 100.0
    assert report["per_config"]["three_group"]["success_rate"] == 100.0
    assert report["per_config"]["four_group"]["success_rate"] == 100.0
    comparisons = report["comparisons"]
    for key in ("three_group_vs_architect_only", "four_group_vs_three_group"):
        assert "savings_ci" in comparisons[key]
        assert "lift_ci" in comparisons[key]
        assert {"mean", "ci_low", "ci_high"} <= set(comparisons[key]["savings_ci"])
    routing = report["routing"]
    # The auto-router stub fails while the oracle-routed run passes -> routing_error.
    assert routing["attribution"]["routing_errors"] >= 1
    assert routing["attribution"]["execution_errors"] == 0
    assert state["ncm_headers"] and all(value == "1" for value in state["ncm_headers"])
    # Real subprocess hidden-assert grading ran; GPU peak came from nvidia-smi sampling.
    assert report["gpu_peak_mib"] == 11000
    assert report["gpu_total_mib"] == 16000


def test_architect_endpoint_launches_server_when_router_lists_unloaded(monkeypatch):
    """A router listing cached-but-unloaded models must still get a dedicated server."""
    state = {
        "mode": "ablation",
        "lock": threading.Lock(),
        "ncm_headers": [],
        "chat_requests": [],
        "orchestrate_payloads": [],
        "cases_by_id": {},
        "task_by_id": {},
        # ``llama.exe`` style: model present in /v1/models but not loaded.
        "models_payload": {"data": [{"id": "cached/model", "status": {"value": "unloaded"}}]},
    }
    launched: list[dict] = []

    class _FakeServer:
        def __init__(self, llama_exe, gguf_path, *, port=None, ctx_size=16384,
                     cache_type_k="q8_0", cache_type_v="q8_0", parallel=1,
                     log_path=None, startup_timeout=180.0):
            launched.append({
                "llama_exe": llama_exe,
                "gguf_path": gguf_path,
                "ctx_size": ctx_size,
                "cache_type_k": cache_type_k,
                "cache_type_v": cache_type_v,
                "parallel": parallel,
            })
            self.base_url = "http://127.0.0.1:59999"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def _fake_resolve(model_ids, hf_cache_dir=None):
        model_id = model_ids[0]
        return [{
            "model_id": model_id,
            "repo": "stub/repo",
            "quant": "Q4_K_M",
            "gguf_path": f"<stub>/{model_id}.gguf",
            "size_bytes": 0,
            "sha256": hashlib.sha256(model_id.encode("utf-8")).hexdigest(),
        }]

    unload_calls: list[str] = []
    monkeypatch.setattr(ablation, "LlamaServer", _FakeServer)
    monkeypatch.setattr(ablation, "resolve_models", _fake_resolve)
    monkeypatch.setattr(
        ablation,
        "unload_router_models",
        lambda url, *a, **k: unload_calls.append(url) or [],
    )

    with _stub_server(state) as base:
        assert ablation._architect_serves_model(base) is False
        with ablation._architect_endpoint(
            base,
            "stub/Model:Q4_K_M",
            llama_exe="<llama>",
            hf_cache_dir=NCM_ROOT,
            llama_router_url=base,  # architect_url == router_url
            ctx_size=4096,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            parallel=1,
        ) as (url, record):
            assert url == "http://127.0.0.1:59999"
            assert record == _fake_resolve(["stub/Model:Q4_K_M"])[0]

    assert len(launched) == 1
    assert launched[0]["gguf_path"] == "<stub>/stub/Model:Q4_K_M.gguf"
    assert launched[0]["ctx_size"] == 4096
    assert unload_calls == [base]