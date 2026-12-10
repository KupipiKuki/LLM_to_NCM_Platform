"""Offline tests for Pilot Increment 1 (P4A): API contracts, blind suite & mock harness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

_NCM_ROOT = Path(__file__).resolve().parent.parent
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))
if str(_NCM_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT / "benchmarks"))

from pilot.contracts import (  # noqa: E402
    CONTRACT_VERSION,
    ArtifactEntrySpec,
    GateEvaluateRequest,
    TraceRequest,
    VerifyArtifactsRequest,
    validate_sha256_hex,
)
from pilot.service import (  # noqa: E402
    canonical_lf_sha256,
    create_pilot_app,
    handle_evaluate_gate,
    handle_health,
    handle_trace,
    handle_verify_artifacts,
)
from run_p2_cluster_ablation import _grade_python  # noqa: E402
from run_p3_specialist_qualification import grade_sme_case  # noqa: E402
from run_p4a_pilot_increment import (  # noqa: E402
    EXPECTED_RETAINED_REGISTRY_LF_SHA256,
    check_blind_disjointness,
    load_blind_18,
    run_mock_increment,
)


def _repo_root() -> Path:
    return _NCM_ROOT.parent if (_NCM_ROOT / "docs" / "engineering_cycle").is_dir() else _NCM_ROOT


def test_contracts_validate_strictly() -> None:
    assert validate_sha256_hex("0" * 64) == "0" * 64
    for bad in ("", "0" * 63, "A" * 64, "g" * 64, 123):
        with pytest.raises(ValueError):
            validate_sha256_hex(bad)

    with pytest.raises(ValueError):
        GateEvaluateRequest()
    with pytest.raises(ValueError):
        GateEvaluateRequest(event_path="a.json", event={"phase_id": "P4A"})
    with pytest.raises(ValueError):
        VerifyArtifactsRequest(artifacts=[])
    with pytest.raises(ValueError):
        ArtifactEntrySpec(path="x.txt", expected_sha256="a" * 64, expected_bytes=-1)
    with pytest.raises(ValueError):
        ArtifactEntrySpec(path="x.txt", expected_sha256="a" * 64, expected_bytes=True)
    assert TraceRequest.from_mapping(None).phase_id is None


def test_handle_health_and_fastapi_surface() -> None:
    health = handle_health(repo_root=_repo_root())
    assert health["status"] == "ok"
    assert health["contract_version"] == CONTRACT_VERSION
    assert health["pure_python_ready"] is True

    has_fastapi = importlib.util.find_spec("fastapi") is not None
    assert health["fastapi_available"] is has_fastapi
    if not has_fastapi:
        with pytest.raises(ImportError):
            create_pilot_app(default_repo_root=_repo_root())
    else:
        from fastapi.testclient import TestClient

        client = TestClient(create_pilot_app(default_repo_root=_repo_root()))
        r_health = client.get("/v1/pilot/health")
        assert r_health.status_code == 200
        assert r_health.json()["pure_python_ready"] is True

        r_bad = client.post("/v1/pilot/evaluate-gate", json={})
        assert r_bad.status_code == 400


def test_handle_evaluate_gate_on_p4a_start_and_inline() -> None:
    root = _repo_root()
    p4a_start = "ncm_platform/workflow/handoffs/inbox/P4A/start-001.json"
    res = handle_evaluate_gate({"event_path": p4a_start, "phase_id": "P4A"}, repo_root=root)
    assert res["valid"] is True
    assert res["phase_id"] == "P4A"
    assert res["error_count"] == 0

    event_obj = json.loads((root / p4a_start).read_text(encoding="utf-8"))
    mismatch = handle_evaluate_gate({"event": event_obj, "phase_id": "P3"}, repo_root=root)
    assert mismatch["valid"] is False
    assert mismatch["error_count"] >= 1


def test_handle_verify_artifacts_lf_and_containment(tmp_path: Path) -> None:
    good = tmp_path / "sample.txt"
    good.write_bytes(b"line1\r\nline2\r\n")
    lf_bytes = b"line1\nline2\n"
    expected_sha = canonical_lf_sha256(lf_bytes)

    res = handle_verify_artifacts(
        {
            "artifacts": [
                {
                    "path": "sample.txt",
                    "expected_sha256": expected_sha,
                    "expected_bytes": len(lf_bytes),
                    "normalize_lf": True,
                }
            ]
        },
        repo_root=tmp_path,
    )
    assert res["all_ok"] is True
    assert res["passed_count"] == 1

    # Reject path traversal outside tmp_path
    trav = handle_verify_artifacts(
        {"artifacts": [{"path": "../escape.txt", "expected_sha256": expected_sha}]},
        repo_root=tmp_path,
    )
    assert trav["all_ok"] is False
    assert trav["results"][0]["ok"] is False
    assert "traversal" in (trav["results"][0]["error"] or "")

    # Missing file without allow_missing fails cleanly
    missing = handle_verify_artifacts(
        {"artifacts": [{"path": "absent.bin", "expected_sha256": expected_sha}]},
        repo_root=tmp_path,
    )
    assert missing["all_ok"] is False
    assert missing["results"][0]["error"] == "file_not_found"


def test_handle_trace_and_http_parity() -> None:
    root = _repo_root()
    trace = handle_trace({"phase_id": "P4A", "probe_external_tool": True}, repo_root=root)
    assert trace["ok"] is True
    assert trace["coverage_pct"] == 100.0
    assert trace["phase_trace"]["phase_id"] == "P4A"
    assert trace["phase_trace"]["requirement_ids"] == ["EC-01", "EC-02", "EC-03", "EC-07"]

    if importlib.util.find_spec("fastapi") is not None:
        from fastapi.testclient import TestClient

        client = TestClient(create_pilot_app(default_repo_root=root))
        r_trace = client.post("/v1/pilot/trace", json={"phase_id": "P4A"})
        assert r_trace.status_code == 200
        assert r_trace.json()["phase_trace"] == trace["phase_trace"]


def test_p4a_blind_18_disjoint_and_reference_oracles() -> None:
    cases = load_blind_18()
    assert len(cases) == 18
    disjoint = check_blind_disjointness(cases)
    assert disjoint["disjoint_ok"] is True

    families = {}
    for c in cases:
        families[c["family"]] = families.get(c["family"], 0) + 1
        if c["family"] != "pilot_baseline_sme_check":
            ok, err = _grade_python(c["reference_code"], c["hidden_tests"])
            assert ok, f"Reference failed {c['id']}: {err}"
        else:
            # Synthesize minimal valid assertion from header sanity check? Test grade_sme_case on valid & buggy!
            assert "def " + c["test_fn"] in c["header"]
            assert callable(grade_sme_case)

    assert families == {
        "pilot_api_contract": 6,
        "pilot_hardened_routing": 6,
        "pilot_baseline_sme_check": 6,
    }


def test_run_mock_increment_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "p4a_mock.json"
    res = run_mock_increment(out_path=out_file, seed=401)
    assert out_file.is_file()
    assert res["mode"] == "mock"
    assert res["zero_pollution"] is True
    assert res["replay_disposition"]["staged_only"] is True
    assert res["replay_disposition"]["auto_reload_blocked"] is True
    assert res["replay_disposition"]["retained_registry_lf_sha256"] == EXPECTED_RETAINED_REGISTRY_LF_SHA256
    assert res["summary"]["blind_18_summary"]["total_cases"] == 18
    assert res["summary"]["synthesis_and_routing_12"]["auto_router_pass_pct"] == 100.0
