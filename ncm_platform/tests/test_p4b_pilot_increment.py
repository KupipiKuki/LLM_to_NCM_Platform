"""Offline tests for Pilot Increment 2 (P4B): CLI, pipeline, rework fix & mock harness."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

_NCM_ROOT = Path(__file__).resolve().parent.parent
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))
if str(_NCM_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT / "benchmarks"))

from pilot.cli import main as cli_main  # noqa: E402
from pilot.contracts import validate_sha256_hex  # noqa: E402
from pilot.pipeline import (  # noqa: E402
    RETAINED_REGISTRY_LF_SHA256,
    build_evidence_bundle,
    ingest_telemetry_jsonl,
    verify_closeout_readiness,
)
from run_p2_cluster_ablation import _grade_python  # noqa: E402
from run_p3_specialist_qualification import build_sme_retrieval_kb  # noqa: E402
from run_p4b_pilot_increment import (  # noqa: E402
    check_blind_disjointness,
    compact_ast_safe_sme_header,
    load_blind_18,
    run_mock_increment,
)
from training.specialist_factory import RetrievalBackedSMEHelper  # noqa: E402


def _repo_root() -> Path:
    return _NCM_ROOT.parent if (_NCM_ROOT / "docs" / "engineering_cycle").is_dir() else _NCM_ROOT


def test_aud_p4a_01_trailing_newline_rejected() -> None:
    assert validate_sha256_hex("b" * 64) == "b" * 64
    with pytest.raises(ValueError):
        validate_sha256_hex(("b" * 64) + "\n")
    with pytest.raises(ValueError):
        validate_sha256_hex(("b" * 64) + "\r\n")


def test_rework_p4b_01_ingest_enforces_staged_only(tmp_path: Path) -> None:
    mixed = (
        '{"event_id": "e1", "phase_id": "P4B", "staged_only": true, "auto_reload": false}\n'
        '{"event_id": "e2", "phase_id": "P4B", "staged_only": false, "auto_reload": false}\n'
        '{"event_id": "e3", "phase_id": "P4B", "staged_only": true, "auto_reload": true}\n'
        '{broken json\n'
    )
    res_strict = ingest_telemetry_jsonl(mixed, require_staged_only=True)
    assert res_strict["ok"] is False
    assert res_strict["valid_count"] == 1
    assert res_strict["skipped_count"] == 1
    assert len(res_strict["staged_only_violations"]) == 2

    res_permissive = ingest_telemetry_jsonl(
        '{"event_id": "e2", "phase_id": "P4B", "staged_only": false}\n',
        require_staged_only=False,
    )
    assert res_permissive["ok"] is True

    # CLI exit codes: 0 on clean staged-only file, 2 on non-staged-only violation
    bad_file = tmp_path / "bad.jsonl"
    good_file = tmp_path / "good.jsonl"
    bad_file.write_text(mixed, encoding="utf-8", newline="\n")
    good_file.write_text(
        '{"event_id": "e1", "phase_id": "P4B", "staged_only": true, "auto_reload": false}\n',
        encoding="utf-8",
        newline="\n",
    )
    assert cli_main(["--repo-root", str(tmp_path), "ingest-telemetry", "--jsonl-path", "bad.jsonl"]) == 2
    assert cli_main(["--repo-root", str(tmp_path), "ingest-telemetry", "--jsonl-path", "good.jsonl"]) == 0


def test_build_evidence_bundle_and_closeout_readiness() -> None:
    root = _repo_root()
    bundle = build_evidence_bundle(
        root,
        ["ncm_platform/pilot/contracts.py", "ncm_platform/pilot/pipeline.py"],
        phase_id="P4B",
    )
    assert bundle["file_count"] == 2
    assert all(len(item["lf_sha256"]) == 64 for item in bundle["files"])

    with pytest.raises(ValueError):
        build_evidence_bundle(root, ["../outside.txt"], phase_id="P4B")

    closeout = verify_closeout_readiness(repo_root=root)
    assert closeout["ready_for_final_acceptance"] is True
    assert closeout["trace_coverage_pct"] == 100.0
    assert closeout["registry_lf_sha256"] == RETAINED_REGISTRY_LF_SHA256
    assert closeout["all_prior_accepted"] is True
    assert cli_main(["--repo-root", str(root), "closeout-check"]) == 0


def test_p4b_blind_18_disjoint_and_compact_sme_framing() -> None:
    cases = load_blind_18()
    assert len(cases) == 18
    disjoint = check_blind_disjointness(cases)
    assert disjoint["disjoint_ok"] is True

    helper = RetrievalBackedSMEHelper(build_sme_retrieval_kb())
    families = {}
    for c in cases:
        families[c["family"]] = families.get(c["family"], 0) + 1
        if c["family"] != "pilot_sme_ast_safe":
            ok, err = _grade_python(c["reference_code"], c["hidden_tests"])
            assert ok, f"Reference failed {c['id']}: {err}"
        else:
            hdr, hits = compact_ast_safe_sme_header(c, helper)
            lines = hdr.splitlines()
            if c.get("is_clean_control"):
                assert hits == []
                assert hdr == c["header"]
            elif hits:
                assert len(hits) == 1
                assert lines[0].startswith("# Hint: ")
            else:
                assert hdr == c["header"]
            assert lines[-1].startswith("def ")

    assert families == {
        "pilot_cli_pipeline": 6,
        "pilot_rework_and_rollback": 6,
        "pilot_sme_ast_safe": 6,
    }


def test_run_p4b_mock_increment_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "p4b_mock.json"
    res = run_mock_increment(out_path=out_file, stage_dir=tmp_path / "stage", seed=402)
    assert out_file.is_file()
    assert res["mode"] == "mock"
    assert res["zero_pollution"] is True
    assert res["cli_and_pipeline_checks"]["aud_p4a_01_trailing_nl_rejected"] is True
    assert res["cli_and_pipeline_checks"]["rework_p4b_01_bad_rejected"] is True
    assert res["cli_and_pipeline_checks"]["cli_health_exit_code"] == 0
    assert res["cli_and_pipeline_checks"]["cli_bad_telemetry_exit_code"] == 2
    assert res["rollback_verification"]["rollback_ok"] is True
    assert res["replay_disposition"]["staged_only"] is True
    assert res["summary"]["blind_18_summary"]["total_cases"] == 18
