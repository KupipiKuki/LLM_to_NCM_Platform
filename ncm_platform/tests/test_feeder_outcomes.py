import json
import sqlite3

import pytest

from benchmarks.feeder_outcomes import import_report
from runtime.telemetry.outcome_store import OutcomeStore


BASELINE = {
    "runtime_commit": "frozen", "artifact_count": 2, "artifact_reference": "reference",
    "registry_sha256": "registry", "artifact_manifest_sha256": "manifest",
}
REGISTRY = {"experts": {"grid": {"pool": "python"}}}
ARTIFACTS = {
    "expert:grid:adapter_model.safetensors": {"sha256": "old-grid"},
    "pool:python:model.safetensors": {"sha256": "base"},
}


def report(**extra):
    return {"runtime_commit": "frozen", "verified_artifacts": 2, **extra}


def test_outcome_import_is_idempotent_and_keeps_only_local_metadata(tmp_path):
    path = tmp_path / "telemetry.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE invocations (id INTEGER)")
        conn.execute("INSERT INTO invocations VALUES (7)")
    raw = report(
        staged_adapter={
            "expert": "grid", "frozen_adapter_sha256": "old-grid",
            "adapter_sha256": "candidate", "evaluation_registry_sha256": "staged-registry",
        },
        results=[
            {
                "case": "solver-1", "family": "solver", "mode": "automatic",
                "expected_expert": "grid", "executed_expert": "grid", "passed": False,
                "failure": "behavior", "verifier_error": "IndexError: private-assertion",
                "returned_code": "private-source", "header": "private-prompt",
            },
            {
                "case": "solver-1", "family": "solver", "mode": "explicit",
                "expected_expert": "grid", "executed_expert": "grid", "passed": True,
            },
        ],
    )
    store = OutcomeStore(path)
    assert import_report(store, raw, BASELINE, REGISTRY, ARTIFACTS)["events_added"] == 2
    reopened = OutcomeStore(path)
    assert not import_report(reopened, raw, BASELINE, REGISTRY, ARTIFACTS)["inserted"]
    row, = reopened.lookup(case_id="solver-1", expert="grid", adapter_sha256="candidate", verdict="fail")
    assert row["requested_expert"] == "auto" and row["adapter_sha256"] == "candidate"
    assert row["evidence"]["error_class"] == "IndexError"
    assert row["provenance"]["evaluation_registry_sha256"] == "staged-registry"
    assert row["provenance"]["eligible_for_reuse"] is False
    assert len(reopened.lookup(verdict="pass")) == 1
    assert "private-" not in json.dumps(row)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT id FROM invocations").fetchone() == (7,)


def test_duplicate_event_rolls_back_the_whole_import(tmp_path):
    store = OutcomeStore(tmp_path / "telemetry.sqlite3")
    row = {
        "case": "solver-1", "mode": "explicit", "expected_expert": "grid",
        "executed_expert": "grid", "passed": False,
    }
    with pytest.raises(sqlite3.IntegrityError):
        import_report(store, report(results=[row, row]), BASELINE, REGISTRY, ARTIFACTS)
    assert store.list_runs() == []
    assert store.lookup() == []


def test_historical_summary_does_not_invent_case_outcomes(tmp_path):
    store = OutcomeStore(tmp_path / "telemetry.sqlite3")
    raw = report(
        report_kind="historical_baseline_summary", source_report="archived",
        mode_summary={"explicit": {"total": 30, "passed": 6}}, family_summary={},
    )
    response = import_report(store, raw, BASELINE, REGISTRY, ARTIFACTS)
    assert response["inserted"] and response["events_added"] == 0
    assert store.list_runs()[0]["summary"]["mode_summary"]["explicit"]["passed"] == 6
    assert store.lookup() == []
