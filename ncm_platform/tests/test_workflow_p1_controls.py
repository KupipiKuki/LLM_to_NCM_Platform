"""Offline deterministic P1 controls tests (VC-01, VC-02, VC-03).

Every temporary Git repository, ledger database and lock file lives inside a
``tempfile.TemporaryDirectory()``.  The only external state touched is the
read-only dry-run reconciliation against this worktree's real
``codex/ncm-engineering-cycle`` history, which never mutates the repository.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest

NCM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = NCM_ROOT.parent
if str(NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(NCM_ROOT))

from workflow import ledger as ledger_module  # noqa: E402
from workflow import monitor as monitor_module  # noqa: E402
from workflow import schema_validator as sv  # noqa: E402
from workflow import sysml_trace as st  # noqa: E402

DOCS = NCM_ROOT / "docs" / "engineering_cycle"
SCHEMA = sv.load_json(DOCS / "handoff.schema.json")
INVENTORY = sv.load_json(DOCS / "phase_inventory.json")
MODEL_TEXT_LF = (DOCS / "EngineeringCycle.sysml").read_text(
    encoding="utf-8-sig"
).replace("\r\n", "\n")
MODEL_SHA256 = hashlib.sha256(MODEL_TEXT_LF.encode("utf-8")).hexdigest()
BRANCH = "codex/ncm-engineering-cycle"
REAL_BASELINE = "0b5ebf3e5075e2e3f1c8bf185dfad9efd1b9edea"
REAL_MODEL_SHA256 = "a44e403b58ea0f8c9159e2aba5bb9fa90e671b3c669accee914419238d1ba97c"
REAL_P1_BLOB_SHA256 = "e6e4046b40561dd4cf872671de4ef005034168176491bf8a533cdc320efb62cd"
DIGEST = "a" * 64


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def temp_env():
    with tempfile.TemporaryDirectory(prefix="ncm-p1-controls-") as directory:
        yield Path(directory)


def _git(repo: Path, *args: str, check: bool = True) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    ).stdout


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def _init_repo(base: Path) -> tuple[Path, str]:
    repo = base / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "symbolic-ref", "HEAD", f"refs/heads/{BRANCH}")
    _git(repo, "config", "user.email", "delivery@example.test")
    _git(repo, "config", "user.name", "NCM Delivery")
    _git(repo, "config", "core.autocrlf", "false")
    _write_lf(
        repo / "ncm_platform/docs/engineering_cycle/EngineeringCycle.sysml",
        MODEL_TEXT_LF,
    )
    baseline = _commit(repo, "baseline engineering model")
    return repo, baseline


def _phase(phase_id: str) -> Mapping[str, Any]:
    return next(phase for phase in INVENTORY["phases"] if phase["id"] == phase_id)


def _base_event(
    event_id: str,
    kind: str,
    phase_id: str,
    *,
    baseline: str,
    payload: dict,
    issued_by: str = "Architect",
) -> dict:
    phase = _phase(phase_id)
    return {
        "schema_version": 1,
        "project_id": "ncm-engineering-cycle",
        "event_id": event_id,
        "kind": kind,
        "phase_id": phase_id,
        "issued_by": issued_by,
        "issued_at": "2026-12-09T10:15:09Z",
        "baseline_git_sha": baseline,
        "model_sha256": MODEL_SHA256,
        "requirement_ids": list(phase["requirements"]),
        "verification_ids": list(phase["checks"]),
        "payload": payload,
    }


def _start_event(
    event_id: str,
    phase_id: str,
    baseline: str,
    *,
    attempt: int = 1,
    preceding: Optional[str] = None,
    rework_id: Optional[str] = None,
    write_paths: Optional[list[str]] = None,
    read_paths: Optional[list[str]] = None,
) -> dict:
    payload = {
        "summary": f"Start {phase_id} controlled work",
        "attempt": attempt,
        "preceding_acceptance_id": preceding,
        "rework_id": rework_id,
        "read_paths": read_paths
        or ["ncm_platform/docs/engineering_cycle/**", "ncm_platform/tests/**"],
        "write_paths": write_paths or [f"ncm_platform/workflow/evidence/{phase_id}/**"],
        "deliverables": [f"Deliver {phase_id} controls"],
    }
    return _base_event(event_id, "phase_start", phase_id, baseline=baseline, payload=payload)


def _acceptance_event(
    event_id: str,
    phase_id: str,
    baseline: str,
    *,
    qa_digest: str = "1" * 64,
    audit_digest: str = "2" * 64,
    issued_by: str = "Architect",
) -> dict:
    payload = {
        "summary": f"Accept {phase_id} candidate",
        "candidate_git_sha": baseline,
        "evidence_sha256": "3" * 64,
        "qa_evidence_sha256": qa_digest,
        "audit_evidence_sha256": audit_digest,
    }
    return _base_event(
        event_id,
        "phase_acceptance",
        phase_id,
        baseline=baseline,
        payload=payload,
        issued_by=issued_by,
    )


def _rework_event(event_id: str, phase_id: str, baseline: str) -> dict:
    payload = {
        "summary": f"Rework {phase_id}",
        "candidate_git_sha": baseline,
        "evidence_sha256": "4" * 64,
        "blocking_findings": ["VC-02 resume guard missing"],
        "correction_paths": ["ncm_platform/workflow/*.py"],
    }
    return _base_event(event_id, "phase_rework", phase_id, baseline=baseline, payload=payload)


def _complete_event(event_id: str, baseline: str, final_acceptance_id: str) -> dict:
    payload = {
        "summary": "Close the engineering cycle",
        "final_acceptance_id": final_acceptance_id,
        "closeout_evidence_sha256": "5" * 64,
    }
    return _base_event(
        event_id, "project_complete", "P4B", baseline=baseline, payload=payload
    )


def _deliver(repo: Path, event: Mapping[str, Any]) -> tuple[str, str]:
    serialized = json.dumps(event, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    path = (
        repo
        / "ncm_platform/workflow/handoffs/inbox"
        / str(event["phase_id"])
        / f"{event['event_id']}.json"
    )
    _write_bytes(path, serialized)
    commit = _commit(repo, str(event["event_id"]))
    return commit, hashlib.sha256(serialized).hexdigest()


def _reconcile(
    repo: Path,
    state_dir: Path,
    *,
    read_only: bool = False,
    identities: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> dict:
    with ledger_module.WorkflowLedger(state_dir) as ledger:
        return monitor_module.reconcile_branch(
            str(repo),
            BRANCH,
            ledger,
            schema=SCHEMA,
            inventory=INVENTORY,
            read_only=read_only,
            identities=identities,
            **kwargs,
        )


def _statuses(summary: Mapping[str, Any]) -> list[tuple[str, str, Optional[str]]]:
    return [
        (receipt.get("event_id"), receipt.get("status"), receipt.get("reason"))
        for receipt in summary["receipts"]
    ]


# ---------------------------------------------------------------------------
# VC-01: model, trace, digest, schema and path validation
# ---------------------------------------------------------------------------


def test_vc01_sysml_parse_completeness():
    parsed = st.parse_engineering_cycle(DOCS / "EngineeringCycle.sysml")

    assert parsed["packages"] == ["EngineeringCycle"]
    for name in ("Architect", "WorkflowAuditor", "PreparationGroup", "ImplementationGroup"):
        assert name in parsed["part_defs"]
    assert {"PhaseBaseline", "PhaseHandoff", "EvidenceBundle"}.issubset(parsed["item_defs"])
    assert {"ValidStart", "PhaseAccepted", "ProjectCompleteConfirmed"}.issubset(
        parsed["attribute_defs"]
    )

    assert list(parsed["requirements"]) == [f"EC-{i:02d}" for i in range(1, 8)]
    assert list(parsed["verifications"]) == [f"VC-{i:02d}" for i in range(1, 8)]
    assert parsed["links"] == {f"VC-{i:02d}": f"EC-{i:02d}" for i in range(1, 8)}

    states = parsed["states"]["ProjectLifecycle"]
    assert len(states) == 7
    assert "executingPhase" in states and "reworkRequired" in states
    assert len(parsed["transitions"]) == 8
    transition_names = {transition["name"] for transition in parsed["transitions"]}
    assert {"receiveStart", "resumePhase", "acceptPhase", "closeProject"}.issubset(
        transition_names
    )
    assert parsed["initial_states"]["ProjectLifecycle"] == [("start", "waitingForStart")]

    assert parsed["actions"]["PhaseDelivery"] == [
        "validateHandoff",
        "prepareWork",
        "implementWork",
        "runIndependentQa",
        "runWorkflowAudit",
        "assembleEvidence",
        "performArchitectAcceptance",
    ]
    assert len(parsed["actions"]["SpecialistLifecycle"]) == 6
    assert st.validate_trace(parsed) == []


def test_vc01_requirement_task_check_coverage_is_100_percent():
    parsed = st.parse_engineering_cycle(DOCS / "EngineeringCycle.sysml")
    fixture = st.default_harness_fixture()
    report = st.check_full_coverage(INVENTORY, parsed, fixture)

    assert report["trace_errors"] == []
    assert report["task_coverage"]["ok"] is True
    assert report["task_coverage"]["task_count"] == 7
    assert report["inventory_coverage"]["coverage_pct"] == 100.0
    assert report["inventory_coverage"]["required"] == report["inventory_coverage"]["covered"]
    for phase_id, phase_report in report["inventory_coverage"]["phases"].items():
        assert phase_report["coverage_pct"] == 100.0, phase_id
        assert phase_report["missing"] == []
    assert report["ok"] is True


def test_vc01_coverage_detects_missing_task():
    parsed = st.parse_engineering_cycle(DOCS / "EngineeringCycle.sysml")
    fixture = [task for task in st.default_harness_fixture() if task["verification_id"] != "VC-03"]
    report = st.check_full_coverage(INVENTORY, parsed, fixture)

    assert report["ok"] is False
    assert report["inventory_coverage"]["coverage_pct"] < 100.0
    assert any("EC-03->VC-03" in item for item in report["inventory_coverage"]["missing"])


def test_vc01_inventory_alignment_and_predecessor_chain():
    assert sv.validate_phase_inventory(INVENTORY) == []
    start = sv.load_json(NCM_ROOT / "workflow/handoffs/inbox/P1/start-001.json")
    assert sv.validate_event_inventory_alignment(start, INVENTORY) == []

    broken_predecessor = json.loads(json.dumps(INVENTORY))
    broken_predecessor["phases"][2]["predecessor"] = "P0"
    errors = sv.validate_phase_inventory(broken_predecessor)
    assert any("predecessor" in error for error in errors)

    misaligned = json.loads(json.dumps(start))
    misaligned["requirement_ids"] = ["EC-04"]
    alignment_errors = sv.validate_event_inventory_alignment(misaligned, INVENTORY)
    assert alignment_errors


def test_vc01_model_sha256_match_and_mismatch():
    match = sv.verify_model_sha256(
        REPO_ROOT, REAL_BASELINE, REAL_MODEL_SHA256
    )
    assert match["matches"] is True
    assert match["actual_sha256"] == REAL_MODEL_SHA256
    assert match["lf_only"] is True

    mismatch = sv.verify_model_sha256(
        REPO_ROOT, REAL_BASELINE, "f" * 64
    )
    assert mismatch["matches"] is False
    assert mismatch["actual_sha256"] == REAL_MODEL_SHA256
    with pytest.raises(sv.ModelHashError):
        sv.verify_model_sha256(
            REPO_ROOT, REAL_BASELINE, "f" * 64, raise_on_mismatch=True
        )


def test_vc01_schema_validator_parity():
    valid_events = [
        sv.load_json(NCM_ROOT / "workflow/handoffs/inbox/P0/start-001.json"),
        sv.load_json(NCM_ROOT / "workflow/handoffs/inbox/P0/acceptance-001.json"),
        sv.load_json(NCM_ROOT / "workflow/handoffs/inbox/P1/start-001.json"),
    ]
    invalid_events = []
    for mutation in (
        lambda e: e.pop("event_id"),
        lambda e: e.__setitem__("schema_version", 2),
        lambda e: e.__setitem__("event_id", "bad id"),
        lambda e: e.__setitem__("issued_at", "not-a-date"),
        lambda e: e["payload"].__setitem__("unexpected", True),
        lambda e: e.__setitem__("verification_ids", ["VC-01", "VC-01"]),
        lambda e: e["payload"].__setitem__("attempt", 0),
        lambda e: e.__setitem__("kind", "bogus_kind"),
        lambda e: e.__setitem__("requirement_ids", ["EC-09"]),
        lambda e: e.__setitem__("baseline_git_sha", "ABC"),
    ):
        candidate = json.loads(json.dumps(valid_events[2]))
        mutation(candidate)
        invalid_events.append(candidate)

    for event in valid_events:
        assert sv.collect_validation_errors(event, SCHEMA, use_jsonschema=False) == []
    for event in invalid_events:
        stdlib_errors = sv.collect_validation_errors(event, SCHEMA, use_jsonschema=False)
        selected_errors = sv.collect_validation_errors(event, SCHEMA, use_jsonschema=True)
        assert stdlib_errors, "pure stdlib validator missed an invalid event"
        assert bool(selected_errors) == bool(stdlib_errors)

    if sv.JSONSCHEMA_AVAILABLE:
        for event in invalid_events:
            assert sv.validate_event_jsonschema(event, SCHEMA)
        assert sv.validate_event_jsonschema(valid_events[2], SCHEMA) == []


def test_vc01_path_traversal_rejection():
    for unsafe in ("/etc/passwd", "C:\\Windows\\x", "..\\escape", "a/../b", "~/home"):
        with pytest.raises(sv.PathScopeError):
            sv.normalize_relative_path(unsafe)

    assert sv.normalize_relative_path("ncm_platform\\workflow\\*.py") == (
        "ncm_platform/workflow/*.py"
    )
    event = json.loads(
        (NCM_ROOT / "workflow/handoffs/inbox/P1/start-001.json").read_text(encoding="utf-8")
    )
    event["payload"]["write_paths"] = ["ncm_platform/workflow/../../escape.py"]
    errors = sv.validate_event_paths(event)
    assert errors and "traversal" in errors[0].lower()


def test_vc01_sysmlv2tool_unavailability_is_honest():
    result = st.run_optional_sysmlv2tool(DOCS / "EngineeringCycle.sysml")
    assert result["sysmlv2tool_available"] is False
    assert result["invoked"] is False
    assert result["parser"] == "pure-python-stdlib"
    assert result["stdout"] is None
    assert result["returncode"] is None
    assert any("not installed" in note for note in result["notes"])
    # The pure parser still produces a complete graph.
    parsed = st.parse_engineering_cycle(DOCS / "EngineeringCycle.sysml")
    assert len(parsed["links"]) == 7


# ---------------------------------------------------------------------------
# VC-02: real temporary Git repository lifecycle/recovery tests
# ---------------------------------------------------------------------------


def test_vc02_p0_bootstrap_start_receipt(temp_env):
    repo, baseline = _init_repo(temp_env)
    event = _start_event("P0-start-001", "P0", baseline)
    commit, blob_sha = _deliver(repo, event)

    summary = _reconcile(repo, temp_env / "ledger")

    assert summary["processed"] == 1 and summary["blocked"] == 0
    receipt = summary["receipts"][0]
    assert receipt["event_id"] == "P0-start-001"
    assert receipt["status"] == "accepted"
    assert receipt["event_commit_sha"] == commit
    assert receipt["event_blob_sha256"] == blob_sha
    assert receipt["model_sha256_verified"] is True
    assert summary["cursor_after"] == commit
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        assert ledger.cursor(BRANCH) == commit
        assert ledger.active_phase() == "P0"
        assert ledger.get_receipt("P0-start-001")["status"] == "accepted"


def test_vc02_duplicate_delivery_returns_original_receipt(temp_env):
    repo, baseline = _init_repo(temp_env)
    event = _start_event("P0-start-001", "P0", baseline)
    commit, blob_sha = _deliver(repo, event)
    first = _reconcile(repo, temp_env / "ledger")
    original = first["receipts"][0]

    # Re-running the monitor after cursor advance observes no new commits.
    second = _reconcile(repo, temp_env / "ledger")
    assert second["receipts"] == []
    assert second["cursor_after"] == commit

    # Direct replay of the same (event_id, content_sha256) returns the original.
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        replay = ledger.process_event(
            event,
            branch=BRANCH,
            event_commit_sha=commit,
            event_blob_sha256=blob_sha,
            repo=repo,
            inventory=INVENTORY,
        )
    assert replay == original


def test_vc02_reused_event_id_mutated_bytes_blocked_with_incident(temp_env):
    repo, baseline = _init_repo(temp_env)
    event = _start_event("P0-start-001", "P0", baseline)
    _deliver(repo, event)
    _reconcile(repo, temp_env / "ledger")

    mutated = json.loads(json.dumps(event))
    mutated["payload"]["summary"] = "Mutated bytes for the same event id"
    _deliver(repo, mutated)
    second = _reconcile(repo, temp_env / "ledger")

    assert second["blocked"] == 1
    blocked = second["receipts"][0]
    assert blocked["status"] == "blocked"
    assert blocked["reason"] == "event_id_reuse_content_mismatch"
    assert blocked.get("incident_id")
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        incidents = ledger.list_incidents()
        assert any(
            incident["event_id"] == "P0-start-001"
            and incident["kind"] == "event_id_reuse_content_mismatch"
            for incident in incidents
        )
        # The original acceptance still governs the state.
        assert ledger.get_receipt("P0-start-001")["status"] == "accepted"


def test_vc02_multicommit_push_and_restart_recovery(temp_env):
    repo, baseline = _init_repo(temp_env)
    _deliver(repo, _start_event("P0-start-001", "P0", baseline))
    acceptance_commit, _ = _deliver(
        repo, _acceptance_event("P0-acceptance-001", "P0", baseline)
    )

    first = _reconcile(repo, temp_env / "ledger")
    assert [item[0] for item in _statuses(first)] == [
        "P0-start-001",
        "P0-acceptance-001",
    ]
    assert all(item[1] == "accepted" for item in _statuses(first))
    assert first["cursor_after"] == acceptance_commit

    # Restart / missed-webhook recovery from the durable cursor.
    restarted = _reconcile(repo, temp_env / "ledger")
    assert restarted["receipts"] == []
    assert restarted["cursor_before"] == acceptance_commit

    _deliver(repo, _start_event("P1-start-001", "P1", baseline, preceding="P0-acceptance-001"))
    resumed = _reconcile(repo, temp_env / "ledger")
    assert [item[0] for item in _statuses(resumed)] == ["P1-start-001"]
    assert resumed["receipts"][0]["status"] == "accepted"


def test_vc02_history_rewrite_rejected(temp_env):
    repo, baseline = _init_repo(temp_env)
    start_commit, _ = _deliver(repo, _start_event("P0-start-001", "P0", baseline))
    _reconcile(repo, temp_env / "ledger")

    # Rewrite history: drop the processed start commit and publish a different
    # event from the baseline instead.
    _git(repo, "reset", "--hard", baseline)
    _deliver(repo, _acceptance_event("P0-acceptance-001", "P0", baseline))
    rewritten = _reconcile(repo, temp_env / "ledger")

    assert rewritten["error"] == "history_rewrite"
    assert rewritten["cursor_after"] == start_commit
    assert rewritten["incidents"] >= 1
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        assert any(
            incident["kind"] == "history_rewrite" for incident in ledger.list_incidents()
        )


def test_vc02_stale_head_rejected(temp_env):
    repo, baseline = _init_repo(temp_env)
    start_commit, _ = _deliver(repo, _start_event("P0-start-001", "P0", baseline))
    _deliver(repo, _acceptance_event("P0-acceptance-001", "P0", baseline))
    _reconcile(repo, temp_env / "ledger")

    # Move the branch backwards behind the cursor.
    _git(repo, "reset", "--hard", start_commit)
    stale = _reconcile(repo, temp_env / "ledger")

    assert stale["error"] == "stale_head"
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        assert any(incident["kind"] == "stale_head" for incident in ledger.list_incidents())


def test_vc02_successor_phase_blocked_before_acceptance(temp_env):
    repo, baseline = _init_repo(temp_env)
    _deliver(repo, _start_event("P1-start-001", "P1", baseline, preceding="P0-acceptance-001"))

    summary = _reconcile(repo, temp_env / "ledger")
    assert summary["blocked"] == 1
    receipt = summary["receipts"][0]
    assert receipt["status"] == "blocked"
    assert receipt["reason"] == "predecessor_acceptance_missing"


def test_vc02_rework_resume_guards(temp_env):
    repo, baseline = _init_repo(temp_env)
    _deliver(repo, _start_event("P0-start-001", "P0", baseline))
    _deliver(repo, _acceptance_event("P0-acceptance-001", "P0", baseline))
    _deliver(repo, _start_event("P1-start-001", "P1", baseline, preceding="P0-acceptance-001"))
    _deliver(repo, _rework_event("P1-rework-001", "P1", baseline))
    first = _reconcile(repo, temp_env / "ledger")
    assert all(item[1] == "accepted" for item in _statuses(first))
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        assert ledger.phase_status() == "rework_required"

    # Resume without rework_id is blocked.
    _deliver(
        repo,
        _start_event(
            "P1-start-002", "P1", baseline, attempt=2, preceding="P0-acceptance-001"
        ),
    )
    without_rework = _reconcile(repo, temp_env / "ledger")
    assert without_rework["receipts"][0]["status"] == "blocked"
    assert without_rework["receipts"][0]["reason"] == "rework_id_required"

    # Resume with rework_id but a non-incremented attempt is blocked.
    _deliver(
        repo,
        _start_event(
            "P1-start-003",
            "P1",
            baseline,
            attempt=1,
            preceding="P0-acceptance-001",
            rework_id="P1-rework-001",
        ),
    )
    bad_attempt = _reconcile(repo, temp_env / "ledger")
    assert bad_attempt["receipts"][0]["status"] == "blocked"
    assert bad_attempt["receipts"][0]["reason"] == "attempt_not_incremented"

    # Valid resume: matching rework_id + attempt 2.
    _deliver(
        repo,
        _start_event(
            "P1-start-004",
            "P1",
            baseline,
            attempt=2,
            preceding="P0-acceptance-001",
            rework_id="P1-rework-001",
        ),
    )
    valid = _reconcile(repo, temp_env / "ledger")
    assert valid["receipts"][0]["status"] == "accepted"
    assert valid["receipts"][0]["attempt"] == 2
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        assert ledger.active_phase() == "P1"
        assert ledger.phase_status() == "executing"


def test_vc02_full_lifecycle_and_idempotent_closeout(temp_env):
    repo, baseline = _init_repo(temp_env)
    identities = {
        "delivery": "delivery-bot",
        "qa": "qaqc-bot",
        "audit": "auditor-bot",
        "architect": "Architect",
    }
    sequence = [
        _start_event("P0-start-001", "P0", baseline),
        _acceptance_event("P0-acceptance-001", "P0", baseline),
        _start_event("P1-start-001", "P1", baseline, preceding="P0-acceptance-001"),
        _acceptance_event("P1-acceptance-001", "P1", baseline),
        _start_event("P2-start-001", "P2", baseline, preceding="P1-acceptance-001"),
        _acceptance_event("P2-acceptance-001", "P2", baseline),
        _start_event("P3-start-001", "P3", baseline, preceding="P2-acceptance-001"),
        _acceptance_event("P3-acceptance-001", "P3", baseline),
        _start_event("P4A-start-001", "P4A", baseline, preceding="P3-acceptance-001"),
        _acceptance_event("P4A-acceptance-001", "P4A", baseline),
        _start_event("P4B-start-001", "P4B", baseline, preceding="P4A-acceptance-001"),
        _acceptance_event("P4B-acceptance-001", "P4B", baseline),
        _complete_event("PROJECT-COMPLETE-001", baseline, "P4B-acceptance-001"),
    ]
    for event in sequence:
        _deliver(repo, event)

    summary = _reconcile(repo, temp_env / "ledger", identities=identities)
    assert summary["blocked"] == 0
    assert summary["processed"] == len(sequence)
    assert [item[0] for item in _statuses(summary)] == [event["event_id"] for event in sequence]
    assert summary["receipts"][-1]["status"] == "closed"
    assert summary["receipts"][-1]["terminal_state"] == "closed"

    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        assert ledger.is_closed() is True
        assert ledger.active_phase() is None
        original_closeout = ledger.get_receipt("PROJECT-COMPLETE-001")

    # Replayed closeout returns the same receipt and does not reopen the project.
    replay = _reconcile(repo, temp_env / "ledger", identities=identities)
    assert replay["receipts"] == []
    with ledger_module.WorkflowLedger(temp_env / "ledger") as ledger:
        replayed = ledger.process_event(
            sequence[-1],
            branch=BRANCH,
            event_commit_sha=original_closeout["event_commit_sha"],
            event_blob_sha256=original_closeout["event_blob_sha256"],
            repo=repo,
            inventory=INVENTORY,
        )
        assert replayed == original_closeout
        assert ledger.is_closed() is True
        assert ledger.active_phase() is None

        # A brand-new phase start after closeout is denied, not reopened.
        post_close = _start_event("P0-start-002", "P0", baseline)
        blocked = ledger.process_event(
            post_close,
            branch=BRANCH,
            event_commit_sha=ledger.cursor(BRANCH),
            repo=repo,
            inventory=INVENTORY,
        )
        assert blocked["status"] == "blocked"
        assert blocked["reason"] == "project_closed"
        assert ledger.is_closed() is True


def test_vc02_readonly_dry_run_against_real_repository(temp_env):
    before = _git(REPO_ROOT, "status", "--porcelain")
    summary = _reconcile(
        REPO_ROOT,
        temp_env / "dry-run-ledger",
        read_only=True,
    )
    after = _git(REPO_ROOT, "status", "--porcelain")

    assert summary["processed"] >= 3
    assert summary["blocked"] == 0
    statuses = _statuses(summary)
    assert [item[0] for item in statuses[:3]] == [
        "P0-start-001",
        "P0-acceptance-001",
        "P1-start-001",
    ]
    for receipt in summary["receipts"]:
        expected_status = "closed" if receipt["kind"] == "project_complete" else "accepted"
        assert receipt["status"] == expected_status
    assert re.fullmatch(r"[0-9a-f]{40}", summary["cursor_after"])
    assert summary["sysmlv2tool_available"] is False

    p1 = summary["receipts"][2]
    assert p1["event_id"] == "P1-start-001"
    assert p1["event_commit_sha"] == "dc717ae3c478b53e53d29e12f1a2d32879523a9f"
    assert p1["event_blob_sha256"] == REAL_P1_BLOB_SHA256
    assert p1["baseline_git_sha"] == REAL_BASELINE
    assert p1["model_sha256"] == REAL_MODEL_SHA256
    assert p1["model_sha256_verified"] is True
    assert p1["status"] == "accepted"
    assert before == after


# ---------------------------------------------------------------------------
# VC-03: role isolation, evidence digests and write-scope enforcement
# ---------------------------------------------------------------------------


def _seed_active_phase(state_dir: Path, baseline: str = "0" * 40) -> None:
    with ledger_module.WorkflowLedger(state_dir) as ledger:
        start = _start_event("P0-start-001", "P0", baseline)
        receipt = ledger.process_event(start, branch=BRANCH, event_commit_sha="1" * 40)
        assert receipt["status"] == "accepted"


def test_vc03_conflicting_role_identity_denied(temp_env):
    state_dir = temp_env / "ledger"
    _seed_active_phase(state_dir)
    acceptance = _acceptance_event("P0-acceptance-001", "P0", "0" * 40)
    identities = {role: "same-bot" for role in ("delivery", "qa", "audit", "architect")}

    with ledger_module.WorkflowLedger(state_dir) as ledger:
        receipt = ledger.process_event(
            acceptance,
            branch=BRANCH,
            event_commit_sha="2" * 40,
            identities=identities,
        )
        assert receipt["status"] == "blocked"
        assert receipt["reason"] == "role_isolation_violation"
        assert "not distinct" in receipt["violations"][0]
        assert ledger.active_phase() == "P0"
        assert any(
            incident["kind"] == "role_isolation_violation"
            for incident in ledger.list_incidents()
        )


def test_vc03_missing_or_mismatched_evidence_digest_denied(temp_env):
    state_dir = temp_env / "ledger"
    _seed_active_phase(state_dir)
    identities = {
        "delivery": "delivery-bot",
        "qa": "qaqc-bot",
        "audit": "auditor-bot",
        "architect": "Architect",
    }

    with ledger_module.WorkflowLedger(state_dir) as ledger:
        missing = _acceptance_event(
            "P0-acceptance-001", "P0", "0" * 40, qa_digest=""
        )
        receipt = ledger.process_event(
            missing, branch=BRANCH, event_commit_sha="2" * 40, identities=identities
        )
        assert receipt["status"] == "blocked"
        assert receipt["reason"] == "role_isolation_violation"
        assert any("qa_evidence_sha256" in item for item in receipt["violations"])

        short_audit = _acceptance_event(
            "P0-acceptance-002", "P0", "0" * 40, audit_digest="b" * 63
        )
        receipt = ledger.process_event(
            short_audit, branch=BRANCH, event_commit_sha="3" * 40, identities=identities
        )
        assert receipt["status"] == "blocked"
        assert any("audit_evidence_sha256" in item for item in receipt["violations"])

        duplicated_roles = dict(identities)
        duplicated_roles["qa"] = "auditor-bot"
        conflict = _acceptance_event("P0-acceptance-003", "P0", "0" * 40)
        receipt = ledger.process_event(
            conflict,
            branch=BRANCH,
            event_commit_sha="4" * 40,
            identities=duplicated_roles,
        )
        assert receipt["status"] == "blocked"
        assert receipt["reason"] == "role_isolation_violation"
        assert ledger.active_phase() == "P0"

        blocking_report = _acceptance_event("P0-acceptance-004", "P0", "0" * 40)
        receipt = ledger.process_event(
            blocking_report,
            branch=BRANCH,
            event_commit_sha="5" * 40,
            identities=identities,
            reports={"qa": {"status": "FAIL", "blocking_findings": ["critical"]}},
        )
        assert receipt["status"] == "blocked"
        assert receipt["reason"] == "role_isolation_violation"
        assert ledger.active_phase() == "P0"


def test_vc03_out_of_scope_write_paths_denied(temp_env):
    state_dir = temp_env / "ledger"
    out_of_scope = _start_event(
        "P0-start-001",
        "P0",
        "0" * 40,
        write_paths=["ncm_platform/runtime/server/api_orchestrator_route.py"],
    )
    allowed = ["ncm_platform/workflow/evidence/P0/**", "ncm_platform/workflow/*.py"]

    with ledger_module.WorkflowLedger(state_dir) as ledger:
        receipt = ledger.process_event(
            out_of_scope,
            branch=BRANCH,
            event_commit_sha="1" * 40,
            allowed_write_paths=allowed,
        )
        assert receipt["status"] == "blocked"
        assert receipt["reason"] == "write_scope_violation"
        assert receipt["violations"]
        assert ledger.active_phase() is None

        traversal = _start_event(
            "P0-start-002",
            "P0",
            "0" * 40,
            write_paths=["ncm_platform/workflow/../../escape.py"],
        )
        receipt = ledger.process_event(
            traversal,
            branch=BRANCH,
            event_commit_sha="2" * 40,
            allowed_write_paths=allowed,
        )
        assert receipt["status"] == "blocked"
        assert receipt["reason"] == "invalid_paths"

        in_scope = _start_event(
            "P0-start-003",
            "P0",
            "0" * 40,
            write_paths=["ncm_platform/workflow/evidence/P0/**"],
        )
        receipt = ledger.process_event(
            in_scope,
            branch=BRANCH,
            event_commit_sha="3" * 40,
            allowed_write_paths=allowed,
        )
        assert receipt["status"] == "accepted"
        assert ledger.active_phase() == "P0"