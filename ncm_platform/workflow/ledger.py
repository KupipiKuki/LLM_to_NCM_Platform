"""Serialized-lock durable SQLite workflow ledger.

The ledger is the durable source of truth for the engineering-cycle monitor.
It records the branch cursor, processed events, phase starts/acceptances,
rework records and incidents in a single SQLite database guarded by a
thread + inter-process file lock.

Guarantees implemented here:

* duplicate delivery of ``(event_id, content_sha256)`` returns the original
  receipt byte-for-byte (idempotent replay);
* a reused ``event_id`` with different bytes is blocked and a durable incident
  is written;
* history rewrites / stale heads are blocked when a Git repository is supplied;
* lifecycle guards: P0 bootstrap, predecessor acceptance, rework resume with a
  matching ``rework_id`` and incremented ``attempt``, final-phase-only
  ``project_complete`` that closes the ledger idempotently;
* EC-03 role isolation: distinct delivery/QA/audit/Architect identities and
  non-empty QA/Audit evidence digests on acceptance;
* normalised ``write_paths`` containment against the caller's allowed scope.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from . import WORKFLOW_VERSION
from . import schema_validator

PHASE_ORDER = list(schema_validator.PHASE_ORDER)
FINAL_PHASE = PHASE_ORDER[-1]
ROLE_KEYS = ("delivery", "qa", "audit", "architect")
BLOCKING_STATUSES = {"fail", "failed", "block", "blocked", "blocking", "reject", "rejected"}
INBOX_PREFIX = "ncm_platform/workflow/handoffs/inbox/"


class LedgerError(RuntimeError):
    """Raised for ledger infrastructure failures (lock, schema, storage)."""


class EventBlocked(LedgerError):
    """Raised by strict callers when an event transition is blocked."""

    def __init__(self, receipt: Mapping[str, Any]):
        self.receipt = dict(receipt)
        super().__init__(f"event blocked: {receipt.get('reason')}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_event_sha256(event: Mapping[str, Any]) -> str:
    payload = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_is_ancestor(repo: "str | Path", ancestor: str, descendant: str) -> bool:
    """Return True when *ancestor* is an ancestor of (or equal to) *descendant*."""

    if not ancestor or not descendant:
        return False
    try:
        completed = subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=str(repo),
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _payload(event: Mapping[str, Any]) -> dict:
    payload = event.get("payload")
    return payload if isinstance(payload, dict) else {}


def _phase_predecessor(phase_id: str, inventory: Optional[Mapping[str, Any]]) -> Optional[str]:
    if inventory:
        for phase in inventory.get("phases", []):
            if phase.get("id") == phase_id:
                return phase.get("predecessor")
    if phase_id in PHASE_ORDER:
        index = PHASE_ORDER.index(phase_id)
        return PHASE_ORDER[index - 1] if index > 0 else None
    return None


def _is_digest(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    lowered = value.strip().lower()
    return len(lowered) == 64 and all(char in "0123456789abcdef" for char in lowered)


class _SerializedLock:
    """Re-entrant thread lock plus best-effort exclusive file lock.

    The lock file lives in the caller-provided state directory and is removed
    by the ledger context manager on clean exit.
    """

    def __init__(self, path: "str | Path", timeout: float = 30.0):
        self.path = Path(path)
        self.timeout = float(timeout)
        self._thread_lock = threading.RLock()
        self._handle = None
        self._depth = 0

    def acquire(self) -> None:
        self._thread_lock.acquire()
        if self._depth > 0:
            self._depth += 1
            return
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                handle = open(self.path, "a+b")
            except OSError as exc:  # pragma: no cover - filesystem dependent
                self._thread_lock.release()
                raise LedgerError(f"unable to open lock file {self.path}: {exc}") from exc
            try:
                if os.name == "nt":  # pragma: no cover - Windows specific
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - POSIX specific
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                if time.monotonic() >= deadline:
                    self._thread_lock.release()
                    raise LedgerError(f"timed out waiting for ledger lock {self.path}")
                time.sleep(0.02)
                continue
            self._handle = handle
            self._depth = 1
            return

    def release(self, *, remove: bool = True) -> None:
        if self._depth > 1:
            self._depth -= 1
            self._thread_lock.release()
            return
        self._depth = 0
        handle = self._handle
        self._handle = None
        if handle is not None:
            try:
                if os.name == "nt":  # pragma: no cover - Windows specific
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover - POSIX specific
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
        if remove:
            try:
                self.path.unlink()
            except OSError:
                pass
        self._thread_lock.release()


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


class WorkflowLedger:
    """Durable, serialized workflow state ledger."""

    def __init__(
        self,
        state_dir: "str | Path",
        *,
        project_id: str = "ncm-engineering-cycle",
        db_name: str = "workflow_ledger.sqlite3",
        lock_name: str = "workflow_ledger.lock",
        lock_timeout: float = 30.0,
        workflow_version: str = WORKFLOW_VERSION,
    ):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / db_name
        self.lock_path = self.state_dir / lock_name
        self.project_id = project_id
        self.workflow_version = workflow_version
        self._lock = _SerializedLock(self.lock_path, timeout=lock_timeout)
        self._conn: Optional[sqlite3.Connection] = None
        self._depth = 0

    # -- context management -------------------------------------------------

    def __enter__(self) -> "WorkflowLedger":
        self._lock.acquire()
        self._depth += 1
        if self._depth == 1:
            self._conn = sqlite3.connect(str(self.db_path), timeout=30)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._init_schema()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._depth -= 1
        if self._depth <= 0:
            self._depth = 0
            if self._conn is not None:
                try:
                    if exc_type is None:
                        self._conn.commit()
                    else:
                        self._conn.rollback()
                finally:
                    self._conn.close()
                    self._conn = None
            self._lock.release()
        else:
            self._lock.release(remove=False)

    def _ensure_open(self) -> None:
        if self._conn is None:
            with self:
                pass
        if self._conn is None:  # pragma: no cover - defensive
            raise LedgerError("ledger is not open")

    # -- schema -------------------------------------------------------------

    def _init_schema(self) -> None:
        assert self._conn is not None
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS processed_events (
                event_id TEXT PRIMARY KEY,
                content_sha256 TEXT NOT NULL,
                git_sha TEXT,
                kind TEXT,
                phase_id TEXT,
                attempt INTEGER,
                status TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS phase_starts (
                event_id TEXT PRIMARY KEY,
                phase_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                rework_id TEXT,
                preceding_acceptance_id TEXT,
                status TEXT NOT NULL,
                git_sha TEXT,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS acceptances (
                event_id TEXT PRIMARY KEY,
                phase_id TEXT NOT NULL,
                attempt INTEGER,
                candidate_git_sha TEXT,
                evidence_sha256 TEXT,
                qa_evidence_sha256 TEXT NOT NULL,
                audit_evidence_sha256 TEXT NOT NULL,
                git_sha TEXT,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reworks (
                event_id TEXT PRIMARY KEY,
                phase_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                candidate_git_sha TEXT,
                evidence_sha256 TEXT,
                blocking_findings TEXT,
                correction_paths TEXT,
                status TEXT NOT NULL,
                git_sha TEXT,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_id TEXT,
                kind TEXT NOT NULL,
                detail_json TEXT NOT NULL,
                resolved INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self._conn.commit()
        if self._get_meta("ledger_id") is None:
            self._set_meta("ledger_id", str(uuid.uuid4()))
        if self._get_meta("closed") is None:
            self._set_meta("closed", "0")
        self._conn.commit()

    # -- meta ---------------------------------------------------------------

    def _get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        self._ensure_open()
        assert self._conn is not None
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row is not None else default

    def _set_meta(self, key: str, value: str) -> None:
        self._ensure_open()
        assert self._conn is not None
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    @property
    def ledger_id(self) -> Optional[str]:
        return self._get_meta("ledger_id")

    def cursor(self, branch: Optional[str] = None) -> Optional[str]:
        if branch:
            value = self._get_meta(f"last_commit_sha:{branch}")
            if value:
                return value
        return self._get_meta("last_commit_sha")

    def set_cursor(self, branch: str, commit_sha: str) -> None:
        self._set_meta(f"last_commit_sha:{branch}", commit_sha)
        self._set_meta("last_commit_sha", commit_sha)
        assert self._conn is not None
        self._conn.commit()

    def active_phase(self) -> Optional[str]:
        return self._get_meta("active_phase") or None

    def phase_status(self) -> Optional[str]:
        return self._get_meta("phase_status") or None

    def is_closed(self) -> bool:
        return self._get_meta("closed", "0") == "1"

    def last_acceptance_id(self) -> Optional[str]:
        return self._get_meta("last_acceptance_id")

    # -- incidents ----------------------------------------------------------

    def add_incident(
        self,
        event_id: Optional[str],
        kind: str,
        detail: Mapping[str, Any] | str,
        *,
        now: Optional[str] = None,
    ) -> int:
        self._ensure_open()
        assert self._conn is not None
        payload = detail if isinstance(detail, str) else json.dumps(detail, sort_keys=True)
        cursor = self._conn.execute(
            "INSERT INTO incidents(created_at, event_id, kind, detail_json) VALUES(?, ?, ?, ?)",
            (now or utc_now(), event_id, kind, payload),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def list_incidents(self) -> list[dict]:
        self._ensure_open()
        assert self._conn is not None
        rows = self._conn.execute(
            "SELECT id, created_at, event_id, kind, detail_json, resolved "
            "FROM incidents ORDER BY id"
        ).fetchall()
        incidents = []
        for row in rows:
            item = dict(row)
            try:
                item["detail"] = json.loads(item.pop("detail_json"))
            except (ValueError, TypeError):
                item["detail"] = item.pop("detail_json")
            incidents.append(item)
        return incidents

    # -- lookups ------------------------------------------------------------

    def get_processed(self, event_id: str) -> Optional[dict]:
        self._ensure_open()
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT * FROM processed_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_receipt(self, event_id: str) -> Optional[dict]:
        row = self.get_processed(event_id)
        if row is None:
            return None
        return json.loads(row["receipt_json"])

    def get_acceptance(self, event_id: str) -> Optional[dict]:
        self._ensure_open()
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT * FROM acceptances WHERE event_id = ?", (event_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_rework(self, event_id: str) -> Optional[dict]:
        self._ensure_open()
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT * FROM reworks WHERE event_id = ?", (event_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_phase_start(self, event_id: str) -> Optional[dict]:
        self._ensure_open()
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT * FROM phase_starts WHERE event_id = ?", (event_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def has_acceptance_for_phase(self, phase_id: str) -> bool:
        self._ensure_open()
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT 1 FROM acceptances WHERE phase_id = ? LIMIT 1", (phase_id,)
        ).fetchone()
        return row is not None

    # -- receipts -----------------------------------------------------------

    def _build_receipt(
        self,
        event: Mapping[str, Any],
        *,
        status: str,
        branch: str,
        event_commit_sha: Optional[str],
        event_blob_sha256: Optional[str],
        now: str,
        reason: Optional[str] = None,
        incident_id: Optional[int] = None,
        extra: Optional[Mapping[str, Any]] = None,
        model_sha256_verified: Optional[bool] = None,
    ) -> dict:
        payload = _payload(event)
        receipt: dict[str, Any] = {
            "schema_version": 1,
            "project_id": event.get("project_id", self.project_id),
            "event_id": event.get("event_id"),
            "kind": event.get("kind"),
            "phase_id": event.get("phase_id"),
            "attempt": payload.get("attempt"),
            "status": status,
            "branch": branch,
            "event_commit_sha": event_commit_sha,
            "event_blob_sha256": event_blob_sha256,
            "baseline_git_sha": event.get("baseline_git_sha"),
            "model_sha256": event.get("model_sha256"),
            "model_sha256_verified": model_sha256_verified,
            "requirement_ids": list(event.get("requirement_ids") or []),
            "verification_ids": list(event.get("verification_ids") or []),
            "acknowledged_at": now,
            "workflow_version": self.workflow_version,
            "ledger_id": self._get_meta("ledger_id"),
            "cursor": event_commit_sha,
        }
        if reason is not None:
            receipt["reason"] = reason
        if incident_id is not None:
            receipt["incident_id"] = incident_id
        if extra:
            receipt.update(extra)
        return receipt

    # -- persistence --------------------------------------------------------

    def _store_processed(
        self,
        event: Mapping[str, Any],
        *,
        content_sha256: str,
        git_sha: Optional[str],
        status: str,
        receipt: Mapping[str, Any],
        now: str,
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            "INSERT OR IGNORE INTO processed_events"
            "(event_id, content_sha256, git_sha, kind, phase_id, attempt, status, "
            " receipt_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.get("event_id"),
                content_sha256,
                git_sha,
                event.get("kind"),
                event.get("phase_id"),
                _payload(event).get("attempt"),
                status,
                json.dumps(receipt, sort_keys=True),
                now,
            ),
        )

    def _block(
        self,
        event: Mapping[str, Any],
        *,
        content_sha256: str,
        branch: str,
        event_commit_sha: Optional[str],
        reason: str,
        detail: Mapping[str, Any] | str,
        now: str,
        model_sha256_verified: Optional[bool] = None,
        store: bool = True,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        incident_id = self.add_incident(
            event.get("event_id"), reason, detail, now=now
        )
        receipt = self._build_receipt(
            event,
            status="blocked",
            branch=branch,
            event_commit_sha=event_commit_sha,
            event_blob_sha256=content_sha256,
            now=now,
            reason=reason,
            incident_id=incident_id,
            extra=extra,
            model_sha256_verified=model_sha256_verified,
        )
        if store:
            self._store_processed(
                event,
                content_sha256=content_sha256,
                git_sha=event_commit_sha,
                status="blocked",
                receipt=receipt,
                now=now,
            )
            assert self._conn is not None
            self._conn.commit()
        return receipt

    # -- role isolation -----------------------------------------------------

    def _resolve_identities(
        self,
        event: Mapping[str, Any],
        identities: Optional[Mapping[str, str]],
    ) -> dict[str, Optional[str]]:
        payload = _payload(event)
        resolved: dict[str, Optional[str]] = {
            "delivery": payload.get("delivery_identity") or payload.get("delivery_issued_by"),
            "qa": payload.get("qa_identity") or payload.get("qa_issued_by"),
            "audit": payload.get("audit_identity") or payload.get("audit_issued_by"),
            "architect": payload.get("architect_identity") or payload.get("architect_issued_by"),
        }
        if identities:
            for key in ROLE_KEYS:
                value = identities.get(key)
                if value:
                    resolved[key] = value
        return resolved

    def check_acceptance_roles(
        self,
        event: Mapping[str, Any],
        identities: Optional[Mapping[str, str]] = None,
        reports: Optional[Mapping[str, Any]] = None,
    ) -> list[str]:
        errors: list[str] = []
        payload = _payload(event)
        qa_digest = payload.get("qa_evidence_sha256")
        audit_digest = payload.get("audit_evidence_sha256")
        if not qa_digest or not isinstance(qa_digest, str) or not qa_digest.strip():
            errors.append("qa_evidence_sha256 is missing or empty")
        elif not _is_digest(qa_digest):
            errors.append("qa_evidence_sha256 is not a 64-character lowercase digest")
        if not audit_digest or not isinstance(audit_digest, str) or not audit_digest.strip():
            errors.append("audit_evidence_sha256 is missing or empty")
        elif not _is_digest(audit_digest):
            errors.append("audit_evidence_sha256 is not a 64-character lowercase digest")

        resolved = self._resolve_identities(event, identities)
        provided = {key: value for key, value in resolved.items() if value}
        if provided:
            for key in ROLE_KEYS:
                if not resolved.get(key):
                    errors.append(f"missing {key} identity for independent review")
            values = [resolved[key] for key in ROLE_KEYS if resolved.get(key)]
            if len(values) != len(set(values)):
                errors.append("role identities are not distinct across delivery/QA/audit/Architect")
            architect = resolved.get("architect")
            if architect and event.get("issued_by") and architect != event.get("issued_by"):
                errors.append(
                    "architect identity does not match the event issued_by identity"
                )

        if reports:
            for role in ("qa", "audit"):
                entry = reports.get(role) or reports.get(f"{role}_report")
                if entry is None:
                    continue
                status = ""
                findings: Any = None
                if isinstance(entry, str):
                    status = entry.strip().lower()
                elif isinstance(entry, Mapping):
                    status = str(entry.get("status", "")).strip().lower()
                    findings = (
                        entry.get("blocking_findings")
                        or entry.get("blocking")
                        or entry.get("blocking_finding_count")
                    )
                if status in BLOCKING_STATUSES:
                    errors.append(f"{role} report status {status!r} blocks acceptance")
                if findings:
                    errors.append(f"{role} report declares unresolved blocking findings")
        return errors

    # -- transitions --------------------------------------------------------

    def _apply_start(
        self,
        event: Mapping[str, Any],
        *,
        inventory: Optional[Mapping[str, Any]],
        allowed_write_paths: Optional[Iterable[str]],
        now: str,
    ) -> tuple[Optional[str], Optional[str], dict]:
        phase_id = event.get("phase_id")
        payload = _payload(event)
        attempt = int(payload.get("attempt") or 1)
        rework_id = payload.get("rework_id")
        preceding = payload.get("preceding_acceptance_id")
        active_phase = self.active_phase()
        active_status = self.phase_status()

        if phase_id not in PHASE_ORDER:
            return "unknown_phase", f"unknown phase_id {phase_id!r}", {}

        # Rework resume path.
        if rework_id:
            rework = self.get_rework(str(rework_id))
            if rework is None:
                return "rework_not_found", f"rework_id {rework_id!r} does not exist", {}
            if rework["phase_id"] != phase_id:
                return (
                    "rework_phase_mismatch",
                    f"rework {rework_id} belongs to {rework['phase_id']}, not {phase_id}",
                    {},
                )
            expected_attempt = int(rework["attempt"]) + 1
            if attempt != expected_attempt:
                return (
                    "attempt_not_incremented",
                    f"rework resume requires attempt {expected_attempt}, got {attempt}",
                    {},
                )
            if active_phase != phase_id or active_status != "rework_required":
                return (
                    "rework_not_active",
                    f"phase {phase_id} is not in rework_required state",
                    {},
                )
        else:
            if attempt != 1:
                return (
                    "rework_id_required",
                    f"attempt {attempt} for {phase_id} requires a rework_id",
                    {},
                )
            if active_phase is not None:
                return (
                    "phase_already_active",
                    f"phase {active_phase} is still active ({active_status})",
                    {},
                )
            if self.has_acceptance_for_phase(phase_id):
                return (
                    "phase_already_accepted",
                    f"phase {phase_id} already has a durable acceptance",
                    {},
                )

        # Predecessor acceptance (single P0 bootstrap exception).
        expected_predecessor = _phase_predecessor(phase_id, inventory)
        if phase_id == "P0" and attempt == 1 and not rework_id:
            if preceding is not None:
                return (
                    "bootstrap_predecessor_invalid",
                    "P0 bootstrap must not declare a preceding acceptance",
                    {},
                )
        else:
            if not preceding:
                return (
                    "predecessor_required",
                    f"phase {phase_id} requires preceding_acceptance_id",
                    {},
                )
            acceptance = self.get_acceptance(str(preceding))
            if acceptance is None:
                return (
                    "predecessor_acceptance_missing",
                    f"preceding acceptance {preceding!r} is not durable",
                    {},
                )
            if acceptance["phase_id"] != expected_predecessor:
                return (
                    "predecessor_phase_mismatch",
                    f"preceding acceptance {preceding} is for {acceptance['phase_id']}, "
                    f"expected {expected_predecessor}",
                    {},
                )

        write_paths = list(payload.get("write_paths") or [])
        if allowed_write_paths is not None:
            violations = schema_validator.validate_write_scope(write_paths, allowed_write_paths)
            if violations:
                return "write_scope_violation", "; ".join(violations), {"violations": violations}

        assert self._conn is not None
        extra = {
            "write_paths": write_paths,
            "read_paths": list(payload.get("read_paths") or []),
            "preceding_acceptance_id": preceding,
            "rework_id": rework_id,
        }
        return None, None, extra

    def _apply_acceptance(
        self,
        event: Mapping[str, Any],
        *,
        identities: Optional[Mapping[str, str]],
        reports: Optional[Mapping[str, Any]] = None,
    ) -> tuple[Optional[str], Optional[str], dict]:
        phase_id = event.get("phase_id")
        payload = _payload(event)
        active_phase = self.active_phase()
        if active_phase is None:
            return "no_active_phase", f"cannot accept inactive phase {phase_id}", {}
        if active_phase != phase_id:
            return (
                "phase_mismatch",
                f"active phase is {active_phase}, acceptance is for {phase_id}",
                {},
            )
        role_errors = self.check_acceptance_roles(event, identities, reports)
        if role_errors:
            return "role_isolation_violation", "; ".join(role_errors), {"violations": role_errors}
        qa_digest = payload.get("qa_evidence_sha256")
        audit_digest = payload.get("audit_evidence_sha256")
        if not qa_digest or not audit_digest:
            return "missing_independent_evidence", "QA and Audit evidence is required", {}
        attempt = self._get_meta("active_attempt")
        extra = {
            "candidate_git_sha": payload.get("candidate_git_sha"),
            "evidence_sha256": payload.get("evidence_sha256"),
            "qa_evidence_sha256": qa_digest,
            "audit_evidence_sha256": audit_digest,
            "identities": self._resolve_identities(event, identities),
        }
        return None, None, extra

    def _apply_rework(self, event: Mapping[str, Any]) -> tuple[Optional[str], Optional[str], dict]:
        phase_id = event.get("phase_id")
        payload = _payload(event)
        active_phase = self.active_phase()
        if active_phase is None or active_phase != phase_id:
            return (
                "no_active_phase",
                f"cannot rework inactive phase {phase_id}",
                {},
            )
        findings = payload.get("blocking_findings")
        if not isinstance(findings, list) or not findings:
            return "missing_blocking_findings", "phase_rework requires blocking findings", {}
        extra = {
            "candidate_git_sha": payload.get("candidate_git_sha"),
            "evidence_sha256": payload.get("evidence_sha256"),
            "blocking_findings": findings,
            "correction_paths": list(payload.get("correction_paths") or []),
            "attempt": int(self._get_meta("active_attempt") or 1),
        }
        return None, None, extra

    def _apply_complete(self, event: Mapping[str, Any]) -> tuple[Optional[str], Optional[str], dict]:
        payload = _payload(event)
        final_acceptance_id = payload.get("final_acceptance_id")
        if not final_acceptance_id:
            return "missing_final_acceptance", "project_complete requires final_acceptance_id", {}
        acceptance = self.get_acceptance(str(final_acceptance_id))
        if acceptance is None:
            return (
                "final_acceptance_missing",
                f"final acceptance {final_acceptance_id!r} is not durable",
                {},
            )
        if acceptance["phase_id"] != FINAL_PHASE:
            return (
                "final_acceptance_not_final",
                f"final acceptance {final_acceptance_id} is for {acceptance['phase_id']}, "
                f"not {FINAL_PHASE}",
                {},
            )
        if self.active_phase() is not None:
            return (
                "active_work_remaining",
                f"phase {self.active_phase()} is still active",
                {},
            )
        extra = {
            "final_acceptance_id": final_acceptance_id,
            "closeout_evidence_sha256": payload.get("closeout_evidence_sha256"),
            "terminal_state": "closed",
        }
        return None, None, extra

    # -- main entry point ---------------------------------------------------

    def process_event(
        self,
        event: Mapping[str, Any],
        *,
        branch: str = "codex/ncm-engineering-cycle",
        event_commit_sha: Optional[str] = None,
        event_blob_sha256: Optional[str] = None,
        repo: Optional["str | Path"] = None,
        inventory: Optional[Mapping[str, Any]] = None,
        allowed_write_paths: Optional[Iterable[str]] = None,
        identities: Optional[Mapping[str, str]] = None,
        reports: Optional[Mapping[str, Any]] = None,
        model_sha256_verified: Optional[bool] = None,
        validation_errors: Optional[Iterable[str]] = None,
        now: Optional[str] = None,
        worker: Optional[Callable[[dict, Mapping[str, Any]], Any]] = None,
        strict: bool = False,
    ) -> dict:
        """Validate guards, persist the transition and return a durable receipt.

        Blocked transitions return ``{"status": "blocked", "reason": ...}`` and
        write an incident.  Set ``strict=True`` to raise :class:`EventBlocked`
        instead (the receipt is still available on the exception).
        """

        now = now or utc_now()
        content_sha = event_blob_sha256 or canonical_event_sha256(event)
        event_id = event.get("event_id") or f"invalid-{content_sha[:12]}"
        if not event.get("event_id"):
            event = dict(event)
            event["event_id"] = event_id

        with self:
            # 1. Idempotency / event-id reuse.
            existing = self.get_processed(event_id)
            if existing is not None:
                if existing["content_sha256"] == content_sha:
                    return json.loads(existing["receipt_json"])
                receipt = self._block(
                    event,
                    content_sha256=content_sha,
                    branch=branch,
                    event_commit_sha=event_commit_sha,
                    reason="event_id_reuse_content_mismatch",
                    detail={
                        "event_id": event_id,
                        "existing_content_sha256": existing["content_sha256"],
                        "new_content_sha256": content_sha,
                        "existing_git_sha": existing["git_sha"],
                        "new_git_sha": event_commit_sha,
                    },
                    now=now,
                    model_sha256_verified=model_sha256_verified,
                    store=False,
                )
                if strict:
                    raise EventBlocked(receipt)
                return receipt

            # 2. History rewrite / stale head detection.
            cursor = self.cursor(branch)
            if cursor and event_commit_sha and cursor != event_commit_sha and repo is not None:
                if not git_is_ancestor(repo, cursor, event_commit_sha):
                    kind = (
                        "stale_head"
                        if git_is_ancestor(repo, event_commit_sha, cursor)
                        else "history_rewrite"
                    )
                    receipt = self._block(
                        event,
                        content_sha256=content_sha,
                        branch=branch,
                        event_commit_sha=event_commit_sha,
                        reason=kind,
                        detail={
                            "cursor": cursor,
                            "event_commit_sha": event_commit_sha,
                            "branch": branch,
                        },
                        now=now,
                        model_sha256_verified=model_sha256_verified,
                        store=False,
                    )
                    if strict:
                        raise EventBlocked(receipt)
                    return receipt

            # 3. Terminal closeout guard.
            if self.is_closed() and event.get("kind") != "project_complete":
                receipt = self._block(
                    event,
                    content_sha256=content_sha,
                    branch=branch,
                    event_commit_sha=event_commit_sha,
                    reason="project_closed",
                    detail={"event_id": event_id, "kind": event.get("kind")},
                    now=now,
                    model_sha256_verified=model_sha256_verified,
                )
                if strict:
                    raise EventBlocked(receipt)
                return receipt

            # 4. Pre-validation supplied by the monitor.
            errors = list(validation_errors or [])
            if not errors and model_sha256_verified is False:
                errors.append("model_sha256 does not match the canonical baseline blob")
            if errors:
                receipt = self._block(
                    event,
                    content_sha256=content_sha,
                    branch=branch,
                    event_commit_sha=event_commit_sha,
                    reason="validation_failed",
                    detail={"errors": errors},
                    now=now,
                    model_sha256_verified=model_sha256_verified,
                )
                if strict:
                    raise EventBlocked(receipt)
                return receipt

            # 5. Path normalisation and write-scope containment.
            path_errors = schema_validator.validate_event_paths(event)
            if path_errors:
                receipt = self._block(
                    event,
                    content_sha256=content_sha,
                    branch=branch,
                    event_commit_sha=event_commit_sha,
                    reason="invalid_paths",
                    detail={"errors": path_errors},
                    now=now,
                    model_sha256_verified=model_sha256_verified,
                )
                if strict:
                    raise EventBlocked(receipt)
                return receipt

            # 6. Lifecycle transition.
            kind = event.get("kind")
            extra: dict[str, Any] = {}
            if kind == "phase_start":
                reason, message, extra = self._apply_start(
                    event,
                    inventory=inventory,
                    allowed_write_paths=allowed_write_paths,
                    now=now,
                )
            elif kind == "phase_acceptance":
                reason, message, extra = self._apply_acceptance(
                    event, identities=identities, reports=reports
                )
            elif kind == "phase_rework":
                reason, message, extra = self._apply_rework(event)
            elif kind == "project_complete":
                reason, message, extra = self._apply_complete(event)
            else:
                reason, message, extra = (
                    "unknown_kind",
                    f"unknown handoff kind {kind!r}",
                    {},
                )

            if reason:
                receipt = self._block(
                    event,
                    content_sha256=content_sha,
                    branch=branch,
                    event_commit_sha=event_commit_sha,
                    reason=reason,
                    detail={"message": message, **{k: v for k, v in extra.items() if k == "violations"}},
                    now=now,
                    model_sha256_verified=model_sha256_verified,
                    extra=extra if extra else None,
                )
                if strict:
                    raise EventBlocked(receipt)
                return receipt

            # 7. Commit the successful transition.
            receipt = self._build_receipt(
                event,
                status="accepted",
                branch=branch,
                event_commit_sha=event_commit_sha,
                event_blob_sha256=content_sha,
                now=now,
                extra=extra,
                model_sha256_verified=model_sha256_verified,
            )
            if kind == "project_complete":
                receipt["status"] = "closed"

            assert self._conn is not None
            if kind == "phase_start":
                self._conn.execute(
                    "INSERT INTO phase_starts(event_id, phase_id, attempt, rework_id, "
                    "preceding_acceptance_id, status, git_sha, created_at, receipt_json) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_id,
                        event.get("phase_id"),
                        int(_payload(event).get("attempt") or 1),
                        _payload(event).get("rework_id"),
                        _payload(event).get("preceding_acceptance_id"),
                        "accepted",
                        event_commit_sha,
                        now,
                        json.dumps(receipt, sort_keys=True),
                    ),
                )
                self._set_meta("active_phase", str(event.get("phase_id")))
                self._set_meta("active_attempt", str(int(_payload(event).get("attempt") or 1)))
                self._set_meta("phase_status", "executing")
                self._set_meta("active_start_id", event_id)
                self._set_meta("last_start_id", event_id)
            elif kind == "phase_acceptance":
                self._conn.execute(
                    "INSERT INTO acceptances(event_id, phase_id, attempt, candidate_git_sha, "
                    "evidence_sha256, qa_evidence_sha256, audit_evidence_sha256, git_sha, "
                    "created_at, receipt_json) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_id,
                        event.get("phase_id"),
                        int(self._get_meta("active_attempt") or 1),
                        _payload(event).get("candidate_git_sha"),
                        _payload(event).get("evidence_sha256"),
                        _payload(event).get("qa_evidence_sha256"),
                        _payload(event).get("audit_evidence_sha256"),
                        event_commit_sha,
                        now,
                        json.dumps(receipt, sort_keys=True),
                    ),
                )
                self._set_meta("active_phase", "")
                self._set_meta("active_attempt", "")
                self._set_meta("phase_status", "accepted")
                self._set_meta("last_acceptance_id", event_id)
            elif kind == "phase_rework":
                self._conn.execute(
                    "INSERT INTO reworks(event_id, phase_id, attempt, candidate_git_sha, "
                    "evidence_sha256, blocking_findings, correction_paths, status, git_sha, "
                    "created_at, receipt_json) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_id,
                        event.get("phase_id"),
                        int(_payload(event).get("attempt") or self._get_meta("active_attempt") or 1),
                        _payload(event).get("candidate_git_sha"),
                        _payload(event).get("evidence_sha256"),
                        json.dumps(_payload(event).get("blocking_findings") or []),
                        json.dumps(_payload(event).get("correction_paths") or []),
                        "rework_required",
                        event_commit_sha,
                        now,
                        json.dumps(receipt, sort_keys=True),
                    ),
                )
                self._set_meta("phase_status", "rework_required")
                self._set_meta("last_rework_id", event_id)
            elif kind == "project_complete":
                self._set_meta("closed", "1")
                self._set_meta("phase_status", "project_complete")
                self._set_meta("project_complete_id", event_id)

            self._store_processed(
                event,
                content_sha256=content_sha,
                git_sha=event_commit_sha,
                status=receipt["status"],
                receipt=receipt,
                now=now,
            )
            if event_commit_sha:
                self._set_meta(f"last_commit_sha:{branch}", event_commit_sha)
                self._set_meta("last_commit_sha", event_commit_sha)
            self._conn.commit()

        # 8. Optional pluggable worker dispatch (after the durable commit).
        if worker is not None:
            try:
                worker(dict(receipt), dict(event))
            except Exception as exc:  # pragma: no cover - defensive
                self.add_incident(event_id, "worker_dispatch_failed", {"error": str(exc)})
        return receipt

    # -- monitor helpers ----------------------------------------------------

    def record_unparseable(
        self,
        *,
        branch: str,
        event_commit_sha: str,
        path: str,
        content_sha256: str,
        error: str,
        now: Optional[str] = None,
    ) -> dict:
        """Record a durable rejection for bytes that are not JSON events."""

        now = now or utc_now()
        with self:
            event_id = f"unparseable-{content_sha256[:12]}"
            incident_id = self.add_incident(
                event_id,
                "unparseable_event",
                {"path": path, "commit": event_commit_sha, "error": error},
                now=now,
            )
            receipt = {
                "schema_version": 1,
                "project_id": self.project_id,
                "event_id": event_id,
                "kind": None,
                "phase_id": None,
                "status": "blocked",
                "reason": "unparseable_event",
                "branch": branch,
                "event_commit_sha": event_commit_sha,
                "event_blob_sha256": content_sha256,
                "path": path,
                "error": error,
                "incident_id": incident_id,
                "acknowledged_at": now,
                "workflow_version": self.workflow_version,
                "ledger_id": self._get_meta("ledger_id"),
            }
            assert self._conn is not None
            self._conn.execute(
                "INSERT OR IGNORE INTO processed_events"
                "(event_id, content_sha256, git_sha, kind, phase_id, attempt, status, "
                " receipt_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_id,
                    content_sha256,
                    event_commit_sha,
                    None,
                    None,
                    None,
                    "blocked",
                    json.dumps(receipt, sort_keys=True),
                    now,
                ),
            )
            self._set_meta(f"last_commit_sha:{branch}", event_commit_sha)
            self._set_meta("last_commit_sha", event_commit_sha)
            self._conn.commit()
        return receipt


__all__ = [
    "PHASE_ORDER",
    "FINAL_PHASE",
    "ROLE_KEYS",
    "INBOX_PREFIX",
    "LedgerError",
    "EventBlocked",
    "WorkflowLedger",
    "utc_now",
    "canonical_event_sha256",
    "sha256_bytes",
    "git_is_ancestor",
]