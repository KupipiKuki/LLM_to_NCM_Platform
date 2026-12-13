"""SQLite-backed Visual Job Manager and Immutable Artifact Store.

Pure Python (stdlib only) with Windows-safe SQLite connection/cursor closure.
Implements:
  - Shared versioned job contract (REST + MCP)
  - Idempotent submission / replay resolution
  - Verified-only DAG dependency gating (failed deps block descendants; siblings proceed)
  - Capacity reservation held until cancelled worker ceases execution
  - Restart recovery preventing late/stale workers from publishing cancelled/superseded results
  - Atomic staging, independent verification, and immutable SHA-256 artifact manifests
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import uuid

from runtime.visual.contracts import (
    ALLOWED_MEDIA_TYPES,
    VISUAL_CONTRACT_SCHEMA_VERSION,
    BackendCapability,
    VisualBackendRegistry,
    canonical_json_sha256,
)
from runtime.visual.pbr_glb_worker import (
    WORKER_VERSION,
    build_editable_pbr_glb,
    generate_procedural_pbr_maps,
)
from runtime.visual.verifiers import verify_glb_bytes, verify_pbr_bundle


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_safe_rel_path(rel_path: str) -> bool:
    if not rel_path or rel_path.startswith(("/", "\\")):
        return False
    if "://" in rel_path or ":" in rel_path.split("/")[0]:
        return False
    parts = Path(rel_path).parts
    return not any(p in ("..", "") for p in parts)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: Any) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True).encode("utf-8") + b"\n"
    _atomic_write_bytes(path, raw)


VISUAL_STATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS visual_jobs (
    job_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    idempotency_key TEXT UNIQUE,
    request_sha256 TEXT NOT NULL,
    requested_identity TEXT NOT NULL,
    resolved_identity TEXT,
    executed_identity TEXT,
    backend_id TEXT,
    state TEXT NOT NULL,
    outcome_code TEXT NOT NULL,
    error_detail TEXT NOT NULL DEFAULT '',
    inputs_json TEXT NOT NULL,
    depends_on_json TEXT NOT NULL,
    expected_outputs_json TEXT NOT NULL,
    constraints_json TEXT NOT NULL,
    seed INTEGER,
    deadline_s REAL NOT NULL,
    epoch_id TEXT NOT NULL,
    run_token TEXT NOT NULL,
    artifact_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS visual_artifacts (
    artifact_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    job_id TEXT NOT NULL,
    media_type TEXT NOT NULL,
    byte_count INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    authorized_ref TEXT NOT NULL,
    producer_version TEXT NOT NULL,
    registry_version TEXT NOT NULL,
    input_digests_json TEXT NOT NULL,
    seed INTEGER,
    verification_disposition TEXT NOT NULL,
    verifier_report_json TEXT NOT NULL,
    constituents_json TEXT NOT NULL,
    manifest_ref TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class ArtifactStore:
    """Stages, verifies, and atomically publishes immutable visual artifact manifests."""

    def __init__(self, root_dir: Path, *, registry_version: str = "3.3.0-visual-foundations") -> None:
        self.root_dir = Path(root_dir).resolve()
        self.artifacts_dir = self.root_dir / "artifacts"
        self.staging_dir = self.root_dir / "staging"
        self.quarantine_dir = self.root_dir / "quarantine"
        self.registry_version = registry_version
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)

    def resolve_authorized_path(self, authorized_ref: str) -> Path:
        if not _is_safe_rel_path(authorized_ref):
            raise ValueError(f"Unsafe artifact reference rejected: {authorized_ref!r}")
        target = (self.artifacts_dir / authorized_ref).resolve()
        try:
            target.relative_to(self.artifacts_dir)
        except ValueError as exc:
            raise ValueError(f"Artifact reference escapes root: {authorized_ref!r}") from exc
        return target

    def _quarantine_stage(self, stage_path: Path, artifact_id: str) -> None:
        if not stage_path.exists():
            return
        q_dir = self.quarantine_dir / artifact_id
        if q_dir.exists():
            shutil.rmtree(q_dir, ignore_errors=True)
        shutil.move(str(stage_path), str(q_dir))

    def stage_and_publish(
        self,
        *,
        job_id: str,
        media_type: str,
        primary_filename: str,
        primary_bytes: bytes,
        expected_sha256: Optional[str] = None,
        constituent_files: Optional[Mapping[str, Tuple[str, bytes, Dict[str, Any]]]] = None,
        producer_version: str = WORKER_VERSION,
        input_digests: Optional[Mapping[str, str]] = None,
        seed: Optional[int] = None,
        verifier_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Stage files, verify media type, digest, and structure, then atomically publish.

        Returns ``(published_ok, outcome_code, manifest_or_rejection_dict)``.
        """
        artifact_id = f"art_{uuid.uuid4().hex[:16]}"
        if media_type not in ALLOWED_MEDIA_TYPES:
            return (
                False,
                "rejected_media",
                {
                    "artifact_id": artifact_id,
                    "verification_disposition": "rejected",
                    "outcome_code": "rejected_media",
                    "errors": [f"Disallowed media type: {media_type!r}"],
                },
            )
        if not _is_safe_rel_path(primary_filename):
            return (
                False,
                "rejected_media",
                {
                    "artifact_id": artifact_id,
                    "verification_disposition": "rejected",
                    "outcome_code": "rejected_media",
                    "errors": [f"Unsafe primary filename: {primary_filename!r}"],
                },
            )

        actual_sha = hashlib.sha256(primary_bytes).hexdigest()
        if expected_sha256 is not None and actual_sha != expected_sha256:
            return (
                False,
                "digest_mismatch",
                {
                    "artifact_id": artifact_id,
                    "verification_disposition": "rejected",
                    "outcome_code": "digest_mismatch",
                    "errors": [f"Primary SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"],
                },
            )

        stage_path = self.staging_dir / artifact_id
        stage_path.mkdir(parents=True, exist_ok=True)
        try:
            _atomic_write_bytes(stage_path / primary_filename, primary_bytes)
            constituents_meta: Dict[str, Any] = {}
            for cname, (cfile, cbytes, cextra) in (constituent_files or {}).items():
                if not _is_safe_rel_path(cfile):
                    self._quarantine_stage(stage_path, artifact_id)
                    return (
                        False,
                        "rejected_media",
                        {
                            "artifact_id": artifact_id,
                            "verification_disposition": "rejected",
                            "outcome_code": "rejected_media",
                            "errors": [f"Unsafe constituent filename for {cname}: {cfile!r}"],
                        },
                    )
                c_media = str(cextra.get("media_type", ""))
                if c_media not in ALLOWED_MEDIA_TYPES:
                    self._quarantine_stage(stage_path, artifact_id)
                    return (
                        False,
                        "rejected_media",
                        {
                            "artifact_id": artifact_id,
                            "verification_disposition": "rejected",
                            "outcome_code": "rejected_media",
                            "errors": [f"Disallowed constituent media type for {cname}: {c_media!r}"],
                        },
                    )
                c_sha = hashlib.sha256(cbytes).hexdigest()
                if cextra.get("sha256") and cextra["sha256"] != c_sha:
                    self._quarantine_stage(stage_path, artifact_id)
                    return (
                        False,
                        "digest_mismatch",
                        {
                            "artifact_id": artifact_id,
                            "verification_disposition": "rejected",
                            "outcome_code": "digest_mismatch",
                            "errors": [f"Constituent {cname} SHA-256 mismatch"],
                        },
                    )
                _atomic_write_bytes(stage_path / cfile, cbytes)
                constituents_meta[cname] = {
                    **dict(cextra),
                    "authorized_ref": f"{artifact_id}/{cfile}",
                    "byte_count": len(cbytes),
                    "sha256": c_sha,
                }

            verifier_report: Dict[str, Any] = {"ok": True, "outcome_code": "ok", "errors": []}
            if verifier_fn is not None:
                verifier_report = verifier_fn(stage_path)
                if not verifier_report.get("ok", False):
                    code = str(verifier_report.get("outcome_code") or "verification_failed")
                    self._quarantine_stage(stage_path, artifact_id)
                    return (
                        False,
                        code,
                        {
                            "artifact_id": artifact_id,
                            "verification_disposition": "rejected",
                            "outcome_code": code,
                            "verifier_report": verifier_report,
                            "errors": list(verifier_report.get("errors", [])),
                        },
                    )

            manifest = {
                "schema_version": VISUAL_CONTRACT_SCHEMA_VERSION,
                "artifact_id": artifact_id,
                "job_id": job_id,
                "media_type": media_type,
                "byte_count": len(primary_bytes),
                "sha256": actual_sha,
                "authorized_ref": f"{artifact_id}/{primary_filename}",
                "manifest_ref": f"{artifact_id}/manifest.json",
                "producer_version": producer_version,
                "registry_version": self.registry_version,
                "input_digests": dict(input_digests or {}),
                "seed": seed,
                "verification_disposition": "verified",
                "verifier_report": verifier_report,
                "constituents": constituents_meta,
                "created_at": _utc_now(),
            }
            _atomic_write_json(stage_path / "manifest.json", manifest)
            final_dir = self.artifacts_dir / artifact_id
            os.replace(stage_path, final_dir)
            return True, "ok", manifest
        finally:
            if stage_path.exists():
                shutil.rmtree(stage_path, ignore_errors=True)


class VisualJobManager:
    """Manages typed visual jobs, DAG dependencies, capacity reservations, cancellation, and restarts."""

    def __init__(
        self,
        state_dir: Path,
        *,
        registry: Optional[VisualBackendRegistry] = None,
        worker_hooks: Optional[Dict[str, Callable[[Dict[str, Any], threading.Event], Dict[str, Any]]]] = None,
    ) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "visual_jobs.db"
        self.registry = registry or VisualBackendRegistry(visual_profile_enabled=True)
        self.artifact_store = ArtifactStore(self.state_dir, registry_version=self.registry.registry_version)
        self.epoch_id = f"epoch_{uuid.uuid4().hex[:12]}"
        self._worker_hooks = dict(worker_hooks or {})
        self._lock = threading.RLock()
        self._active_reservations: Dict[str, str] = {}  # job_id -> backend_id
        self._cancel_events: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._init_db()
        self._reconcile_prior_epoch()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.executescript(VISUAL_STATE_SCHEMA_SQL)

    def _reconcile_prior_epoch(self) -> None:
        """Mark any jobs left in-flight from a prior process epoch as terminal so restarts cannot publish them."""
        now = _utc_now()
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    """
                    UPDATE visual_jobs
                    SET state = CASE WHEN state = 'cancelling' THEN 'cancelled' ELSE 'failed' END,
                        outcome_code = CASE WHEN state = 'cancelling' THEN 'cancelled' ELSE 'restart_interrupted' END,
                        error_detail = CASE WHEN state = 'cancelling'
                            THEN 'Cancelled prior to restart'
                            ELSE 'Worker interrupted by manager restart' END,
                        updated_at = ?
                    WHERE epoch_id != ? AND state IN ('queued', 'running', 'cancelling')
                    """,
                    (now, self.epoch_id),
                )

    def is_reserved(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._active_reservations

    def active_reservation_count(self, backend_id: Optional[str] = None) -> int:
        with self._lock:
            if backend_id is None:
                return len(self._active_reservations)
            return sum(1 for b in self._active_reservations.values() if b == backend_id)

    def _acquire_reservation(self, job_id: str, cap: BackendCapability) -> bool:
        with self._lock:
            in_use = sum(1 for b in self._active_reservations.values() if b == cap.backend_id)
            if in_use >= cap.capacity.max_concurrency:
                return False
            self._active_reservations[job_id] = cap.backend_id
            return True

    def _release_reservation(self, job_id: str) -> None:
        with self._lock:
            self._active_reservations.pop(job_id, None)
            self._cancel_events.pop(job_id, None)

    def _row_to_job(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "schema_version": row["schema_version"],
            "job_id": row["job_id"],
            "idempotency_key": row["idempotency_key"],
            "request_sha256": row["request_sha256"],
            "requested_identity": row["requested_identity"],
            "resolved_identity": row["resolved_identity"],
            "executed_identity": row["executed_identity"],
            "backend_id": row["backend_id"],
            "state": row["state"],
            "outcome_code": row["outcome_code"],
            "error_detail": row["error_detail"],
            "inputs": json.loads(row["inputs_json"]),
            "depends_on": json.loads(row["depends_on_json"]),
            "expected_outputs": json.loads(row["expected_outputs_json"]),
            "constraints": json.loads(row["constraints_json"]),
            "seed": row["seed"],
            "deadline_s": row["deadline_s"],
            "epoch_id": row["epoch_id"],
            "artifact_id": row["artifact_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute("SELECT * FROM visual_jobs WHERE job_id = ?", (job_id,))
                row = cur.fetchone()
                return self._row_to_job(row) if row is not None else None

    def get_artifact(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute("SELECT * FROM visual_artifacts WHERE artifact_id = ?", (artifact_id,))
                row = cur.fetchone()
                if row is None:
                    return None
                return {
                    "schema_version": row["schema_version"],
                    "artifact_id": row["artifact_id"],
                    "job_id": row["job_id"],
                    "media_type": row["media_type"],
                    "byte_count": row["byte_count"],
                    "sha256": row["sha256"],
                    "authorized_ref": row["authorized_ref"],
                    "producer_version": row["producer_version"],
                    "registry_version": row["registry_version"],
                    "input_digests": json.loads(row["input_digests_json"]),
                    "seed": row["seed"],
                    "verification_disposition": row["verification_disposition"],
                    "verifier_report": json.loads(row["verifier_report_json"]),
                    "constituents": json.loads(row["constituents_json"]),
                    "manifest_ref": row["manifest_ref"],
                    "created_at": row["created_at"],
                }

    def _record_artifact(self, manifest: Mapping[str, Any]) -> None:
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO visual_artifacts (
                        artifact_id, schema_version, job_id, media_type, byte_count, sha256,
                        authorized_ref, producer_version, registry_version, input_digests_json,
                        seed, verification_disposition, verifier_report_json, constituents_json,
                        manifest_ref, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        manifest["artifact_id"],
                        int(manifest["schema_version"]),
                        manifest["job_id"],
                        manifest["media_type"],
                        int(manifest["byte_count"]),
                        manifest["sha256"],
                        manifest["authorized_ref"],
                        manifest["producer_version"],
                        manifest["registry_version"],
                        json.dumps(manifest.get("input_digests", {}), sort_keys=True),
                        manifest.get("seed"),
                        manifest["verification_disposition"],
                        json.dumps(manifest.get("verifier_report", {}), sort_keys=True),
                        json.dumps(manifest.get("constituents", {}), sort_keys=True),
                        manifest["manifest_ref"],
                        manifest["created_at"],
                    ),
                )

    def _check_dependencies(self, depends_on: Sequence[str], cap: BackendCapability) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify all DAG dependencies are terminal succeeded + verified + media-type compatible."""
        resolved_artifacts: Dict[str, Any] = {}
        for dep in depends_on:
            art = self.get_artifact(dep)
            if art is None:
                dep_job = self.get_job(dep)
                if dep_job is None:
                    return False, f"Unknown dependency: {dep}", {}
                if dep_job["state"] != "succeeded" or not dep_job.get("artifact_id"):
                    return (
                        False,
                        f"Upstream job {dep} is not succeeded (state={dep_job['state']}, outcome={dep_job['outcome_code']})",
                        {},
                    )
                art = self.get_artifact(dep_job["artifact_id"])
            if art is None or art.get("verification_disposition") != "verified":
                return False, f"Dependency {dep} has no verified artifact", {}
            if cap.input_media_types and art["media_type"] not in cap.input_media_types:
                return (
                    False,
                    f"Dependency {dep} media_type {art['media_type']!r} incompatible with {cap.capability_id}",
                    {},
                )
            resolved_artifacts[dep] = art
        return True, "", resolved_artifacts

    def submit_job(
        self,
        *,
        capability_id: str,
        inputs: Optional[Mapping[str, Any]] = None,
        depends_on: Optional[Sequence[str]] = None,
        expected_outputs: Optional[Sequence[str]] = None,
        constraints: Optional[Mapping[str, Any]] = None,
        deadline_s: float = 30.0,
        idempotency_key: Optional[str] = None,
        seed: Optional[int] = 42,
        run_async: bool = False,
    ) -> Dict[str, Any]:
        """Submit a typed visual job; enforces idempotency, capability routing, DAG gating, and capacity."""
        inputs_dict = dict(inputs or {})
        deps_list = list(depends_on or [])
        exp_out_list = list(expected_outputs or [])
        constraints_dict = dict(constraints or {})
        request_sha = canonical_json_sha256({
            "capability_id": capability_id,
            "inputs": inputs_dict,
            "depends_on": deps_list,
            "expected_outputs": exp_out_list,
            "constraints": constraints_dict,
            "seed": seed,
        })

        with self._lock:
            if idempotency_key:
                with self._connect() as conn:
                    with closing(conn.cursor()) as cur:
                        cur.execute(
                            "SELECT * FROM visual_jobs WHERE idempotency_key = ?",
                            (idempotency_key,),
                        )
                        existing = cur.fetchone()
                if existing is not None:
                    job_rec = self._row_to_job(existing)
                    if job_rec["request_sha256"] != request_sha:
                        return {
                            "schema_version": VISUAL_CONTRACT_SCHEMA_VERSION,
                            "job_id": job_rec["job_id"],
                            "state": "rejected",
                            "outcome_code": "idempotency_conflict",
                            "error_detail": f"Idempotency key {idempotency_key!r} already bound to different request",
                            "replayed": False,
                        }
                    job_rec["replayed"] = True
                    return job_rec

            job_id = f"vjob_{uuid.uuid4().hex[:16]}"
            run_token = f"rtok_{uuid.uuid4().hex[:16]}"
            now = _utc_now()
            cap = self.registry.resolve(capability_id)

            if cap is None:
                return self._insert_terminal_job(
                    job_id=job_id,
                    idempotency_key=idempotency_key,
                    request_sha=request_sha,
                    requested_identity=capability_id,
                    resolved_identity=None,
                    backend_id=None,
                    state="rejected",
                    outcome_code="unsupported_capability",
                    error_detail=f"Capability {capability_id!r} is not routable in active profile",
                    inputs_dict=inputs_dict,
                    deps_list=deps_list,
                    exp_out_list=exp_out_list,
                    constraints_dict=constraints_dict,
                    seed=seed,
                    deadline_s=deadline_s,
                    run_token=run_token,
                    now=now,
                )

            deps_ok, dep_err, resolved_deps = self._check_dependencies(deps_list, cap)
            if not deps_ok:
                return self._insert_terminal_job(
                    job_id=job_id,
                    idempotency_key=idempotency_key,
                    request_sha=request_sha,
                    requested_identity=capability_id,
                    resolved_identity=cap.capability_id,
                    backend_id=cap.backend_id,
                    state="blocked",
                    outcome_code="dependency_failed",
                    error_detail=dep_err,
                    inputs_dict=inputs_dict,
                    deps_list=deps_list,
                    exp_out_list=exp_out_list,
                    constraints_dict=constraints_dict,
                    seed=seed,
                    deadline_s=deadline_s,
                    run_token=run_token,
                    now=now,
                )

            if not self._acquire_reservation(job_id, cap):
                return self._insert_terminal_job(
                    job_id=job_id,
                    idempotency_key=idempotency_key,
                    request_sha=request_sha,
                    requested_identity=capability_id,
                    resolved_identity=cap.capability_id,
                    backend_id=cap.backend_id,
                    state="rejected",
                    outcome_code="capacity_unavailable",
                    error_detail=f"Backend {cap.backend_id!r} is at max_concurrency={cap.capacity.max_concurrency}",
                    inputs_dict=inputs_dict,
                    deps_list=deps_list,
                    exp_out_list=exp_out_list,
                    constraints_dict=constraints_dict,
                    seed=seed,
                    deadline_s=deadline_s,
                    run_token=run_token,
                    now=now,
                )

            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            with self._connect() as conn:
                with closing(conn.cursor()) as cur:
                    cur.execute(
                        """
                        INSERT INTO visual_jobs (
                            job_id, schema_version, idempotency_key, request_sha256,
                            requested_identity, resolved_identity, executed_identity, backend_id,
                            state, outcome_code, error_detail, inputs_json, depends_on_json,
                            expected_outputs_json, constraints_json, seed, deadline_s,
                            epoch_id, run_token, artifact_id, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job_id,
                            VISUAL_CONTRACT_SCHEMA_VERSION,
                            idempotency_key,
                            request_sha,
                            capability_id,
                            cap.capability_id,
                            None,
                            cap.backend_id,
                            "running",
                            "ok",
                            "",
                            json.dumps(inputs_dict, sort_keys=True),
                            json.dumps(deps_list),
                            json.dumps(exp_out_list),
                            json.dumps(constraints_dict, sort_keys=True),
                            seed,
                            float(deadline_s),
                            self.epoch_id,
                            run_token,
                            None,
                            now,
                            now,
                        ),
                    )

        if run_async:
            t = threading.Thread(
                target=self._execute_job,
                args=(job_id, cap, inputs_dict, resolved_deps, constraints_dict, seed, deadline_s, run_token, cancel_ev),
                daemon=True,
                name=f"visual-worker-{job_id}",
            )
            with self._lock:
                self._threads[job_id] = t
            t.start()
            job = self.get_job(job_id) or {}
            job["replayed"] = False
            return job

        self._execute_job(job_id, cap, inputs_dict, resolved_deps, constraints_dict, seed, deadline_s, run_token, cancel_ev)
        job = self.get_job(job_id) or {}
        job["replayed"] = False
        return job

    def _insert_terminal_job(
        self,
        *,
        job_id: str,
        idempotency_key: Optional[str],
        request_sha: str,
        requested_identity: str,
        resolved_identity: Optional[str],
        backend_id: Optional[str],
        state: str,
        outcome_code: str,
        error_detail: str,
        inputs_dict: Dict[str, Any],
        deps_list: List[str],
        exp_out_list: List[str],
        constraints_dict: Dict[str, Any],
        seed: Optional[int],
        deadline_s: float,
        run_token: str,
        now: str,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    """
                    INSERT INTO visual_jobs (
                        job_id, schema_version, idempotency_key, request_sha256,
                        requested_identity, resolved_identity, executed_identity, backend_id,
                        state, outcome_code, error_detail, inputs_json, depends_on_json,
                        expected_outputs_json, constraints_json, seed, deadline_s,
                        epoch_id, run_token, artifact_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        VISUAL_CONTRACT_SCHEMA_VERSION,
                        idempotency_key,
                        request_sha,
                        requested_identity,
                        resolved_identity,
                        None,
                        backend_id,
                        state,
                        outcome_code,
                        error_detail,
                        json.dumps(inputs_dict, sort_keys=True),
                        json.dumps(deps_list),
                        json.dumps(exp_out_list),
                        json.dumps(constraints_dict, sort_keys=True),
                        seed,
                        float(deadline_s),
                        self.epoch_id,
                        run_token,
                        None,
                        now,
                        now,
                    ),
                )
        rec = self.get_job(job_id) or {}
        rec["replayed"] = False
        return rec

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Request cancellation of an in-flight job. Keeps reservation until worker ceases."""
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            if job["state"] in ("succeeded", "failed", "cancelled", "blocked", "rejected"):
                return job
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            now = _utc_now()
            with self._connect() as conn:
                with closing(conn.cursor()) as cur:
                    cur.execute(
                        """
                        UPDATE visual_jobs
                        SET state = 'cancelling', outcome_code = 'cancelled',
                            error_detail = 'Cancellation requested; awaiting worker exit',
                            updated_at = ?
                        WHERE job_id = ? AND state = 'running'
                        """,
                        (now, job_id),
                    )
            return self.get_job(job_id) or job

    def wait_for_job(self, job_id: str, timeout_s: float = 10.0) -> Optional[Dict[str, Any]]:
        t = self._threads.get(job_id)
        if t is not None:
            t.join(timeout=timeout_s)
        return self.get_job(job_id)

    def try_publish_terminal(
        self,
        *,
        job_id: str,
        run_token: str,
        executed_identity: str,
        state: str,
        outcome_code: str,
        error_detail: str = "",
        artifact_manifest: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Atomically commit a terminal result ONLY if epoch, run_token, and running state still match.

        Prevents cancelled or pre-restart workers from publishing stale/superseded results.
        """
        now = _utc_now()
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    "SELECT state, epoch_id, run_token FROM visual_jobs WHERE job_id = ?",
                    (job_id,),
                )
                row = cur.fetchone()
                if row is None:
                    return False
                if row["epoch_id"] != self.epoch_id or row["run_token"] != run_token:
                    return False
                if row["state"] != "running":
                    # If cancelling, always finalize cleanly to cancelled without publishing any artifact
                    # (closes the liveness window when cancel_job flips state right before terminal publish).
                    if row["state"] == "cancelling":
                        cur.execute(
                            """
                            UPDATE visual_jobs
                            SET state = 'cancelled', outcome_code = 'cancelled',
                                executed_identity = ?, error_detail = ?, artifact_id = NULL, updated_at = ?
                            WHERE job_id = ? AND epoch_id = ? AND run_token = ? AND state = 'cancelling'
                            """,
                            (
                                executed_identity,
                                error_detail if state == "cancelled" and error_detail else "Cancelled before terminal publication",
                                now,
                                job_id,
                                self.epoch_id,
                                run_token,
                            ),
                        )
                        return state == "cancelled" and cur.rowcount == 1
                    return False

                art_id = artifact_manifest["artifact_id"] if (state == "succeeded" and artifact_manifest) else None
                cur.execute(
                    """
                    UPDATE visual_jobs
                    SET state = ?, outcome_code = ?, executed_identity = ?,
                        error_detail = ?, artifact_id = ?, updated_at = ?
                    WHERE job_id = ? AND epoch_id = ? AND run_token = ? AND state = 'running'
                    """,
                    (state, outcome_code, executed_identity, error_detail, art_id, now, job_id, self.epoch_id, run_token),
                )
                if cur.rowcount != 1:
                    return False
        if state == "succeeded" and artifact_manifest is not None:
            self._record_artifact(artifact_manifest)
        return True

    def _execute_job(
        self,
        job_id: str,
        cap: BackendCapability,
        inputs: Dict[str, Any],
        resolved_deps: Dict[str, Any],
        constraints: Dict[str, Any],
        seed: Optional[int],
        deadline_s: float,
        run_token: str,
        cancel_ev: threading.Event,
    ) -> None:
        t0 = time.perf_counter()
        try:
            hook = self._worker_hooks.get(cap.capability_id)
            if hook is not None:
                payload = hook(
                    {
                        "job_id": job_id,
                        "capability_id": cap.capability_id,
                        "inputs": inputs,
                        "resolved_deps": resolved_deps,
                        "constraints": constraints,
                        "seed": seed,
                    },
                    cancel_ev,
                )
            else:
                payload = self._run_builtin_worker(cap, inputs, resolved_deps, constraints, seed, cancel_ev)

            if cancel_ev.is_set():
                self.try_publish_terminal(
                    job_id=job_id,
                    run_token=run_token,
                    executed_identity=cap.capability_id,
                    state="cancelled",
                    outcome_code="cancelled",
                    error_detail="Worker ceased after cancellation request",
                )
                return

            if (time.perf_counter() - t0) > deadline_s:
                self.try_publish_terminal(
                    job_id=job_id,
                    run_token=run_token,
                    executed_identity=cap.capability_id,
                    state="failed",
                    outcome_code="deadline_exceeded",
                    error_detail=f"Job exceeded deadline_s={deadline_s}",
                )
                return

            pub_ok, outcome_code, manifest = self.artifact_store.stage_and_publish(
                job_id=job_id,
                media_type=payload["media_type"],
                primary_filename=payload["primary_filename"],
                primary_bytes=payload["primary_bytes"],
                expected_sha256=payload.get("expected_sha256"),
                constituent_files=payload.get("constituent_files"),
                producer_version=payload.get("producer_version", WORKER_VERSION),
                input_digests=payload.get("input_digests", {}),
                seed=seed,
                verifier_fn=payload.get("verifier_fn"),
            )
            if not pub_ok:
                self.try_publish_terminal(
                    job_id=job_id,
                    run_token=run_token,
                    executed_identity=cap.capability_id,
                    state="failed",
                    outcome_code=outcome_code,
                    error_detail="; ".join(manifest.get("errors", [])) or outcome_code,
                )
                return

            self.try_publish_terminal(
                job_id=job_id,
                run_token=run_token,
                executed_identity=cap.capability_id,
                state="succeeded",
                outcome_code="ok",
                artifact_manifest=manifest,
            )
        except Exception as exc:
            self.try_publish_terminal(
                job_id=job_id,
                run_token=run_token,
                executed_identity=cap.capability_id,
                state="failed",
                outcome_code="worker_exit",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
        finally:
            # Reservation is released ONLY after worker execution has completely ceased
            self._release_reservation(job_id)

    def _run_builtin_worker(
        self,
        cap: BackendCapability,
        inputs: Dict[str, Any],
        resolved_deps: Dict[str, Any],
        constraints: Dict[str, Any],
        seed: Optional[int],
        cancel_ev: threading.Event,
    ) -> Dict[str, Any]:
        if cap.capability_id == "TEX-01-procedural-pbr":
            width = int(inputs.get("width", 32))
            height = int(inputs.get("height", 32))
            preset = str(inputs.get("material_preset", "brushed_steel"))
            eff_seed = int(seed if seed is not None else 42)
            out = generate_procedural_pbr_maps(
                seed=eff_seed,
                width=width,
                height=height,
                material_preset=preset,
            )
            bundle_meta = out["bundle_meta"]
            files = out["files"]
            primary_bytes = json.dumps(bundle_meta, indent=2, sort_keys=True, ensure_ascii=True).encode("utf-8") + b"\n"
            constituent_files = {
                name: (bundle_meta["maps"][name]["filename"], files[name], dict(bundle_meta["maps"][name]))
                for name in ("albedo", "normal", "roughness")
            }

            def _verify_staged_bundle(stage_path: Path) -> Dict[str, Any]:
                staged_meta = json.loads((stage_path / "pbr_bundle.json").read_text(encoding="utf-8"))
                return verify_pbr_bundle(
                    staged_meta,
                    lambda mname: (stage_path / staged_meta["maps"][mname]["filename"]).read_bytes(),
                )

            return {
                "media_type": "application/vnd.ncm.pbr-bundle+json",
                "primary_filename": "pbr_bundle.json",
                "primary_bytes": primary_bytes,
                "constituent_files": constituent_files,
                "input_digests": {"params_sha256": canonical_json_sha256(inputs)},
                "verifier_fn": _verify_staged_bundle,
            }

        if cap.capability_id == "GEO-01-pbr-glb-bind":
            mesh_preset = str(inputs.get("mesh_preset", "unit_quad"))
            material_name = str(inputs.get("material_name", "procedural_pbr_material"))
            max_triangles = int(constraints.get("max_triangles", 100_000))

            # Resolve verified PBR bundle from DAG dependency or explicit artifact_id input
            pbr_art = None
            for dep_art in resolved_deps.values():
                if dep_art.get("media_type") == "application/vnd.ncm.pbr-bundle+json":
                    pbr_art = dep_art
                    break
            if pbr_art is None and inputs.get("pbr_artifact_id"):
                cand = self.get_artifact(str(inputs["pbr_artifact_id"]))
                if cand is not None and cand.get("verification_disposition") == "verified":
                    pbr_art = cand
            if pbr_art is None:
                raise ValueError("GEO-01-pbr-glb-bind requires a verified PBR bundle dependency or pbr_artifact_id")

            constituents = pbr_art.get("constituents", {})
            albedo_bytes = self.artifact_store.resolve_authorized_path(constituents["albedo"]["authorized_ref"]).read_bytes()
            normal_bytes = self.artifact_store.resolve_authorized_path(constituents["normal"]["authorized_ref"]).read_bytes()
            rough_bytes = self.artifact_store.resolve_authorized_path(constituents["roughness"]["authorized_ref"]).read_bytes()

            glb_bytes = build_editable_pbr_glb(
                albedo_png=albedo_bytes,
                normal_png=normal_bytes,
                roughness_png=rough_bytes,
                mesh_preset=mesh_preset,
                material_name=material_name,
            )

            def _verify_staged_glb(stage_path: Path) -> Dict[str, Any]:
                return verify_glb_bytes((stage_path / "asset.glb").read_bytes(), max_triangles=max_triangles)

            return {
                "media_type": "model/gltf-binary",
                "primary_filename": "asset.glb",
                "primary_bytes": glb_bytes,
                "input_digests": {
                    "pbr_bundle_sha256": pbr_art["sha256"],
                    "params_sha256": canonical_json_sha256(inputs),
                },
                "verifier_fn": _verify_staged_glb,
            }

        raise ValueError(f"No built-in worker registered for capability {cap.capability_id!r}")
