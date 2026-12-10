"""Deterministic Pilot Increment 1 (P4A) Telemetry & Release-Gate handlers.

Wraps the existing ``workflow.schema_validator``, ``workflow.sysml_trace``, and
``training.specialist_factory.canonical_lf_sha256`` modules without duplicating
validation or hashing logic.  FastAPI integration is strictly lazy inside
``create_pilot_app()`` so pure-Python callers work cleanly without FastAPI.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from training.specialist_factory import canonical_lf_sha256 as _lf_sha256
from workflow.schema_validator import (
    collect_validation_errors,
    default_inventory_path,
    default_schema_path,
    load_default_schema,
    load_json,
    validate_event_inventory_alignment,
    validate_event_paths,
)
from workflow.sysml_trace import (
    check_full_coverage,
    parse_model_file,
    run_optional_sysmlv2tool,
)

from pilot.contracts import (
    ArtifactCheckResult,
    GateEvaluateRequest,
    GateEvaluateResponse,
    HealthResponse,
    TraceRequest,
    TraceResponse,
    VerifyArtifactsRequest,
    VerifyArtifactsResponse,
)

_NCM_ROOT = Path(__file__).resolve().parent.parent


def canonical_lf_sha256(target: Union[bytes, bytearray, str, Path]) -> str:
    """Compute SHA-256 over CRLF->LF normalized bytes or file path."""
    if isinstance(target, (bytes, bytearray)):
        return hashlib.sha256(bytes(target).replace(b"\r\n", b"\n")).hexdigest()
    return _lf_sha256(Path(target))


def _default_repo_root() -> Path:
    if (_NCM_ROOT / "docs" / "engineering_cycle").is_dir():
        return _NCM_ROOT.parent
    return _NCM_ROOT


def _resolve_repo_root(repo_root: Optional[Union[str, Path]]) -> Path:
    if repo_root is None:
        return _default_repo_root().resolve()
    root = Path(repo_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"repo_root does not exist: {root}")
    return root


def _resolve_contained_path(root: Path, raw_path: str) -> Path:
    """Resolve ``raw_path`` and reject traversal outside ``root``."""
    cleaned = raw_path.replace("\\", "/").strip()
    if not cleaned:
        raise ValueError("path must not be empty")
    rel_parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if ".." in rel_parts:
        raise ValueError(f"path traversal ('..') is forbidden: {raw_path!r}")

    candidate = Path(cleaned)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"path escapes repo_root containment ({root}): {raw_path!r}"
        ) from exc
    return resolved


def _resolve_docs_file(root: Path, override: Optional[str], filename: str) -> Path:
    if override is not None:
        path = _resolve_contained_path(root, override)
        if not path.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        return path
    if filename == "handoff.schema.json":
        found = default_schema_path(root)
    elif filename == "phase_inventory.json":
        found = default_inventory_path(root)
    else:
        candidates = (
            root / "docs" / "engineering_cycle" / filename,
            root / "ncm_platform" / "docs" / "engineering_cycle" / filename,
            _NCM_ROOT / "docs" / "engineering_cycle" / filename,
        )
        found = next((c for c in candidates if c.is_file()), None)
    if found is None or not found.is_file():
        raise FileNotFoundError(f"Engineering cycle file not found: {filename}")
    return found


def handle_health(repo_root: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Return Pilot Increment 1 service health and runtime availability."""
    root = _resolve_repo_root(repo_root)
    fastapi_ok = importlib.util.find_spec("fastapi") is not None
    return HealthResponse(
        status="ok",
        service="ncm-pilot-telemetry-gate",
        pure_python_ready=True,
        fastapi_available=fastapi_ok,
        default_repo_root=str(root),
    ).to_dict()


def handle_evaluate_gate(
    payload: Union[Mapping[str, Any], GateEvaluateRequest],
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate a handoff event against ``handoff.schema.json``, path rules, and phase inventory."""
    req = (
        payload
        if isinstance(payload, GateEvaluateRequest)
        else GateEvaluateRequest.from_mapping(payload)
    )
    root = _resolve_repo_root(req.repo_root if req.repo_root is not None else repo_root)

    if req.event_path is not None:
        event_file = _resolve_contained_path(root, req.event_path)
        if not event_file.is_file():
            raise FileNotFoundError(f"Handoff event not found: {event_file}")
        event_obj = json.loads(event_file.read_text(encoding="utf-8-sig"))
    else:
        event_obj = dict(req.event or {})

    if not isinstance(event_obj, dict):
        raise ValueError("Handoff event JSON must decode to an object")

    schema = load_default_schema(root)
    schema_errors = collect_validation_errors(event_obj, schema=schema)
    path_errors = validate_event_paths(event_obj)

    inventory_errors: List[str] = []
    if req.check_inventory_alignment:
        inv_path = default_inventory_path(root)
        if inv_path is not None and inv_path.is_file():
            inventory = load_json(inv_path)
            inventory_errors.extend(validate_event_inventory_alignment(event_obj, inventory))
        else:
            inventory_errors.append("phase_inventory.json not found for inventory alignment check")

    if req.phase_id is not None and event_obj.get("phase_id") != req.phase_id:
        inventory_errors.append(
            f"event phase_id {event_obj.get('phase_id')!r} != requested phase_id {req.phase_id!r}"
        )

    total_errors = len(schema_errors) + len(path_errors) + len(inventory_errors)
    return GateEvaluateResponse(
        valid=(total_errors == 0),
        phase_id=event_obj.get("phase_id"),
        event_id=event_obj.get("event_id"),
        kind=event_obj.get("kind"),
        schema_errors=schema_errors,
        path_errors=path_errors,
        inventory_errors=inventory_errors,
        error_count=total_errors,
    ).to_dict()


def handle_verify_artifacts(
    payload: Union[Mapping[str, Any], VerifyArtifactsRequest],
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Verify containment, existence, byte sizes, and SHA-256 digests of artifacts."""
    req = (
        payload
        if isinstance(payload, VerifyArtifactsRequest)
        else VerifyArtifactsRequest.from_mapping(payload)
    )
    root = _resolve_repo_root(req.repo_root if req.repo_root is not None else repo_root)

    results: List[ArtifactCheckResult] = []
    passed = 0
    for spec in req.artifacts:
        try:
            target = _resolve_contained_path(root, spec.path)
        except ValueError as exc:
            results.append(
                ArtifactCheckResult(
                    path=spec.path,
                    exists=False,
                    sha256_actual=None,
                    expected_sha256=spec.expected_sha256,
                    sha256_match=False,
                    bytes_actual=None,
                    expected_bytes=spec.expected_bytes,
                    bytes_match=False,
                    ok=False,
                    error=str(exc),
                )
            )
            continue

        if not target.is_file():
            ok = bool(req.allow_missing)
            if ok:
                passed += 1
            results.append(
                ArtifactCheckResult(
                    path=spec.path,
                    exists=False,
                    sha256_actual=None,
                    expected_sha256=spec.expected_sha256,
                    sha256_match=False,
                    bytes_actual=None,
                    expected_bytes=spec.expected_bytes,
                    bytes_match=False,
                    ok=ok,
                    error=None if ok else "file_not_found",
                )
            )
            continue

        raw = target.read_bytes()
        norm_bytes = raw.replace(b"\r\n", b"\n") if spec.normalize_lf else raw
        actual_sha = (
            canonical_lf_sha256(raw)
            if spec.normalize_lf
            else hashlib.sha256(raw).hexdigest()
        )
        actual_bytes = len(norm_bytes)
        sha_match = actual_sha == spec.expected_sha256
        bytes_match = (
            True if spec.expected_bytes is None else actual_bytes == spec.expected_bytes
        )
        item_ok = sha_match and bytes_match
        if item_ok:
            passed += 1
        err: Optional[str] = None
        if not sha_match:
            err = f"sha256_mismatch: actual={actual_sha} expected={spec.expected_sha256}"
        elif not bytes_match:
            err = f"bytes_mismatch: actual={actual_bytes} expected={spec.expected_bytes}"

        results.append(
            ArtifactCheckResult(
                path=spec.path,
                exists=True,
                sha256_actual=actual_sha,
                expected_sha256=spec.expected_sha256,
                sha256_match=sha_match,
                bytes_actual=actual_bytes,
                expected_bytes=spec.expected_bytes,
                bytes_match=bytes_match,
                ok=item_ok,
                error=err,
            )
        )

    total = len(results)
    return VerifyArtifactsResponse(
        all_ok=(passed == total),
        checked_count=total,
        passed_count=passed,
        failed_count=total - passed,
        results=results,
    ).to_dict()


def handle_trace(
    payload: Optional[Union[Mapping[str, Any], TraceRequest]] = None,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute SysML v2 -> phase_inventory requirement/verification traceability."""
    req = (
        payload
        if isinstance(payload, TraceRequest)
        else TraceRequest.from_mapping(payload)
    )
    root = _resolve_repo_root(req.repo_root if req.repo_root is not None else repo_root)

    sysml_file = _resolve_docs_file(root, req.sysml_path, "EngineeringCycle.sysml")
    inv_file = _resolve_docs_file(root, req.inventory_path, "phase_inventory.json")

    parsed = parse_model_file(sysml_file)
    inventory = load_json(inv_file)
    report = check_full_coverage(inventory, parsed)

    inv_cov = report["inventory_coverage"]
    task_cov = report["task_coverage"]
    raw_inv_missing = inv_cov.get("missing", [])
    raw_task_missing = task_cov.get("missing", [])
    if isinstance(raw_inv_missing, Mapping):
        missing_reqs = list(raw_inv_missing.get("requirements", []))
        missing_vers = list(raw_inv_missing.get("verifications", []))
    else:
        missing_reqs = list(raw_task_missing) if isinstance(raw_task_missing, list) else []
        missing_vers = list(raw_inv_missing) if isinstance(raw_inv_missing, list) else []

    phase_trace: Optional[Dict[str, Any]] = None
    if req.phase_id is not None:
        raw_phases = inventory.get("phases", [])
        if isinstance(raw_phases, list):
            phases_by_id = {
                str(entry["id"]): entry
                for entry in raw_phases
                if isinstance(entry, Mapping) and "id" in entry
            }
        elif isinstance(raw_phases, Mapping):
            phases_by_id = dict(raw_phases)
        else:
            phases_by_id = {}
        if req.phase_id not in phases_by_id:
            raise ValueError(f"Unknown phase_id in phase_inventory.json: {req.phase_id!r}")
        p_entry = phases_by_id[req.phase_id]
        req_ids = list(p_entry.get("requirements", p_entry.get("requirement_ids", [])))
        ver_ids = list(p_entry.get("checks", p_entry.get("verification_ids", [])))
        phase_trace = {
            "phase_id": req.phase_id,
            "predecessor": p_entry.get("predecessor"),
            "requirement_ids": req_ids,
            "verification_ids": ver_ids,
            "gate": p_entry.get("gate"),
        }

    notes: List[str] = []
    sysml_tool_available = False
    if req.probe_external_tool:
        tool_info = run_optional_sysmlv2tool(sysml_file)
        sysml_tool_available = bool(tool_info.get("sysmlv2tool_available", False))
        notes = list(tool_info.get("notes", []))

    return TraceResponse(
        ok=bool(report.get("ok", False)),
        coverage_pct=float(report.get("coverage_pct", 0.0)),
        trace_errors=list(report.get("trace_errors", [])),
        task_coverage_ok=bool(task_cov.get("ok", False)),
        inventory_coverage_ok=bool(inv_cov.get("ok", False)),
        missing_requirements=missing_reqs,
        missing_verifications=missing_vers,
        phase_trace=phase_trace,
        sysmlv2tool_available=sysml_tool_available,
        notes=notes,
    ).to_dict()


def create_pilot_app(*, default_repo_root: Optional[Union[str, Path]] = None) -> Any:
    """Create the lazy FastAPI application exposing all four P4A Pilot endpoints."""
    try:
        from fastapi import Body, FastAPI, HTTPException
    except ImportError as exc:  # pragma: no cover - verified explicitly in System Python
        raise ImportError(
            "fastapi is required for create_pilot_app(); use pure-Python handle_* functions instead"
        ) from exc

    app = FastAPI(
        title="NCM Pilot Increment 1 (P4A) Telemetry & Release-Gate Service",
        version="0.1.0",
    )
    resolved_default = (
        _resolve_repo_root(default_repo_root)
        if default_repo_root is not None
        else _default_repo_root()
    )

    @app.get("/v1/pilot/health")
    def _health() -> Dict[str, Any]:
        return handle_health(repo_root=resolved_default)

    @app.post("/v1/pilot/evaluate-gate")
    def _evaluate_gate(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return handle_evaluate_gate(payload, repo_root=resolved_default)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/pilot/verify-artifacts")
    def _verify_artifacts(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return handle_verify_artifacts(payload, repo_root=resolved_default)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/pilot/trace")
    def _trace(payload: Optional[Dict[str, Any]] = Body(default=None)) -> Dict[str, Any]:
        try:
            return handle_trace(payload, repo_root=resolved_default)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
