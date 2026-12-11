"""Deterministic CLI / Data-Pipeline Extensions for Pilot Increment 2 (P4B).

Reuses containment, canonical LF SHA-256 hashing, SysML trace coverage, and
gate evaluation primitives from ``pilot.service`` without duplicating logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pilot.service import (
    _resolve_contained_path,
    _resolve_repo_root,
    canonical_lf_sha256,
    handle_evaluate_gate,
    handle_trace,
)

RETAINED_REGISTRY_RELPATH = "ncm_platform/config/registry_v32_15b_27experts.json"
RETAINED_REGISTRY_LF_SHA256 = (
    "f2829a9ce14faff67fc06c30559494250355b809d63f59ca4f88780327b943ac"
)


def ingest_telemetry_jsonl(
    path_or_text: Union[str, Path],
    *,
    require_staged_only: bool = True,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Parse newline-delimited telemetry/replay JSONL records and quarantine invalid rows."""
    if isinstance(path_or_text, Path):
        raw_text = path_or_text.read_text(encoding="utf-8-sig")
    elif (
        isinstance(path_or_text, str)
        and "\n" not in path_or_text
        and path_or_text.strip().endswith(".jsonl")
    ):
        root = _resolve_repo_root(repo_root)
        target = _resolve_contained_path(root, path_or_text.strip())
        if not target.is_file():
            raise FileNotFoundError(f"Telemetry JSONL file not found: {target}")
        raw_text = target.read_text(encoding="utf-8-sig")
    else:
        raw_text = str(path_or_text or "")

    records: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    staged_only_violations: List[Dict[str, Any]] = []
    required_keys = ("event_id", "phase_id")

    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            quarantined.append({"line": line_no, "reason": f"json_decode_error:{exc.msg}"})
            continue
        if not isinstance(parsed, Mapping):
            quarantined.append({"line": line_no, "reason": "non_object_json"})
            continue
        missing_keys = [k for k in required_keys if not parsed.get(k)]
        if missing_keys:
            quarantined.append(
                {"line": line_no, "reason": f"missing_keys:{','.join(missing_keys)}"}
            )
            continue

        rec = dict(parsed)
        if require_staged_only:
            reasons: List[str] = []
            if rec.get("staged_only") is not True:
                reasons.append("staged_only_not_true")
            if rec.get("auto_reload") is True:
                reasons.append("auto_reload_must_be_false")
            if reasons:
                staged_only_violations.append(
                    {
                        "line": line_no,
                        "event_id": rec.get("event_id"),
                        "reasons": reasons,
                    }
                )
                continue
        records.append(rec)

    return {
        "ok": (
            len(records) > 0
            and len(quarantined) == 0
            and len(staged_only_violations) == 0
        ),
        "require_staged_only": bool(require_staged_only),
        "valid_count": len(records),
        "skipped_count": len(quarantined),
        "quarantined_reasons": quarantined,
        "staged_only_violations": staged_only_violations,
        "records": records,
    }


def build_evidence_bundle(
    repo_root: Optional[Union[str, Path]],
    file_paths: Sequence[str],
    *,
    phase_id: str = "P4B",
) -> Dict[str, Any]:
    """Compute contained LF byte sizes and SHA-256 digests for a list of repo files."""
    if not file_paths:
        raise ValueError("file_paths must not be empty")
    root = _resolve_repo_root(repo_root)
    entries: List[Dict[str, Any]] = []
    for rel in file_paths:
        target = _resolve_contained_path(root, str(rel))
        if not target.is_file():
            raise FileNotFoundError(f"Bundle artifact not found: {target}")
        raw = target.read_bytes()
        norm_bytes = raw.replace(b"\r\n", b"\n")
        entries.append(
            {
                "path": target.relative_to(root).as_posix(),
                "lf_bytes": len(norm_bytes),
                "lf_sha256": canonical_lf_sha256(raw),
            }
        )
    return {
        "phase_id": phase_id,
        "file_count": len(entries),
        "files": entries,
    }


def verify_closeout_readiness(
    repo_root: Optional[Union[str, Path]] = None,
    *,
    required_phases: Tuple[str, ...] = ("P0", "P1", "P2", "P3", "P4A"),
) -> Dict[str, Any]:
    """Verify SysML trace, immutable retained registry, and accepted prior phases."""
    root = _resolve_repo_root(repo_root)
    trace = handle_trace({"phase_id": "P4B", "probe_external_tool": True}, repo_root=root)

    reg_path = _resolve_contained_path(root, RETAINED_REGISTRY_RELPATH)
    reg_exists = reg_path.is_file()
    reg_sha = canonical_lf_sha256(reg_path) if reg_exists else None
    reg_immutable = reg_sha == RETAINED_REGISTRY_LF_SHA256

    phase_gates: Dict[str, Any] = {}
    all_prior_valid = True
    for phase in required_phases:
        rel_acc = f"ncm_platform/workflow/handoffs/inbox/{phase}/acceptance-001.json"
        if not (root / rel_acc).is_file():
            phase_gates[phase] = {"exists": False, "valid": False}
            all_prior_valid = False
            continue
        gate = handle_evaluate_gate({"event_path": rel_acc, "phase_id": phase}, repo_root=root)
        phase_gates[phase] = {"exists": True, "valid": bool(gate["valid"])}
        if not gate["valid"]:
            all_prior_valid = False

    ready = bool(trace["ok"] and reg_immutable and all_prior_valid)
    return {
        "ready_for_final_acceptance": ready,
        "trace_ok": bool(trace["ok"]),
        "trace_coverage_pct": float(trace["coverage_pct"]),
        "registry_immutable": reg_immutable,
        "registry_lf_sha256": reg_sha,
        "prior_phases_accepted": phase_gates,
        "all_prior_accepted": all_prior_valid,
    }
