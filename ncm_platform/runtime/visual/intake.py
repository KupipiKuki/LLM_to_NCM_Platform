"""Controlled Visual Source Intake, Rights/Lineage Quarantine, and Grouped Split Guard.

Pure Python (stdlib only). Aligns with the Dataset Harvester contract and Architect
review (`proposal_review.md`):
  - Records source_id, asset_id, source_revision, creator/generator, permitted uses,
    raw & normalized SHA-256 hashes, transformation lineage, modality metadata,
    related_group_id, split, and separate structural vs aesthetic verification status.
  - Quarantines unknown/restricted rights, broken transformation lineage, and missing hashes.
  - Rejects split leakage when related artifacts (textures, meshes, derivatives) sharing
    `related_group_id` are assigned to different splits.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from runtime.io_contract import VERSION, validate_io_contract


_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
ALLOWED_PERMITTED_USES = frozenset({"training", "evaluation", "redistribution"})
RESTRICTED_RIGHTS_MARKERS = frozenset({"unknown", "restricted", "all-rights-reserved", "non-commercial", "nc", "nd"})
ALLOWED_SPLITS = frozenset({"train", "dev", "eval"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_intake_record(record: Mapping[str, Any], *, legacy_replay: bool = False) -> Tuple[bool, List[str]]:
    """Validate rights, provenance, transformation lineage, and modality metadata for one record."""
    reasons: List[str] = []

    for req in ("source_id", "asset_id", "source_revision", "creator", "related_group_id"):
        val = record.get(req)
        if not isinstance(val, str) or not val.strip():
            reasons.append(f"missing_required_field:{req}")

    # Rights & permitted uses
    rights = str(record.get("rights_evidence", "")).strip()
    if not rights or any(m in rights.lower() for m in RESTRICTED_RIGHTS_MARKERS):
        reasons.append("rights_violation:unknown_or_restricted_rights")
    permitted = record.get("permitted_uses")
    if not isinstance(permitted, list) or not permitted:
        reasons.append("rights_violation:missing_permitted_uses")
    else:
        bad_uses = [u for u in permitted if u not in ALLOWED_PERMITTED_USES]
        if bad_uses:
            reasons.append(f"rights_violation:invalid_permitted_uses:{bad_uses}")

    # Hashes & transformation lineage
    raw_sha = str(record.get("raw_sha256", "")).strip().lower()
    norm_sha = str(record.get("normalized_sha256", "")).strip().lower()
    if not _HEX64_RE.match(raw_sha):
        reasons.append("lineage_broken:invalid_raw_sha256")
    if not _HEX64_RE.match(norm_sha):
        reasons.append("lineage_broken:invalid_normalized_sha256")

    lineage = record.get("transformation_lineage")
    if not isinstance(lineage, list) or not lineage:
        reasons.append("lineage_broken:empty_transformation_lineage")
    else:
        for idx, step in enumerate(lineage):
            if not isinstance(step, Mapping) or not step.get("step") or not step.get("tool_version"):
                reasons.append(f"lineage_broken:malformed_step_{idx}")

    # Split validity
    split = record.get("split")
    if split not in ALLOWED_SPLITS:
        reasons.append(f"invalid_split:{split!r}")

    # Separate structural/channel metadata verification vs aesthetic/task rubric
    modality_meta = record.get("modality_metadata")
    if not isinstance(modality_meta, Mapping) or not modality_meta.get("media_type"):
        reasons.append("metadata_missing:modality_metadata")
    if record.get("structural_verification_ok") is not True:
        reasons.append("structural_verification_failed")
    if not legacy_replay or record.get("io_contract") is not None:
        try:
            validate_io_contract(record.get("io_contract"), require_verified=True)
        except ValueError as exc:
            reasons.append(f"io_contract: {exc}")

    return len(reasons) == 0, reasons


def build_visual_release_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    release_id: str,
    harvester_commit: str = "procedural-cpu-pilot-v1",
    legacy_replay: bool = False,
) -> Dict[str, Any]:
    """Screen visual intake records, enforce related-group split integrity, and emit a release manifest."""
    accepted: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    group_splits: Dict[str, Set[str]] = {}

    preliminary_ok: List[Dict[str, Any]] = []
    for rec in records:
        ok, reasons = validate_intake_record(rec, legacy_replay=legacy_replay)
        if not ok:
            quarantined.append({
                "asset_id": rec.get("asset_id"),
                "related_group_id": rec.get("related_group_id"),
                "reasons": reasons,
            })
            continue
        gid = str(rec["related_group_id"])
        group_splits.setdefault(gid, set()).add(str(rec["split"]))
        preliminary_ok.append(dict(rec))

    # Enforce related-artifact grouping across splits (textures, meshes, derivatives stay together)
    leaked_groups = {gid for gid, splits in group_splits.items() if len(splits) > 1}
    for rec in preliminary_ok:
        gid = str(rec["related_group_id"])
        if gid in leaked_groups:
            quarantined.append({
                "asset_id": rec.get("asset_id"),
                "related_group_id": gid,
                "reasons": [f"related_group_split_leakage:{sorted(group_splits[gid])}"],
            })
        else:
            accepted.append(rec)

    manifest_body = {
        "schema_version": 1,
        "release_id": release_id,
        "harvester_commit": harvester_commit,
        "created_at": _utc_now(),
        "accepted_count": len(accepted),
        "quarantined_count": len(quarantined),
        "leaked_group_count": len(leaked_groups),
        "leaked_groups": sorted(leaked_groups),
        "accepted": accepted,
        "quarantined": quarantined,
    }
    if not legacy_replay:
        manifest_body["io_standard"] = VERSION
    digest_payload = json.dumps(
        {k: v for k, v in manifest_body.items() if k != "created_at"},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    manifest_body["manifest_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    return manifest_body
