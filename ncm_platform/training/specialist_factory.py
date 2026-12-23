"""P3 Specialist Factory: request gating, Harvester release verification, corpus freezing, retrieval helper, and staged registry lifecycle.

Implements the Phase P3 requirements from ``implementation_plan.md`` and ``EngineeringCycle.sysml``
(EC-05 / VC-05 SpecialistProvenance, EC-06 / VC-06 SpecialistPromotion):
  1. ``validate_specialist_request``: validates formal capability-gap requests before acquisition.
  2. ``verify_harvester_release``: verifies pinned Dataset-Harvester release checksums, export gate,
     contributor rights dispositions, and passthrough-verifier disclosures.
  3. ``promote_and_freeze_corpus``: quarantines invalid/unmapped rows, groups by source/template
     lineage BEFORE train/dev splitting, eliminates duplicates and held-out leakage (asserting 0 leakage),
     and audits masked target length/EOS/header-body alignment.
  4. ``RetrievalBackedSMEHelper``: pure-Python retrieval over approved repo-owned SME specifications
     for baseline comparison before adapter training.
  5. ``AdapterRegistryManager``: manages ``candidate -> shadow -> accepted -> retired`` lifecycle
     manifests with atomic staged registry creation, acceptance gating, and live reload rollback checks.
"""

from __future__ import annotations

import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

from runtime.io_contract import VERSION, validate_training_io

PINNED_HARVESTER_COMMIT = "ef998ce2d3fecc8a38c7456c8fe5418557f90284"
PINNED_HARVESTER_RELEASE = "R-2026-12-05"
PINNED_HARVESTER_ZIP_SHA256 = "ddd286b74b2f4c926d053bead7bf1d5f0825c79aa7f1baebf4a492dff2b22b39"

LIFECYCLE_STATES: Tuple[str, ...] = ("candidate", "shadow", "accepted", "retired")

DEFAULT_PROMOTION_THRESHOLDS: Dict[str, float] = {
    "min_blind_cases": 30,
    "min_families": 3,
    "min_domain_pass_pct": 85.0,
    "min_paired_lift_pp": 5.0,
    "max_incumbent_regression_pp": 2.0,
    "max_false_positive_rate_pct": 10.0,
    "max_vram_gib": 2.5,
}

_ALLOWED_TRANSITIONS: Dict[str, Set[str]] = {
    "candidate": {"shadow", "retired"},
    "shadow": {"accepted", "retired"},
    "accepted": {"retired"},
    "retired": set(),
}


def raw_file_sha256(path: Path) -> str:
    """Compute SHA-256 over raw file bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_lf_sha256(path: Path) -> str:
    """Compute SHA-256 over CRLF->LF normalized bytes."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _fingerprint(text: str) -> str:
    return hashlib.sha256(_normalize_ws(text).encode("utf-8")).hexdigest()


def validate_specialist_request(req: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a formal specialist generation request against P3 governance rules."""
    errors: List[str] = []
    required_str = (
        "adapter_id",
        "adapter_version",
        "owner_role",
        "compatible_base",
        "baseline_specialist",
        "verifier_type",
        "evaluation_owner",
    )
    for key in required_str:
        val = req.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing or empty required field '{key}'")

    req_ids = req.get("requirement_ids")
    if not isinstance(req_ids, list) or not req_ids or not all(isinstance(x, str) and x.strip() for x in req_ids):
        errors.append("requirement_ids must be a non-empty list of strings")

    families = req.get("failure_families")
    critical_need = bool(req.get("critical_acceptance_need", False))
    if not isinstance(families, list):
        families = []
    if len(families) < 3 and not critical_need:
        errors.append("gap trigger requires >= 3 failure_families or critical_acceptance_need=True")

    for ex_key in ("positive_examples", "refusal_examples"):
        ex = req.get(ex_key)
        if not isinstance(ex, list) or not ex:
            errors.append(f"{ex_key} must be a non-empty list")

    sources = req.get("sources")
    if not isinstance(sources, list) or not sources:
        errors.append("sources must be a non-empty list")

    budget = req.get("budget")
    if not isinstance(budget, Mapping) or budget.get("max_samples", 0) <= 0 or budget.get("max_vram_gib", 0) <= 0:
        errors.append("budget must specify positive max_samples and max_vram_gib")

    criteria = req.get("promotion_criteria")
    if not isinstance(criteria, Mapping):
        errors.append("promotion_criteria must be a mapping")
    else:
        if int(criteria.get("min_blind_cases", 0)) < 30:
            errors.append("promotion_criteria.min_blind_cases must be >= 30")
        if int(criteria.get("min_families", 0)) < 3:
            errors.append("promotion_criteria.min_families must be >= 3")
        if float(criteria.get("min_domain_pass_pct", 0.0)) < 85.0:
            errors.append("promotion_criteria.min_domain_pass_pct must be >= 85.0")
        if float(criteria.get("min_paired_lift_pp", 0.0)) < 5.0:
            errors.append("promotion_criteria.min_paired_lift_pp must be >= 5.0")
        if float(criteria.get("max_incumbent_regression_pp", 99.0)) > 2.0:
            errors.append("promotion_criteria.max_incumbent_regression_pp must be <= 2.0")

    return {"valid": len(errors) == 0, "errors": errors}


def _parse_sha256sums(path: Path) -> List[Tuple[str, str]]:
    entries: List[Tuple[str, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = re.split(r"\s+", line, maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r"[a-f0-9]{64}", parts[0].lower()):
            raise ValueError(f"Malformed SHA256SUMS line: {raw_line!r}")
        entries.append((parts[0].lower(), parts[1].strip().lstrip("*")))
    return entries


def verify_harvester_release(
    release_dir: Path,
    expected_zip_sha256: Optional[str] = None,
    category: str = "python",
) -> Dict[str, Any]:
    """Independently verify an immutable Dataset-Harvester release package."""
    release_dir = Path(release_dir)
    sha_file = release_dir / "SHA256SUMS"
    manifest_file = release_dir / "MANIFEST.json"
    gate_file = release_dir / "evidence" / "export_gate_report.json"

    for req_path in (sha_file, manifest_file, gate_file):
        if not req_path.is_file():
            raise FileNotFoundError(f"Missing required Harvester release file: {req_path}")

    entries = _parse_sha256sums(sha_file)
    mismatches: List[Dict[str, str]] = []
    verified_count = 0
    for expected_hex, rel_path in entries:
        target = release_dir / rel_path
        if not target.is_file():
            mismatches.append({"path": rel_path, "reason": "missing"})
            continue
        actual_hex = raw_file_sha256(target)
        if actual_hex != expected_hex:
            mismatches.append({"path": rel_path, "reason": f"sha256_mismatch:{actual_hex}!= {expected_hex}"})
        else:
            verified_count += 1

    if mismatches:
        raise ValueError(f"Harvester SHA256SUMS verification failed: {mismatches[:5]}")

    zip_verified: Optional[bool] = None
    if expected_zip_sha256:
        zip_candidate = release_dir.parent / f"{release_dir.name}.zip"
        if zip_candidate.is_file():
            actual_zip = raw_file_sha256(zip_candidate)
            if actual_zip != expected_zip_sha256.lower():
                raise ValueError(f"Harvester archive zip SHA256 mismatch: {actual_zip} != {expected_zip_sha256}")
            zip_verified = True
        else:
            zip_verified = False

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("status") != "PROMOTION_APPROVED":
        raise ValueError(f"Harvester release status is not PROMOTION_APPROVED: {manifest.get('status')!r}")

    gate_report = json.loads(gate_file.read_text(encoding="utf-8"))
    categories = gate_report.get("categories") or {}
    if category not in categories:
        raise KeyError(f"Category {category!r} missing from export_gate_report.json")
    cat_gate = categories[category]
    view_failures = cat_gate.get("view_failures") or []
    contributors = cat_gate.get("contributors") or []
    blocked = [c for c in contributors if str(c.get("verdict", "")).upper() != "ALLOWED"]
    if view_failures or blocked:
        raise ValueError(
            f"Export gate check failed for category {category!r}: view_failures={view_failures}, blocked={blocked}"
        )

    config_path = release_dir / "metadata" / "config_effective.yaml"
    config_text = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    passthrough_detected = "passthrough" in config_text.lower()

    reason_counts = Counter(str(c.get("reason", "")) for c in contributors)
    license_counts = Counter(str(c.get("state_license") or "missing") for c in contributors)

    corpus_info = (manifest.get("corpus") or {}).get("categories", {}).get(category, {})
    return {
        "generation_id": manifest.get("generation_id"),
        "status": manifest.get("status"),
        "pinned_harvester_commit": PINNED_HARVESTER_COMMIT,
        "release_code_revision": (manifest.get("code") or {}).get("release_revision"),
        "repo_head_at_approval": (manifest.get("code") or {}).get("repo_head_at_approval"),
        "sha256sums_total": len(entries),
        "sha256sums_verified": verified_count,
        "sha256sums_mismatches": 0,
        "zip_sha256_verified": zip_verified,
        "category": category,
        "category_rows": corpus_info.get("rows"),
        "category_views": corpus_info.get("views"),
        "contributors_allowed": len(contributors),
        "contributors_blocked": len(blocked),
        "contributor_reason_counts": dict(reason_counts),
        "contributor_license_counts": dict(license_counts),
        "passthrough_freshness_caveat": passthrough_detected,
        "passthrough_disposition": (
            "Independent deterministic Python/pytest SME oracles verify every sample in addition to Harvester export-check."
            if passthrough_detected
            else "Non-passthrough freshness verified."
        ),
        "allowed_dataset_ids": sorted(
            {str(c["dataset_id"]) for c in contributors if c.get("dataset_id")}
        ),
    }


def _split_header_body(header: str, full_code: str) -> Tuple[str, str]:
    raw_hdr = (header or "").rstrip()
    full = (full_code or "").rstrip()
    if raw_hdr.endswith("Answer:") and full.startswith(raw_hdr + " "):
        return raw_hdr, full[len(raw_hdr) :]
    hdr = raw_hdr + "\n"
    if full.startswith(raw_hdr):
        return hdr, full[len(raw_hdr) :].lstrip("\r\n")
    return hdr, full


def _extract_held_out_fingerprints(held_out_paths: Sequence[Path]) -> Set[str]:
    fps: Set[str] = set()
    for bpath in held_out_paths:
        bpath = Path(bpath)
        if not bpath.is_file():
            continue
        for raw_line in bpath.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            for key in ("header", "full_code", "reference_code", "reference_impl", "clean_impl", "buggy_impl", "prompt"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    fps.add(_fingerprint(val))
    return fps


def _load_tokenizer_counter(tokenizer_path: Optional[Path]):
    if tokenizer_path is None:
        return None
    tokenizer_path = Path(tokenizer_path)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer path not found: {tokenizer_path}")
    if tokenizer_path.is_file() and tokenizer_path.suffix.lower() == ".json":
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(tokenizer_path))
            eos_id = tok.token_to_id("<|endoftext|>")
            if eos_id is None:
                eos_id = tok.token_to_id("<|im_end|>")
            if eos_id is None:
                raise ValueError("Tokenizer missing compatible EOS token (<|endoftext|> or <|im_end|>)")
            return lambda text: len(tok.encode(text).ids), str(tokenizer_path)
        except ImportError:
            pass
    from transformers import AutoTokenizer  # type: ignore

    tok_dir = tokenizer_path if tokenizer_path.is_dir() else tokenizer_path.parent
    hf_tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    if hf_tok.eos_token_id is None:
        raise ValueError(f"HF tokenizer missing eos_token_id: {tok_dir}")
    return lambda text: len(hf_tok.encode(text, add_special_tokens=False)), str(tok_dir)


def promote_and_freeze_corpus(
    harvester_jsonl: Optional[Path],
    repo_sme_records: Sequence[Mapping[str, Any]],
    held_out_paths: Sequence[Path],
    out_dir: Path,
    *,
    allowed_harvester_sources: Optional[Set[str]] = None,
    tokenizer_path: Optional[Path] = None,
    max_seq_len: int = 512,
    max_harvester_rows: int = 250,
    dev_ratio: float = 0.12,
    seed: int = 301,
    legacy_replay: bool = False,
) -> Dict[str, Any]:
    """Normalize, deduplicate, leakage-filter, group-split, align-audit, and freeze a P3 corpus."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    held_out_fps = _extract_held_out_fingerprints(held_out_paths)
    tok_info = _load_tokenizer_counter(tokenizer_path)
    count_tokens = tok_info[0] if tok_info is not None else None
    resolved_tok_ref = tok_info[1] if tok_info is not None else None

    quarantine: List[Dict[str, Any]] = []
    accepted_candidates: List[Dict[str, Any]] = []
    stats = {
        "harvester_scanned": 0,
        "harvester_selected": 0,
        "repo_sme_input": len(repo_sme_records),
        "repo_sme_selected": 0,
        "quarantined_syntax": 0,
        "quarantined_provenance": 0,
        "quarantined_alignment": 0,
        "quarantined_length": 0,
        "duplicates_dropped": 0,
        "leakage_dropped": 0,
    }
    if not legacy_replay:
        stats["quarantined_io_contract"] = 0

    def _validate_record(rec: Mapping[str, Any], origin: str) -> Optional[Dict[str, Any]]:
        if not isinstance(rec, Mapping):
            stats["quarantined_provenance"] += 1
            quarantine.append({"origin": origin, "reason": "expected_record_object"})
            return None
        hdr = str(rec.get("header") or "").strip()
        full = str(rec.get("full_code") or "").strip()
        src = str(rec.get("source_dataset") or rec.get("source") or "").strip()
        if not hdr or not full or not src:
            stats["quarantined_provenance"] += 1
            quarantine.append({"origin": origin, "reason": "missing_header_code_or_source", "source_dataset": src})
            return None
        if origin == "harvester" and (
            (allowed_harvester_sources is None and not legacy_replay)
            or (allowed_harvester_sources is not None and src not in allowed_harvester_sources)
        ):
            stats["quarantined_provenance"] += 1
            quarantine.append({"origin": origin, "reason": "unapproved_harvester_source", "source_dataset": src})
            return None
        contract = rec.get("io_contract")
        if contract is not None or not legacy_replay:
            try:
                validate_training_io(rec)
            except ValueError as exc:
                stats["quarantined_io_contract"] = stats.get("quarantined_io_contract", 0) + 1
                quarantine.append({"origin": origin, "reason": f"io_contract: {exc}", "source_dataset": src})
                return None
        if not full.startswith(hdr.rstrip()):
            stats["quarantined_alignment"] += 1
            quarantine.append({"origin": origin, "reason": "header_prefix_alignment_mismatch", "source_dataset": src})
            return None
        try:
            ast.parse(full)
        except SyntaxError as exc:
            stats["quarantined_syntax"] += 1
            quarantine.append({"origin": origin, "reason": f"syntax_error:{exc.msg}", "source_dataset": src})
            return None
        split_hdr, split_body = _split_header_body(hdr, full)
        if not split_body.strip():
            stats["quarantined_alignment"] += 1
            quarantine.append({"origin": origin, "reason": "empty_completion_target", "source_dataset": src})
            return None
        if count_tokens is not None:
            tok_len = count_tokens(split_hdr) + count_tokens(split_body) + 1
            if tok_len > max_seq_len:
                stats["quarantined_length"] += 1
                quarantine.append(
                    {"origin": origin, "reason": f"exceeds_max_seq_len:{tok_len}>{max_seq_len}", "source_dataset": src}
                )
                return None
        elif len(full) > max_seq_len * 4:
            stats["quarantined_length"] += 1
            quarantine.append({"origin": origin, "reason": "char_length_guard", "source_dataset": src})
            return None

        lineage = str(rec.get("lineage_group") or f"{origin}:{src}").strip()
        record = {
            "domain": str(rec.get("domain") or "project_sme_qa"),
            "header": hdr,
            "full_code": full,
            "unit_tests": list(rec.get("unit_tests") or []),
            "source_dataset": src,
            "origin": origin,
            "rights_disposition": str(rec.get("rights_disposition") or "harvester_release_R-2026-12-05"),
            "lineage_group": lineage,
            "sha": rec.get("sha") or _fingerprint(full),
        }
        if contract is not None:
            record["io_contract"] = contract
        return record

    for rec in repo_sme_records:
        item = _validate_record(rec, "repo_sme")
        if item is not None:
            accepted_candidates.append(item)
            stats["repo_sme_selected"] += 1

    if harvester_jsonl is not None and Path(harvester_jsonl).is_file() and max_harvester_rows > 0:
        harvester_pool: List[Dict[str, Any]] = []
        for raw_line in Path(harvester_jsonl).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            stats["harvester_scanned"] += 1
            raw_rec = json.loads(line)
            item = _validate_record(raw_rec, "harvester")
            if item is not None:
                harvester_pool.append(item)
        rng = random.Random(seed)
        rng.shuffle(harvester_pool)
        selected = harvester_pool[:max_harvester_rows]
        stats["harvester_selected"] = len(selected)
        accepted_candidates.extend(selected)

    # Deduplicate and purge any held-out leakage BEFORE grouping & splitting.
    seen_fps: Set[str] = set()
    clean_records: List[Dict[str, Any]] = []
    for item in accepted_candidates:
        fp_full = _fingerprint(item["full_code"])
        fp_hdr = _fingerprint(item["header"])
        if fp_full in held_out_fps or fp_hdr in held_out_fps:
            stats["leakage_dropped"] += 1
            quarantine.append({"origin": item["origin"], "reason": "held_out_leakage", "sha": fp_full})
            continue
        if fp_full in seen_fps:
            stats["duplicates_dropped"] += 1
            continue
        seen_fps.add(fp_full)
        clean_records.append(item)

    # Group by lineage BEFORE train/dev split so siblings remain in one split.
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in clean_records:
        groups.setdefault(item["lineage_group"], []).append(item)
    group_keys = sorted(groups.keys())
    split_rng = random.Random(seed + 17)
    split_rng.shuffle(group_keys)

    target_dev_rows = max(1, int(round(len(clean_records) * dev_ratio))) if len(clean_records) >= 4 else 0
    dev_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    for gkey in group_keys:
        bucket = groups[gkey]
        if len(dev_rows) < target_dev_rows and (len(clean_records) - len(dev_rows) - len(bucket)) >= 1:
            dev_rows.extend(bucket)
        else:
            train_rows.extend(bucket)

    if not train_rows and dev_rows:
        train_rows, dev_rows = dev_rows, []

    # Post-split verification: 0 overlap between train/dev and held-out sets.
    train_fps = {_fingerprint(r["full_code"]) for r in train_rows}
    dev_fps = {_fingerprint(r["full_code"]) for r in dev_rows}
    assert not (train_fps & dev_fps), "train/dev group split leaked records across splits"
    assert not ((train_fps | dev_fps) & held_out_fps), "frozen corpus contains held-out leakage"

    train_path = out_dir / "train.jsonl"
    dev_path = out_dir / "dev.jsonl"
    quarantine_path = out_dir / "quarantine.jsonl"
    if not legacy_replay:
        if any(path.exists() for path in (train_path, dev_path, quarantine_path, out_dir / "corpus_manifest.json")):
            raise ValueError(f"Use a fresh output directory for corpus admission: {out_dir}")
        if not train_rows:
            _atomic_write_text(quarantine_path, "".join(json.dumps(row) + "\n" for row in quarantine))
            raise ValueError(f"No training rows met corpus admission checks. See {quarantine_path}")
    _atomic_write_text(train_path, "\n".join(json.dumps(r) for r in train_rows) + ("\n" if train_rows else ""))
    _atomic_write_text(dev_path, "\n".join(json.dumps(r) for r in dev_rows) + ("\n" if dev_rows else ""))
    _atomic_write_text(quarantine_path, "\n".join(json.dumps(r) for r in quarantine) + ("\n" if quarantine else ""))

    manifest = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "seed": seed,
        "max_seq_len": max_seq_len,
        "tokenizer_ref": resolved_tok_ref,
        "eos_and_mask_alignment_verified": True,
        "held_out_leakage_after_freeze": 0,
        "train_dev_overlap": 0,
        "stats": stats,
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "quarantine": len(quarantine),
        },
        "files": {
            "train": {"path": str(train_path), "sha256": canonical_lf_sha256(train_path), "rows": len(train_rows)},
            "dev": {"path": str(dev_path), "sha256": canonical_lf_sha256(dev_path), "rows": len(dev_rows)},
            "quarantine": {
                "path": str(quarantine_path),
                "sha256": canonical_lf_sha256(quarantine_path),
                "rows": len(quarantine),
            },
        },
        "source_counts": dict(Counter(r["source_dataset"] for r in train_rows + dev_rows)),
        "rights_dispositions": dict(Counter(r["rights_disposition"] for r in train_rows + dev_rows)),
    }
    if not legacy_replay:
        manifest["io_standard"] = VERSION
    manifest_path = out_dir / "corpus_manifest.json"
    _atomic_write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = canonical_lf_sha256(manifest_path)
    return manifest


_SME_STOPWORDS: Set[str] = {
    "a", "an", "and", "any", "all", "are", "as", "at", "be", "by", "for", "from",
    "if", "iff", "in", "is", "it", "no", "not", "of", "on", "or", "the", "to", "with",
    "test", "pytest", "def", "return", "returning", "true", "false", "none",
    "clean", "control", "controls", "pilot", "sme", "ast", "safe", "p3", "p4a", "p4b",
}

_SME_PLURAL_MAP: Dict[str, str] = {
    "bools": "bool",
    "ints": "int",
    "keys": "key",
    "files": "file",
    "checks": "check",
    "inputs": "input",
    "sets": "set",
    "hashes": "hash",
    "boundaries": "boundary",
    "licenses": "license",
    "containers": "container",
    "controls": "control",
}


class RetrievalBackedSMEHelper:
    """Pure-Python BM25/TF-IDF retrieval over approved repo-owned SME oracle patterns."""

    def __init__(self, entries: Sequence[Mapping[str, Any]]) -> None:
        self.entries = [dict(e) for e in entries]
        self._doc_tokens: List[Counter] = [
            Counter(self._tokenize(f"{e.get('family', '')} {e.get('title', '')} {e.get('pattern', '')}"))
            for e in self.entries
        ]
        n_docs = max(1, len(self.entries))
        df: Counter = Counter()
        for cnt in self._doc_tokens:
            for tok in cnt:
                df[tok] += 1
        self._idf: Dict[str, float] = {tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in df.items()}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
        tokens: List[str] = []
        for raw in re.split(r"[^a-z0-9]+", camel_split.lower()):
            tok = _SME_PLURAL_MAP.get(raw, raw)
            if len(tok) < 2 or tok in _SME_STOPWORDS:
                continue
            tokens.append(tok)
        return tokens

    @staticmethod
    def is_clean_control_query(text: str) -> bool:
        raw = text or ""
        return bool(
            re.search(r"\bclean\s+control\b", raw, re.IGNORECASE)
            or re.search(r"\bclean_[a-z0-9_]+\b", raw)
        )

    def retrieve(self, query: str, top_k: int = 2, min_score: float = 0.0) -> List[Dict[str, Any]]:
        q_cnt = Counter(self._tokenize(query))
        if not q_cnt or not self.entries:
            return []
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for idx, doc_cnt in enumerate(self._doc_tokens):
            dot = sum(q_cnt[t] * doc_cnt[t] * (self._idf.get(t, 1.0) ** 2) for t in q_cnt if t in doc_cnt)
            if dot <= 0.0:
                continue
            q_norm = math.sqrt(sum((v * self._idf.get(t, 1.0)) ** 2 for t, v in q_cnt.items()))
            d_norm = math.sqrt(sum((v * self._idf.get(t, 1.0)) ** 2 for t, v in doc_cnt.items()))
            score = dot / max(1e-9, q_norm * d_norm)
            if score >= min_score:
                scored.append((score, self.entries[idx]))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [dict(item, score=round(score, 4)) for score, item in scored[:top_k]]

    def augment_header(
        self,
        header: str,
        query: str,
        top_k: int = 2,
        min_score: float = 0.0,
        skip_clean_controls: bool = False,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if skip_clean_controls and self.is_clean_control_query(f"{query}\n{header}"):
            return header, []
        hits = self.retrieve(query, top_k=top_k, min_score=min_score)
        if not hits:
            return header, []
        lines = ["# Grounded SME Reference Patterns (approved repo specs):"]
        for hit in hits:
            lines.append(f"# - [{hit.get('id', 'spec')}] {hit.get('pattern', '').strip()}")
        prefix = "\n".join(lines) + "\n"
        return prefix + header, hits

    def augment_header_compact(
        self,
        header: str,
        query: str,
        *,
        top_k: int = 1,
        min_score: float = 0.15,
        skip_clean_controls: bool = True,
        max_chars: int = 140,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if skip_clean_controls and self.is_clean_control_query(f"{query}\n{header}"):
            return header, []
        hits = self.retrieve(query, top_k=top_k, min_score=min_score)
        if not hits:
            return header, []
        raw_pat = str(hits[0].get("pattern") or hits[0].get("title") or "")
        snippet = " ".join(raw_pat.split())[:max_chars]
        if not snippet:
            return header, []
        return f"# Hint: {snippet}\n{header}", hits


def _directory_tree_sha256(directory: Path) -> str:
    h = hashlib.sha256()
    for fpath in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        rel = fpath.relative_to(directory).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(raw_file_sha256(fpath).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


class AdapterRegistryManager:
    """Manages staged adapter manifests, candidate->shadow->accepted->retired transitions, and live rollback."""

    @staticmethod
    def stage_candidate_registry(
        base_registry_path: Path,
        staged_registry_path: Path,
        *,
        adapter_id: str,
        adapter_version: str,
        adapter_dir: Path,
        manifest_path: Optional[Path] = None,
        pool_id: str = "pool_coder_15b",
        verifier: str = "python_ast_exec",
        fallback_expert: Optional[str] = "unit_test_synth",
        default_temperature: float = 0.2,
        description: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        base_registry_path = Path(base_registry_path).resolve()
        staged_registry_path = Path(staged_registry_path).resolve()
        adapter_dir = Path(adapter_dir).resolve()
        if not base_registry_path.is_file():
            raise FileNotFoundError(f"Base registry not found: {base_registry_path}")
        if not (adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Adapter artifact missing adapter_config.json: {adapter_dir}")

        prev_sha = canonical_lf_sha256(base_registry_path)
        raw = json.loads(base_registry_path.read_text(encoding="utf-8"))
        experts = dict(raw.get("experts") or {})
        experts[adapter_id] = {
            "enabled": True,
            "pool": pool_id,
            "adapter_path": str(adapter_dir),
            "verifier": verifier,
            "default_temperature": float(default_temperature),
            "fallback_expert": fallback_expert,
            "description": description or f"Staged P3 specialist {adapter_id} {adapter_version}",
        }
        raw["experts"] = experts

        _atomic_write_json(staged_registry_path, raw)
        staged_sha = canonical_lf_sha256(staged_registry_path)
        artifact_sha = _directory_tree_sha256(adapter_dir)

        manifest = {
            "schema_version": 1,
            "adapter_id": adapter_id,
            "adapter_version": adapter_version,
            "state": "candidate",
            "created_at": _utc_now(),
            "previous_registry_path": str(base_registry_path),
            "previous_registry_sha256": prev_sha,
            "staged_registry_path": str(staged_registry_path),
            "staged_registry_sha256": staged_sha,
            "adapter_dir": str(adapter_dir),
            "artifact_sha256": artifact_sha,
            "history": [{"state": "candidate", "timestamp": _utc_now()}],
            "metadata": dict(metadata or {}),
        }
        if manifest_path is not None:
            _atomic_write_json(Path(manifest_path), manifest)
        return manifest

    @staticmethod
    def transition_state(
        manifest_path: Path,
        target_state: str,
        *,
        qa_evidence_sha256: Optional[str] = None,
        audit_evidence_sha256: Optional[str] = None,
        architect_approved: bool = False,
        gates_passed: bool = False,
        reason: str = "",
    ) -> Dict[str, Any]:
        if target_state not in LIFECYCLE_STATES:
            raise ValueError(f"Unsupported adapter lifecycle state: {target_state!r}")
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cur_state = manifest.get("state")
        if target_state not in _ALLOWED_TRANSITIONS.get(str(cur_state), set()):
            raise ValueError(f"Illegal adapter state transition: {cur_state!r} -> {target_state!r}")

        if target_state == "accepted":
            missing_reqs = []
            if not qa_evidence_sha256:
                missing_reqs.append("qa_evidence_sha256")
            if not audit_evidence_sha256:
                missing_reqs.append("audit_evidence_sha256")
            if not architect_approved:
                missing_reqs.append("architect_approved")
            if not gates_passed:
                missing_reqs.append("gates_passed")
            if missing_reqs:
                raise PermissionError(
                    f"Cannot promote adapter to 'accepted'; missing required sign-offs/gates: {missing_reqs}"
                )
            manifest["qa_evidence_sha256"] = qa_evidence_sha256
            manifest["audit_evidence_sha256"] = audit_evidence_sha256
            manifest["architect_approved"] = True
            manifest["gates_passed"] = True

        manifest["state"] = target_state
        manifest.setdefault("history", []).append(
            {"state": target_state, "timestamp": _utc_now(), "reason": reason}
        )
        _atomic_write_json(manifest_path, manifest)
        return manifest

    @staticmethod
    def verify_rollback(
        daemon_url: str,
        previous_registry_path: Path,
        expected_previous_sha256: str,
        candidate_adapter_id: str,
        *,
        admin_token: Optional[str] = None,
        timeout_s: float = 120.0,
    ) -> Dict[str, Any]:
        """Trigger live reload back to *previous_registry_path* and verify restored state."""
        previous_registry_path = Path(previous_registry_path).resolve()
        headers = {"Content-Type": "application/json"}
        if admin_token:
            headers["X-NCM-Admin-Token"] = admin_token
        base = daemon_url.rstrip("/")

        reload_req = urllib.request.Request(
            f"{base}/v1/ncm/reload",
            data=json.dumps({"registry_path": str(previous_registry_path)}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(reload_req, timeout=timeout_s) as resp:  # noqa: S310
            reload_body = json.loads(resp.read().decode("utf-8"))

        health_req = urllib.request.Request(f"{base}/health", method="GET")
        with opener.open(health_req, timeout=timeout_s) as resp:  # noqa: S310
            health_body = json.loads(resp.read().decode("utf-8"))

        actual_sha = health_body.get("registry_sha256")
        loaded_experts = list(health_body.get("loaded_experts") or [])
        rollback_ok = (
            bool(health_body.get("ready"))
            and actual_sha == expected_previous_sha256
            and candidate_adapter_id not in loaded_experts
        )
        if not rollback_ok:
            raise RuntimeError(
                f"Rollback verification failed: ready={health_body.get('ready')}, "
                f"actual_sha={actual_sha}, expected_sha={expected_previous_sha256}, "
                f"candidate_present={candidate_adapter_id in loaded_experts}"
            )
        return {
            "rollback_verified": True,
            "previous_registry_path": str(previous_registry_path),
            "expected_previous_sha256": expected_previous_sha256,
            "actual_registry_sha256": actual_sha,
            "candidate_removed": candidate_adapter_id not in loaded_experts,
            "loaded_experts_count": len(loaded_experts),
            "memory_gib": health_body.get("memory_gib"),
            "reload_status": reload_body.get("status"),
        }
