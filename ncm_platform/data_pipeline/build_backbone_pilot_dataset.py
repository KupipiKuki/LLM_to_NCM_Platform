"""Build verified, leak-free train/val/public_eval splits for the specialist-backbone pilot.

Covers `regex_parsing` and `data` specialists:
1. Executes the production Python AST/sandbox verifier on every candidate source record
   before reusing it.
2. Deduplicates by normalized code SHA-256 and splits strictly by function-name / contract
   family so no function name overlaps across train, val, public_eval, or frozen hidden tests.
3. Records full source lineage, provenance profile, verifier outcomes, and SHA-256 hashes
   in `manifest.json` outside Git.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure ncm_platform is importable
_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.verifiers import check_python_ast_safety, verify_python_candidate


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_fn_names(code: str) -> Set[str]:
    names: Set[str] = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
    except SyntaxError:
        for m in re.finditer(r"def\s+([A-Za-z_]\w*)\s*\(", code):
            names.add(m.group(1))
    return names


def primary_fn_name(header: str) -> str:
    m = re.search(r"(?:^|\n)\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", header)
    return m.group(1) if m else "unknown"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256_bytes(text.encode("utf-8"))


def normalize_record(
    rec: Dict[str, Any],
    domain: str,
    source_file: str,
    source_sha256: str,
    provenance_profile: str,
) -> Optional[Dict[str, Any]]:
    hdr = str(rec.get("header") or "").rstrip()
    full = str(rec.get("full_code") or rec.get("reference_code") or "").rstrip()
    if not hdr or not full or "def " not in hdr:
        return None
    if not full.startswith(hdr):
        return None
    body = full[len(hdr) :].strip()
    if not body or len(full) > 2400:
        return None
    if domain == "regex_parsing":
        if "re." not in full:
            return None
        if "import re" not in hdr:
            hdr = f"import re\n\n{hdr}"
            full = f"import re\n\n{full}"
    tests = rec.get("unit_tests") or []
    if isinstance(tests, str):
        tests = [tests]
    tests = [str(t).strip() for t in tests if str(t).strip()]
    return {
        "id": str(rec.get("id") or ""),
        "domain": domain,
        "contract_family": primary_fn_name(hdr),
        "header": hdr,
        "full_code": full,
        "unit_tests": tests,
        "source_lineage": {
            "source_file": source_file,
            "source_sha256": source_sha256,
            "original_source": rec.get("source", "ncm_internal_corpus"),
            "provenance_profile": provenance_profile,
        },
    }


def curate_domain(
    domain: str,
    source_specs: List[Tuple[Path, str]],
    forbidden_fns: Set[str],
    max_verified: int,
    val_ratio: float,
    seed: int,
    verify_exec: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    seen_code_sha: Set[str] = set()
    family_buckets: Dict[str, List[Dict[str, Any]]] = {}
    stats: Dict[str, Any] = {
        "domain": domain,
        "sources": [],
        "raw_total": 0,
        "dropped_format": 0,
        "dropped_duplicate": 0,
        "dropped_forbidden_overlap": 0,
        "dropped_ast_unsafe": 0,
        "dropped_verifier_fail": 0,
        "kept_verified": 0,
    }

    for src_path, profile in source_specs:
        if not src_path.exists():
            continue
        src_sha = sha256_file(src_path)
        raw_rows = load_jsonl(src_path)
        stats["sources"].append({
            "path": str(src_path),
            "sha256": src_sha,
            "rows": len(raw_rows),
            "provenance_profile": profile,
        })
        rng = random.Random(seed)
        indices = list(range(len(raw_rows)))
        rng.shuffle(indices)

        for idx in indices:
            if stats["kept_verified"] >= max_verified:
                break
            stats["raw_total"] += 1
            norm = normalize_record(raw_rows[idx], domain, src_path.name, src_sha, profile)
            if norm is None:
                stats["dropped_format"] += 1
                continue
            code_sha = sha256_bytes(norm["full_code"].encode("utf-8"))
            if code_sha in seen_code_sha:
                stats["dropped_duplicate"] += 1
                continue
            fns = extract_fn_names(norm["full_code"])
            if not fns or (fns & forbidden_fns):
                stats["dropped_forbidden_overlap"] += 1
                continue
            ast_ok, ast_err = check_python_ast_safety(norm["full_code"])
            if not ast_ok:
                stats["dropped_ast_unsafe"] += 1
                continue
            if verify_exec and norm["unit_tests"]:
                vres = verify_python_candidate(norm["full_code"], norm["unit_tests"], timeout_sec=5.0)
                if not (vres.ast_valid and vres.tests_passed):
                    stats["dropped_verifier_fail"] += 1
                    continue
                norm["verifier_outcome"] = {"ast_valid": True, "tests_passed": True, "n_tests": len(norm["unit_tests"])}
            else:
                norm["verifier_outcome"] = {"ast_valid": True, "tests_passed": None, "n_tests": 0}

            seen_code_sha.add(code_sha)
            norm["code_sha256"] = code_sha
            if not norm["id"]:
                norm["id"] = f"{domain.upper()}-TRAIN-{stats['kept_verified'] + 1:04d}"
            fam = norm["contract_family"]
            family_buckets.setdefault(fam, []).append(norm)
            stats["kept_verified"] += 1

    # Group records by connected components of ALL defined function names (including helpers)
    all_kept = [r for bucket in family_buckets.values() for r in bucket]
    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for r in all_kept:
        fns = sorted(extract_fn_names(r["full_code"]))
        for fn in fns:
            parent.setdefault(fn, fn)
        for fn in fns[1:]:
            _union(fns[0], fn)

    comp_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_kept:
        fns = sorted(extract_fn_names(r["full_code"]))
        comp_id = _find(fns[0])
        comp_buckets.setdefault(comp_id, []).append(r)

    families = sorted(comp_buckets.keys())
    rng = random.Random(seed)
    rng.shuffle(families)
    n_val_fam = max(1, int(round(len(families) * val_ratio)))
    val_fams = set(families[:n_val_fam])

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for fam in families:
        if fam in val_fams:
            val_rows.extend(comp_buckets[fam])
        else:
            train_rows.extend(comp_buckets[fam])

    train_fns = {fn for r in train_rows for fn in extract_fn_names(r["full_code"])}
    val_fns = {fn for r in val_rows for fn in extract_fn_names(r["full_code"])}
    assert not (train_fns & val_fns), f"Train/val fn overlap in {domain}: {train_fns & val_fns}"
    assert not (train_fns & forbidden_fns), f"Train/forbidden fn overlap in {domain}"
    assert not (val_fns & forbidden_fns), f"Val/forbidden fn overlap in {domain}"

    stats["unique_families"] = len(families)
    stats["train_rows"] = len(train_rows)
    stats["val_rows"] = len(val_rows)
    stats["train_families"] = len(families) - len(val_fams)
    stats["val_families"] = len(val_fams)
    stats["overlap_checks"] = {
        "train_val_fn_overlap": len(train_fns & val_fns),
        "train_eval_hidden_fn_overlap": len(train_fns & forbidden_fns),
        "val_eval_hidden_fn_overlap": len(val_fns & forbidden_fns),
    }
    return train_rows, val_rows, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build verified pilot datasets for regex_parsing and data.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing train_v5/ and train_v7/")
    parser.add_argument("--benchmarks-dir", type=Path, required=True, help="Directory with public eval jsonl files")
    parser.add_argument("--hidden-frozen", type=Path, required=True, help="Frozen hidden JSON file from GLM 5.3 Flash")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory outside Git")
    parser.add_argument("--max-per-domain", type=int, default=400)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load public eval cases
    pub_rx = [r for r in load_jsonl(args.benchmarks_dir / "eval_v32_wave2_70.jsonl") if r.get("domain") == "regex_parsing"]
    pub_data = [r for r in load_jsonl(args.benchmarks_dir / "eval_specialists_v25.jsonl") if r.get("domain") == "data"]

    # Load frozen hidden cases
    hidden_raw = json.loads(args.hidden_frozen.read_text(encoding="utf-8"))
    hidden_cases = hidden_raw["cases"] if isinstance(hidden_raw, dict) and "cases" in hidden_raw else hidden_raw
    hid_rx = [c for c in hidden_cases if c.get("domain") == "regex_parsing"]
    hid_data = [c for c in hidden_cases if c.get("domain") == "data"]

    # Collect all forbidden function names from public eval + frozen hidden
    forbidden_rx: Set[str] = set()
    for c in pub_rx + hid_rx:
        forbidden_rx |= extract_fn_names(str(c.get("header", "")))
        if c.get("reference_code"):
            forbidden_rx |= extract_fn_names(str(c["reference_code"]))
        for t in (c.get("unit_tests") or []) + (c.get("public_unit_tests") or []) + (c.get("hidden_unit_tests") or []):
            forbidden_rx |= extract_fn_names(str(t))

    forbidden_data: Set[str] = set()
    for c in pub_data + hid_data:
        forbidden_data |= extract_fn_names(str(c.get("header", "")))
        if c.get("reference_code"):
            forbidden_data |= extract_fn_names(str(c["reference_code"]))
        for t in (c.get("unit_tests") or []) + (c.get("public_unit_tests") or []) + (c.get("hidden_unit_tests") or []):
            forbidden_data |= extract_fn_names(str(t))

    # Curate & verify both domains
    rx_train, rx_val, rx_stats = curate_domain(
        domain="regex_parsing",
        source_specs=[
            (args.data_root / "train_v7" / "v32_regex_parsing.jsonl", "internal_verified_v7"),
            (args.data_root / "train_v5" / "pool_a_string_regex_parser.jsonl", "internal_verified_v5"),
        ],
        forbidden_fns=forbidden_rx,
        max_verified=args.max_per_domain,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    data_train, data_val, data_stats = curate_domain(
        domain="data",
        source_specs=[
            (args.data_root / "train_v5" / "pool_a_data_v24.jsonl", "internal_verified_v5_v24"),
            (args.data_root / "train_v5" / "pool_a_data.jsonl", "internal_verified_v5"),
        ],
        forbidden_fns=forbidden_data,
        max_verified=args.max_per_domain,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "regex_parsing_train": {
            "path": str(out_dir / "regex_parsing_train.jsonl"),
            "rows": len(rx_train),
            "sha256": write_jsonl(out_dir / "regex_parsing_train.jsonl", rx_train),
        },
        "regex_parsing_val": {
            "path": str(out_dir / "regex_parsing_val.jsonl"),
            "rows": len(rx_val),
            "sha256": write_jsonl(out_dir / "regex_parsing_val.jsonl", rx_val),
        },
        "data_train": {
            "path": str(out_dir / "data_train.jsonl"),
            "rows": len(data_train),
            "sha256": write_jsonl(out_dir / "data_train.jsonl", data_train),
        },
        "data_val": {
            "path": str(out_dir / "data_val.jsonl"),
            "rows": len(data_val),
            "sha256": write_jsonl(out_dir / "data_val.jsonl", data_val),
        },
        "public_eval_regex_parsing": {
            "path": str(out_dir / "public_eval_regex_parsing.jsonl"),
            "rows": len(pub_rx),
            "sha256": write_jsonl(out_dir / "public_eval_regex_parsing.jsonl", pub_rx),
        },
        "public_eval_data": {
            "path": str(out_dir / "public_eval_data.jsonl"),
            "rows": len(pub_data),
            "sha256": write_jsonl(out_dir / "public_eval_data.jsonl", pub_data),
        },
        "hidden_frozen": {
            "path": str(args.hidden_frozen),
            "rows": len(hidden_cases),
            "regex_parsing_rows": len(hid_rx),
            "data_rows": len(hid_data),
            "sha256": sha256_file(args.hidden_frozen),
        },
    }

    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "max_per_domain": args.max_per_domain,
        "val_ratio": args.val_ratio,
        "forbidden_fn_counts": {
            "regex_parsing": len(forbidden_rx),
            "data": len(forbidden_data),
        },
        "domain_stats": {
            "regex_parsing": rx_stats,
            "data": data_stats,
        },
        "artifacts": artifacts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
