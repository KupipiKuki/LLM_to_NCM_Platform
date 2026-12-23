"""Lessons Learned Error-Infill: failure normalization, verified repair pairs, SQLite store, replay export, and augmented infill.

Follows the Extension #1 design gates in ``proposal_review.md``:
  - Uses the platform verifier (``verify_python_candidate`` -> ``VerificationResult``) on non-empty tests;
    original code MUST fail and repaired code MUST pass the same executed checks.
  - Enforces exact ``prefix_code`` / ``suffix_code`` preservation around scoped repair spans.
  - Groups repairs by ``(family_id, near_dup_group)`` BEFORE train/eval splitting; keeps held-out ``eval``
    families strictly excluded from runtime retrieval and staged replay exports.
  - Supports TTL expiry and pinned ``package_versions`` invalidation.
  - Uses explicit cursor/connection closing on Windows SQLite to prevent directory cleanup locks.
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from runtime.engine.verifiers import VerificationResult, verify_python_candidate
from runtime.telemetry.knowledge_db import NCMKnowledgeDB
from runtime.telemetry.repair_contract import lesson_contract, output_contract_conflict, request_contract


LESSONS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repair_lessons (
    lesson_id TEXT PRIMARY KEY,
    created_ts REAL NOT NULL,
    expires_ts REAL,
    domain TEXT NOT NULL,
    family_id TEXT NOT NULL,
    near_dup_group TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT 'unassigned',
    signature_key TEXT NOT NULL,
    signature_sha256 TEXT NOT NULL,
    error_type TEXT NOT NULL,
    normalized_error TEXT NOT NULL,
    prefix_code TEXT NOT NULL,
    broken_span TEXT NOT NULL,
    repaired_span TEXT NOT NULL,
    suffix_code TEXT NOT NULL,
    unit_tests_json TEXT NOT NULL,
    before_error TEXT NOT NULL,
    after_verified INTEGER NOT NULL,
    verifier_type TEXT NOT NULL,
    package_versions_json TEXT NOT NULL,
    source_frontier_id INTEGER,
    source_provenance_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS lesson_quarantine (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    domain TEXT NOT NULL,
    family_id TEXT NOT NULL,
    source_frontier_id INTEGER,
    reason TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""

_ERR_TYPE_RE = re.compile(
    r"\b(AssertionError|KeyError|TypeError|AttributeError|ValueError|ZeroDivisionError|"
    r"IndexError|NameError|SyntaxError|ModuleNotFoundError|ImportError|RecursionError|TimeoutError|RuntimeError)\b"
)

_LESSON_STOPWORDS: Set[str] = {
    "a", "an", "and", "any", "all", "are", "as", "at", "be", "by", "def", "else",
    "for", "from", "if", "in", "is", "it", "none", "not", "of", "on", "or",
    "pass", "return", "self", "the", "to", "true", "false", "with", "error", "failed",
    "bool", "data", "dict", "float", "input", "int", "item", "items", "list", "output",
    "result", "str", "val", "value",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fout:
        fout.write(text)
    os.replace(tmp, target)


def _lf_sha256(path: Path) -> str:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _tokenize_code(text: str) -> List[str]:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    out: List[str] = []
    for tok in re.split(r"[^a-z0-9]+", camel_split.lower()):
        if len(tok) < 2 or tok in _LESSON_STOPWORDS:
            continue
        out.append(tok)
    return out


def normalize_failure_signature(error_text: str, domain: str = "") -> Dict[str, str]:
    """Normalize runtime/verifier failure tracebacks into a deterministic signature."""
    raw = (error_text or "").strip()
    matches = _ERR_TYPE_RE.findall(raw)
    error_type = matches[-1] if matches else ("SyntaxError" if "syntax" in raw.lower() else "VerificationError")

    cleaned = raw
    cleaned = re.sub(r'File "[^"]+", line \d+', 'File "<file>", line <n>', cleaned)
    cleaned = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "<win_path>", cleaned)
    cleaned = re.sub(r"/(?:tmp|var|home|Users|mnt)/[^\s'\"]+", "<posix_path>", cleaned)
    cleaned = re.sub(r"\btmp[a-z0-9_]{4,}\b", "<tmpdir>", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"0x[0-9a-fA-F]+", "0x<addr>", cleaned)
    cleaned = re.sub(r"\bline \d+\b", "line <n>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    dom_part = (domain or "").strip().lower()
    tail = cleaned[:160]
    signature_key = f"{dom_part}::{error_type}::{tail}" if dom_part else f"{error_type}::{tail}"
    sig_sha = hashlib.sha256(signature_key.encode("utf-8")).hexdigest()
    return {
        "error_type": error_type,
        "normalized_error": cleaned,
        "signature_key": signature_key,
        "signature_sha256": sig_sha,
    }


def extract_scoped_repair_span(before_code: str, after_code: str) -> Optional[Dict[str, str]]:
    """Extract non-overlapping exact line-scoped ``(prefix_code, broken_span, repaired_span, suffix_code)``."""
    if not isinstance(before_code, str) or not isinstance(after_code, str):
        return None
    if not before_code.strip() or not after_code.strip() or before_code == after_code:
        return None

    b_lines = before_code.splitlines(keepends=True)
    a_lines = after_code.splitlines(keepends=True)
    min_len = min(len(b_lines), len(a_lines))

    prefix_n = 0
    while prefix_n < min_len and b_lines[prefix_n] == a_lines[prefix_n]:
        prefix_n += 1

    suffix_n = 0
    while (
        suffix_n < (min_len - prefix_n)
        and b_lines[len(b_lines) - 1 - suffix_n] == a_lines[len(a_lines) - 1 - suffix_n]
    ):
        suffix_n += 1

    prefix_code = "".join(b_lines[:prefix_n])
    suffix_code = "".join(b_lines[len(b_lines) - suffix_n :]) if suffix_n > 0 else ""
    broken_span = "".join(b_lines[prefix_n : len(b_lines) - suffix_n])
    repaired_span = "".join(a_lines[prefix_n : len(a_lines) - suffix_n])

    if broken_span == repaired_span:
        return None
    if prefix_code + broken_span + suffix_code != before_code:
        return None
    if prefix_code + repaired_span + suffix_code != after_code:
        return None

    return {
        "prefix_code": prefix_code,
        "broken_span": broken_span,
        "repaired_span": repaired_span,
        "suffix_code": suffix_code,
    }


@dataclass
class RepairPairVerification:
    verified: bool
    reason: str
    before_result: Optional[VerificationResult] = None
    after_result: Optional[VerificationResult] = None
    span: Optional[Dict[str, str]] = None
    failure_signature: Optional[Dict[str, str]] = None


def _run_platform_verifier(
    verifier_fn: Callable[..., VerificationResult],
    code: str,
    tests: List[str],
    timeout_sec: float,
) -> VerificationResult:
    if verifier_fn is verify_python_candidate:
        return verifier_fn(code, unit_tests=tests, timeout_sec=timeout_sec)
    try:
        return verifier_fn(code, unit_tests=tests, timeout_sec=timeout_sec)
    except TypeError:
        return verifier_fn(code, tests)


def verify_repair_pair(
    before_code: Optional[str],
    after_code: Optional[str],
    unit_tests: Optional[Sequence[str]],
    *,
    domain: str = "",
    verifier_fn: Optional[Callable[..., VerificationResult]] = None,
    timeout_sec: float = 2.0,
) -> RepairPairVerification:
    """Verify a before/after repair pair using the platform ``VerificationResult`` verifier."""
    if not isinstance(before_code, str) or not before_code.strip():
        return RepairPairVerification(verified=False, reason="missing_before_or_after_pair")
    if not isinstance(after_code, str) or not after_code.strip():
        return RepairPairVerification(verified=False, reason="missing_before_or_after_pair")

    if isinstance(unit_tests, str):
        clean_tests = [unit_tests.strip()] if unit_tests.strip() else []
    else:
        clean_tests = [str(t).strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
    if not clean_tests:
        return RepairPairVerification(verified=False, reason="empty_or_skipped_tests_forbidden")

    span = extract_scoped_repair_span(before_code, after_code)
    if span is None:
        return RepairPairVerification(verified=False, reason="no_op_repair_span")

    fn = verifier_fn or verify_python_candidate
    before_res = _run_platform_verifier(fn, before_code, clean_tests, timeout_sec)
    if before_res.ast_valid and before_res.tests_passed:
        return RepairPairVerification(
            verified=False,
            reason="before_code_did_not_fail",
            before_result=before_res,
            span=span,
        )

    after_res = _run_platform_verifier(fn, after_code, clean_tests, timeout_sec)
    if not (after_res.ast_valid and after_res.tests_passed):
        return RepairPairVerification(
            verified=False,
            reason="after_code_failed_verification",
            before_result=before_res,
            after_result=after_res,
            span=span,
        )

    sig = normalize_failure_signature(before_res.error or "AssertionError", domain=domain)
    return RepairPairVerification(
        verified=True,
        reason="verified",
        before_result=before_res,
        after_result=after_res,
        span=span,
        failure_signature=sig,
    )


def _compact_lesson_hint(repaired_span: str, broken_span: str, normalized_error: str, max_chars: int = 120) -> str:
    rep_lines = [" ".join(ln.strip().split()) for ln in (repaired_span or "").splitlines() if ln.strip()]
    if rep_lines:
        body = " ; ".join(rep_lines[:2])
        if len(body) <= max_chars:
            return body
        return body[: max_chars - 3].rstrip() + "..."
    return f"Fix {normalized_error[: max(24, max_chars - 4)]}"


class LessonsLearnedStore:
    """Persistent SQLite store for verified error-infill lessons, family splits, and replay exports."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(LESSONS_SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _quarantine(
        self,
        *,
        domain: str,
        family_id: str,
        source_frontier_id: Optional[int],
        reason: str,
        payload: Mapping[str, Any],
        now_ts: Optional[float] = None,
    ) -> None:
        ts = time.time() if now_ts is None else float(now_ts)
        with self._connect() as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    """
                    INSERT INTO lesson_quarantine (ts, domain, family_id, source_frontier_id, reason, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (ts, domain, family_id, source_frontier_id, reason, json.dumps(dict(payload))),
                )

    def record_verified_repair(
        self,
        *,
        domain: str,
        family_id: str,
        before_code: Optional[str],
        after_code: Optional[str],
        unit_tests: Optional[Sequence[str]],
        near_dup_group: Optional[str] = None,
        package_versions: Optional[Mapping[str, str]] = None,
        ttl_seconds: Optional[float] = None,
        created_ts: Optional[float] = None,
        source_frontier_id: Optional[int] = None,
        source_provenance: Optional[Mapping[str, Any]] = None,
        verifier_fn: Optional[Callable[..., VerificationResult]] = None,
        verifier_type: str = "python_ast_exec",
        lesson_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = time.time() if created_ts is None else float(created_ts)
        ver = verify_repair_pair(
            before_code,
            after_code,
            unit_tests,
            domain=domain,
            verifier_fn=verifier_fn,
        )
        if not ver.verified or ver.span is None or ver.failure_signature is None:
            self._quarantine(
                domain=domain,
                family_id=family_id,
                source_frontier_id=source_frontier_id,
                reason=ver.reason,
                payload={
                    "has_before": bool(before_code and str(before_code).strip()),
                    "has_after": bool(after_code and str(after_code).strip()),
                    "unit_test_count": len(list(unit_tests or [])) if not isinstance(unit_tests, str) else 1,
                    "before_error": ver.before_result.error if ver.before_result else None,
                    "after_error": ver.after_result.error if ver.after_result else None,
                },
                now_ts=ts,
            )
            return {"accepted": False, "reason": ver.reason}

        span = ver.span
        sig = ver.failure_signature
        clean_tests = (
            [unit_tests.strip()]
            if isinstance(unit_tests, str)
            else [str(t).strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
        )
        norm_before = re.sub(r"\s+", " ", (before_code or "").strip())
        norm_after = re.sub(r"\s+", " ", (after_code or "").strip())
        sig_sha = sig["signature_sha256"]
        dup_grp = near_dup_group or f"{family_id}::{hashlib.sha256((norm_before + '=>' + norm_after).encode('utf-8')).hexdigest()[:12]}"
        lid = lesson_id or f"lsn_{hashlib.sha256(f'{domain}|{family_id}|{sig_sha}|{norm_after}'.encode('utf-8')).hexdigest()[:16]}"
        expires_ts = (ts + float(ttl_seconds)) if ttl_seconds is not None else None
        pkg_map = {str(k): str(v) for k, v in sorted((package_versions or {}).items())}
        prov_map = dict(source_provenance or {})

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            with closing(conn.cursor()) as cur:
                existing = cur.execute(
                    "SELECT family_id, near_dup_group, split FROM repair_lessons WHERE lesson_id = ?",
                    (lid,),
                ).fetchone()
                if existing is not None and existing[:2] != (family_id, dup_grp):
                    raise ValueError("Cannot change the family or duplicate group of an existing lesson")
                split = existing[2] if existing is not None else "unassigned"
                cur.execute(
                    """
                    INSERT OR REPLACE INTO repair_lessons (
                        lesson_id, created_ts, expires_ts, domain, family_id, near_dup_group,
                        split, signature_key, signature_sha256, error_type, normalized_error,
                        prefix_code, broken_span, repaired_span, suffix_code, unit_tests_json,
                        before_error, after_verified, verifier_type, package_versions_json,
                        source_frontier_id, source_provenance_json, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 'active')
                    """,
                    (
                        lid,
                        ts,
                        expires_ts,
                        domain,
                        family_id,
                        dup_grp,
                        split,
                        sig["signature_key"],
                        sig["signature_sha256"],
                        sig["error_type"],
                        sig["normalized_error"],
                        span["prefix_code"],
                        span["broken_span"],
                        span["repaired_span"],
                        span["suffix_code"],
                        json.dumps(clean_tests),
                        str(ver.before_result.error if ver.before_result else ""),
                        verifier_type,
                        json.dumps(pkg_map),
                        source_frontier_id,
                        json.dumps(prov_map),
                    ),
                )

        return {
            "accepted": True,
            "lesson_id": lid,
            "family_id": family_id,
            "near_dup_group": dup_grp,
            "signature_key": sig["signature_key"],
            "signature_sha256": sig["signature_sha256"],
            "error_type": sig["error_type"],
        }

    def ingest_frontier_repair_pairs(
        self,
        knowledge_db: NCMKnowledgeDB,
        repair_candidates: Sequence[Mapping[str, Any]],
        *,
        verifier_fn: Optional[Callable[..., VerificationResult]] = None,
    ) -> Dict[str, Any]:
        """Ingest repair candidates paired with open frontier records; quarantine incomplete frontier rows."""
        with knowledge_db._connect() as kconn:
            with closing(kconn.execute(
                "SELECT id, domain, header, reason, source FROM frontier_questions WHERE resolved = 0 ORDER BY id ASC"
            )) as cur:
                open_rows = cur.fetchall()

        by_fid: Dict[int, Mapping[str, Any]] = {}
        by_hdr: Dict[Tuple[str, str], Mapping[str, Any]] = {}
        for cand in repair_candidates:
            fid = cand.get("frontier_id", cand.get("source_frontier_id"))
            if fid is not None:
                by_fid[int(fid)] = cand
            cdom = str(cand.get("domain", "")).strip()
            chdr = str(cand.get("header", "")).strip()
            if cdom and chdr:
                by_hdr[(cdom, chdr)] = cand

        accepted = 0
        quarantined = 0
        details: List[Dict[str, Any]] = []

        for fid, fdom, fhdr, freason, fsource in open_rows:
            cand = by_fid.get(int(fid)) or by_hdr.get((str(fdom).strip(), str(fhdr).strip()))
            if cand is None or not str(cand.get("before_code") or "").strip() or not str(cand.get("after_code") or "").strip():
                fam = str(cand.get("family_id") or f"frontier_{fid}") if cand else f"frontier_{fid}"
                self._quarantine(
                    domain=str(fdom),
                    family_id=fam,
                    source_frontier_id=int(fid),
                    reason="frontier_missing_before_after_pair",
                    payload={"frontier_id": int(fid), "source": str(fsource), "frontier_reason": str(freason)},
                )
                quarantined += 1
                details.append({"frontier_id": int(fid), "accepted": False, "reason": "frontier_missing_before_after_pair"})
                continue

            rec_res = self.record_verified_repair(
                domain=str(cand.get("domain") or fdom),
                family_id=str(cand.get("family_id") or f"frontier_{fid}"),
                before_code=cand.get("before_code"),
                after_code=cand.get("after_code"),
                unit_tests=cand.get("unit_tests"),
                near_dup_group=cand.get("near_dup_group"),
                package_versions=cand.get("package_versions"),
                ttl_seconds=cand.get("ttl_seconds"),
                created_ts=cand.get("created_ts"),
                source_frontier_id=int(fid),
                source_provenance={"frontier_id": int(fid), "frontier_source": str(fsource)},
                verifier_fn=verifier_fn,
            )
            if rec_res["accepted"]:
                accepted += 1
            else:
                quarantined += 1
            details.append({"frontier_id": int(fid), **rec_res})

        return {
            "frontier_scanned": len(open_rows),
            "accepted": accepted,
            "quarantined": quarantined,
            "details": details,
        }

    def freeze_family_splits(
        self,
        *,
        eval_families: Optional[Iterable[str]] = None,
        eval_ratio: float = 0.25,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Group verified lessons by connected ``(family_id, near_dup_group)`` components and preserve previously frozen assignments."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            with closing(conn.execute(
                "SELECT lesson_id, family_id, near_dup_group, split FROM repair_lessons WHERE after_verified = 1 AND (status = 'active' OR split != 'unassigned') ORDER BY lesson_id ASC"
            )) as cur:
                rows = cur.fetchall()

            if not rows:
                return {"train_count": 0, "eval_count": 0, "train_families": [], "eval_families": [], "component_count": 0}

            # Union-Find over family_id nodes linked via shared near_dup_group so siblings never cross splits
            parent: Dict[str, str] = {}

            def _find(x: str) -> str:
                parent.setdefault(x, x)
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: str, b: str) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            by_dup: Dict[str, List[str]] = {}
            for _, fam, dup, _ in rows:
                _find(fam)
                by_dup.setdefault(dup, []).append(fam)
            for fams in by_dup.values():
                for fam in fams[1:]:
                    _union(fams[0], fam)

            comp_to_lessons: Dict[str, List[Tuple[str, str]]] = {}
            frozen_splits: Dict[str, Set[str]] = {}
            for lid, fam, _, split in rows:
                comp = _find(fam)
                comp_to_lessons.setdefault(comp, []).append((lid, fam))
                if split != "unassigned":
                    frozen_splits.setdefault(comp, set()).add(split)

            if any(len(splits) > 1 for splits in frozen_splits.values()):
                raise ValueError("A duplicate group joins previously frozen train and eval families")

            explicit_eval = {str(f) for f in eval_families} if eval_families is not None else None
            eval_comps = {comp for comp, splits in frozen_splits.items() if splits == {"eval"}}
            unassigned = set(comp_to_lessons) - set(frozen_splits)
            if explicit_eval is not None:
                for comp in unassigned:
                    if any(fam in explicit_eval for _, fam in comp_to_lessons[comp]):
                        eval_comps.add(comp)
            else:
                comps = sorted(unassigned)
                rng = random.Random(seed)
                rng.shuffle(comps)
                total = len(comp_to_lessons)
                target = max(1, round(total * eval_ratio)) if total >= 2 else 0
                eval_comps.update(comps[:max(0, target - len(eval_comps))])

            train_ids: List[str] = []
            eval_ids: List[str] = []
            train_fams: Set[str] = set()
            eval_fams: Set[str] = set()
            for comp, items in comp_to_lessons.items():
                is_eval = comp in eval_comps
                for lid, fam in items:
                    if is_eval:
                        eval_ids.append(lid)
                        eval_fams.add(fam)
                    else:
                        train_ids.append(lid)
                        train_fams.add(fam)

            assert not (train_fams & eval_fams), "Family split leak detected across train and eval splits"

            with closing(conn.cursor()) as cur:
                for lid in train_ids:
                    cur.execute("UPDATE repair_lessons SET split = 'train' WHERE lesson_id = ?", (lid,))
                for lid in eval_ids:
                    cur.execute("UPDATE repair_lessons SET split = 'eval' WHERE lesson_id = ?", (lid,))

        return {
            "train_count": len(train_ids),
            "eval_count": len(eval_ids),
            "train_families": sorted(train_fams),
            "eval_families": sorted(eval_fams),
            "component_count": len(comp_to_lessons),
            "held_out_family_overlap": 0,
        }

    @staticmethod
    def is_lesson_active(
        lesson: Mapping[str, Any],
        *,
        active_packages: Optional[Mapping[str, str]] = None,
        now_ts: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if str(lesson.get("status", "active")) != "active" or not int(lesson.get("after_verified", 0)):
            return False, "inactive_or_unverified"
        now = time.time() if now_ts is None else float(now_ts)
        exp = lesson.get("expires_ts")
        if exp is not None and now >= float(exp):
            return False, "expired_ttl"
        pkg_raw = lesson.get("package_versions")
        if pkg_raw is None and isinstance(lesson.get("package_versions_json"), str):
            pkg_raw = json.loads(lesson["package_versions_json"])
        if active_packages is not None and isinstance(pkg_raw, Mapping):
            for pkg, pinned_ver in pkg_raw.items():
                cur_ver = active_packages.get(str(pkg))
                if cur_ver is None or str(cur_ver) != str(pinned_ver):
                    return False, f"package_version_mismatch:{pkg}"
        return True, "active"

    def _row_to_dict(self, row: Tuple[Any, ...]) -> Dict[str, Any]:
        return {
            "lesson_id": row[0],
            "created_ts": row[1],
            "expires_ts": row[2],
            "domain": row[3],
            "family_id": row[4],
            "near_dup_group": row[5],
            "split": row[6],
            "signature_key": row[7],
            "signature_sha256": row[8],
            "error_type": row[9],
            "normalized_error": row[10],
            "prefix_code": row[11],
            "broken_span": row[12],
            "repaired_span": row[13],
            "suffix_code": row[14],
            "unit_tests": json.loads(row[15]),
            "before_error": row[16],
            "after_verified": bool(row[17]),
            "verifier_type": row[18],
            "package_versions": json.loads(row[19]),
            "source_frontier_id": row[20],
            "source_provenance": json.loads(row[21]),
            "status": row[22],
        }

    def list_lessons(self, *, split: Optional[str] = None) -> List[Dict[str, Any]]:
        query = (
            "SELECT lesson_id, created_ts, expires_ts, domain, family_id, near_dup_group, "
            "split, signature_key, signature_sha256, error_type, normalized_error, "
            "prefix_code, broken_span, repaired_span, suffix_code, unit_tests_json, "
            "before_error, after_verified, verifier_type, package_versions_json, "
            "source_frontier_id, source_provenance_json, status FROM repair_lessons"
        )
        params: Tuple[Any, ...] = ()
        if split is not None:
            query += " WHERE split = ?"
            params = (split,)
        query += " ORDER BY lesson_id ASC"
        with self._connect() as conn:
            with closing(conn.execute(query, params)) as cur:
                rows = cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_quarantined(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            with closing(conn.execute(
                "SELECT id, ts, domain, family_id, source_frontier_id, reason, payload_json FROM lesson_quarantine ORDER BY id ASC"
            )) as cur:
                rows = cur.fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "domain": r[2],
                "family_id": r[3],
                "source_frontier_id": r[4],
                "reason": r[5],
                "payload": json.loads(r[6]),
            }
            for r in rows
        ]

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            with closing(conn.execute("SELECT split, COUNT(*) FROM repair_lessons WHERE status = 'active' GROUP BY split")) as cur:
                split_counts = {str(r[0]): int(r[1]) for r in cur.fetchall()}
            with closing(conn.execute("SELECT COUNT(*) FROM lesson_quarantine")) as cur:
                q_count = int(cur.fetchone()[0])
        return {"split_counts": split_counts, "quarantine_count": q_count}

    def retrieve_lessons(
        self,
        error_text: str,
        prefix_code: str,
        suffix_code: str,
        *,
        domain: Optional[str] = None,
        unit_tests: Sequence[str] = (),
        active_packages: Optional[Mapping[str, str]] = None,
        excluded_families: Optional[Iterable[str]] = None,
        required_provenance: Optional[Mapping[str, Any]] = None,
        now_ts: Optional[float] = None,
        top_k: int = 2,
        min_score: float = 0.15,
    ) -> List[Dict[str, Any]]:
        """Retrieve active train lessons with related context and compatible known contracts."""
        with self._connect() as conn:
            with closing(conn.execute(
                "SELECT lesson_id, created_ts, expires_ts, domain, family_id, near_dup_group, "
                "split, signature_key, signature_sha256, error_type, normalized_error, "
                "prefix_code, broken_span, repaired_span, suffix_code, unit_tests_json, "
                "before_error, after_verified, verifier_type, package_versions_json, "
                "source_frontier_id, source_provenance_json, status "
                "FROM repair_lessons WHERE status = 'active' AND after_verified = 1 AND split = 'train' ORDER BY lesson_id ASC"
            )) as cur:
                rows = [self._row_to_dict(r) for r in cur.fetchall()]

        excl = {str(f) for f in (excluded_families or [])}
        eligible: List[Dict[str, Any]] = []
        for row in rows:
            if row["family_id"] in excl or (domain is not None and row["domain"] != domain):
                continue
            if required_provenance and any(
                row["source_provenance"].get(key) != value for key, value in required_provenance.items()
            ):
                continue
            ok, _ = self.is_lesson_active(row, active_packages=active_packages, now_ts=now_ts)
            if ok:
                eligible.append(row)

        if not eligible:
            return []

        q_tokens = Counter(_tokenize_code(f"{prefix_code} {suffix_code}"))
        if not q_tokens:
            return []

        # A shared verifier symptom can break ties, but cannot qualify a lesson.
        # Rank the contexts surrounding the gap without using the solution as a search term.
        doc_tokens = [
            Counter(_tokenize_code(f"{item['prefix_code']} {item['suffix_code']}"))
            for item in eligible
        ]
        df: Counter = Counter(token for counts in doc_tokens for token in counts)
        idf = {token: math.log((len(eligible) + 1.0) / (freq + 1.0)) + 1.0 for token, freq in df.items()}
        q_weights = {token: count * idf.get(token, 1.0) for token, count in q_tokens.items()}
        q_norm = math.sqrt(sum(weight * weight for weight in q_weights.values()))
        q_sig = normalize_failure_signature(error_text, domain=domain or "")
        contract = request_contract(prefix_code, unit_tests)

        scored: List[Tuple[float, bool, bool, Dict[str, Any]]] = []
        for item, counts in zip(eligible, doc_tokens):
            shared = [token for token in q_weights if token in counts]
            if not shared:
                continue
            doc_weights = {token: count * idf[token] for token, count in counts.items()}
            doc_norm = math.sqrt(sum(weight * weight for weight in doc_weights.values()))
            similarity = sum(q_weights[token] * doc_weights[token] for token in shared) / (q_norm * doc_norm)
            if similarity < min_score:
                continue
            if contract.returns or contract.errors is not None or contract.fallback is not None:
                source_contract = lesson_contract(
                    item["prefix_code"], item["repaired_span"], item["suffix_code"], item["unit_tests"],
                )
                if not contract.permits_lesson(source_contract):
                    continue
            enriched = dict(
                item,
                score=round(similarity, 4),
                lesson_hint=_compact_lesson_hint(item["repaired_span"], item["broken_span"], item["normalized_error"]),
            )
            scored.append((similarity, item["signature_key"] == q_sig["signature_key"],
                           item["error_type"] == q_sig["error_type"], enriched))

        scored.sort(key=lambda match: match[:3], reverse=True)
        return [item for _, _, _, item in scored[:top_k]]

    def export_staged_replay(
        self,
        out_dir: Path,
        *,
        candidate_version: str = "ext1-lessons-v1",
        active_packages: Optional[Mapping[str, str]] = None,
        excluded_families: Optional[Iterable[str]] = None,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Export active, non-expired, compatible ``train``-only lessons into a staged replay bundle."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        excl = {str(f) for f in (excluded_families or [])}
        all_rows = self.list_lessons()

        eval_families: Set[str] = {r["family_id"] for r in all_rows if r["split"] == "eval"}
        eval_duplicate_groups = {r["near_dup_group"] for r in all_rows if r["split"] == "eval"}
        exported_rows: List[Dict[str, Any]] = []
        skipped_eval = 0
        skipped_expired = 0
        skipped_excluded = 0

        for row in all_rows:
            if row["split"] != "train":
                skipped_eval += 1
                continue
            if (
                row["family_id"] in excl | eval_families
                or row["near_dup_group"] in eval_duplicate_groups
            ):
                skipped_excluded += 1
                continue
            ok, _ = self.is_lesson_active(row, active_packages=active_packages, now_ts=now_ts)
            if not ok:
                skipped_expired += 1
                continue
            exported_rows.append(
                {
                    "lesson_id": row["lesson_id"],
                    "domain": row["domain"],
                    "family_id": row["family_id"],
                    "near_dup_group": row["near_dup_group"],
                    "split": row["split"],
                    "signature_key": row["signature_key"],
                    "error_type": row["error_type"],
                    "prefix_code": row["prefix_code"],
                    "repaired_span": row["repaired_span"],
                    "suffix_code": row["suffix_code"],
                    "full_code": row["prefix_code"] + row["repaired_span"] + row["suffix_code"],
                    "unit_tests": row["unit_tests"],
                    "verifier_type": row["verifier_type"],
                    "package_versions": row["package_versions"],
                    "source_frontier_id": row["source_frontier_id"],
                    "source_provenance": row["source_provenance"],
                    "candidate_version": candidate_version,
                }
            )

        exported_fams = {r["family_id"] for r in exported_rows}
        held_out_leakage = len(exported_fams & (eval_families | excl))
        assert held_out_leakage == 0, "Held-out family leaked into replay export"

        jsonl_path = out_path / "replay_lessons.jsonl"
        jsonl_text = "\n".join(json.dumps(r) for r in exported_rows) + ("\n" if exported_rows else "")
        _atomic_write_text(jsonl_path, jsonl_text)

        manifest = {
            "schema_version": 1,
            "created_at": _utc_now(),
            "candidate_version": candidate_version,
            "staged_only": True,
            "auto_retrain_enabled": False,
            "auto_reload_enabled": False,
            "exported_count": len(exported_rows),
            "skipped_eval_count": skipped_eval,
            "skipped_expired_count": skipped_expired,
            "skipped_excluded_family_count": skipped_excluded,
            "held_out_leakage_count": held_out_leakage,
            "replay_file": str(jsonl_path.name),
            "replay_lf_sha256": _lf_sha256(jsonl_path),
        }
        manifest_path = out_path / "replay_manifest.json"
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
        return {**manifest, "replay_path": str(jsonl_path), "manifest_path": str(manifest_path)}


def format_infill_lesson_hint(lesson, prefix_code, unit_tests):
    constraint = request_contract(prefix_code, unit_tests).hint_constraint()
    contract_note = f" | Expected contract: {constraint}." if constraint else ""
    return f"# Lesson ({lesson['error_type']}): {lesson['lesson_hint']}{contract_note}\n"


class LessonAugmentedInfillRunner:
    """Runs paired baseline vs lesson-augmented infill comparisons with strict prefix/suffix preservation."""

    def __init__(
        self,
        store: LessonsLearnedStore,
        infill_fn: Callable[[str, str, str, List[str]], Mapping[str, Any]],
        verifier_fn: Optional[Callable[..., VerificationResult]] = None,
    ) -> None:
        self.store = store
        self.infill_fn = infill_fn
        self.verifier_fn = verifier_fn or verify_python_candidate

    @staticmethod
    def _reconstruct_exact(raw_code: str, hint_line: str, prefix_code: str, suffix_code: str) -> Tuple[str, bool]:
        text = str(raw_code or "")
        if hint_line and text.startswith(hint_line):
            text = text[len(hint_line) :]
        preserved = text.startswith(prefix_code) and text.endswith(suffix_code) and len(text) >= len(prefix_code) + len(suffix_code)
        return text, preserved

    def run_baseline(self, case: Mapping[str, Any]) -> Dict[str, Any]:
        expert = str(case.get("expert", "core"))
        prefix = str(case["prefix_code"])
        suffix = str(case["suffix_code"])
        tests = list(case["unit_tests"])
        t0 = time.perf_counter()
        resp = self.infill_fn(expert, prefix, suffix, tests)
        latency_ms = float(resp.get("latency_ms") or round((time.perf_counter() - t0) * 1000.0, 2))
        code, preserved = self._reconstruct_exact(str(resp.get("code") or ""), "", prefix, suffix)
        if not preserved:
            return {
                "passed": False,
                "ast_valid": False,
                "prefix_suffix_preserved": False,
                "used_fallback": False,
                "latency_ms": latency_ms,
                "error": "prefix_or_suffix_preservation_failed",
                "code": code,
            }
        vr = _run_platform_verifier(self.verifier_fn, code, tests, timeout_sec=2.0)
        return {
            "passed": bool(vr.ast_valid and vr.tests_passed),
            "ast_valid": bool(vr.ast_valid),
            "prefix_suffix_preserved": True,
            "used_fallback": False,
            "latency_ms": latency_ms,
            "error": vr.error,
            "code": code,
        }

    def run_augmented(
        self,
        case: Mapping[str, Any],
        *,
        active_packages: Optional[Mapping[str, str]] = None,
        excluded_families: Optional[Iterable[str]] = None,
        now_ts: Optional[float] = None,
        allow_fallback: bool = True,
    ) -> Dict[str, Any]:
        expert = str(case.get("expert", "core"))
        prefix = str(case["prefix_code"])
        suffix = str(case["suffix_code"])
        tests = list(case["unit_tests"])
        before_err = str(case.get("before_error") or "")
        excl = set(str(f) for f in (excluded_families or []))

        hits = self.store.retrieve_lessons(
            before_err,
            prefix,
            suffix,
            domain=expert,
            unit_tests=tests,
            active_packages=active_packages,
            excluded_families=excl,
            now_ts=now_ts,
            top_k=1,
            min_score=0.15,
        )
        if not hits:
            base = self.run_baseline(case)
            return {**base, "lessons_used": [], "hint_applied": False}

        top_hit = hits[0]
        expected = request_contract(prefix, tests)
        hint_line = format_infill_lesson_hint(top_hit, prefix, tests)
        t0 = time.perf_counter()
        resp = self.infill_fn(expert, hint_line + prefix, suffix, tests)
        aug_ms = float(resp.get("latency_ms") or round((time.perf_counter() - t0) * 1000.0, 2))
        code, preserved = self._reconstruct_exact(str(resp.get("code") or ""), hint_line, prefix, suffix)
        conflict = output_contract_conflict(code, prefix, expected) if preserved else None
        if conflict:
            aug_ok, aug_ast, aug_err = False, True, conflict
        elif preserved:
            vr = _run_platform_verifier(self.verifier_fn, code, tests, timeout_sec=2.0)
            aug_ok = bool(vr.ast_valid and vr.tests_passed)
            aug_err = vr.error
            aug_ast = bool(vr.ast_valid)
        else:
            aug_ok = False
            aug_ast = False
            aug_err = "prefix_or_suffix_preservation_failed"

        if aug_ok or not allow_fallback:
            return {
                "passed": aug_ok,
                "ast_valid": aug_ast,
                "prefix_suffix_preserved": preserved,
                "used_fallback": False,
                "latency_ms": aug_ms,
                "error": aug_err,
                "code": code,
                "lessons_used": [top_hit["lesson_id"]],
                "hint_applied": True,
            }

        fb = self.run_baseline(case)
        return {
            "passed": fb["passed"],
            "ast_valid": fb["ast_valid"],
            "prefix_suffix_preserved": fb["prefix_suffix_preserved"],
            "used_fallback": True,
            "latency_ms": round(aug_ms + fb["latency_ms"], 2),
            "error": fb["error"],
            "code": fb["code"],
            "lessons_used": [top_hit["lesson_id"]],
            "hint_applied": True,
        }
