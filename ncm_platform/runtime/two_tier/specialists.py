"""Two-Tier On-Demand Specialists: Versioned Pinned-Doc Retrieval, Demand/Quality Watcher, and Staged Promotion.

Implements Extension #2 from ``proposal_review.md``:
  - Tier 1 starts with TF-IDF retrieval over approved, versioned documentation (``PinnedDocStore``).
  - ``DemandQualityWatcher`` deduplicates demand/quality telemetry by ``event_id`` and emits
    immutable capability-gap proposals for Architect review.
  - ``TwoTierSpecialistCoordinator`` enforces independent Architect + QA/Audit approval,
    fresh doc SHA-256 binding, full content digests across adapter weights/configs,
    serialized staging/rollback via ``AdapterRegistryManager``, zero orphaned registry entries
    on failure, immediate stale-adapter invalidation on doc changes, and Windows-safe SQLite
    connection/cursor closure.
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from training.specialist_factory import (
    AdapterRegistryManager,
    _directory_tree_sha256,
    canonical_lf_sha256,
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_TWO_TIER_STOPWORDS: Set[str] = {
    "a", "an", "and", "any", "all", "are", "as", "at", "be", "by", "for", "from",
    "if", "in", "is", "it", "no", "not", "of", "on", "or", "the", "to", "with",
}

TWO_TIER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pinned_docs (
    doc_id TEXT NOT NULL,
    version TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_uri TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    approved INTEGER NOT NULL DEFAULT 1,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    PRIMARY KEY (doc_id, version)
);

CREATE TABLE IF NOT EXISTS demand_events (
    event_id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    topic_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_sha256 TEXT NOT NULL,
    tier_used TEXT NOT NULL,
    success INTEGER NOT NULL,
    quality_score REAL NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS capability_gap_proposals (
    proposal_id TEXT PRIMARY KEY,
    proposal_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_version TEXT NOT NULL,
    doc_sha256 TEXT NOT NULL,
    demand_count INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    avg_quality REAL NOT NULL,
    evidence_event_ids_json TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS specialist_pointers (
    state_dir TEXT PRIMARY KEY,
    snapshot_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS promoted_adapters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    action TEXT NOT NULL,
    pointer_generation INTEGER NOT NULL,
    topic_id TEXT NOT NULL,
    proposal_id TEXT,
    adapter_id TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    bound_doc_id TEXT NOT NULL,
    bound_doc_sha256 TEXT NOT NULL,
    staged_registry_path TEXT NOT NULL,
    staged_registry_sha256 TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _lf_bytes_sha256(text: str) -> str:
    norm = (text or "").replace("\r\n", "\n").encode("utf-8")
    return hashlib.sha256(norm).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fout:
        fout.write(text)
    os.replace(tmp, target)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _tokenize_doc(text: str) -> List[str]:
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return [
        tok
        for tok in re.split(r"[^a-z0-9]+", camel.lower())
        if len(tok) >= 2 and tok not in _TWO_TIER_STOPWORDS
    ]


@contextmanager
def _sqlite_connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _init_schema(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _sqlite_connect(db_path) as conn:
        conn.executescript(TWO_TIER_SCHEMA_SQL)


class PinnedDocStore:
    """Versioned SQLite store for approved documentation used in Tier-1 retrieval."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        _init_schema(self.db_path)

    def register_doc(
        self,
        doc_id: str,
        version: str,
        title: str,
        content: str,
        *,
        approved: bool = True,
        source_uri: str = "",
        tags: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        norm_content = (content or "").replace("\r\n", "\n")
        content_sha = _lf_bytes_sha256(f"{title}\n{norm_content}")
        now = _utc_now()
        active_flag = 1 if approved else 0
        approved_flag = 1 if approved else 0
        tag_list = [str(t) for t in (tags or [])]

        with _sqlite_connect(self.db_path) as conn:
            with closing(conn.cursor()) as cur:
                if approved:
                    cur.execute("UPDATE pinned_docs SET active = 0 WHERE doc_id = ?", (doc_id,))
                cur.execute(
                    """
                    INSERT OR REPLACE INTO pinned_docs
                    (doc_id, version, content_sha256, title, content, source_uri, tags_json, approved, active, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        version,
                        content_sha,
                        title,
                        norm_content,
                        source_uri,
                        json.dumps(tag_list),
                        approved_flag,
                        active_flag,
                        now,
                    ),
                )
        return {
            "doc_id": doc_id,
            "version": version,
            "content_sha256": content_sha,
            "title": title,
            "approved": bool(approved),
            "active": bool(active_flag),
            "created_at": now,
        }

    def get_active_doc(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with _sqlite_connect(self.db_path) as conn:
            with closing(
                conn.execute(
                    "SELECT doc_id, version, content_sha256, title, content, source_uri, tags_json, approved, active, created_at "
                    "FROM pinned_docs WHERE doc_id = ? AND approved = 1 AND active = 1 LIMIT 1",
                    (doc_id,),
                )
            ) as cur:
                row = cur.fetchone()
        if row is None:
            return None
        return {
            "doc_id": row[0],
            "version": row[1],
            "content_sha256": row[2],
            "title": row[3],
            "content": row[4],
            "source_uri": row[5],
            "tags": json.loads(row[6]),
            "approved": bool(row[7]),
            "active": bool(row[8]),
            "created_at": row[9],
        }

    def get_active_doc_sha(self, doc_id: str) -> Optional[str]:
        doc = self.get_active_doc(doc_id)
        return str(doc["content_sha256"]) if doc is not None else None

    def retrieve(
        self,
        query: str,
        *,
        doc_id: Optional[str] = None,
        top_k: int = 2,
        min_score: float = 0.08,
    ) -> List[Dict[str, Any]]:
        sql = (
            "SELECT doc_id, version, content_sha256, title, content, tags_json "
            "FROM pinned_docs WHERE approved = 1 AND active = 1"
        )
        params: Tuple[Any, ...] = ()
        if doc_id is not None:
            sql += " AND doc_id = ?"
            params = (doc_id,)
        sql += " ORDER BY doc_id ASC"
        with _sqlite_connect(self.db_path) as conn:
            with closing(conn.execute(sql, params)) as cur:
                rows = cur.fetchall()

        if not rows:
            return []

        docs = [
            {
                "doc_id": r[0],
                "version": r[1],
                "content_sha256": r[2],
                "title": r[3],
                "content": r[4],
                "tags": json.loads(r[5]),
            }
            for r in rows
        ]
        q_cnt = Counter(_tokenize_doc(query))
        if not q_cnt:
            return []

        doc_tokens = [
            Counter(_tokenize_doc(f"{d['doc_id']} {d['title']} {' '.join(d['tags'])} {d['content']}"))
            for d in docs
        ]
        n_docs = max(1, len(doc_tokens))
        df: Counter = Counter()
        for cnt in doc_tokens:
            for tok in cnt:
                df[tok] += 1
        idf = {tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in df.items()}

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for doc, d_cnt in zip(docs, doc_tokens):
            dot = sum(q_cnt[t] * d_cnt[t] * (idf.get(t, 1.0) ** 2) for t in q_cnt if t in d_cnt)
            if dot <= 0.0:
                continue
            qn = math.sqrt(sum((v * idf.get(t, 1.0)) ** 2 for t, v in q_cnt.items()))
            dn = math.sqrt(sum((v * idf.get(t, 1.0)) ** 2 for t, v in d_cnt.items()))
            score = dot / max(1e-9, qn * dn)
            if score >= min_score:
                snippet = " ".join(doc["content"].split())[:200]
                scored.append(
                    (
                        score,
                        {
                            "doc_id": doc["doc_id"],
                            "version": doc["version"],
                            "content_sha256": doc["content_sha256"],
                            "title": doc["title"],
                            "snippet": snippet,
                            "score": round(score, 4),
                        },
                    )
                )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]


class DemandQualityWatcher:
    """Deduplicating demand/quality logger emitting immutable capability-gap proposals for Architect review."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        _init_schema(self.db_path)

    def record_event(
        self,
        event_id: str,
        topic_id: str,
        doc_id: str,
        doc_sha256: str,
        *,
        tier_used: str = "tier1_retrieval",
        success: bool,
        quality_score: float,
        latency_ms: float = 0.0,
        metadata: Optional[Mapping[str, Any]] = None,
        ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        eid = str(event_id).strip()
        if not eid:
            raise ValueError("event_id must be non-empty")
        now_ts = time.time() if ts is None else float(ts)
        with _sqlite_connect(self.db_path) as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO demand_events
                    (event_id, ts, topic_id, doc_id, doc_sha256, tier_used, success, quality_score, latency_ms, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        now_ts,
                        topic_id,
                        doc_id,
                        doc_sha256,
                        tier_used,
                        int(bool(success)),
                        float(quality_score),
                        float(latency_ms),
                        json.dumps(dict(metadata or {})),
                    ),
                )
                inserted = cur.rowcount > 0
        return {"event_id": eid, "recorded": inserted, "duplicate": not inserted}

    def get_event_count(self, topic_id: Optional[str] = None) -> int:
        sql = "SELECT COUNT(*) FROM demand_events"
        params: Tuple[Any, ...] = ()
        if topic_id is not None:
            sql += " WHERE topic_id = ?"
            params = (topic_id,)
        with _sqlite_connect(self.db_path) as conn:
            with closing(conn.execute(sql, params)) as cur:
                return int(cur.fetchone()[0])

    def evaluate_capability_gap(
        self,
        topic_id: str,
        doc_id: str,
        doc_store: PinnedDocStore,
        *,
        min_events: int = 3,
        max_pass_rate: float = 0.65,
        min_avg_quality: float = 0.75,
        owner_role: str = "Architect",
    ) -> Optional[Dict[str, Any]]:
        active_doc = doc_store.get_active_doc(doc_id)
        if active_doc is None:
            return None
        doc_sha = str(active_doc["content_sha256"])

        with _sqlite_connect(self.db_path) as conn:
            with closing(
                conn.execute(
                    "SELECT event_id, success, quality_score FROM demand_events "
                    "WHERE topic_id = ? AND doc_id = ? AND doc_sha256 = ? ORDER BY event_id ASC",
                    (topic_id, doc_id, doc_sha),
                )
            ) as cur:
                rows = cur.fetchall()

        if len(rows) < min_events:
            return None

        event_ids = [str(r[0]) for r in rows]
        pass_rate = round(sum(int(r[1]) for r in rows) / len(rows), 4)
        avg_quality = round(sum(float(r[2]) for r in rows) / len(rows), 4)
        if pass_rate > max_pass_rate and avg_quality >= min_avg_quality:
            return None

        evidence_key = f"{topic_id}|{doc_id}|{doc_sha}|{','.join(event_ids)}"
        proposal_id = f"gap_{hashlib.sha256(evidence_key.encode('utf-8')).hexdigest()[:16]}"

        with _sqlite_connect(self.db_path) as conn:
            with closing(
                conn.execute(
                    "SELECT proposal_sha256, payload_json, status FROM capability_gap_proposals WHERE proposal_id = ?",
                    (proposal_id,),
                )
            ) as cur:
                existing = cur.fetchone()
        if existing is not None:
            payload = json.loads(existing[1])
            payload["status"] = existing[2]
            return {**payload, "proposal_sha256": existing[0], "reused": True}

        created_at = _utc_now()
        payload = {
            "schema_version": 1,
            "proposal_id": proposal_id,
            "created_at": created_at,
            "owner_role": owner_role,
            "topic_id": topic_id,
            "doc_id": doc_id,
            "doc_version": active_doc["version"],
            "doc_sha256": doc_sha,
            "demand_count": len(rows),
            "pass_rate": pass_rate,
            "avg_quality": avg_quality,
            "evidence_event_ids": event_ids,
            "status": "pending_architect_review",
            "doc_to_lora_enabled": False,
        }
        canonical_json = json.dumps(payload, sort_keys=True)
        proposal_sha = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        with _sqlite_connect(self.db_path) as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO capability_gap_proposals
                    (proposal_id, proposal_sha256, created_at, topic_id, doc_id, doc_version, doc_sha256,
                     demand_count, pass_rate, avg_quality, evidence_event_ids_json, status, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        proposal_id,
                        proposal_sha,
                        created_at,
                        topic_id,
                        doc_id,
                        active_doc["version"],
                        doc_sha,
                        len(rows),
                        pass_rate,
                        avg_quality,
                        json.dumps(event_ids),
                        "pending_architect_review",
                        canonical_json,
                    ),
                )
                inserted = cur.rowcount > 0

        if not inserted:
            stored = self.get_proposal(proposal_id)
            assert stored is not None
            return {**stored, "reused": True}
        return {**payload, "proposal_sha256": proposal_sha, "reused": False}

    def get_proposal(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        with _sqlite_connect(self.db_path) as conn:
            with closing(
                conn.execute(
                    "SELECT proposal_sha256, payload_json, status FROM capability_gap_proposals WHERE proposal_id = ?",
                    (proposal_id,),
                )
            ) as cur:
                row = cur.fetchone()
        if row is None:
            return None
        payload = json.loads(row[1])
        payload["status"] = row[2]
        payload["proposal_sha256"] = row[0]
        return payload

    def mark_proposal_status(self, proposal_id: str, status: str) -> None:
        with _sqlite_connect(self.db_path) as conn:
            with closing(conn.cursor()) as cur:
                cur.execute(
                    "UPDATE capability_gap_proposals SET status = ? WHERE proposal_id = ?",
                    (status, proposal_id),
                )


class TwoTierSpecialistCoordinator:
    """Thread-safe coordinator binding Tier-1 pinned-doc retrieval with atomic Tier-2 adapter promotion & rollback."""

    def __init__(
        self,
        state_dir: str | Path,
        base_registry_path: str | Path,
        db_path: Optional[str | Path] = None,
    ) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.base_registry_path = Path(base_registry_path).resolve()
        if not self.base_registry_path.is_file():
            raise FileNotFoundError(f"Base registry not found: {self.base_registry_path}")

        self.db_path = Path(db_path).resolve() if db_path else (self.state_dir / "two_tier_state.db")
        _init_schema(self.db_path)
        self.doc_store = PinnedDocStore(self.db_path)
        self.watcher = DemandQualityWatcher(self.db_path)

        self._promotion_lock = threading.RLock()
        self._versions_dir = self.state_dir / "versions"
        self._versions_dir.mkdir(parents=True, exist_ok=True)

        # Import a prior file-backed pointer once. SQLite owns subsequent pointer and history updates.
        legacy_pointer = self.state_dir / "active_pointer.json"
        with _sqlite_connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT 1 FROM specialist_pointers WHERE state_dir = ?", (str(self.state_dir),)).fetchone()
            if row is None:
                snapshot = json.loads(legacy_pointer.read_text(encoding="utf-8")) if legacy_pointer.is_file() else {
                    "schema_version": 1,
                    "pointer_generation": 0,
                    "active_registry_path": str(self.base_registry_path),
                    "active_registry_sha256": canonical_lf_sha256(self.base_registry_path),
                    "mounted_topics": {},
                    "previous_pointer": None,
                    "updated_at": _utc_now(),
                }
                self._write_pointer(conn, snapshot)

    @staticmethod
    def compute_adapter_content_digest(adapter_dir: Path) -> str:
        """Hash relative paths + raw SHA-256 bytes of every file in *adapter_dir* (weights + config)."""
        target = Path(adapter_dir).resolve()
        if not target.is_dir():
            raise FileNotFoundError(f"Adapter directory not found: {target}")
        return _directory_tree_sha256(target)

    def get_pointer_snapshot(self) -> Dict[str, Any]:
        with _sqlite_connect(self.db_path) as conn:
            return self._read_pointer(conn)

    def _read_pointer(self, conn: sqlite3.Connection) -> Dict[str, Any]:
        row = conn.execute(
            "SELECT snapshot_json FROM specialist_pointers WHERE state_dir = ?", (str(self.state_dir),)
        ).fetchone()
        return json.loads(row[0])

    def _write_pointer(self, conn: sqlite3.Connection, snapshot: Mapping[str, Any]) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO specialist_pointers (state_dir, snapshot_json) VALUES (?, ?)",
            (str(self.state_dir), json.dumps(snapshot)),
        )

    @staticmethod
    def _normalize_staged_registry_paths(staged_registry_path: Path, source_registry_path: Path) -> str:
        """Ensure relative base_model/adapter_path entries stay self-contained when staged outside config/."""
        raw = json.loads(staged_registry_path.read_text(encoding="utf-8"))
        src_parent = source_registry_path.resolve().parent
        pkg_root = src_parent.parent if src_parent.name == "config" else src_parent

        def _abs_if_exists(val: Optional[str]) -> Optional[str]:
            if not val:
                return val
            p = Path(val)
            if p.is_absolute():
                return str(p)
            cand_dir = (src_parent / p).resolve()
            if cand_dir.exists():
                return str(cand_dir)
            cand_pkg = (pkg_root / p).resolve()
            if cand_pkg.exists():
                return str(cand_pkg)
            return val

        for pool_cfg in (raw.get("pools") or {}).values():
            if pool_cfg.get("base_model"):
                pool_cfg["base_model"] = _abs_if_exists(pool_cfg["base_model"])
        for exp_cfg in (raw.get("experts") or {}).values():
            if exp_cfg.get("adapter_path"):
                exp_cfg["adapter_path"] = _abs_if_exists(exp_cfg["adapter_path"])

        _atomic_write_json(staged_registry_path, raw)
        return canonical_lf_sha256(staged_registry_path)

    def resolve_specialist(
        self,
        topic_id: str,
        query: str,
        *,
        doc_id: Optional[str] = None,
        top_k: int = 2,
    ) -> Dict[str, Any]:
        snap = self.get_pointer_snapshot()

        snap_gen = int(snap["pointer_generation"])
        snap_reg = str(snap["active_registry_path"])
        entry = (snap.get("mounted_topics") or {}).get(topic_id)

        if entry is not None:
            bound_doc_id = str(entry["doc_id"])
            current_doc_sha = self.doc_store.get_active_doc_sha(bound_doc_id)
            adapter_path = Path(entry["adapter_dir"])
            live_artifact_sha = (
                self.compute_adapter_content_digest(adapter_path) if adapter_path.is_dir() else ""
            )
            doc_changed = current_doc_sha != entry["bound_doc_sha256"]
            art_changed = live_artifact_sha != entry["artifact_sha256"]

            if doc_changed or art_changed:
                reason = "doc_sha256_changed" if doc_changed else "artifact_digest_changed"
                hits = self.doc_store.retrieve(query, doc_id=doc_id or bound_doc_id, top_k=top_k)
                return {
                    "tier": "tier1_retrieval",
                    "stale_adapter_invalidated": True,
                    "invalidation_reason": reason,
                    "pointer_generation": snap_gen,
                    "registry_path": snap_reg,
                    "hits": hits,
                }

            return {
                "tier": "tier2_adapter",
                "stale_adapter_invalidated": False,
                "adapter_id": entry["adapter_id"],
                "adapter_version": entry["adapter_version"],
                "artifact_sha256": entry["artifact_sha256"],
                "bound_doc_id": bound_doc_id,
                "bound_doc_sha256": entry["bound_doc_sha256"],
                "registry_path": snap_reg,
                "pointer_generation": snap_gen,
            }

        hits = self.doc_store.retrieve(query, doc_id=doc_id, top_k=top_k)
        return {
            "tier": "tier1_retrieval",
            "stale_adapter_invalidated": False,
            "pointer_generation": snap_gen,
            "registry_path": snap_reg,
            "hits": hits,
        }

    def _record_promotion_db(
        self,
        conn: sqlite3.Connection,
        *,
        action: str,
        pointer_generation: int,
        topic_id: str,
        proposal_id: Optional[str],
        adapter_id: str,
        adapter_version: str,
        artifact_sha256: str,
        bound_doc_id: str,
        bound_doc_sha256: str,
        staged_registry_path: str,
        staged_registry_sha256: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO promoted_adapters
            (ts, action, pointer_generation, topic_id, proposal_id, adapter_id, adapter_version,
             artifact_sha256, bound_doc_id, bound_doc_sha256, staged_registry_path, staged_registry_sha256)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                action,
                pointer_generation,
                topic_id,
                proposal_id,
                adapter_id,
                adapter_version,
                artifact_sha256,
                bound_doc_id,
                bound_doc_sha256,
                staged_registry_path,
                staged_registry_sha256,
            ),
        )

    def list_promotion_history(self) -> List[Dict[str, Any]]:
        with _sqlite_connect(self.db_path) as conn:
            with closing(
                conn.execute(
                    "SELECT action, pointer_generation, topic_id, proposal_id, adapter_id, adapter_version, "
                    "artifact_sha256, bound_doc_id, bound_doc_sha256, staged_registry_path, staged_registry_sha256 "
                    "FROM promoted_adapters ORDER BY id ASC"
                )
            ) as cur:
                rows = cur.fetchall()
        return [
            {
                "action": r[0],
                "pointer_generation": r[1],
                "topic_id": r[2],
                "proposal_id": r[3],
                "adapter_id": r[4],
                "adapter_version": r[5],
                "artifact_sha256": r[6],
                "bound_doc_id": r[7],
                "bound_doc_sha256": r[8],
                "staged_registry_path": r[9],
                "staged_registry_sha256": r[10],
            }
            for r in rows
        ]

    def promote_specialist(
        self,
        *,
        topic_id: str,
        proposal_id: str,
        adapter_id: str,
        adapter_version: str,
        adapter_dir: Path,
        doc_id: str,
        bound_doc_sha256: str,
        qa_evidence_sha256: str,
        audit_evidence_sha256: str,
        architect_approved: bool,
        gates_passed: bool,
        pool_id: str = "pool_coder_15b",
        verifier: str = "python_ast_exec",
        fallback_expert: Optional[str] = "unit_test_synth",
        default_temperature: float = 0.2,
        reload_callback: Optional[Callable[[Path], Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Stage a candidate and commit its pointer and history together.

        An optional reload callback must either complete the reload or raise while
        preserving the incumbent. Live qualification and approval belong to the caller.
        """
        with self._promotion_lock, _sqlite_connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            # Boundary 1: Proposal & Independent Approval Gate
            proposal = self.watcher.get_proposal(proposal_id)
            if proposal is None:
                raise ValueError(f"Unknown capability-gap proposal_id: {proposal_id!r}")
            if not architect_approved or not gates_passed:
                raise PermissionError("Promotion requires architect_approved=True and gates_passed=True")
            if not isinstance(qa_evidence_sha256, str) or not _HEX64_RE.fullmatch(qa_evidence_sha256):
                raise ValueError("qa_evidence_sha256 must be strict 64-char lowercase hex")
            if not isinstance(audit_evidence_sha256, str) or not _HEX64_RE.fullmatch(audit_evidence_sha256):
                raise ValueError("audit_evidence_sha256 must be strict 64-char lowercase hex")

            # Boundary 2: Fresh Pinned-Doc Binding Gate
            current_doc_sha = self.doc_store.get_active_doc_sha(doc_id)
            if current_doc_sha is None or current_doc_sha != bound_doc_sha256:
                raise ValueError(
                    f"stale_doc_binding: expected active doc sha {bound_doc_sha256!r}, got {current_doc_sha!r}"
                )

            # Boundary 3: Artifact Integrity & Staging
            ad_dir = Path(adapter_dir).resolve()
            if not ad_dir.is_dir():
                raise FileNotFoundError(f"Adapter directory not found: {ad_dir}")
            cfg_file = ad_dir / "adapter_config.json"
            if not cfg_file.is_file():
                raise FileNotFoundError(f"Missing adapter_config.json in {ad_dir}")
            json.loads(cfg_file.read_text(encoding="utf-8"))
            has_weights = (ad_dir / "adapter_model.safetensors").is_file() or (ad_dir / "adapter_model.bin").is_file()
            if not has_weights:
                raise FileNotFoundError(f"Missing adapter weights (.safetensors or .bin) in {ad_dir}")

            artifact_sha = self.compute_adapter_content_digest(ad_dir)
            prev_snap = self._read_pointer(conn)
            prev_reg_path = Path(prev_snap["active_registry_path"]).resolve()

            safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", adapter_id)
            safe_ver = re.sub(r"[^a-zA-Z0-9_.-]+", "_", adapter_version)
            next_generation = int(prev_snap["pointer_generation"]) + 1
            version_dir = Path(tempfile.mkdtemp(
                prefix=f"{safe_id}_{safe_ver}_{artifact_sha[:12]}_{next_generation}_",
                dir=self._versions_dir,
            ))
            staged_reg_path = version_dir / "staged_registry.json"
            manifest_path = version_dir / "adapter_manifest.json"
            reloaded = False

            try:
                manifest = AdapterRegistryManager.stage_candidate_registry(
                    prev_reg_path,
                    staged_reg_path,
                    adapter_id=adapter_id,
                    adapter_version=adapter_version,
                    adapter_dir=ad_dir,
                    manifest_path=manifest_path,
                    pool_id=pool_id,
                    verifier=verifier,
                    fallback_expert=fallback_expert,
                    default_temperature=default_temperature,
                    description=f"Two-tier specialist {adapter_id} ({adapter_version}) bound to {doc_id}",
                    metadata={
                        "topic_id": topic_id,
                        "proposal_id": proposal_id,
                        "doc_id": doc_id,
                        "bound_doc_sha256": bound_doc_sha256,
                        "artifact_sha256": artifact_sha,
                    },
                )
                staged_sha = self._normalize_staged_registry_paths(staged_reg_path, prev_reg_path)
                manifest["staged_registry_sha256"] = staged_sha
                _atomic_write_json(manifest_path, manifest)

                AdapterRegistryManager.transition_state(manifest_path, "shadow", reason="Two-tier staging gate")
                AdapterRegistryManager.transition_state(
                    manifest_path,
                    "accepted",
                    qa_evidence_sha256=qa_evidence_sha256,
                    audit_evidence_sha256=audit_evidence_sha256,
                    architect_approved=True,
                    gates_passed=True,
                    reason="Independent QA/Audit & Architect approval verified",
                )

                new_mounted = copy.deepcopy(prev_snap.get("mounted_topics") or {})
                new_mounted[topic_id] = {
                    "topic_id": topic_id,
                    "proposal_id": proposal_id,
                    "adapter_id": adapter_id,
                    "adapter_version": adapter_version,
                    "adapter_dir": str(ad_dir),
                    "artifact_sha256": artifact_sha,
                    "doc_id": doc_id,
                    "bound_doc_sha256": bound_doc_sha256,
                    "manifest_path": str(manifest_path),
                    "staged_registry_path": str(staged_reg_path),
                    "staged_registry_sha256": staged_sha,
                }
                new_gen = next_generation
                new_pointer = {
                    "schema_version": 1,
                    "pointer_generation": new_gen,
                    "active_registry_path": str(staged_reg_path),
                    "active_registry_sha256": staged_sha,
                    "mounted_topics": new_mounted,
                    "previous_pointer": {
                        "pointer_generation": int(prev_snap["pointer_generation"]),
                        "active_registry_path": str(prev_snap["active_registry_path"]),
                        "active_registry_sha256": str(prev_snap["active_registry_sha256"]),
                        "mounted_topics": copy.deepcopy(prev_snap.get("mounted_topics") or {}),
                        "previous_pointer": prev_snap.get("previous_pointer"),
                    },
                    "updated_at": _utc_now(),
                }
                self._record_promotion_db(
                    conn,
                    action="promote",
                    pointer_generation=new_gen,
                    topic_id=topic_id,
                    proposal_id=proposal_id,
                    adapter_id=adapter_id,
                    adapter_version=adapter_version,
                    artifact_sha256=artifact_sha,
                    bound_doc_id=doc_id,
                    bound_doc_sha256=bound_doc_sha256,
                    staged_registry_path=str(staged_reg_path),
                    staged_registry_sha256=staged_sha,
                )
                conn.execute(
                    "UPDATE capability_gap_proposals SET status = ? WHERE proposal_id = ?",
                    ("promoted", proposal_id),
                )
                self._write_pointer(conn, new_pointer)
                if reload_callback is not None:
                    reload_callback(staged_reg_path)
                    reloaded = True
                conn.commit()
                return {
                    "promoted": True,
                    "pointer_generation": new_gen,
                    "topic_id": topic_id,
                    "adapter_id": adapter_id,
                    "adapter_version": adapter_version,
                    "artifact_sha256": artifact_sha,
                    "staged_registry_path": str(staged_reg_path),
                    "staged_registry_sha256": staged_sha,
                    "manifest_path": str(manifest_path),
                }
            except Exception:
                conn.rollback()
                if reloaded and reload_callback is not None:
                    reload_callback(prev_reg_path)
                shutil.rmtree(version_dir, ignore_errors=True)
                raise

    def rollback_to_previous(
        self,
        *,
        reload_callback: Optional[Callable[[Path], Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        with self._promotion_lock, _sqlite_connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur_snap = self._read_pointer(conn)
            prev = cur_snap.get("previous_pointer")
            if not isinstance(prev, Mapping):
                raise ValueError("no_previous_pointer")

            target_reg = Path(str(prev["active_registry_path"])).resolve()
            if not target_reg.is_file():
                raise FileNotFoundError(f"Previous registry missing: {target_reg}")

            new_gen = int(cur_snap["pointer_generation"]) + 1
            restored_pointer = {
                "schema_version": 1,
                "pointer_generation": new_gen,
                "active_registry_path": str(target_reg),
                "active_registry_sha256": str(prev["active_registry_sha256"]),
                "mounted_topics": copy.deepcopy(prev.get("mounted_topics") or {}),
                "previous_pointer": prev.get("previous_pointer"),
                "updated_at": _utc_now(),
            }
            self._record_promotion_db(
                conn,
                action="rollback",
                pointer_generation=new_gen,
                topic_id="*",
                proposal_id=None,
                adapter_id="rollback",
                adapter_version="restored",
                artifact_sha256=str(prev["active_registry_sha256"]),
                bound_doc_id="",
                bound_doc_sha256="",
                staged_registry_path=str(target_reg),
                staged_registry_sha256=str(prev["active_registry_sha256"]),
            )
            self._write_pointer(conn, restored_pointer)
            if reload_callback is not None:
                reload_callback(target_reg)
            try:
                conn.commit()
            except Exception:
                conn.rollback()
                if reload_callback is not None:
                    reload_callback(Path(cur_snap["active_registry_path"]))
                raise
            return {
                "rolled_back": True,
                "pointer_generation": new_gen,
                "active_registry_path": str(target_reg),
                "active_registry_sha256": str(prev["active_registry_sha256"]),
                "mounted_topics": copy.deepcopy(restored_pointer["mounted_topics"]),
            }
