"""
SQLite Telemetry & Continual-Learning Store (`ncm_knowledge.db`):
- `invocations`: logs every NCM runtime call (latency, entropy, pass/fail, branching).
- `verified_samples`: deduplicated passing outputs queued for Stage 2 replay fine-tuning.
- `frontier_questions`: repeated failures, high-entropy branches, and freshness quarantines
  queued for targeted synthetic expansion.
"""
from contextlib import contextmanager
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS invocations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    expert TEXT NOT NULL,
    pool_id TEXT NOT NULL,
    header TEXT NOT NULL,
    code TEXT NOT NULL,
    ast_valid INTEGER NOT NULL,
    tests_passed INTEGER NOT NULL,
    error TEXT,
    entropy_score REAL NOT NULL,
    branched_to TEXT,
    latency_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS verified_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code_hash TEXT UNIQUE NOT NULL,
    ts REAL NOT NULL,
    domain TEXT NOT NULL,
    header TEXT NOT NULL,
    full_code TEXT NOT NULL,
    unit_tests_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frontier_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_hash TEXT UNIQUE NOT NULL,
    ts REAL NOT NULL,
    domain TEXT NOT NULL,
    header TEXT NOT NULL,
    reason TEXT NOT NULL,
    source TEXT NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0
);
"""


class NCMKnowledgeDB:
    def __init__(self, db_path: str | Path = "ncm_knowledge.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

    def log_invocation(
        self,
        expert: str,
        pool_id: str,
        header: str,
        code: str,
        ast_valid: bool,
        tests_passed: bool,
        error: Optional[str],
        entropy_score: float,
        branched_to: Optional[str],
        latency_ms: float,
        unit_tests: Optional[List[str]] = None,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO invocations
                (ts, expert, pool_id, header, code, ast_valid, tests_passed, error, entropy_score, branched_to, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    expert,
                    pool_id,
                    header,
                    code,
                    int(ast_valid),
                    int(tests_passed),
                    error,
                    entropy_score,
                    branched_to,
                    latency_ms,
                ),
            )
            if ast_valid and tests_passed and unit_tests:
                code_hash = self._hash_text(code)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO verified_samples
                    (code_hash, ts, domain, header, full_code, unit_tests_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (code_hash, now, expert, header, code, json.dumps(unit_tests)),
                )
            elif not tests_passed and not (error and "not found in PATH" in error):
                self._insert_frontier(
                    conn,
                    domain=expert,
                    header=header,
                    reason=error or "Verification failed",
                    source="runtime_failure",
                    ts=now,
                )

    def log_frontier_question(self, domain: str, header: str, reason: str, source: str = "freshness_quarantine") -> None:
        with self._connect() as conn:
            self._insert_frontier(conn, domain=domain, header=header, reason=reason, source=source, ts=time.time())

    def _insert_frontier(
        self,
        conn: sqlite3.Connection,
        domain: str,
        header: str,
        reason: str,
        source: str,
        ts: float,
    ) -> None:
        p_hash = self._hash_text(f"{domain}::{header}")
        conn.execute(
            """
            INSERT OR IGNORE INTO frontier_questions
            (prompt_hash, ts, domain, header, reason, source, resolved)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (p_hash, ts, domain, header, reason, source),
        )

    def export_verified_jsonl(self, out_path: Path, domain: Optional[str] = None) -> int:
        query = "SELECT domain, header, full_code, unit_tests_json FROM verified_samples"
        params = ()
        if domain:
            query += " WHERE domain = ?"
            params = (domain,)
        count = 0
        with self._connect() as conn, open(out_path, "w", encoding="utf-8") as fout:
            for dom, hdr, code, tests_json in conn.execute(query, params):
                rec = {
                    "domain": dom,
                    "header": hdr,
                    "full_code": code,
                    "unit_tests": json.loads(tests_json),
                }
                fout.write(json.dumps(rec) + "\n")
                count += 1
        return count

    def get_summary_stats(self) -> Dict[str, int]:
        with self._connect() as conn:
            inv = conn.execute("SELECT COUNT(*) FROM invocations").fetchone()[0]
            ver = conn.execute("SELECT COUNT(*) FROM verified_samples").fetchone()[0]
            frq = conn.execute("SELECT COUNT(*) FROM frontier_questions WHERE resolved = 0").fetchone()[0]
        return {"invocations": inv, "verified_samples": ver, "open_frontier_questions": frq}

    def list_open_frontier(self, limit: int = 20, domain: Optional[str] = None) -> List[Dict]:
        with self._connect() as conn:
            if domain:
                rows = conn.execute(
                    "SELECT id, domain, header, reason, source FROM frontier_questions WHERE resolved = 0 AND domain = ? ORDER BY ts DESC LIMIT ?",
                    (domain, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, domain, header, reason, source FROM frontier_questions WHERE resolved = 0 ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {"id": r[0], "domain": r[1], "header": r[2], "reason": r[3], "source": r[4]}
            for r in rows
        ]

    def mark_frontier_resolved(self, frontier_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE frontier_questions SET resolved = 1 WHERE id = ?",
                (int(frontier_id),),
            )
            return cur.rowcount > 0


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and export NCM continual-learning telemetry (ncm_knowledge.db).")
    parser.add_argument("--db", type=str, default="ncm_knowledge.db")
    parser.add_argument("--stats", action="store_true", help="Print invocation, verified, and frontier counts")
    parser.add_argument("--export-verified", type=str, default=None, help="Export verified samples to .jsonl for replay")
    parser.add_argument("--domain", type=str, default=None, help="Optional domain filter for --export-verified / --list-frontier")
    parser.add_argument("--list-frontier", type=int, default=0, help="List up to N open frontier questions")
    parser.add_argument("--resolve-frontier", type=int, default=0, help="Mark a frontier_questions row id as resolved")
    args = parser.parse_args()

    db = NCMKnowledgeDB(args.db)
    if args.resolve_frontier > 0:
        ok = db.mark_frontier_resolved(args.resolve_frontier)
        print(json.dumps({"frontier_id": args.resolve_frontier, "resolved": ok}))
    if args.stats or (not args.export_verified and not args.list_frontier and not args.resolve_frontier):
        print(json.dumps(db.get_summary_stats(), indent=2))
    if args.export_verified:
        n = db.export_verified_jsonl(Path(args.export_verified), domain=args.domain)
        print(f"Exported {n} verified samples -> {args.export_verified}")
    if args.list_frontier > 0:
        print(json.dumps(db.list_open_frontier(limit=args.list_frontier, domain=args.domain), indent=2))


if __name__ == "__main__":
    main()
