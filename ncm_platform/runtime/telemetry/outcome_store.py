"""Local, additive storage for finalized NCM evaluation outcomes."""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3


_SCHEMA = """
CREATE TABLE IF NOT EXISTS outcome_runs_v1 (
    run_id TEXT PRIMARY KEY,
    evidence_sha256 TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outcome_events_v1 (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES outcome_runs_v1(run_id),
    case_id TEXT NOT NULL,
    family TEXT,
    mode TEXT NOT NULL,
    step TEXT NOT NULL,
    requested_expert TEXT NOT NULL,
    executed_expert TEXT,
    verdict TEXT NOT NULL CHECK (verdict IN ('pass', 'fail', 'unknown')),
    adapter_sha256 TEXT,
    evidence_json TEXT NOT NULL,
    UNIQUE (run_id, case_id, mode, step)
);
CREATE INDEX IF NOT EXISTS outcome_case_v1 ON outcome_events_v1(case_id, run_id);
CREATE INDEX IF NOT EXISTS outcome_expert_v1 ON outcome_events_v1(executed_expert, verdict);
"""


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class OutcomeStore:
    """Keep outcome evidence local. Opening a lookup does not write to the database."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)

    def record_run(self, *, source_sha256, kind, provenance, summary, events):
        run_id = f"ncm-outcome:{source_sha256}"
        events = list(events)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10.0)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(_SCHEMA)
            with conn:
                result = conn.execute(
                    """INSERT INTO outcome_runs_v1 VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(run_id) DO NOTHING""",
                    (run_id, source_sha256, datetime.now(timezone.utc).isoformat(),
                     kind, canonical_json(provenance), canonical_json(summary)),
                )
                if not result.rowcount:
                    return {"run_id": run_id, "inserted": False, "events_added": 0}
                conn.executemany(
                    """INSERT INTO outcome_events_v1
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        (
                            digest_json((run_id, row["case_id"], row["mode"], row["step"])),
                            run_id, row["case_id"], row["family"], row["mode"], row["step"],
                            row["requested_expert"], row["executed_expert"], row["verdict"],
                            row["adapter_sha256"], canonical_json(row["evidence"]),
                        )
                        for row in events
                    ),
                )
        return {"run_id": run_id, "inserted": True, "events_added": len(events)}

    def _read(self, query, params):
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(query, params)]

    def list_runs(self, *, limit=25):
        rows = self._read(
            "SELECT * FROM outcome_runs_v1 ORDER BY recorded_at DESC, run_id LIMIT ?", (limit,),
        )
        for row in rows:
            row["provenance"] = json.loads(row.pop("provenance_json"))
            row["summary"] = json.loads(row.pop("summary_json"))
        return rows

    def lookup(self, *, run_id=None, case_id=None, expert=None, adapter_sha256=None, verdict=None, limit=25):
        fields = {
            "e.run_id": run_id, "e.case_id": case_id, "e.executed_expert": expert, "e.verdict": verdict,
            "e.adapter_sha256": adapter_sha256,
        }
        criteria = [name + " = ?" for name, value in fields.items() if value is not None]
        params = [value for value in fields.values() if value is not None]
        where = " WHERE " + " AND ".join(criteria) if criteria else ""
        rows = self._read(
            "SELECT e.*, r.kind, r.recorded_at, r.provenance_json FROM outcome_events_v1 e "
            "JOIN outcome_runs_v1 r ON r.run_id = e.run_id" + where
            + " ORDER BY r.recorded_at DESC, e.case_id, e.mode, e.step LIMIT ?",
            (*params, limit),
        )
        for row in rows:
            row["evidence"] = json.loads(row.pop("evidence_json"))
            row["provenance"] = json.loads(row.pop("provenance_json"))
        return rows
