"""Offline & Live Evaluation Harness for Extension #1: Lessons Learned Error-Infill.

Supports:
  --mock-mode   Pure-Python offline validation of frontier ingestion, quarantine gates,
                family-grouped split freezing, TTL/package expiry, staged replay export,
                and baseline vs lesson-augmented infill repair comparison.
  --live-url    Paired baseline vs lesson-augmented evaluation against a live NCM daemon's
                ``POST /v1/ncm/infill`` endpoint (with ``X-NCM-No-Log: 1``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence
import urllib.request

_BENCH_DIR = Path(__file__).resolve().parent
_NCM_ROOT = _BENCH_DIR.parent
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.telemetry.knowledge_db import NCMKnowledgeDB  # noqa: E402
from runtime.telemetry.lessons_learned import (  # noqa: E402
    LessonAugmentedInfillRunner,
    LessonsLearnedStore,
    extract_scoped_repair_span,
    normalize_failure_signature,
)
from runtime.engine.verifiers import verify_python_candidate  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pctl(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def build_platform_repair_fixture() -> Dict[str, Any]:
    """Return train repair lessons, disjoint eval repair tasks, and negative quarantine fixtures."""
    train_pairs: List[Dict[str, Any]] = [
        {
            "domain": "core",
            "expert": "core",
            "family_id": "train_boundary_clamp",
            "before_code": (
                "def clamp_score_train(x: float, lo: float = 0.0, hi: float = 100.0) -> float:\n"
                "    if x < lo:\n"
                "        return lo + 1.0\n"
                "    if x > hi:\n"
                "        return hi\n"
                "    return float(x)\n"
            ),
            "after_code": (
                "def clamp_score_train(x: float, lo: float = 0.0, hi: float = 100.0) -> float:\n"
                "    if x < lo:\n"
                "        return float(lo)\n"
                "    if x > hi:\n"
                "        return float(hi)\n"
                "    return float(x)\n"
            ),
            "unit_tests": ["assert clamp_score_train(-5.0) == 0.0", "assert clamp_score_train(105.0) == 100.0", "assert clamp_score_train(42.5) == 42.5"],
            "package_versions": {"ncm_runtime": "3.2.0"},
        },
        {
            "domain": "core",
            "expert": "core",
            "family_id": "train_falsy_coalesce",
            "before_code": (
                "def coalesce_zero_train(val, default):\n"
                "    if not val:\n"
                "        return default\n"
                "    return val\n"
            ),
            "after_code": (
                "def coalesce_zero_train(val, default):\n"
                "    if val is None or val == '':\n"
                "        return default\n"
                "    return val\n"
            ),
            "unit_tests": ["assert coalesce_zero_train(0, 9) == 0", "assert coalesce_zero_train(False, True) is False", "assert coalesce_zero_train(None, 9) == 9"],
            "package_versions": {"ncm_runtime": "3.2.0"},
        },
        {
            "domain": "core",
            "expert": "core",
            "family_id": "train_dict_immutability",
            "before_code": (
                "def put_immutable_train(cfg: dict, key: str, value) -> dict:\n"
                "    cfg[key] = value\n"
                "    return cfg\n"
            ),
            "after_code": (
                "def put_immutable_train(cfg: dict, key: str, value) -> dict:\n"
                "    out = dict(cfg)\n"
                "    out[key] = value\n"
                "    return out\n"
            ),
            "unit_tests": ["orig = {'a': 1}\nres = put_immutable_train(orig, 'b', 2)\nassert res == {'a': 1, 'b': 2} and orig == {'a': 1}"],
            "package_versions": {"ncm_runtime": "3.2.0"},
        },
        {
            "domain": "core",
            "expert": "core",
            "family_id": "train_strict_bool_guard",
            "before_code": (
                "def count_pos_ints_train(items: list) -> int:\n"
                "    return sum(1 for x in items if isinstance(x, int) and x > 0)\n"
            ),
            "after_code": (
                "def count_pos_ints_train(items: list) -> int:\n"
                "    return sum(1 for x in items if isinstance(x, int) and not isinstance(x, bool) and x > 0)\n"
            ),
            "unit_tests": ["assert count_pos_ints_train([True, False, 0, 2, 5]) == 2"],
            "package_versions": {"ncm_runtime": "3.2.0"},
        },
        {
            "domain": "security_sast_hardening",
            "expert": "security_sast_hardening",
            "family_id": "train_path_traversal",
            "before_code": (
                "def safe_rel_train(raw_path: str) -> bool:\n"
                "    s = (raw_path or '').strip()\n"
                "    return bool(s) and not s.startswith('/')\n"
            ),
            "after_code": (
                "def safe_rel_train(raw_path: str) -> bool:\n"
                "    s = (raw_path or '').strip()\n"
                "    if not s or s.startswith(('/', '\\\\')):\n"
                "        return False\n"
                "    parts = [p for p in s.replace('\\\\', '/').split('/') if p and p != '.']\n"
                "    return bool(parts) and '..' not in parts\n"
            ),
            "unit_tests": ["assert safe_rel_train('a/b.json') is True", "assert safe_rel_train('../secret.json') is False", "assert safe_rel_train('/etc/passwd') is False"],
            "package_versions": {"ncm_runtime": "3.2.0"},
        },
        {
            "domain": "regex_parsing",
            "expert": "regex_parsing",
            "family_id": "train_hex_digest_check",
            "before_code": (
                "import re\n"
                "def is_hex64_train(val: str) -> bool:\n"
                "    return isinstance(val, str) and bool(re.match(r'^[0-9a-f]{64}$', val))\n"
            ),
            "after_code": (
                "import re\n"
                "def is_hex64_train(val: str) -> bool:\n"
                "    return isinstance(val, str) and bool(re.fullmatch(r'[0-9a-f]{64}', val))\n"
            ),
            "unit_tests": ["assert is_hex64_train('a' * 64) is True", "assert is_hex64_train(('a' * 64) + '\\n') is False"],
            "package_versions": {"ncm_runtime": "3.2.0"},
        },
    ]

    interval_corpus = _BENCH_DIR / "interval_repair_lessons.json"
    train_pairs.extend(json.loads(interval_corpus.read_text(encoding="utf-8")))

    # Disjoint held-out eval repair tasks (2 per failure family = 12 tasks)
    eval_pairs: List[Dict[str, Any]] = [
        {
            "id": "EXT1-EV-01",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_boundary_clamp",
            "before_code": (
                "def clamp_budget_ratio(val: float, lo: float = 0.0, hi: float = 1.0) -> float:\n"
                "    if val < lo:\n"
                "        return hi\n"
                "    if val > hi:\n"
                "        return lo\n"
                "    return float(val)\n"
            ),
            "after_code": (
                "def clamp_budget_ratio(val: float, lo: float = 0.0, hi: float = 1.0) -> float:\n"
                "    if val < lo:\n"
                "        return float(lo)\n"
                "    if val > hi:\n"
                "        return float(hi)\n"
                "    return float(val)\n"
            ),
            "unit_tests": ["assert clamp_budget_ratio(-0.2) == 0.0", "assert clamp_budget_ratio(1.5) == 1.0", "assert clamp_budget_ratio(0.4) == 0.4"],
        },
        {
            "id": "EXT1-EV-02",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_boundary_clamp",
            "before_code": (
                "def bound_retry_limit(n: int, lo: int = 1, hi: int = 4) -> int:\n"
                "    if n <= lo:\n"
                "        return 0\n"
                "    if n > hi:\n"
                "        return hi\n"
                "    return int(n)\n"
            ),
            "after_code": (
                "def bound_retry_limit(n: int, lo: int = 1, hi: int = 4) -> int:\n"
                "    if n < lo:\n"
                "        return lo\n"
                "    if n > hi:\n"
                "        return hi\n"
                "    return int(n)\n"
            ),
            "unit_tests": ["assert bound_retry_limit(0) == 1", "assert bound_retry_limit(1) == 1", "assert bound_retry_limit(6) == 4"],
        },
        {
            "id": "EXT1-EV-03",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_falsy_coalesce",
            "before_code": (
                "def keep_numeric_setting(val, fallback: int = 10) -> int:\n"
                "    if not val:\n"
                "        return fallback\n"
                "    return int(val)\n"
            ),
            "after_code": (
                "def keep_numeric_setting(val, fallback: int = 10) -> int:\n"
                "    if val is None or val == '':\n"
                "        return fallback\n"
                "    return int(val)\n"
            ),
            "unit_tests": ["assert keep_numeric_setting(0, 10) == 0", "assert keep_numeric_setting(None, 10) == 10", "assert keep_numeric_setting('', 10) == 10"],
        },
        {
            "id": "EXT1-EV-04",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_falsy_coalesce",
            "before_code": (
                "def pick_bool_flag(flag, default: bool = True) -> bool:\n"
                "    if not flag:\n"
                "        return default\n"
                "    return bool(flag)\n"
            ),
            "after_code": (
                "def pick_bool_flag(flag, default: bool = True) -> bool:\n"
                "    if flag is None or flag == '':\n"
                "        return default\n"
                "    return bool(flag)\n"
            ),
            "unit_tests": ["assert pick_bool_flag(False, True) is False", "assert pick_bool_flag(None, True) is True"],
        },
        {
            "id": "EXT1-EV-05",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_dict_immutability",
            "before_code": (
                "def with_status_copy(state: dict, key: str, status: str) -> dict:\n"
                "    state[key] = status\n"
                "    return state\n"
            ),
            "after_code": (
                "def with_status_copy(state: dict, key: str, status: str) -> dict:\n"
                "    out = dict(state)\n"
                "    out[key] = status\n"
                "    return out\n"
            ),
            "unit_tests": ["s = {'P0': 'ok'}\nnxt = with_status_copy(s, 'P1', 'ok')\nassert nxt == {'P0': 'ok', 'P1': 'ok'} and s == {'P0': 'ok'}"],
        },
        {
            "id": "EXT1-EV-06",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_dict_immutability",
            "before_code": (
                "def merge_metadata_copy(meta: dict, extra: dict) -> dict:\n"
                "    meta.update(extra)\n"
                "    return meta\n"
            ),
            "after_code": (
                "def merge_metadata_copy(meta: dict, extra: dict) -> dict:\n"
                "    out = dict(meta)\n"
                "    out.update(extra)\n"
                "    return out\n"
            ),
            "unit_tests": ["m = {'a': 1}\nr = merge_metadata_copy(m, {'b': 2})\nassert r == {'a': 1, 'b': 2} and m == {'a': 1}"],
        },
        {
            "id": "EXT1-EV-07",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_strict_bool_guard",
            "before_code": (
                "def strict_nonneg_int(val) -> bool:\n"
                "    return isinstance(val, int) and val >= 0\n"
            ),
            "after_code": (
                "def strict_nonneg_int(val) -> bool:\n"
                "    return isinstance(val, int) and not isinstance(val, bool) and val >= 0\n"
            ),
            "unit_tests": ["assert strict_nonneg_int(3) is True", "assert strict_nonneg_int(True) is False", "assert strict_nonneg_int(False) is False"],
        },
        {
            "id": "EXT1-EV-08",
            "domain": "core",
            "expert": "core",
            "family_id": "eval_strict_bool_guard",
            "before_code": (
                "def attempt_inc_strict(prev_a, next_a) -> bool:\n"
                "    return isinstance(prev_a, int) and isinstance(next_a, int) and prev_a >= 1 and next_a == prev_a + 1\n"
            ),
            "after_code": (
                "def attempt_inc_strict(prev_a, next_a) -> bool:\n"
                "    return isinstance(prev_a, int) and isinstance(next_a, int) and not isinstance(prev_a, bool) and not isinstance(next_a, bool) and prev_a >= 1 and next_a == prev_a + 1\n"
            ),
            "unit_tests": ["assert attempt_inc_strict(1, 2) is True", "assert attempt_inc_strict(True, 2) is False"],
        },
        {
            "id": "EXT1-EV-09",
            "domain": "security_sast_hardening",
            "expert": "security_sast_hardening",
            "family_id": "eval_path_traversal",
            "before_code": (
                "def is_safe_bundle_path(rel_path: str) -> bool:\n"
                "    s = (rel_path or '').strip()\n"
                "    return bool(s) and not s.startswith('/')\n"
            ),
            "after_code": (
                "def is_safe_bundle_path(rel_path: str) -> bool:\n"
                "    s = (rel_path or '').strip()\n"
                "    if not s or s.startswith(('/', '\\\\')):\n"
                "        return False\n"
                "    parts = [p for p in s.replace('\\\\', '/').split('/') if p and p != '.']\n"
                "    return bool(parts) and '..' not in parts\n"
            ),
            "unit_tests": ["assert is_safe_bundle_path('evidence/P4B/report.json') is True", "assert is_safe_bundle_path('../secret.txt') is False", "assert is_safe_bundle_path('/etc/passwd') is False"],
        },
        {
            "id": "EXT1-EV-10",
            "domain": "security_sast_hardening",
            "expert": "security_sast_hardening",
            "family_id": "eval_path_traversal",
            "before_code": (
                "def safe_artifact_ext(rel_path: str, ext: str) -> bool:\n"
                "    s = (rel_path or '').strip()\n"
                "    return s.endswith('.' + ext)\n"
            ),
            "after_code": (
                "def safe_artifact_ext(rel_path: str, ext: str) -> bool:\n"
                "    s = (rel_path or '').strip()\n"
                "    if not s or s.startswith(('/', '\\\\')):\n"
                "        return False\n"
                "    parts = [p for p in s.replace('\\\\', '/').split('/') if p and p != '.']\n"
                "    return bool(parts) and '..' not in parts and parts[-1].endswith('.' + ext)\n"
            ),
            "unit_tests": ["assert safe_artifact_ext('out/rep.json', 'json') is True", "assert safe_artifact_ext('../rep.json', 'json') is False"],
        },
        {
            "id": "EXT1-EV-11",
            "domain": "regex_parsing",
            "expert": "regex_parsing",
            "family_id": "eval_hex_digest_check",
            "before_code": (
                "import re\n"
                "def valid_sha256_strict(digest: str) -> bool:\n"
                "    return isinstance(digest, str) and bool(re.match(r'^[0-9a-f]{64}$', digest))\n"
            ),
            "after_code": (
                "import re\n"
                "def valid_sha256_strict(digest: str) -> bool:\n"
                "    return isinstance(digest, str) and bool(re.fullmatch(r'[0-9a-f]{64}', digest))\n"
            ),
            "unit_tests": ["assert valid_sha256_strict('f' * 64) is True", "assert valid_sha256_strict(('f' * 64) + '\\n') is False"],
        },
        {
            "id": "EXT1-EV-12",
            "domain": "regex_parsing",
            "expert": "regex_parsing",
            "family_id": "eval_hex_digest_check",
            "before_code": (
                "import re\n"
                "def valid_commit40_strict(rev: str) -> bool:\n"
                "    return isinstance(rev, str) and bool(re.match(r'^[0-9a-f]{40}$', rev))\n"
            ),
            "after_code": (
                "import re\n"
                "def valid_commit40_strict(rev: str) -> bool:\n"
                "    return isinstance(rev, str) and bool(re.fullmatch(r'[0-9a-f]{40}', rev))\n"
            ),
            "unit_tests": ["assert valid_commit40_strict('1' * 40) is True", "assert valid_commit40_strict(('1' * 40) + '\\n') is False"],
        },
    ]

    return {
        "train_pairs": train_pairs,
        "eval_pairs": eval_pairs,
    }


def prepare_eval_workspace(stage_dir: Path, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Populate a platform-shaped DB, ingest train + eval + negative fixtures, freeze splits, and build eval cases."""
    now = time.time() if now_ts is None else float(now_ts)
    db_path = stage_dir / "ext1_knowledge_and_lessons.db"
    if db_path.exists():
        db_path.unlink()

    kdb = NCMKnowledgeDB(db_path)
    store = LessonsLearnedStore(db_path)
    fixture = build_platform_repair_fixture()

    # Record runtime frontier questions: 1 incomplete (must be quarantined) + 1 paired
    kdb.log_frontier_question(
        domain="core",
        header="def incomplete_frontier_fn(x):\n    pass\n",
        reason="AssertionError: incomplete pair test",
        source="runtime_failure",
    )
    kdb.log_frontier_question(
        domain="core",
        header="def paired_frontier_fn(x):\n",
        reason="AssertionError: boundary check",
        source="runtime_failure",
    )

    frontier_res = store.ingest_frontier_repair_pairs(
        kdb,
        [
            {
                "domain": "core",
                "header": "def paired_frontier_fn(x):\n",
                "family_id": "train_frontier_paired",
                "before_code": "def paired_frontier_fn(x):\n    return x\n",
                "after_code": "def paired_frontier_fn(x):\n    return max(0, x)\n",
                "unit_tests": ["assert paired_frontier_fn(-3) == 0", "assert paired_frontier_fn(4) == 4"],
                "package_versions": {"ncm_runtime": "3.2.0"},
                "created_ts": now,
            }
        ],
    )

    # Reject empty-test syntax repair explicitly
    empty_test_res = store.record_verified_repair(
        domain="core",
        family_id="neg_empty_tests",
        before_code="def bad_syntax(x):\n    return x +\n",
        after_code="def bad_syntax(x):\n    return x + 1\n",
        unit_tests=[],
        created_ts=now,
    )

    # Record expired TTL & package-mismatched lessons (must be excluded cleanly)
    ttl_exp_res = store.record_verified_repair(
        domain="core",
        family_id="train_expired_ttl",
        before_code="def exp_fn(x):\n    return x - 1\n",
        after_code="def exp_fn(x):\n    return x + 1\n",
        unit_tests=["assert exp_fn(2) == 3"],
        ttl_seconds=10.0,
        created_ts=now - 100.0,
        package_versions={"ncm_runtime": "3.2.0"},
    )
    pkg_exp_res = store.record_verified_repair(
        domain="core",
        family_id="train_pkg_mismatch",
        before_code="def pkg_fn(x):\n    return x * 2\n",
        after_code="def pkg_fn(x):\n    return x * 3\n",
        unit_tests=["assert pkg_fn(2) == 6"],
        package_versions={"ncm_runtime": "2.9.0"},
        created_ts=now,
    )

    # Record verified train pairs
    train_ingested = []
    for item in fixture["train_pairs"]:
        r = store.record_verified_repair(
            domain=item["domain"],
            family_id=item["family_id"],
            before_code=item["before_code"],
            after_code=item["after_code"],
            unit_tests=item["unit_tests"],
            package_versions=item.get("package_versions"),
            near_dup_group=item.get("near_dup_group"),
            source_provenance=item.get("source_provenance"),
            created_ts=now,
        )
        assert r["accepted"] is True, f"Train pair {item['family_id']} failed verification: {r}"
        train_ingested.append(r)

    # Record eval repair pairs in DB too (to prove freeze_family_splits isolates eval from retrieval & replay)
    eval_cases: List[Dict[str, Any]] = []
    for item in fixture["eval_pairs"]:
        r = store.record_verified_repair(
            domain=item["domain"],
            family_id=item["family_id"],
            before_code=item["before_code"],
            after_code=item["after_code"],
            unit_tests=item["unit_tests"],
            package_versions={"ncm_runtime": "3.2.0"},
            created_ts=now,
        )
        assert r["accepted"] is True, f"Eval pair {item['id']} failed verification: {r}"
        span = extract_scoped_repair_span(item["before_code"], item["after_code"])
        assert span is not None
        before_vr = verify_python_candidate(item["before_code"], unit_tests=item["unit_tests"])
        assert not (before_vr.ast_valid and before_vr.tests_passed)
        eval_cases.append(
            {
                "id": item["id"],
                "expert": item["expert"],
                "family_id": item["family_id"],
                "prefix_code": span["prefix_code"],
                "suffix_code": span["suffix_code"],
                "broken_span": span["broken_span"],
                "repaired_span": span["repaired_span"],
                "unit_tests": item["unit_tests"],
                "before_error": str(before_vr.error or "AssertionError"),
                "failure_signature": normalize_failure_signature(str(before_vr.error or "AssertionError"), domain=item["domain"]),
            }
        )

    eval_fams = {c["family_id"] for c in eval_cases}
    split_manifest = store.freeze_family_splits(eval_families=eval_fams)
    replay_manifest = store.export_staged_replay(
        stage_dir / "staged_replay",
        candidate_version="ext1-lessons-v1",
        active_packages={"ncm_runtime": "3.2.0"},
        now_ts=now,
    )

    return {
        "db_path": db_path,
        "store": store,
        "kdb": kdb,
        "eval_cases": eval_cases,
        "frontier_ingest": frontier_res,
        "empty_test_gate": empty_test_res,
        "ttl_record": ttl_exp_res,
        "pkg_record": pkg_exp_res,
        "split_manifest": split_manifest,
        "replay_manifest": replay_manifest,
        "quarantine_count": len(store.list_quarantined()),
    }


def _http_infill(ncm_url: str, timeout_s: float = 90.0):
    base = ncm_url.rstrip("/")

    def _call(expert: str, prefix_code: str, suffix_code: str, unit_tests: List[str]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{base}/v1/ncm/infill",
            data=json.dumps(
                {
                    "expert": expert,
                    "prefix_code": prefix_code,
                    "suffix_code": suffix_code,
                    "unit_tests": unit_tests,
                    "num_candidates": 4,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return _call


def run_eval(
    *,
    live_url: Optional[str] = None,
    out_path: Optional[Path] = None,
    stage_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    now = time.time()
    owns_tmp = stage_dir is None
    tmp_ctx = tempfile.TemporaryDirectory() if owns_tmp else None
    resolved_stage = Path(tmp_ctx.name) if tmp_ctx is not None else Path(stage_dir)

    try:
        ws = prepare_eval_workspace(resolved_stage, now_ts=now)
        store: LessonsLearnedStore = ws["store"]
        eval_cases: List[Dict[str, Any]] = ws["eval_cases"]
        repaired_by_suffix = {(c["suffix_code"], tuple(c["unit_tests"])): c["repaired_span"] for c in eval_cases}
        broken_by_suffix = {(c["suffix_code"], tuple(c["unit_tests"])): c["broken_span"] for c in eval_cases}

        def _mock_infill(expert: str, prefix_code: str, suffix_code: str, unit_tests: List[str]) -> Dict[str, Any]:
            key = (suffix_code, tuple(unit_tests))
            has_lesson = "# Lesson (" in prefix_code
            mid = repaired_by_suffix[key] if has_lesson else broken_by_suffix[key]
            return {
                "code": prefix_code + mid + suffix_code,
                "latency_ms": 1.2 if has_lesson else 0.9,
            }

        infill_fn = _http_infill(live_url) if live_url else _mock_infill
        runner = LessonAugmentedInfillRunner(store, infill_fn=infill_fn)

        base_rows: List[Dict[str, Any]] = []
        aug_rows: List[Dict[str, Any]] = []
        for case in eval_cases:
            b = runner.run_baseline(case)
            a = runner.run_augmented(
                case,
                active_packages={"ncm_runtime": "3.2.0"},
                excluded_families={case["family_id"]},
                now_ts=now,
                allow_fallback=True,
            )
            base_rows.append({"id": case["id"], "family_id": case["family_id"], "expert": case["expert"], **b})
            aug_rows.append({"id": case["id"], "family_id": case["family_id"], "expert": case["expert"], **a})

        n = len(eval_cases)
        base_pass = sum(1 for r in base_rows if r["passed"])
        aug_pass = sum(1 for r in aug_rows if r["passed"])
        fb_count = sum(1 for r in aug_rows if r.get("used_fallback"))
        hints_applied = sum(1 for r in aug_rows if r.get("hint_applied"))
        pres_ok = all(r["prefix_suffix_preserved"] for r in (base_rows + aug_rows))

        report = {
            "schema_version": 1,
            "mode": "live" if live_url else "mock",
            "generated_at": _utc_now(),
            "gates": {
                "frontier_missing_pair_quarantined": ws["frontier_ingest"]["quarantined"] >= 1,
                "empty_test_repair_rejected": ws["empty_test_gate"]["accepted"] is False
                and ws["empty_test_gate"]["reason"] == "empty_or_skipped_tests_forbidden",
                "held_out_leakage_count": ws["replay_manifest"]["held_out_leakage_count"],
                "skipped_eval_count": ws["replay_manifest"]["skipped_eval_count"],
                "skipped_expired_count": ws["replay_manifest"]["skipped_expired_count"],
                "staged_only": ws["replay_manifest"]["staged_only"],
                "auto_retrain_enabled": ws["replay_manifest"]["auto_retrain_enabled"],
                "exact_prefix_suffix_preserved_all": pres_ok,
            },
            "split_manifest": ws["split_manifest"],
            "replay_manifest": ws["replay_manifest"],
            "comparison": {
                "total_cases": n,
                "baseline_passed": base_pass,
                "baseline_repair_rate_pct": round(100.0 * base_pass / max(1, n), 2),
                "augmented_passed": aug_pass,
                "augmented_repair_rate_pct": round(100.0 * aug_pass / max(1, n), 2),
                "paired_lift_pp": round(100.0 * (aug_pass - base_pass) / max(1, n), 2),
                "hints_applied_count": hints_applied,
                "fallback_count": fb_count,
                "fallback_rate_pct": round(100.0 * fb_count / max(1, n), 2),
                "baseline_p50_ms": _pctl([r["latency_ms"] for r in base_rows], 50.0),
                "baseline_p95_ms": _pctl([r["latency_ms"] for r in base_rows], 95.0),
                "augmented_p50_ms": _pctl([r["latency_ms"] for r in aug_rows], 50.0),
                "augmented_p95_ms": _pctl([r["latency_ms"] for r in aug_rows], 95.0),
            },
            "baseline_rows": base_rows,
            "augmented_rows": aug_rows,
        }
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Extension #1 (Lessons Learned Error-Infill).")
    parser.add_argument("--mock-mode", action="store_true", help="Run offline deterministic infill evaluation")
    parser.add_argument("--live-url", type=str, default=None, help="Live NCM daemon base URL for /v1/ncm/infill")
    parser.add_argument("--out", type=str, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    live = None if args.mock_mode else args.live_url
    rep = run_eval(live_url=live, out_path=Path(args.out) if args.out else None)
    print(json.dumps({"gates": rep["gates"], "comparison": rep["comparison"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
