"""Offline test suite for Extension #1: Lessons Learned Error-Infill."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext1_lessons_infill_eval import run_eval  # noqa: E402
from runtime.telemetry.knowledge_db import NCMKnowledgeDB  # noqa: E402
from runtime.telemetry.lessons_learned import (  # noqa: E402
    LessonAugmentedInfillRunner,
    LessonsLearnedStore,
    extract_scoped_repair_span,
    normalize_failure_signature,
    verify_repair_pair,
)


def test_normalize_failure_signature_and_scoped_span() -> None:
    s1 = normalize_failure_signature(
        'File "C:\\Users\\alice\\AppData\\Local\\Temp\\tmp_9abc\\cand.py", line 14\nAssertionError: 0x00007FF1234',
        domain="core",
    )
    s2 = normalize_failure_signature(
        'File "/tmp/tmp_xyz/cand.py", line 99\nAssertionError: 0xdeadbeef',
        domain="core",
    )
    assert s1["error_type"] == "AssertionError"
    assert s1["signature_key"] == s2["signature_key"]
    assert s1["signature_sha256"] == s2["signature_sha256"]

    before = "def clamp(x):\n    if x < 0:\n        return 1\n    return x\n"
    after = "def clamp(x):\n    if x < 0:\n        return 0\n    return x\n"
    span = extract_scoped_repair_span(before, after)
    assert span is not None
    assert span["prefix_code"] == "def clamp(x):\n    if x < 0:\n"
    assert span["suffix_code"] == "    return x\n"
    assert span["prefix_code"] + span["broken_span"] + span["suffix_code"] == before
    assert span["prefix_code"] + span["repaired_span"] + span["suffix_code"] == after


def test_repair_pair_rejects_empty_tests_noop_before_pass_and_after_fail() -> None:
    before = "def inc(x):\n    return x\n"
    after = "def inc(x):\n    return x + 1\n"

    # Empty or whitespace-only tests forbidden (never accept syntax-only repair)
    res_empty = verify_repair_pair("def inc(x):\n    return x +\n", after, [])
    assert res_empty.verified is False
    assert res_empty.reason == "empty_or_skipped_tests_forbidden"

    res_blank = verify_repair_pair(before, after, ["   "])
    assert res_blank.verified is False
    assert res_blank.reason == "empty_or_skipped_tests_forbidden"

    # Missing pair rejected
    res_missing = verify_repair_pair("", after, ["assert inc(1) == 2"])
    assert res_missing.verified is False
    assert res_missing.reason == "missing_before_or_after_pair"

    # Before code that already passes tests rejected
    res_before_ok = verify_repair_pair(after, "def inc(x):\n    return int(x + 1)\n", ["assert inc(1) == 2"])
    assert res_before_ok.verified is False
    assert res_before_ok.reason == "before_code_did_not_fail"

    # After code that still fails tests rejected
    res_after_fail = verify_repair_pair(before, "def inc(x):\n    return x + 2\n", ["assert inc(1) == 2"])
    assert res_after_fail.verified is False
    assert res_after_fail.reason == "after_code_failed_verification"

    # Valid repair pair passes using platform VerificationResult
    res_ok = verify_repair_pair(before, after, ["assert inc(1) == 2"], domain="core")
    assert res_ok.verified is True
    assert res_ok.before_result is not None and not res_ok.before_result.tests_passed
    assert res_ok.after_result is not None and res_ok.after_result.tests_passed
    assert res_ok.failure_signature is not None and res_ok.failure_signature["error_type"] == "AssertionError"


def test_frontier_quarantine_split_isolation_expiry_and_windows_cleanup() -> None:
    now = 1_800_000_000.0
    # Exercise inside TemporaryDirectory() so Windows SQLite lock leaks raise PermissionError immediately
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        db_path = ws / "ncm_knowledge.db"
        kdb = NCMKnowledgeDB(db_path)
        store = LessonsLearnedStore(db_path)

        # Frontier record lacking before/after pair must be quarantined, never skipped silently
        kdb.log_frontier_question(
            domain="core",
            header="def orphan_fn(x):\n    pass\n",
            reason="AssertionError: orphan",
            source="runtime_failure",
        )
        ing = store.ingest_frontier_repair_pairs(kdb, [])
        assert ing["frontier_scanned"] == 1
        assert ing["quarantined"] == 1
        q_rows = store.list_quarantined()
        assert len(q_rows) == 1
        assert q_rows[0]["reason"] == "frontier_missing_before_after_pair"

        # Empty-test syntax repair must also be quarantined
        bad_syn = store.record_verified_repair(
            domain="core",
            family_id="fam_bad",
            before_code="def f(x):\n    return x +\n",
            after_code="def f(x):\n    return x + 1\n",
            unit_tests=[],
            created_ts=now,
        )
        assert bad_syn["accepted"] is False
        assert bad_syn["reason"] == "empty_or_skipped_tests_forbidden"

        # Active train lesson, near-dup sibling in same family, held-out eval lesson, expired TTL, and pkg mismatch
        r_train = store.record_verified_repair(
            domain="core",
            family_id="fam_clamp_train",
            near_dup_group="dup_clamp",
            before_code="def clamp_a(x):\n    if x < 0:\n        return 1\n    return x\n",
            after_code="def clamp_a(x):\n    if x < 0:\n        return 0\n    return x\n",
            unit_tests=["assert clamp_a(-1) == 0", "assert clamp_a(2) == 2"],
            package_versions={"ncm_runtime": "3.2.0"},
            created_ts=now,
        )
        assert r_train["accepted"] is True

        r_eval = store.record_verified_repair(
            domain="core",
            family_id="fam_eval_heldout",
            near_dup_group="dup_eval",
            before_code="def eval_hold(x):\n    if x < 0:\n        return 9\n    return x\n",
            after_code="def eval_hold(x):\n    if x < 0:\n        return 0\n    return x\n",
            unit_tests=["assert eval_hold(-2) == 0"],
            package_versions={"ncm_runtime": "3.2.0"},
            created_ts=now,
        )
        assert r_eval["accepted"] is True

        r_ttl = store.record_verified_repair(
            domain="core",
            family_id="fam_ttl_expired",
            before_code="def ttl_fn(x):\n    return x - 1\n",
            after_code="def ttl_fn(x):\n    return x + 1\n",
            unit_tests=["assert ttl_fn(1) == 2"],
            ttl_seconds=30.0,
            created_ts=now - 100.0,
            package_versions={"ncm_runtime": "3.2.0"},
        )
        assert r_ttl["accepted"] is True

        r_pkg = store.record_verified_repair(
            domain="core",
            family_id="fam_pkg_old",
            before_code="def pkg_old(x):\n    return x\n",
            after_code="def pkg_old(x):\n    return x * 2\n",
            unit_tests=["assert pkg_old(3) == 6"],
            package_versions={"ncm_runtime": "2.5.0"},
            created_ts=now,
        )
        assert r_pkg["accepted"] is True

        split_info = store.freeze_family_splits(eval_families={"fam_eval_heldout"})
        assert split_info["held_out_family_overlap"] == 0
        assert "fam_eval_heldout" in split_info["eval_families"]
        rerun = store.freeze_family_splits(eval_families=set())
        assert rerun["eval_families"] == split_info["eval_families"]

        # Held-out eval lesson, expired TTL lesson, and mismatched package lesson must NOT be retrieved
        hits = store.retrieve_lessons(
            "AssertionError",
            "def probe_clamp(x):\n    if x < 0:\n",
            "    return x\n",
            domain="core",
            active_packages={"ncm_runtime": "3.2.0"},
            now_ts=now,
            top_k=10,
            min_score=0.05,
        )
        hit_fams = {h["family_id"] for h in hits}
        assert "fam_eval_heldout" not in hit_fams
        assert "fam_ttl_expired" not in hit_fams
        assert "fam_pkg_old" not in hit_fams
        assert "fam_clamp_train" in hit_fams

        # Replay export excludes held-out eval + expired/incompatible lessons and keeps auto-retrain disabled
        rep = store.export_staged_replay(
            ws / "staged_replay",
            candidate_version="ext1-test-v1",
            active_packages={"ncm_runtime": "3.2.0"},
            now_ts=now,
        )
        assert rep["staged_only"] is True
        assert rep["auto_retrain_enabled"] is False
        assert rep["auto_reload_enabled"] is False
        assert rep["held_out_leakage_count"] == 0
        assert rep["exported_count"] == 1
        assert rep["skipped_eval_count"] == 1
        assert rep["skipped_expired_count"] == 2
        exported = [json.loads(ln) for ln in Path(rep["replay_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [row["family_id"] for row in exported] == ["fam_clamp_train"]


def test_prefix_suffix_tamper_detection_and_mock_eval_e2e(tmp_path: Path) -> None:
    store = LessonsLearnedStore(tmp_path / "runner.db")
    case = {
        "id": "C1",
        "expert": "core",
        "family_id": "fam_c1",
        "prefix_code": "def f(x):\n",
        "suffix_code": "    return y\n",
        "unit_tests": ["assert f(1) == 2"],
        "before_error": "AssertionError",
    }

    def _tampering_infill(expert: str, prefix: str, suffix: str, tests):
        return {"code": "# tampered prefix\n    y = x + 1\n" + suffix, "latency_ms": 1.0}

    runner = LessonAugmentedInfillRunner(store, infill_fn=_tampering_infill)
    bad = runner.run_baseline(case)
    assert bad["passed"] is False
    assert bad["prefix_suffix_preserved"] is False
    assert bad["error"] == "prefix_or_suffix_preservation_failed"

    rep = run_eval(out_path=tmp_path / "ext1_mock.json", stage_dir=tmp_path / "stage")
    assert rep["mode"] == "mock"
    assert rep["gates"]["frontier_missing_pair_quarantined"] is True
    assert rep["gates"]["empty_test_repair_rejected"] is True
    assert rep["gates"]["held_out_leakage_count"] == 0
    corpus_path = Path(__file__).resolve().parents[1] / "benchmarks" / "interval_repair_lessons.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    exported = [json.loads(line) for line in Path(rep["replay_manifest"]["replay_path"]).read_text(encoding="utf-8").splitlines()]
    by_family = {row["family_id"]: row for row in exported}
    for lesson in corpus:
        row = by_family[lesson["family_id"]]
        assert row["split"] == "train"
        assert row["source_provenance"] == lesson["source_provenance"]
    assert rep["gates"]["staged_only"] is True
    assert rep["gates"]["auto_retrain_enabled"] is False
    assert rep["gates"]["exact_prefix_suffix_preserved_all"] is True
    assert rep["comparison"]["total_cases"] == 12
    assert rep["comparison"]["baseline_passed"] == 0
    hinted = rep["comparison"]["hints_applied_count"]
    assert 0 < hinted < rep["comparison"]["total_cases"]
    assert rep["comparison"]["augmented_passed"] == hinted


def test_generic_failure_cannot_retrieve_an_unrelated_repair(tmp_path: Path) -> None:
    store = LessonsLearnedStore(tmp_path / "lessons.db")
    lesson = store.record_verified_repair(
        domain="core",
        family_id="numeric_floor",
        before_code="def clamp_rate(rate):\n    return rate\n",
        after_code="def clamp_rate(rate):\n    return max(0, rate)\n",
        unit_tests=["assert clamp_rate(-1) == 0"],
    )
    assert lesson["accepted"]
    store.freeze_family_splits(eval_families=set())
    context = (
        'def inside_shift(start, end, instant):\n'
        '    """Return whether the instant is in the half-open window."""\n'
    )
    case = {
        "expert": "core",
        "prefix_code": context,
        "suffix_code": "",
        "unit_tests": ["assert inside_shift(4, 6, 4)"],
        "before_error": "AssertionError",
    }

    def infill(expert, prefix, suffix, tests):
        assert prefix == context
        return {"code": prefix + "    return start <= instant < end\n" + suffix}

    runner = LessonAugmentedInfillRunner(store, infill_fn=infill)
    outcome = runner.run_augmented(case)
    assert outcome["passed"] and not outcome["hint_applied"]
    hits = store.retrieve_lessons(
        "AssertionError", "def clamp_rate_probe(rate):\n", "", domain="core",
    )
    assert [hit["lesson_id"] for hit in hits] == [lesson["lesson_id"]]


def test_retrieval_checks_default_return_and_error_contracts(tmp_path: Path) -> None:
    store = LessonsLearnedStore(tmp_path / "contracts.db")
    examples = (
        (
            "clamp",
            'def clamp_overlap_length(value, lower, upper):\n'
            '    """Return the numeric value clamped between the bounds."""\n',
            "    if value > upper:\n        return value\n    return max(lower, value)\n",
            "    if value > upper:\n        return upper\n    return max(lower, value)\n",
            ["assert clamp_overlap_length(8, 2, 5) == 5"],
        ),
        (
            "overlap_measure",
            'def overlap_length_example(a_start, a_end, b_start, b_end):\n'
            '    """Return the overlap length. For disjoint spans return 0."""\n',
            "    return min(a_end, b_end) - max(a_start, b_start)\n",
            "    length = min(a_end, b_end) - max(a_start, b_start)\n"
            "    return length if length > 0 else 0\n",
            ["assert overlap_length_example(0, 1, 2, 3) == 0", "assert overlap_length_example(0, 3, 2, 4) == 1"],
        ),
        (
            "predicate",
            'def interval_contains_example(start, end):\n'
            '    """Return True iff an interval is ordered. Return False for invalid bounds."""\n',
            "    return True\n",
            "    return start <= end\n",
            ["assert interval_contains_example(2, 1) is False", "assert interval_contains_example(1, 2) is True"],
        ),
        (
            "raises",
            'def interval_contains_strict(start, end):\n'
            '    """Return True for valid bounds. Raise ValueError for an invalid interval."""\n',
            "    return start <= end\n",
            "    if start > end:\n        raise ValueError('invalid bounds')\n    return True\n",
            ["try:\n    interval_contains_strict(2, 1)\nexcept ValueError:\n    rejected = True\n"
             "else:\n    rejected = False\nassert rejected"],
        ),
    )
    for family, prefix, broken, fixed, checks in examples:
        result = store.record_verified_repair(
            domain="core", family_id=family, before_code=prefix + broken, after_code=prefix + fixed,
            unit_tests=checks,
        )
        assert result["accepted"]
    store.freeze_family_splits(eval_families=set())

    length_context = (
        'def requested_overlap_length(a_start, a_end, b_start, b_end):\n'
        '    """Return the length of the overlap. Disjoint spans have an overlap length of 0."""\n'
    )
    length_cases = ["assert requested_overlap_length(0, 1, 2, 3) == 0"]
    hits = store.retrieve_lessons("AssertionError", length_context, "", domain="core", unit_tests=length_cases)
    assert [hit["family_id"] for hit in hits] == ["overlap_measure"]

    predicate_context = (
        'def requested_interval_contains(start, end):\n'
        '    """Return True iff the interval is ordered. Return False for invalid bounds."""\n'
    )
    case = {"prefix_code": predicate_context, "suffix_code": "", "expert": "core",
            "before_error": "AssertionError", "unit_tests": ["assert requested_interval_contains(1, 2) is True"]}
    hits = store.retrieve_lessons("AssertionError", predicate_context, "", domain="core", unit_tests=case["unit_tests"])
    assert [hit["family_id"] for hit in hits] == ["predicate"]
    strict_context = predicate_context.replace("Return False for invalid bounds.", "Raise ValueError for invalid bounds.")
    hits = store.retrieve_lessons("AssertionError", strict_context, "", domain="core", unit_tests=case["unit_tests"])
    assert [hit["family_id"] for hit in hits] == ["raises"]

    def infill(expert, prefix, suffix, tests):
        if prefix.startswith("# Lesson"):
            assert "Expected contract: return bool; on failure return False" in prefix
            return {"code": prefix + "    if start > end:\n        raise AssertionError('bad bounds')\n    return True\n"}
        return {"code": prefix + "    return start <= end\n"}

    runner = LessonAugmentedInfillRunner(store, infill_fn=infill)
    outcome = runner.run_augmented(case, allow_fallback=False)
    assert outcome["hint_applied"] and not outcome["passed"]
    assert outcome["error"] == "repair_error_contract_conflict"
    outcome = runner.run_augmented(case)
    assert outcome["passed"] and outcome["used_fallback"] and outcome["prefix_suffix_preserved"]



def test_retrieval_requires_evidence_for_explicit_invalid_input_policy(tmp_path: Path) -> None:
    from runtime.telemetry.repair_contract import request_contract

    prefix = (
        'def reading_within_tolerance(reading, target, tolerance):\n'
        '    """Return True when the absolute reading difference is within tolerance.\n'
        '    Unusable inputs (None, non-numeric values, booleans, NaN, or a negative tolerance)\n'
        '    return False instead of raising TypeError.\n'
        '    """\n'
    )
    public = ["assert reading_within_tolerance(6, 5, 1) is True"]
    invalid = [
        "assert reading_within_tolerance(None, 5, 1) is False",
        "assert reading_within_tolerance('six', 5, 1) is False",
        "assert reading_within_tolerance(True, 1, 1) is False",
        "assert reading_within_tolerance(float('nan'), 5, 1) is False",
        "assert reading_within_tolerance(6, 5, tolerance=-1) is False",
    ]
    expected = request_contract(prefix, public)
    assert expected.returns == {"bool"}
    assert expected.errors == frozenset()
    assert expected.fallback == "false"
    assert expected.rejected_inputs == {"none", "non_numeric", "bool", "nan", "negative"}
    mixed = prefix.replace(
        'instead of raising TypeError.', 'rather than raising TypeError. Raise ValueError for incompatible units.'
    )
    assert request_contract(mixed, public).errors == {"ValueError"}

    store = LessonsLearnedStore(tmp_path / "tolerance.db")
    incomplete = prefix.replace(
        '    Unusable inputs (None, non-numeric values, booleans, NaN, or a negative tolerance)\n'
        '    return False instead of raising TypeError.\n', ''
    )
    fixed = "    return abs(reading - target) <= tolerance\n"
    validated = (
        "    if any(type(value) not in (int, float) or value != value for value in (reading, target, tolerance)):\n"
        "        return False\n"
        "    return tolerance >= 0 and abs(reading - target) <= tolerance\n"
    )
    for family, context, repair, tests in (
        ("implicit_types", incomplete, fixed, public),
        ("untested_policy", prefix, fixed, public),
        ("verified_policy", prefix, validated, public + invalid),
    ):
        result = store.record_verified_repair(
            domain="core", family_id=family, before_code=context + "    return False\n",
            after_code=context + repair, unit_tests=tests,
        )
        assert result["accepted"]
    store.freeze_family_splits(eval_families=set())

    hits = store.retrieve_lessons("AssertionError", prefix, "", domain="core", unit_tests=public)
    assert [hit["family_id"] for hit in hits] == ["verified_policy"]
    hits = store.retrieve_lessons(
        "AssertionError", prefix, "", domain="core", unit_tests=public, excluded_families={"verified_policy"}
    )
    assert hits == []
