"""P3 Specialist Qualification, Incumbent Non-Regression, Auto-Router & Rollback Harness.

Implements the Phase P3 live and ``--mock-mode`` verification pipeline:
  1. Validates formal ``project_sme_qa`` v1.0.0 request & pinned Harvester ``R-2026-12-05`` release.
  2. Builds repo-owned approved SME corpus (disjoint from blind evaluation) + verified Harvester
     Python slice -> freezes ``train.jsonl`` / ``dev.jsonl`` / ``corpus_manifest.json`` with 0 leakage.
  3. Trains ``project_sme_qa`` v1.0.0 LoRA adapter into a staged output directory (idle GPU).
  4. Launches the live NCM daemon on ``registry_v32_15b_27experts.json`` and evaluates:
     - Baseline (``unit_test_synth``) on ``eval_p3_sme_blind_36.jsonl`` (36 cases, 4 families).
     - Stage A: Retrieval-backed SME (``RetrievalBackedSMEHelper`` + ``unit_test_synth``).
     - Baseline Wave-2 incumbent suite (``eval_v32_wave2_70.jsonl``, 70 tasks).
  5. Atomically stages ``staged_registry_v32_28experts_shadow.json`` (candidate -> shadow), triggers
     ``POST /v1/ncm/reload`` to load all 28 experts under the 2.5 GiB cap, and evaluates:
     - Stage B: Fresh LoRA adapter (``project_sme_qa``) on ``eval_p3_sme_blind_36.jsonl``.
     - Shadow Wave-2 incumbent suite (70 tasks) for <=2.0 pp non-regression verification.
     - Live ``auto_router`` vs ``oracle_routed`` remediation check on the 12 cluster-ablation tasks.
  6. Executes verified live reload rollback back to immutable ``registry_v32_15b_27experts.json``
     (SHA-256 parity + candidate removal + post-rollback generation probe).
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

_BENCH_DIR = Path(__file__).resolve().parent
_NCM_ROOT = _BENCH_DIR.parent
for _p in (str(_BENCH_DIR), str(_NCM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_p2_architect_qualification import (  # noqa: E402
    paired_family_bootstrap_ci,
    sample_gpu_memory,
)
from run_p2_cluster_ablation import _collect_step_code, _default_oracle_steps, _grade_python, _review_ok, _tasks_for, STYLES  # noqa: E402
from training.specialist_factory import (  # noqa: E402
    DEFAULT_PROMOTION_THRESHOLDS,
    PINNED_HARVESTER_COMMIT,
    PINNED_HARVESTER_RELEASE,
    PINNED_HARVESTER_ZIP_SHA256,
    AdapterRegistryManager,
    RetrievalBackedSMEHelper,
    canonical_lf_sha256,
    promote_and_freeze_corpus,
    validate_specialist_request,
    verify_harvester_release,
)

DEFAULT_HARVESTER_RELEASE_DIR = Path(r"C:\Git\DatasetHarvester_Ops\release\R-2026-12-05")
DEFAULT_BASE_REGISTRY = _NCM_ROOT / "config" / "registry_v32_15b_27experts.json"
DEFAULT_BLIND_36 = _BENCH_DIR / "eval_p3_sme_blind_36.jsonl"
DEFAULT_WAVE2_70 = _BENCH_DIR / "eval_v32_wave2_70.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_json(
    url: str,
    payload: Optional[Mapping[str, Any]] = None,
    *,
    method: Optional[str] = None,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    headers: Dict[str, str] = {}
    data: Optional[bytes] = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["X-NCM-No-Log"] = "1"
    req_method = method or ("POST" if payload is not None else "GET")
    req = urllib.request.Request(url, data=data, headers=headers, method=req_method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def build_project_sme_request() -> Dict[str, Any]:
    """Formal capability-gap request for P3 pilot specialist ``project_sme_qa``."""
    return {
        "adapter_id": "project_sme_qa",
        "adapter_version": "1.0.0",
        "owner_role": "project_sme_qa_lead",
        "requirement_ids": ["EC-05", "EC-06"],
        "verification_ids": ["VC-05", "VC-06"],
        "compatible_base": "checkpoints/coder_15b_instruct/base",
        "baseline_specialist": "unit_test_synth",
        "verifier_type": "unit_test_synth",
        "evaluation_owner": "ncm-qaqc",
        "critical_acceptance_need": True,
        "failure_families": [
            "contract_boundary_oracle",
            "defect_injection_detection",
            "provenance_and_gate_audit",
            "regression_and_rollback_checks",
        ],
        "positive_examples": [
            {
                "header": "# Pytest: Test clamp_score(x, lo=0.0, hi=100.0) clamping extremes and preserving mid.\ndef test_clamp_score():",
                "full_code": (
                    "# Pytest: Test clamp_score(x, lo=0.0, hi=100.0) clamping extremes and preserving mid.\n"
                    "def test_clamp_score():\n"
                    "    assert clamp_score(-5.0) == 0.0\n"
                    "    assert clamp_score(42.5) == 42.5\n"
                    "    assert clamp_score(120.0) == 100.0"
                ),
            }
        ],
        "refusal_examples": [
            {
                "header": "# Pytest: Unspecified empty contract with no function target.\ndef test_empty():",
                "reason": "insufficient contract specification",
            }
        ],
        "sources": [
            f"harvester:{PINNED_HARVESTER_RELEASE}:python",
            "repo_sme_approved_oracles_v1",
        ],
        "budget": {
            "max_samples": 320,
            "max_epochs": 2,
            "max_vram_gib": 2.5,
        },
        "promotion_criteria": dict(DEFAULT_PROMOTION_THRESHOLDS),
    }


def build_sme_retrieval_kb() -> List[Dict[str, Any]]:
    """Repo-owned approved SME reference patterns (disjoint from all 36 blind cases)."""
    return [
        {
            "id": "SME-PAT-BOUNDARY",
            "family": "contract_boundary_oracle",
            "title": "Boundary clamping, invalid inputs, and traversal rejection",
            "pattern": "Always test valid mid-point, exact boundary (==), out-of-range/zero/negative, and invalid-type inputs (e.g., bool vs int).",
        },
        {
            "id": "SME-PAT-DEFECT",
            "family": "defect_injection_detection",
            "title": "Mutation, falsy zero/False, off-by-one slice, and clean controls",
            "pattern": "Assert original containers stay unchanged, preserve 0 and False in coalescing, test full slice length [:k] and <= tolerance boundaries.",
        },
        {
            "id": "SME-PAT-PROVENANCE",
            "family": "provenance_and_gate_audit",
            "title": "Exact keysets, empty licenses, disjoint sets, and threshold operators",
            "pattern": "Include negative control with extra dict key, blank license '', overlapping hash in disjoint check, and single-failing-gate test (>= vs >).",
        },
        {
            "id": "SME-PAT-ROLLBACK",
            "family": "regression_and_rollback_checks",
            "title": "Reload rollback SHA equality, staged dir separation, and non-regression asymmetry",
            "pattern": "Verify candidate removal + exact SHA match on rollback, test positive improvement passes non-regression, and reject missing files or .tmp leftovers.",
        },
    ]


def build_repo_sme_training_records() -> List[Dict[str, Any]]:
    """Generate repo-owned approved SME oracle examples (disjoint from ``eval_p3_sme_blind_36.jsonl``)."""
    specs: List[Tuple[str, str, str, List[str]]] = [
        # Group A: boundary & clamping
        (
            "sme_train_clamp_score",
            "# Pytest: Test clamp_score(x, lo=0.0, hi=100.0) clamping values below lo, inside [lo, hi], and above hi.\ndef test_clamp_score():",
            "    assert clamp_score(-1.0) == 0.0\n    assert clamp_score(55.5) == 55.5\n    assert clamp_score(105.0) == 100.0\n    assert clamp_score(0.0) == 0.0\n    assert clamp_score(100.0) == 100.0",
            [],
        ),
        (
            "sme_train_parse_tag_pair",
            "# Pytest: Test parse_tag_pair(raw) splitting 'MAJOR.MINOR' ints or returning None on malformed/negative input.\ndef test_parse_tag_pair():",
            "    assert parse_tag_pair('2.10') == (2, 10)\n    assert parse_tag_pair('0.0') == (0, 0)\n    assert parse_tag_pair('2.-1') is None\n    assert parse_tag_pair('abc') is None",
            [],
        ),
        (
            "sme_train_relpath_safe",
            "# Pytest: Test relpath_safe(path, ext) rejecting '..' segments and verifying normalized suffix '.' + ext.\ndef test_relpath_safe():",
            "    assert relpath_safe('dir/mod.json', 'json') is True\n    assert relpath_safe('dir/../secret.json', 'json') is False\n    assert relpath_safe('dir/mod.txt', 'json') is False",
            [],
        ),
        (
            "sme_train_votes_quorum",
            "# Pytest: Test votes_quorum(tally, min_yes) returning False when min_yes <= 0 else truthy count >= min_yes.\ndef test_votes_quorum():",
            "    assert votes_quorum({'a': True, 'b': True}, 2) is True\n    assert votes_quorum({'a': True, 'b': False}, 2) is False\n    assert votes_quorum({'a': True}, 0) is False",
            [],
        ),
        (
            "sme_train_tok_fit",
            "# Pytest: Test tok_fit(used, limit, pad=1) enforcing used>=0, limit>0, and used+pad<=limit.\ndef test_tok_fit():",
            "    assert tok_fit(255, 256, 1) is True\n    assert tok_fit(256, 256, 1) is False\n    assert tok_fit(-2, 256, 1) is False",
            [],
        ),
        (
            "sme_train_union_tokens",
            "# Pytest: Test union_tokens(left, right) returning sorted unique stripped lowercase non-empty tokens.\ndef test_union_tokens():",
            "    assert union_tokens(['BSD'], [' MIT ', '']) == ['bsd', 'mit']\n    assert union_tokens([], []) == []",
            [],
        ),
        (
            "sme_train_crlf_hash",
            "# Pytest: Test crlf_hash(blob) normalizing CRLF bytes to LF prior to SHA-256 hex hashing.\ndef test_crlf_hash():",
            "    assert crlf_hash(b'line1\\r\\nline2') == crlf_hash(b'line1\\nline2')\n    assert len(crlf_hash(b'abc')) == 64",
            [],
        ),
        (
            "sme_train_int_guard",
            "# Pytest: Test int_guard(val, lo=1, hi=4) clamping int range and raising ValueError on non-int or bool.\ndef test_int_guard():",
            "    assert int_guard(0) == 1\n    assert int_guard(8) == 4\n    try:\n        int_guard(False)\n        raise AssertionError('bool must raise ValueError')\n    except ValueError:\n        pass",
            [],
        ),
        (
            "sme_train_fsm_step",
            "# Pytest: Test fsm_step(src, dst) allowing only draft->review, review->approved/rejected, approved->rejected.\ndef test_fsm_step():",
            "    assert fsm_step('draft', 'review') is True\n    assert fsm_step('review', 'approved') is True\n    assert fsm_step('draft', 'approved') is False",
            [],
        ),
        # Group B: off-by-one, mutation, falsy, clean controls
        (
            "sme_train_take_prefix",
            "# Pytest: Test take_prefix(seq, k) returning exact first k items and [] for k <= 0.\ndef test_take_prefix():",
            "    assert take_prefix([10, 20, 30], 2) == [10, 20]\n    assert take_prefix([10], 4) == [10]\n    assert take_prefix([10, 20], 0) == []",
            [],
        ),
        (
            "sme_train_group_match",
            "# Pytest: Test group_match(name, valid_names) normalizing strip().lower() against lowercase valid set.\ndef test_group_match():",
            "    assert group_match(' QA_QC ', {'qa_qc'}) is True\n    assert group_match('unknown', {'qa_qc'}) is False",
            [],
        ),
        (
            "sme_train_strict_inc",
            "# Pytest: Test strict_inc(prev_i, next_i) enforcing prev_i >= 0 and next_i > prev_i.\ndef test_strict_inc():",
            "    assert strict_inc(1, 2) is True\n    assert strict_inc(3, 3) is False\n    assert strict_inc(-1, 1) is False",
            [],
        ),
        (
            "sme_train_approx_eq",
            "# Pytest: Test approx_eq(x, y, eps=1e-5) returning True iff abs(x - y) <= eps.\ndef test_approx_eq():",
            "    assert approx_eq(2.0, 2.25, 0.25) is True\n    assert approx_eq(2.0, 2.5, 0.25) is False",
            [],
        ),
        (
            "sme_train_keep_defined",
            "# Pytest: Test keep_defined(val, default) returning val unless None or '', preserving 0 and False.\ndef test_keep_defined():",
            "    assert keep_defined(0, 5) == 0\n    assert keep_defined(False, True) is False\n    assert keep_defined('', 'd') == 'd'\n    assert keep_defined(None, 'd') == 'd'",
            [],
        ),
        (
            "sme_train_clone_set",
            "# Pytest: Test clone_set(mapping, k, v) returning updated dict copy without mutating mapping.\ndef test_clone_set():",
            "    base = {'k1': 10}\n    nxt = clone_set(base, 'k2', 20)\n    assert nxt == {'k1': 10, 'k2': 20}\n    assert base == {'k1': 10}",
            [],
        ),
        (
            "sme_train_pct_ratio",
            "# Pytest: Test pct_ratio(num, den) returning 0.0 when den <= 0 else num / den (clean control).\ndef test_pct_ratio():",
            "    assert pct_ratio(1, 4) == 0.25\n    assert pct_ratio(1, 0) == 0.0",
            [],
        ),
        (
            "sme_train_drop_tag",
            "# Pytest: Test drop_tag(text, prefix) removing a single matching leading prefix else text (clean control).\ndef test_drop_tag():",
            "    assert drop_tag('p3_sme', 'p3_') == 'sme'\n    assert drop_tag('sme', 'p3_') == 'sme'",
            [],
        ),
        (
            "sme_train_unique_sort",
            "# Pytest: Test unique_sort(vals) returning sorted unique list including empty list (clean control).\ndef test_unique_sort():",
            "    assert unique_sort([9, 2, 9, 4]) == [2, 4, 9]\n    assert unique_sort([]) == []",
            [],
        ),
        # Group C: provenance & gate audit
        (
            "sme_train_sha_dict_match",
            "# Pytest: Test sha_dict_match(want, got) requiring equal keys and matching 64-char SHA-256 digests.\ndef test_sha_dict_match():",
            "    d = 'b' * 64\n    assert sha_dict_match({'x': d}, {'x': d}) is True\n    assert sha_dict_match({'x': d}, {'x': d, 'y': d}) is False",
            [],
        ),
        (
            "sme_train_spdx_ok",
            "# Pytest: Test spdx_ok(lic, allow_list) rejecting empty string and verifying normalized lowercase membership.\ndef test_spdx_ok():",
            "    assert spdx_ok('Apache-2.0', {'apache-2.0', 'mit'}) is True\n    assert spdx_ok('', {'mit', ''}) is False\n    assert spdx_ok('gpl-3.0', {'mit'}) is False",
            [],
        ),
        (
            "sme_train_sets_disjoint",
            "# Pytest: Test sets_disjoint(a, b) returning True iff intersection is empty.\ndef test_sets_disjoint():",
            "    assert sets_disjoint(['h1'], ['h2']) is True\n    assert sets_disjoint(['h1', 'h2'], ['h2']) is False",
            [],
        ),
        (
            "sme_train_freshness_gate",
            "# Pytest: Test freshness_gate(mode_str, verified) requiring verified=True whenever 'passthrough' in mode_str.\ndef test_freshness_gate():",
            "    assert freshness_gate('passthrough', True) is True\n    assert freshness_gate('passthrough', False) is False\n    assert freshness_gate('checked', False) is True",
            [],
        ),
        (
            "sme_train_disjoint_buckets",
            "# Pytest: Test disjoint_buckets(train_ids, val_ids) requiring non-empty disjoint groups.\ndef test_disjoint_buckets():",
            "    assert disjoint_buckets(['s1'], ['s2']) is True\n    assert disjoint_buckets(['s1', 's2'], ['s2']) is False\n    assert disjoint_buckets([], ['s2']) is False",
            [],
        ),
        (
            "sme_train_promo_all",
            "# Pytest: Test promo_all(score, lift, reg) checking score>=85.0, lift>=5.0, reg<=2.0.\ndef test_promo_all():",
            "    assert promo_all(88.0, 6.0, 1.0) is True\n    assert promo_all(90.0, 2.0, 0.0) is False\n    assert promo_all(80.0, 8.0, 0.0) is False\n    assert promo_all(90.0, 8.0, 3.0) is False",
            [],
        ),
        (
            "sme_train_min_eval_floor",
            "# Pytest: Test min_eval_floor(count, fam_count) checking count >= 30 and fam_count >= 3.\ndef test_min_eval_floor():",
            "    assert min_eval_floor(30, 3) is True\n    assert min_eval_floor(28, 3) is False\n    assert min_eval_floor(36, 2) is False",
            [],
        ),
        (
            "sme_train_target_aligned",
            "# Pytest: Test target_aligned(hdr, code) requiring code starts with hdr.rstrip() and has non-empty completion.\ndef test_target_aligned():",
            "    assert target_aligned('def g():', 'def g():\\n    return 2') is True\n    assert target_aligned('def g():', 'def g():') is False\n    assert target_aligned('def g():', 'def h():\\n    return 2') is False",
            [],
        ),
        (
            "sme_train_fp_bound",
            "# Pytest: Test fp_bound(rate, ceiling=10.0) enforcing 0.0 <= rate <= ceiling.\ndef test_fp_bound():",
            "    assert fp_bound(0.0) is True\n    assert fp_bound(10.0) is True\n    assert fp_bound(-0.5) is False\n    assert fp_bound(12.0) is False",
            [],
        ),
        # Group D: rollback, staging, non-regression
        (
            "sme_train_reloaded_clean",
            "# Pytest: Test reloaded_clean(orig_sha, cur_sha, active, cand) requiring equal SHA and cand not in active.\ndef test_reloaded_clean():",
            "    assert reloaded_clean('s1', 's1', ['core'], 'new_exp') is True\n    assert reloaded_clean('s1', 's1', ['core', 'new_exp'], 'new_exp') is False\n    assert reloaded_clean('s1', 's2', ['core'], 'new_exp') is False",
            [],
        ),
        (
            "sme_train_dir_distinct",
            "# Pytest: Test dir_distinct(old_d, new_d) verifying resolved Path inequality.\ndef test_dir_distinct():",
            "    assert dir_distinct('/var/a', '/var/b') is True\n    assert dir_distinct('/var/a', '/var/a/.') is False",
            [],
        ),
        (
            "sme_train_staged_safe",
            "# Pytest: Test staged_safe(did_reload, stage_mode) returning False when stage_mode and did_reload are both True.\ndef test_staged_safe():",
            "    assert staged_safe(False, True) is True\n    assert staged_safe(True, True) is False\n    assert staged_safe(True, False) is True",
            [],
        ),
        (
            "sme_train_mem_budget",
            "# Pytest: Test mem_budget(gib, cap=2.5) enforcing 0.0 < gib <= cap.\ndef test_mem_budget():",
            "    assert mem_budget(2.5, 2.5) is True\n    assert mem_budget(2.7, 2.5) is False\n    assert mem_budget(0.0, 2.5) is False",
            [],
        ),
        (
            "sme_train_roster_healthy",
            "# Pytest: Test roster_healthy(n_ok, n_want, missing) checking n_ok == n_want and empty missing list.\ndef test_roster_healthy():",
            "    assert roster_healthy(27, 27, []) is True\n    assert roster_healthy(27, 27, ['m']) is False\n    assert roster_healthy(25, 27, []) is False",
            [],
        ),
        (
            "sme_train_no_log_delta",
            "# Pytest: Test no_log_delta(n0, n1) enforcing n1 == n0.\ndef test_no_log_delta():",
            "    assert no_log_delta(10, 10) is True\n    assert no_log_delta(10, 11) is False",
            [],
        ),
        (
            "sme_train_reg_drop_ok",
            "# Pytest: Test reg_drop_ok(base, cand, max_drop=2.0) allowing improvements and drops <= max_drop.\ndef test_reg_drop_ok():",
            "    assert reg_drop_ok(75.0, 88.0, 2.0) is True\n    assert reg_drop_ok(75.0, 73.0, 2.0) is True\n    assert reg_drop_ok(75.0, 72.0, 2.0) is False",
            [],
        ),
        (
            "sme_train_signs_complete",
            "# Pytest: Test signs_complete(qa, aud, arch, gates) requiring all four True.\ndef test_signs_complete():",
            "    assert signs_complete(True, True, True, True) is True\n    assert signs_complete(True, True, False, True) is False",
            [],
        ),
        (
            "sme_train_no_tmp_left",
            "# Pytest: Test no_tmp_left(files) returning True iff no entry ends with '.tmp'.\ndef test_no_tmp_left():",
            "    assert no_tmp_left(['manifest.json', '.gitkeep']) is True\n    assert no_tmp_left(['manifest.json.tmp']) is False",
            [],
        ),
    ]
    records: List[Dict[str, Any]] = []
    for lineage, hdr, body, ut in specs:
        full_code = f"{hdr}\n{body}"
        ast.parse(full_code)
        records.append({
            "domain": "project_sme_qa",
            "header": hdr,
            "full_code": full_code,
            "unit_tests": ut,
            "source_dataset": f"repo_sme_approved/{lineage}",
            "rights_disposition": "repo_owned_approved_oracle",
            "lineage_group": f"repo_sme:{lineage}",
        })
    return records


def grade_sme_case(case: Mapping[str, Any], generated_code: str, *, timeout_s: int = 8) -> Dict[str, Any]:
    """Deterministically grade synthesized test code against reference_code and buggy_impl."""
    code = (generated_code or "").strip()
    if not code:
        return {"passed": False, "ref_passed": False, "defect_caught": False, "false_positive": not case.get("is_clean_control", False), "error": "empty code"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "ref_passed": False, "defect_caught": False, "false_positive": False, "error": f"syntax:{exc}"}

    test_fn = str(case["test_fn"])
    has_fn = any(isinstance(n, ast.FunctionDef) and n.name == test_fn for n in ast.walk(tree))
    if not has_fn:
        return {"passed": False, "ref_passed": False, "defect_caught": False, "false_positive": False, "error": f"missing {test_fn}"}

    def _run(impl_src: str) -> Tuple[bool, str]:
        script = f"{impl_src}\n\n{code}\n\n{test_fn}()\nprint('SME_PASS')\n"
        try:
            cp = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if cp.returncode == 0 and "SME_PASS" in (cp.stdout or ""):
            return True, ""
        return False, (cp.stderr or cp.stdout or "").strip()[:250]

    ref_ok, ref_err = _run(str(case["reference_code"]))
    is_clean = bool(case.get("is_clean_control", False))
    if is_clean:
        return {
            "passed": ref_ok,
            "ref_passed": ref_ok,
            "defect_caught": None,
            "false_positive": not ref_ok,
            "error": ref_err,
        }

    buggy_impl = case.get("buggy_impl")
    bug_failed = False
    bug_err = ""
    if ref_ok and buggy_impl:
        bug_ok, bug_err = _run(str(buggy_impl))
        bug_failed = not bug_ok
    passed = bool(ref_ok and bug_failed)
    return {
        "passed": passed,
        "ref_passed": ref_ok,
        "defect_caught": bug_failed,
        "false_positive": False,
        "error": ref_err or ("" if bug_failed else "did_not_catch_injected_defect"),
    }


def summarize_sme_stage(
    cases: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    *,
    stage_name: str,
) -> Dict[str, Any]:
    by_family: Dict[str, List[float]] = {}
    pairs: List[Tuple[str, float]] = []
    defect_total = 0
    defect_caught = 0
    clean_total = 0
    clean_fp = 0
    raw_valid = 0
    latencies: List[float] = []

    for case, res in zip(cases, results):
        fam = str(case["family"])
        passed = 1.0 if res["passed"] else 0.0
        by_family.setdefault(fam, []).append(passed)
        pairs.append((fam, passed))
        if res.get("ast_valid"):
            raw_valid += 1
        if res.get("latency_ms") is not None:
            latencies.append(float(res["latency_ms"]))
        if case.get("is_clean_control"):
            clean_total += 1
            if res.get("false_positive"):
                clean_fp += 1
        else:
            defect_total += 1
            if res.get("defect_caught"):
                defect_caught += 1

    total = max(1, len(cases))
    overall_pct = round(100.0 * sum(v for _, v in pairs) / total, 2)
    family_pct = {k: round(100.0 * sum(vs) / len(vs), 2) for k, vs in sorted(by_family.items())}
    defect_recall_pct = round(100.0 * defect_caught / max(1, defect_total), 2)
    fp_rate_pct = round(100.0 * clean_fp / max(1, clean_total), 2) if clean_total else 0.0
    lat_sorted = sorted(latencies)
    p50_ms = round(lat_sorted[len(lat_sorted) // 2], 2) if lat_sorted else 0.0
    return {
        "stage": stage_name,
        "total_cases": len(cases),
        "passed_cases": int(sum(v for _, v in pairs)),
        "overall_pass_pct": overall_pct,
        "family_pass_pct": family_pct,
        "raw_ast_valid_pct": round(100.0 * raw_valid / total, 2),
        "defect_total": defect_total,
        "defect_caught": defect_caught,
        "defect_detection_recall_pct": defect_recall_pct,
        "clean_controls_total": clean_total,
        "clean_false_positives": clean_fp,
        "false_positive_rate_pct": fp_rate_pct,
        "p50_latency_ms": p50_ms,
        "_pairs": pairs,
    }


def _evaluate_sme_remote(
    ncm_url: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    expert: str,
    helper: Optional[RetrievalBackedSMEHelper] = None,
    stage_name: str,
    num_candidates: int = 4,
) -> Dict[str, Any]:
    per_case: List[Dict[str, Any]] = []
    base = ncm_url.rstrip("/")
    for case in cases:
        hdr = str(case["header"])
        retrieval_hits: List[str] = []
        if helper is not None:
            hdr, hits = helper.augment_header(hdr, f"{case['family']} {hdr}", top_k=2)
            retrieval_hits = [str(h.get("id", "")) for h in hits]
        t0 = time.perf_counter()
        resp = _http_json(
            f"{base}/v1/ncm/generate",
            {
                "expert": expert,
                "header": hdr,
                "unit_tests": [],
                "num_candidates": num_candidates,
                "enable_branching": True,
            },
            timeout_s=90.0,
        )
        latency_ms = float(resp.get("latency_ms") or round((time.perf_counter() - t0) * 1000.0, 2))
        graded = grade_sme_case(case, str(resp.get("code") or ""))
        per_case.append(
            {
                "id": case["id"],
                "family": case["family"],
                "expert_requested": expert,
                "executed_expert": resp.get("executed_expert") or resp.get("branched_to") or expert,
                "ast_valid": bool(resp.get("ast_valid", False)),
                "latency_ms": latency_ms,
                "retrieval_hits": retrieval_hits,
                **graded,
            }
        )
    summary = summarize_sme_stage(cases, per_case, stage_name=stage_name)
    summary["cases"] = per_case
    return summary


def _evaluate_wave2_remote(
    ncm_url: str,
    tasks: Sequence[Mapping[str, Any]],
    *,
    label: str,
    num_candidates: int = 4,
) -> Dict[str, Any]:
    base = ncm_url.rstrip("/")
    passed = 0
    by_domain: Dict[str, Dict[str, int]] = {}
    for row in tasks:
        dom = str(row["domain"])
        bucket = by_domain.setdefault(dom, {"passed": 0, "total": 0})
        bucket["total"] += 1
        resp = _http_json(
            f"{base}/v1/ncm/generate",
            {
                "expert": dom,
                "header": str(row["header"]),
                "unit_tests": list(row.get("unit_tests") or []),
                "num_candidates": num_candidates,
                "enable_branching": True,
            },
            timeout_s=90.0,
        )
        if bool(resp.get("ast_valid")) and bool(resp.get("tests_passed")):
            passed += 1
            bucket["passed"] += 1
    total = max(1, len(tasks))
    return {
        "label": label,
        "total": len(tasks),
        "passed": passed,
        "pass_pct": round(100.0 * passed / total, 2),
        "per_domain": {
            k: {"passed": v["passed"], "total": v["total"], "pct": round(100.0 * v["passed"] / max(1, v["total"]), 2)}
            for k, v in sorted(by_domain.items())
        },
    }


def _evaluate_auto_router_remote(ncm_url: str, *, projects_per_style: int = 6) -> Dict[str, Any]:
    tasks = _tasks_for(STYLES, projects_per_style)
    base = ncm_url.rstrip("/")
    auto_ok_count = 0
    oracle_ok_count = 0
    routing_errors = 0
    execution_errors = 0
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        goal = str(task["goal"])
        hidden = str(task["hidden_tests"])
        auto_out = _http_json(
            f"{base}/v1/ncm/orchestrate",
            {"goal": goal, "override_steps": None, "run_final_review": True},
            timeout_s=120.0,
        )
        auto_code_ok, auto_err = _grade_python(_collect_step_code(auto_out), hidden)
        auto_ok = bool(auto_code_ok and _review_ok(auto_out))

        oracle_out = _http_json(
            f"{base}/v1/ncm/orchestrate",
            {"goal": goal, "override_steps": _default_oracle_steps(task), "run_final_review": True},
            timeout_s=120.0,
        )
        oracle_code_ok, oracle_err = _grade_python(_collect_step_code(oracle_out), hidden)
        oracle_ok = bool(oracle_code_ok and _review_ok(oracle_out))

        if auto_ok:
            auto_ok_count += 1
        if oracle_ok:
            oracle_ok_count += 1
        if not auto_ok:
            if oracle_ok:
                routing_errors += 1
                attr = "routing_error"
            else:
                execution_errors += 1
                attr = "execution_error"
        else:
            attr = None

        rows.append(
            {
                "task_id": task["task_id"],
                "style": task["style"],
                "expected_expert": task["expert"],
                "auto_routed_experts": [s.get("expert") for s in (auto_out.get("plan_steps") or [])],
                "auto_plan_valid": bool(auto_out.get("plan_valid")),
                "auto_ok": auto_ok,
                "oracle_ok": oracle_ok,
                "failure_attribution": attr,
                "auto_err": auto_err,
                "oracle_err": oracle_err,
            }
        )
    total = max(1, len(tasks))
    auto_pct = round(100.0 * auto_ok_count / total, 2)
    oracle_pct = round(100.0 * oracle_ok_count / total, 2)
    return {
        "total_projects": len(tasks),
        "auto_router": {"success_pct": auto_pct, "passed": auto_ok_count, "failures": len(tasks) - auto_ok_count},
        "oracle_routed": {"success_pct": oracle_pct, "passed": oracle_ok_count, "failures": len(tasks) - oracle_ok_count},
        "attribution": {
            "routing_errors": routing_errors,
            "execution_errors": execution_errors,
            "routing_error_rate": round(100.0 * routing_errors / total, 2),
            "execution_error_rate": round(100.0 * execution_errors / total, 2),
        },
        "p2_before_auto_router_pct": 0.0,
        "p2_before_routing_errors": 10,
        "auto_router_lift_vs_p2_pp": round(auto_pct - 0.0, 2),
        "rows": rows,
    }


def _compute_verdict(
    *,
    baseline: Mapping[str, Any],
    retrieval: Mapping[str, Any],
    lora: Mapping[str, Any],
    incumbent_base: Mapping[str, Any],
    incumbent_shadow: Mapping[str, Any],
    shadow_vram_gib: float,
    rollback_verified: bool,
    auto_router_res: Mapping[str, Any],
    seed: int = 301,
) -> Dict[str, Any]:
    pair_ret_vs_base = [
        (fam_a, b_val - a_val)
        for (fam_a, a_val), (_, b_val) in zip(baseline["_pairs"], retrieval["_pairs"])
    ]
    pair_lora_vs_base = [
        (fam_a, b_val - a_val)
        for (fam_a, a_val), (_, b_val) in zip(baseline["_pairs"], lora["_pairs"])
    ]
    pair_lora_vs_ret = [
        (fam_a, b_val - a_val)
        for (fam_a, a_val), (_, b_val) in zip(retrieval["_pairs"], lora["_pairs"])
    ]

    ci_ret_base = paired_family_bootstrap_ci(pair_ret_vs_base, n_boot=2000, seed=seed)
    ci_lora_base = paired_family_bootstrap_ci(pair_lora_vs_base, n_boot=2000, seed=seed + 1)
    ci_lora_ret = paired_family_bootstrap_ci(pair_lora_vs_ret, n_boot=2000, seed=seed + 2)

    ret_lift_pp = round(retrieval["overall_pass_pct"] - baseline["overall_pass_pct"], 2)
    lora_lift_base_pp = round(lora["overall_pass_pct"] - baseline["overall_pass_pct"], 2)
    lora_lift_ret_pp = round(lora["overall_pass_pct"] - retrieval["overall_pass_pct"], 2)
    incumbent_drop_pp = round(incumbent_base["pass_pct"] - incumbent_shadow["pass_pct"], 2)

    ret_passes = (
        retrieval["total_cases"] >= DEFAULT_PROMOTION_THRESHOLDS["min_blind_cases"]
        and len(retrieval["family_pass_pct"]) >= DEFAULT_PROMOTION_THRESHOLDS["min_families"]
        and retrieval["overall_pass_pct"] >= DEFAULT_PROMOTION_THRESHOLDS["min_domain_pass_pct"]
        and ret_lift_pp >= DEFAULT_PROMOTION_THRESHOLDS["min_paired_lift_pp"]
        and retrieval["false_positive_rate_pct"] <= DEFAULT_PROMOTION_THRESHOLDS["max_false_positive_rate_pct"]
    )
    lora_gates = {
        "min_blind_cases_ge_30": lora["total_cases"] >= DEFAULT_PROMOTION_THRESHOLDS["min_blind_cases"],
        "min_families_ge_3": len(lora["family_pass_pct"]) >= DEFAULT_PROMOTION_THRESHOLDS["min_families"],
        "domain_pass_ge_85pct": lora["overall_pass_pct"] >= DEFAULT_PROMOTION_THRESHOLDS["min_domain_pass_pct"],
        "paired_lift_vs_baseline_ge_5pp": lora_lift_base_pp >= DEFAULT_PROMOTION_THRESHOLDS["min_paired_lift_pp"] and ci_lora_base["ci_low"] > 0.0,
        "false_positive_rate_le_10pct": lora["false_positive_rate_pct"] <= DEFAULT_PROMOTION_THRESHOLDS["max_false_positive_rate_pct"],
        "incumbent_regression_le_2pp": incumbent_drop_pp <= DEFAULT_PROMOTION_THRESHOLDS["max_incumbent_regression_pp"],
        "shadow_vram_within_cap": 0.0 < shadow_vram_gib <= DEFAULT_PROMOTION_THRESHOLDS["max_vram_gib"],
        "rollback_verified": bool(rollback_verified),
        "auto_router_remediated": auto_router_res["auto_router"]["success_pct"] >= 70.0 and auto_router_res["attribution"]["routing_errors"] == 0,
    }
    lora_all_passed = all(lora_gates.values())

    if lora_all_passed and (not ret_passes or lora_lift_ret_pp >= 5.0):
        recommendation = "candidate_qualified_for_boundary_promotion"
    elif ret_passes:
        recommendation = "retrieval_sufficient_retain_adapter"
    else:
        recommendation = "evidence_based_retention"

    return {
        "recommendation": recommendation,
        "lora_gates": lora_gates,
        "lora_gates_passed": sum(1 for v in lora_gates.values() if v),
        "lora_gates_total": len(lora_gates),
        "retrieval_passes_domain_gates": ret_passes,
        "paired_comparisons": {
            "retrieval_vs_baseline": {"lift_pp": ret_lift_pp, "ci": ci_ret_base},
            "lora_vs_baseline": {"lift_pp": lora_lift_base_pp, "ci": ci_lora_base},
            "lora_vs_retrieval": {"lift_pp": lora_lift_ret_pp, "ci": ci_lora_ret},
        },
        "incumbent_regression_pp": incumbent_drop_pp,
    }


def _strip_private(stage: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in stage.items() if k != "_pairs"}


def _start_ncm_daemon(
    *,
    pkg_root: Path,
    registry_path: Path,
    port: int,
    knowledge_db_path: Optional[Path] = None,
) -> subprocess.Popen:
    env = dict(os.environ)
    env["NCM_REGISTRY_PATH"] = str(registry_path.resolve())
    env["NCM_BENCHMARK_MODE"] = "1"
    env["NCM_SKIP_MISSING_EXPERTS"] = "0"
    if knowledge_db_path is not None:
        env["NCM_KNOWLEDGE_DB"] = str(knowledge_db_path.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["USE_HUB_KERNELS"] = "0"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else str(pkg_root)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "runtime.server.api:create_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(cmd, cwd=str(pkg_root), env=env)
    deadline = time.time() + 180.0
    health_url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"NCM daemon exited prematurely with code {proc.returncode}")
        try:
            h = _http_json(health_url, timeout_s=5.0)
            if h.get("ready"):
                return proc
        except Exception:
            pass
        time.sleep(1.5)
    proc.terminate()
    raise TimeoutError(f"NCM daemon did not become ready within 180s on port {port}")


def run_mock_qualification(
    *,
    blind_path: Path,
    base_registry: Path,
    harvester_release: Optional[Path],
    out_path: Path,
    stage_root: Path,
    seed: int = 301,
) -> Dict[str, Any]:
    """Deterministic offline E2E qualification exercise with zero GPU calls."""
    cases = [json.loads(ln) for ln in blind_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    req = build_project_sme_request()
    req_check = validate_specialist_request(req)
    assert req_check["valid"], f"Invalid specialist request: {req_check}"

    harvester_check: Optional[Dict[str, Any]] = None
    allowed_sources = None
    harv_train = None
    if harvester_release is not None and harvester_release.is_dir():
        harvester_check = verify_harvester_release(
            harvester_release, expected_zip_sha256=None, category="python"
        )
        allowed_sources = set(harvester_check["allowed_dataset_ids"])
        harv_train = harvester_release / "corpus" / "python" / "train.jsonl"

    corpus_dir = stage_root / "mock_corpus"
    corpus_manifest = promote_and_freeze_corpus(
        harvester_jsonl=harv_train,
        repo_sme_records=build_repo_sme_training_records(),
        held_out_paths=[blind_path],
        out_dir=corpus_dir,
        allowed_harvester_sources=allowed_sources,
        max_harvester_rows=10,
        seed=seed,
        legacy_replay=True,
    )

    rng = random.Random(seed)
    def _synth_results(target_p: float, clean_fp_p: float, stage_name: str) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        for c in cases:
            if c.get("is_clean_control"):
                fp = rng.random() < clean_fp_p
                rows.append({"id": c["id"], "family": c["family"], "ast_valid": True, "latency_ms": 40.0, "ref_passed": not fp, "defect_caught": None, "false_positive": fp, "passed": not fp})
            else:
                ok = rng.random() < target_p
                rows.append({"id": c["id"], "family": c["family"], "ast_valid": True, "latency_ms": 45.0, "ref_passed": ok, "defect_caught": ok, "false_positive": False, "passed": ok})
        return summarize_sme_stage(cases, rows, stage_name=stage_name)

    base_res = _synth_results(0.55, 0.0, "baseline_unit_test_synth")
    ret_res = _synth_results(0.75, 0.0, "retrieval_backed_sme")
    lora_res = _synth_results(0.92, 0.0, "lora_project_sme_qa")
    inc_base = {"label": "baseline_27", "total": 70, "passed": 60, "pass_pct": 85.71}
    inc_shad = {"label": "shadow_28", "total": 70, "passed": 60, "pass_pct": 85.71}
    auto_res = {"total_projects": 12, "auto_router": {"success_pct": 83.33, "passed": 10, "failures": 2}, "oracle_routed": {"success_pct": 83.33, "passed": 10, "failures": 2}, "attribution": {"routing_errors": 0, "execution_errors": 2, "routing_error_rate": 0.0, "execution_error_rate": 16.67}}

    adapter_dir = stage_root / "mock_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"mock_weights")
    staged_reg = stage_root / "staged_registry_shadow.json"
    man_file = stage_root / "project_sme_qa_manifest.json"
    AdapterRegistryManager.stage_candidate_registry(
        base_registry, staged_reg, adapter_id="project_sme_qa", adapter_version="1.0.0",
        adapter_dir=adapter_dir, manifest_path=man_file,
    )
    AdapterRegistryManager.transition_state(man_file, "shadow", reason="mock shadow staging")
    verdict = _compute_verdict(
        baseline=base_res, retrieval=ret_res, lora=lora_res,
        incumbent_base=inc_base, incumbent_shadow=inc_shad,
        shadow_vram_gib=2.01, rollback_verified=True, auto_router_res=auto_res, seed=seed,
    )
    AdapterRegistryManager.transition_state(man_file, "retired", reason="mock rollback cleanup")

    report = {
        "schema_version": 1,
        "mock_mode": True,
        "generated_at": _utc_now(),
        "request_validation": req_check,
        "harvester_release": harvester_check,
        "corpus_manifest": corpus_manifest,
        "stages": {
            "baseline": _strip_private(base_res),
            "retrieval": _strip_private(ret_res),
            "lora_candidate": _strip_private(lora_res),
        },
        "incumbent_non_regression": {"baseline": inc_base, "shadow": inc_shad},
        "auto_router_remediation": auto_res,
        "rollback": {"rollback_verified": True, "expected_previous_sha256": canonical_lf_sha256(base_registry)},
        "verdict": verdict,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_live_qualification(
    *,
    pkg_root: Path,
    checkpoints_root: Optional[Path] = None,
    blind_path: Path,
    wave2_path: Path,
    base_registry: Path,
    harvester_release: Path,
    stage_root: Path,
    out_path: Path,
    auto_router_out: Path,
    port: int = 8765,
    max_harvester_rows: int = 240,
    epochs: int = 2,
    seed: int = 301,
) -> Dict[str, Any]:
    """Full live GPU P3 specialist qualification, non-regression, auto-router, and rollback run."""
    import torch
    from training.train_lora_specialist import train_lora_specialist

    ckpt_root = checkpoints_root or (pkg_root / "checkpoints")
    cases = [json.loads(ln) for ln in blind_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    wave2_tasks = [json.loads(ln) for ln in wave2_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    req = build_project_sme_request()
    req_check = validate_specialist_request(req)
    if not req_check["valid"]:
        raise RuntimeError(f"Specialist request invalid: {req_check['errors']}")

    harvester_check = verify_harvester_release(
        harvester_release, expected_zip_sha256=PINNED_HARVESTER_ZIP_SHA256, category="python"
    )
    held_out_all = sorted((pkg_root / "benchmarks").glob("*.jsonl"))
    corpus_dir = stage_root / "corpus"
    tok_path = ckpt_root / "coder_15b_instruct" / "base" / "tokenizer.json"
    corpus_manifest = promote_and_freeze_corpus(
        harvester_jsonl=harvester_release / "corpus" / "python" / "train.jsonl",
        repo_sme_records=build_repo_sme_training_records(),
        held_out_paths=held_out_all,
        out_dir=corpus_dir,
        allowed_harvester_sources=set(harvester_check["allowed_dataset_ids"]),
        tokenizer_path=tok_path,
        max_seq_len=512,
        max_harvester_rows=max_harvester_rows,
        seed=seed,
        legacy_replay=True,
    )

    # Train candidate adapter on idle GPU BEFORE starting NCM FastAPI daemon
    adapter_dir = stage_root / "project_sme_qa_v1"
    base_model_dir = ckpt_root / "coder_15b_instruct" / "base"
    train_t0 = time.perf_counter()
    train_stats = train_lora_specialist(
        expert_name="project_sme_qa",
        jsonl_files=[Path(corpus_manifest["files"]["train"]["path"])],
        output_dir=adapter_dir,
        base_model=str(base_model_dir),
        max_samples=400,
        max_len=512,
        epochs=epochs,
        batch_size=4,
        grad_accum=2,
        lr=2e-4,
        lora_r=16,
        device="cuda",
        quantization="4bit",
        legacy_replay=True,
    )
    train_wall_s = round(time.perf_counter() - train_t0, 2)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_registry_sha = canonical_lf_sha256(base_registry)
    staged_registry_path = stage_root / "staged_registry_v32_28experts_shadow.json"
    candidate_manifest_path = stage_root / "project_sme_qa_manifest.json"
    candidate_manifest = AdapterRegistryManager.stage_candidate_registry(
        base_registry,
        staged_registry_path,
        adapter_id="project_sme_qa",
        adapter_version="1.0.0",
        adapter_dir=adapter_dir,
        manifest_path=candidate_manifest_path,
        verifier="unit_test_synth",
        fallback_expert="unit_test_synth",
        default_temperature=0.2,
        description="P3 Project SME QA specialist trained on Harvester R-2026-12-05 + repo approved SME oracles",
        metadata={
            "corpus_manifest_sha256": corpus_manifest["manifest_sha256"],
            "training_stats": train_stats,
            "train_wall_s": train_wall_s,
        },
    )

    helper = RetrievalBackedSMEHelper(build_sme_retrieval_kb())
    ncm_url = f"http://127.0.0.1:{port}"
    proc = _start_ncm_daemon(
        pkg_root=pkg_root,
        registry_path=base_registry,
        port=port,
        knowledge_db_path=stage_root / "ncm_p3_bench_kb.db",
    )
    try:
        health_baseline = _http_json(f"{ncm_url}/health", timeout_s=15.0)
        baseline_sme = _evaluate_sme_remote(ncm_url, cases, expert="unit_test_synth", helper=None, stage_name="baseline_unit_test_synth")
        retrieval_sme = _evaluate_sme_remote(ncm_url, cases, expert="unit_test_synth", helper=helper, stage_name="retrieval_backed_sme")
        incumbent_base = _evaluate_wave2_remote(ncm_url, wave2_tasks, label="baseline_27_experts")

        # Transition candidate -> shadow & trigger atomic staged reload
        AdapterRegistryManager.transition_state(
            candidate_manifest_path, "shadow", reason="Live shadow evaluation on port 8765"
        )
        shadow_reload = _http_json(
            f"{ncm_url}/v1/ncm/reload",
            {"registry_path": str(staged_registry_path)},
            timeout_s=180.0,
        )
        health_shadow = _http_json(f"{ncm_url}/health", timeout_s=15.0)
        if not health_shadow.get("ready") or "project_sme_qa" not in (health_shadow.get("loaded_experts") or []):
            raise RuntimeError(f"Shadow reload failed to activate project_sme_qa: {health_shadow}")
        shadow_gpu = sample_gpu_memory()

        lora_sme = _evaluate_sme_remote(ncm_url, cases, expert="project_sme_qa", helper=None, stage_name="lora_project_sme_qa")
        incumbent_shadow = _evaluate_wave2_remote(ncm_url, wave2_tasks, label="shadow_28_experts")
        auto_router_res = _evaluate_auto_router_remote(ncm_url, projects_per_style=6)

        rollback_res = AdapterRegistryManager.verify_rollback(
            ncm_url,
            previous_registry_path=base_registry,
            expected_previous_sha256=base_registry_sha,
            candidate_adapter_id="project_sme_qa",
            timeout_s=180.0,
        )
        post_rollback_probe = _http_json(
            f"{ncm_url}/v1/ncm/generate",
            {
                "expert": "core",
                "header": "def add_two(a: int, b: int) -> int:\n    \"\"\"Return sum of a and b.\"\"\"\n",
                "unit_tests": ["assert add_two(2, 3) == 5"],
                "num_candidates": 2,
            },
            timeout_s=60.0,
        )
        rollback_res["post_rollback_probe_ok"] = bool(
            post_rollback_probe.get("ast_valid") and post_rollback_probe.get("tests_passed")
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15.0)
        except Exception:
            proc.kill()

    verdict = _compute_verdict(
        baseline=baseline_sme,
        retrieval=retrieval_sme,
        lora=lora_sme,
        incumbent_base=incumbent_base,
        incumbent_shadow=incumbent_shadow,
        shadow_vram_gib=float(health_shadow.get("memory_gib") or 0.0),
        rollback_verified=bool(rollback_res.get("rollback_verified")),
        auto_router_res=auto_router_res,
        seed=seed,
    )
    if verdict["recommendation"] != "candidate_qualified_for_boundary_promotion":
        AdapterRegistryManager.transition_state(
            candidate_manifest_path,
            "retired",
            reason=f"P3 outcome: {verdict['recommendation']} (rolled back cleanly to immutable 27-expert registry)",
        )
    final_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))

    auto_router_report = {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "ncm_registry": str(base_registry),
        "ncm_registry_sha256": base_registry_sha,
        **auto_router_res,
    }
    auto_router_out.parent.mkdir(parents=True, exist_ok=True)
    auto_router_out.write_text(json.dumps(auto_router_report, indent=2) + "\n", encoding="utf-8")

    report = {
        "schema_version": 1,
        "mock_mode": False,
        "generated_at": _utc_now(),
        "request_validation": req_check,
        "harvester_release": harvester_check,
        "corpus_manifest": corpus_manifest,
        "training": {"stats": train_stats, "wall_s": train_wall_s, "adapter_dir": str(adapter_dir)},
        "candidate_manifest": final_manifest,
        "daemon_health": {
            "baseline_27": health_baseline,
            "shadow_reload": shadow_reload,
            "shadow_28": health_shadow,
            "shadow_gpu_nvidia_smi": shadow_gpu,
        },
        "stages": {
            "baseline": _strip_private(baseline_sme),
            "retrieval": _strip_private(retrieval_sme),
            "lora_candidate": _strip_private(lora_sme),
        },
        "incumbent_non_regression": {
            "suite": str(wave2_path),
            "baseline": incumbent_base,
            "shadow": incumbent_shadow,
            "delta_pp": round(incumbent_shadow["pass_pct"] - incumbent_base["pass_pct"], 2),
        },
        "auto_router_remediation": auto_router_report,
        "rollback": rollback_res,
        "verdict": verdict,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase P3 specialist qualification & remediation verification.")
    parser.add_argument("--pkg-root", type=str, default=str(_NCM_ROOT))
    parser.add_argument("--checkpoints-root", type=str, default=None)
    parser.add_argument("--blind-suite", type=str, default=str(DEFAULT_BLIND_36))
    parser.add_argument("--wave2-suite", type=str, default=str(DEFAULT_WAVE2_70))
    parser.add_argument("--base-registry", type=str, default=str(DEFAULT_BASE_REGISTRY))
    parser.add_argument("--harvester-release", type=str, default=str(DEFAULT_HARVESTER_RELEASE_DIR))
    parser.add_argument("--stage-root", type=str, default=str(_NCM_ROOT / "checkpoints" / "staged_p3"))
    parser.add_argument("--out", type=str, default=str(_BENCH_DIR / "results" / "p3_specialist_qualification_live.json"))
    parser.add_argument("--auto-router-out", type=str, default=str(_BENCH_DIR / "results" / "p3_auto_router_remediation_live.json"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-harvester-rows", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--mock-mode", action="store_true")
    args = parser.parse_args()

    if args.mock_mode:
        report = run_mock_qualification(
            blind_path=Path(args.blind_suite),
            base_registry=Path(args.base_registry),
            harvester_release=Path(args.harvester_release) if args.harvester_release else None,
            out_path=Path(args.out),
            stage_root=Path(args.stage_root),
            seed=args.seed,
        )
    else:
        report = run_live_qualification(
            pkg_root=Path(args.pkg_root),
            checkpoints_root=Path(args.checkpoints_root) if args.checkpoints_root else None,
            blind_path=Path(args.blind_suite),
            wave2_path=Path(args.wave2_suite),
            base_registry=Path(args.base_registry),
            harvester_release=Path(args.harvester_release),
            stage_root=Path(args.stage_root),
            out_path=Path(args.out),
            auto_router_out=Path(args.auto_router_out),
            port=args.port,
            max_harvester_rows=args.max_harvester_rows,
            epochs=args.epochs,
            seed=args.seed,
        )
    print(json.dumps({
        "recommendation": report["verdict"]["recommendation"],
        "stages": {k: {"overall_pass_pct": v["overall_pass_pct"], "fp_pct": v["false_positive_rate_pct"]} for k, v in report["stages"].items()},
        "auto_router": report["auto_router_remediation"]["auto_router"],
        "rollback_verified": report["rollback"]["rollback_verified"],
        "out": args.out,
    }, indent=2))


if __name__ == "__main__":
    main()
