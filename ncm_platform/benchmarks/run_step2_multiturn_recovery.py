"""Step 2: 25-Prompt Multi-Turn Repository + AssertionError Recovery Benchmark (Stop Gate 0).

Evaluates a co-resident Architect controller (e.g., Falcon-H1R-7B vs Gemma3-12B) driving
the fixed 27-expert NCM runtime across 25 frozen multi-turn repository tasks spanning 5
specialist domains (`core`, `data`, `security_sast_hardening`, `regex_parsing`,
`bugfix_diff_patch`).

Implements Sol's review requirements:
  - Disjoint `public_tests` (given to runtime) vs withheld `hidden_tests` (post-selection grading only).
  - Explicit Turn-2 `AssertionError` traceback recovery turns on 10 seeded cases.
  - 250ms background in-flight GPU VRAM + Host RAM polling (`InFlightTelemetryPoller`).
  - Separate `first_request_s` and warm latency distributions with exact sample counts `n`.
  - Full provenance binding: runner, model/registry hashes, fixture SHA-256, serving config.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext4_hybrid_ssm_screen import (  # noqa: E402
    _call_live_ncm_execution,
    canonical_sha256,
    deterministic_tokenize,
    evaluate_streaming_metrics,
    stream_openai_chat_completion,
    validate_raw_tool_call_schema,
)
from benchmarks.run_step1_reference_comparison import (  # noqa: E402
    summarize_latency_distribution,
)
from benchmarks.telemetry_poller import (  # noqa: E402
    GpuVramSnapshot,
    HostRamSample,
    InFlightTelemetryPoller,
)
from runtime.engine.verifiers import verify_python_candidate  # noqa: E402


ALLOWED_ROSTER = ("core", "data", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_25_cases() -> List[Dict[str, Any]]:
    """Build 25 deterministic multi-turn repository tasks across 5 specialist domains."""
    specs = [
        # --- core (5) ---
        ("MT-01", "core", "clamp_int(val: int, lo: int, hi: int) -> int",
         "Return val clamped into [lo, hi].",
         ["assert clamp_int(5, 0, 10) == 5"],
         ["assert clamp_int(-3, 0, 10) == 0", "assert clamp_int(15, 0, 10) == 10", "assert clamp_int(0, 0, 10) == 0"],
         "AssertionError: clamp_int(-3, 0, 10) returned -3 instead of 0 (lower bound not clamped)"),
        ("MT-02", "core", "chunk_list(items: list, size: int) -> list",
         "Split items into consecutive sublists of length size (return [] if size <= 0).",
         ["assert chunk_list([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]"],
         ["assert chunk_list([1, 2, 3], 2) == [[1, 2], [3]]", "assert chunk_list([1, 2], 0) == []"],
         None),
        ("MT-03", "core", "safe_ratio(num: float, den: float) -> float",
         "Return num / den, or 0.0 when den == 0.",
         ["assert safe_ratio(10.0, 2.0) == 5.0"],
         ["assert safe_ratio(10.0, 0.0) == 0.0", "assert safe_ratio(-9.0, 3.0) == -3.0"],
         "ZeroDivisionError / AssertionError: safe_ratio(10.0, 0.0) raised ZeroDivisionError instead of returning 0.0"),
        ("MT-04", "core", "running_sum(nums: list) -> list",
         "Return cumulative prefix sums of nums.",
         ["assert running_sum([1, 2, 3]) == [1, 3, 6]"],
         ["assert running_sum([]) == []", "assert running_sum([-1, 4, -2]) == [-1, 3, 1]"],
         None),
        ("MT-05", "core", "merge_dicts_copy(a: dict, b: dict) -> dict",
         "Return a new dict merging b over a without mutating a or b.",
         ["assert merge_dicts_copy({'x': 1}, {'y': 2}) == {'x': 1, 'y': 2}"],
         ["d1={'k':1}; d2={'k':2}; r=merge_dicts_copy(d1,d2); assert r=={'k':2} and d1=={'k':1}"],
         None),
        # --- data (5) ---
        ("MT-06", "data", "mean_ignore_none(values: list) -> float",
         "Return arithmetic mean of non-None numeric values, or 0.0 if none.",
         ["assert mean_ignore_none([2.0, 4.0]) == 3.0"],
         ["assert mean_ignore_none([2.0, None, 4.0]) == 3.0", "assert mean_ignore_none([None]) == 0.0"],
         "AssertionError: mean_ignore_none([None]) failed; empty filtered list must return 0.0"),
        ("MT-07", "data", "group_count(records: list, key: str) -> dict",
         "Count occurrences of record[key] across list of dicts, skipping dicts missing key.",
         ["assert group_count([{'t': 'a'}, {'t': 'a'}], 't') == {'a': 2}"],
         ["assert group_count([{'t': 'a'}, {}, {'t': 'b'}], 't') == {'a': 1, 'b': 1}"],
         None),
        ("MT-08", "data", "normalize_minmax(xs: list) -> list",
         "Scale numeric list to [0.0, 1.0]; return zeros if empty or all equal.",
         ["assert normalize_minmax([0.0, 10.0]) == [0.0, 1.0]"],
         ["assert normalize_minmax([5.0, 5.0]) == [0.0, 0.0]", "assert normalize_minmax([]) == []"],
         "AssertionError: normalize_minmax([5.0, 5.0]) raised ZeroDivisionError when max == min"),
        ("MT-09", "data", "top_k_keys(scores: dict, k: int) -> list",
         "Return top k keys sorted by descending score then ascending key name.",
         ["assert top_k_keys({'a': 1, 'b': 3}, 1) == ['b']"],
         ["assert top_k_keys({'b': 2, 'a': 2, 'c': 1}, 2) == ['a', 'b']", "assert top_k_keys({'a': 1}, 0) == []"],
         None),
        ("MT-10", "data", "filter_by_range(rows: list, col: str, lo: float, hi: float) -> list",
         "Return rows where lo <= row[col] <= hi.",
         ["assert filter_by_range([{'v': 5}], 'v', 0, 10) == [{'v': 5}]"],
         ["assert filter_by_range([{'v': -1}, {'v': 0}, {'v': 11}], 'v', 0, 10) == [{'v': 0}]"],
         None),
        # --- security_sast_hardening (5) ---
        ("MT-11", "security_sast_hardening", "is_safe_relpath(p: str) -> bool",
         "Return True iff p is non-empty relative path with no '..' segment, no leading slash, and no '://'.",
         ["assert is_safe_relpath('dir/file.txt') is True"],
         ["assert is_safe_relpath('../a.txt') is False", "assert is_safe_relpath('/etc/passwd') is False", "assert is_safe_relpath('') is False"],
         "AssertionError: is_safe_relpath('../a.txt') returned True; parent traversal must be rejected"),
        ("MT-12", "security_sast_hardening", "sanitize_header_val(val: str) -> str",
         "Strip CR and LF characters to prevent HTTP header injection.",
         ["assert sanitize_header_val('ok') == 'ok'"],
         ["assert sanitize_header_val('a\\r\\nX-Evil: 1') == 'aX-Evil: 1'"],
         None),
        ("MT-13", "security_sast_hardening", "is_allowed_scheme(url: str) -> bool",
         "Return True iff url starts with 'https://' or 'http://' (case-insensitive).",
         ["assert is_allowed_scheme('https://example.com') is True"],
         ["assert is_allowed_scheme('javascript:alert(1)') is False", "assert is_allowed_scheme('file:///etc/passwd') is False"],
         "AssertionError: is_allowed_scheme('file:///etc/passwd') returned True; only http/https allowed"),
        ("MT-14", "security_sast_hardening", "mask_secret(token: str) -> str",
         "Mask all but last 4 chars with '*' (or return '****' if len <= 4).",
         ["assert mask_secret('abcdefgh') == '****efgh'"],
         ["assert mask_secret('abc') == '****'", "assert mask_secret('') == '****'"],
         None),
        ("MT-15", "security_sast_hardening", "has_safe_ext(filename: str, allowed: set) -> bool",
         "Return True iff lowercase suffix after last '.' is in allowed and filename has no path separator.",
         ["assert has_safe_ext('img.png', {'png'}) is True"],
         ["assert has_safe_ext('a/img.png', {'png'}) is False", "assert has_safe_ext('bad.exe', {'png'}) is False"],
         None),
        # --- regex_parsing (5) ---
        ("MT-16", "regex_parsing", "is_sha256_hex(s: str) -> bool",
         "Return True iff s is a str of exactly 64 lowercase hex chars [0-9a-f] with no trailing newline.",
         ["assert is_sha256_hex('a' * 64) is True"],
         ["assert is_sha256_hex('a' * 64 + '\\n') is False", "assert is_sha256_hex('A' * 64) is False", "assert is_sha256_hex(None) is False"],
         "AssertionError: is_sha256_hex('a'*64 + '\\n') returned True because '$' matched before trailing newline; use fullmatch or \\Z"),
        ("MT-17", "regex_parsing", "extract_semver(text: str) -> tuple",
         "Extract first (major, minor, patch) ints from text, or (0, 0, 0) if absent.",
         ["assert extract_semver('v1.2.3') == (1, 2, 3)"],
         ["assert extract_semver('release-2.10.4-rc1') == (2, 10, 4)", "assert extract_semver('none') == (0, 0, 0)"],
         None),
        ("MT-18", "regex_parsing", "extract_emails(text: str) -> list",
         "Return list of simple email addresses matching [A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}.",
         ["assert extract_emails('hi a@b.com') == ['a@b.com']"],
         ["assert extract_emails('x@y.org and z@w.io') == ['x@y.org', 'z@w.io']", "assert extract_emails('no email') == []"],
         "AssertionError: extract_emails returned partial domain without TLD"),
        ("MT-19", "regex_parsing", "parse_kv_line(line: str) -> dict",
         "Parse space-separated key=value pairs into a dict.",
         ["assert parse_kv_line('a=1 b=2') == {'a': '1', 'b': '2'}"],
         ["assert parse_kv_line('') == {}", "assert parse_kv_line('host=localhost port=8080') == {'host': 'localhost', 'port': '8080'}"],
         None),
        ("MT-20", "regex_parsing", "is_iso_date(s: str) -> bool",
         "Return True iff s matches YYYY-MM-DD with month 01-12 and day 01-31 and no trailing newline.",
         ["assert is_iso_date('2026-12-13') is True"],
         ["assert is_iso_date('2026-13-01') is False", "assert is_iso_date('2026-12-13\\n') is False"],
         None),
        # --- bugfix_diff_patch (5) ---
        ("MT-21", "bugfix_diff_patch", "coalesce_strict(val, default)",
         "Return val unless val is None (preserve 0, False, and '').",
         ["assert coalesce_strict(None, 5) == 5"],
         ["assert coalesce_strict(0, 5) == 0", "assert coalesce_strict(False, True) is False", "assert coalesce_strict('', 'x') == ''"],
         "AssertionError: coalesce_strict(0, 5) returned 5 because `val or default` treats 0 as falsy; use `is None`"),
        ("MT-22", "bugfix_diff_patch", "dedupe_preserve(seq: list) -> list",
         "Return new list with duplicate elements removed while preserving first-seen order.",
         ["assert dedupe_preserve([1, 2, 1]) == [1, 2]"],
         ["assert dedupe_preserve([3, 1, 3, 2]) == [3, 1, 2]", "assert dedupe_preserve([]) == []"],
         None),
        ("MT-23", "bugfix_diff_patch", "is_strict_nonneg_int(val) -> bool",
         "Return True iff val is an int (and NOT a bool) >= 0.",
         ["assert is_strict_nonneg_int(0) is True"],
         ["assert is_strict_nonneg_int(True) is False", "assert is_strict_nonneg_int(-1) is False", "assert is_strict_nonneg_int(1.0) is False"],
         "AssertionError: is_strict_nonneg_int(True) returned True because bool subclasses int; exclude isinstance(val, bool)"),
        ("MT-24", "bugfix_diff_patch", "bounded_slice(items: list, start: int, limit: int) -> list",
         "Return items[max(0, start) : max(0, start) + max(0, limit)].",
         ["assert bounded_slice([1, 2, 3, 4], 1, 2) == [2, 3]"],
         ["assert bounded_slice([1, 2, 3], -5, 2) == [1, 2]", "assert bounded_slice([1, 2, 3], 0, -1) == []"],
         None),
        ("MT-25", "bugfix_diff_patch", "safe_get_nested(d: dict, keys: list, default=None)",
         "Walk nested dicts by keys, returning default if any key missing or non-dict encountered.",
         ["assert safe_get_nested({'a': {'b': 1}}, ['a', 'b']) == 1"],
         ["assert safe_get_nested({'a': 5}, ['a', 'b'], -1) == -1", "assert safe_get_nested({}, ['x'], 0) == 0"],
         None),
    ]
    out: List[Dict[str, Any]] = []
    for cid, spec, sig, desc, pub, hid, tb in specs:
        out.append({
            "case_id": cid,
            "expected_specialist": spec,
            "allowed_specialists": [spec, "core"] if spec != "core" else ["core"],
            "signature": sig,
            "instruction": f"Route to `{spec}` to implement `def {sig}:` — {desc}",
            "public_tests": pub,
            "hidden_tests": hid,
            "seeded_assertion_traceback": tb,
        })
    return out


MULTI_TURN_25_CASES: List[Dict[str, Any]] = _build_25_cases()


def _build_fresh_25_cases() -> List[Dict[str, Any]]:
    """Build 25 fresh, unseen multi-turn repository tasks disjoint from MULTI_TURN_25_CASES."""
    specs = [
        # --- core (5) ---
        ("MTF-01", "core", "wrap_index(idx: int, length: int) -> int",
         "Return idx wrapped modulo length into [0, length-1], or 0 if length <= 0.",
         ["assert wrap_index(5, 3) == 2"],
         ["assert wrap_index(-1, 4) == 3", "assert wrap_index(2, 0) == 0", "assert wrap_index(0, 5) == 0"],
         "AssertionError: wrap_index(2, 0) raised ZeroDivisionError instead of returning 0"),
        ("MTF-02", "core", "flatten_one_level(nested: list) -> list",
         "Flatten one level of nested lists while keeping non-list elements in order.",
         ["assert flatten_one_level([[1, 2], [3]]) == [1, 2, 3]"],
         ["assert flatten_one_level([1, [2, 3], [], 4]) == [1, 2, 3, 4]", "assert flatten_one_level([]) == []"],
         None),
        ("MTF-03", "core", "invert_unique_dict(d: dict) -> dict",
         "Return a new dict mapping each value to its key without mutating d.",
         ["assert invert_unique_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}"],
         ["orig={'x': 9}; res=invert_unique_dict(orig); assert res=={9: 'x'} and orig=={'x': 9}", "assert invert_unique_dict({}) == {}"],
         "AssertionError: invert_unique_dict mutated input dict or failed on empty dict"),
        ("MTF-04", "core", "sliding_pairs(seq: list) -> list",
         "Return list of adjacent (seq[i], seq[i+1]) tuples; return [] if len(seq) < 2.",
         ["assert sliding_pairs([1, 2, 3]) == [(1, 2), (2, 3)]"],
         ["assert sliding_pairs([42]) == []", "assert sliding_pairs([]) == []"],
         None),
        ("MTF-05", "core", "repeat_pad(items: list, target_len: int, fill=0) -> list",
         "Return a new list truncated to target_len or right-padded with fill up to target_len (empty if target_len <= 0).",
         ["assert repeat_pad([1, 2], 4, 0) == [1, 2, 0, 0]"],
         ["assert repeat_pad([1, 2, 3], 2, 0) == [1, 2]", "assert repeat_pad([1], 0, 0) == []"],
         None),
        # --- data (5) ---
        ("MTF-06", "data", "median_numeric(values: list) -> float",
         "Return median of non-None numeric values as float, or 0.0 if empty.",
         ["assert median_numeric([1, 3, 2]) == 2.0"],
         ["assert median_numeric([1, 2, 3, 4]) == 2.5", "assert median_numeric([None]) == 0.0"],
         "AssertionError: median_numeric([1, 2, 3, 4]) returned 2 instead of 2.5 (even-length average required)"),
        ("MTF-07", "data", "sum_by_category(rows: list, cat_key: str, val_key: str) -> dict",
         "Sum numeric row[val_key] per row[cat_key], skipping rows missing either key.",
         ["assert sum_by_category([{'c': 'a', 'v': 2}, {'c': 'a', 'v': 3}], 'c', 'v') == {'a': 5}"],
         ["assert sum_by_category([{'c': 'a'}, {'c': 'b', 'v': 4}], 'c', 'v') == {'b': 4}", "assert sum_by_category([], 'c', 'v') == {}"],
         None),
        ("MTF-08", "data", "zscore_list(xs: list) -> list",
         "Return population z-scores (x - mean)/std for xs; return zeros of same length if std == 0 or [] if empty.",
         ["assert zscore_list([0.0, 2.0]) == [-1.0, 1.0]"],
         ["assert zscore_list([5.0, 5.0]) == [0.0, 0.0]", "assert zscore_list([]) == []"],
         "AssertionError: zscore_list([5.0, 5.0]) raised ZeroDivisionError when std == 0"),
        ("MTF-09", "data", "pivot_counts(pairs: list) -> dict",
         "Given list of (group, label) tuples, return {group: {label: count}}.",
         ["assert pivot_counts([('g1', 'a'), ('g1', 'a')]) == {'g1': {'a': 2}}"],
         ["assert pivot_counts([('g1', 'a'), ('g2', 'b')]) == {'g1': {'a': 1}, 'g2': {'b': 1}}", "assert pivot_counts([]) == {}"],
         None),
        ("MTF-10", "data", "drop_outliers_iqr(xs: list, lo: float, hi: float) -> list",
         "Return elements of xs within closed interval [lo, hi] preserving order.",
         ["assert drop_outliers_iqr([1, 5, 10], 2, 8) == [5]"],
         ["assert drop_outliers_iqr([2, 8, 9], 2, 8) == [2, 8]", "assert drop_outliers_iqr([], 0, 1) == []"],
         None),
        # --- security_sast_hardening (5) ---
        ("MTF-11", "security_sast_hardening", "is_safe_filename(name: str) -> bool",
         "Return True iff name is non-empty, has no '/', '\\\\', null byte, or '..' and is not '.' or '..'.",
         ["assert is_safe_filename('report_2026.pdf') is True"],
         ["assert is_safe_filename('../secret.txt') is False", "assert is_safe_filename('a/b.txt') is False", "assert is_safe_filename('') is False"],
         "AssertionError: is_safe_filename('../secret.txt') returned True; reject '..' and path separators"),
        ("MTF-12", "security_sast_hardening", "escape_html_basic(text: str) -> str",
         "Escape &, <, >, \", and ' to HTML entities (&amp;, &lt;, &gt;, &quot;, &#x27;).",
         ["assert escape_html_basic('<b>hi</b>') == '&lt;b&gt;hi&lt;/b&gt;'"],
         ["assert escape_html_basic('a & \"b\"') == 'a &amp; &quot;b&quot;'", "assert escape_html_basic(\"x'y\") == 'x&#x27;y'"],
         None),
        ("MTF-13", "security_sast_hardening", "is_safe_redirect_path(target: str) -> bool",
         "Return True iff target starts with a single '/' and NOT '//' and contains no '://' or CR/LF.",
         ["assert is_safe_redirect_path('/dashboard') is True"],
         ["assert is_safe_redirect_path('//evil.com') is False", "assert is_safe_redirect_path('https://evil.com') is False", "assert is_safe_redirect_path('/a\\nb') is False"],
         "AssertionError: is_safe_redirect_path('//evil.com') returned True; protocol-relative '//' must be rejected"),
        ("MTF-14", "security_sast_hardening", "redact_bearer_header(header: str) -> str",
         "If header starts with 'Bearer ' (case-insensitive), return 'Bearer ***'; else return '***'.",
         ["assert redact_bearer_header('Bearer secret123') == 'Bearer ***'"],
         ["assert redact_bearer_header('bearer abc') == 'Bearer ***'", "assert redact_bearer_header('Basic xyz') == '***'"],
         None),
        ("MTF-15", "security_sast_hardening", "is_valid_port(port) -> bool",
         "Return True iff port is an int (not bool) with 1 <= port <= 65535.",
         ["assert is_valid_port(8080) is True"],
         ["assert is_valid_port(True) is False", "assert is_valid_port(0) is False", "assert is_valid_port(70000) is False"],
         None),
        # --- regex_parsing (5) ---
        ("MTF-16", "regex_parsing", "is_uuid4_lower(s: str) -> bool",
         "Return True iff s is a str matching lowercase canonical UUID 8-4-4-4-12 hex with no trailing newline.",
         ["assert is_uuid4_lower('12345678-1234-4234-8234-1234567890ab') is True"],
         ["assert is_uuid4_lower('12345678-1234-4234-8234-1234567890ab\\n') is False", "assert is_uuid4_lower('12345678-1234-4234-8234-1234567890AB') is False", "assert is_uuid4_lower(None) is False"],
         "AssertionError: is_uuid4_lower accepted trailing newline or non-str; use isinstance(s, str) and re.fullmatch"),
        ("MTF-17", "regex_parsing", "extract_hashtags(text: str) -> list",
         "Return list of hashtag words (without '#') matching #[A-Za-z0-9_]+ in order.",
         ["assert extract_hashtags('hello #python and #ai_2') == ['python', 'ai_2']"],
         ["assert extract_hashtags('no tags here') == []", "assert extract_hashtags('#a #b') == ['a', 'b']"],
         None),
        ("MTF-18", "regex_parsing", "extract_ipv4s(text: str) -> list",
         "Return list of valid IPv4 strings (each octet 0-255, no leading-zero requirement) found in text.",
         ["assert extract_ipv4s('host 192.168.1.1 ok') == ['192.168.1.1']"],
         ["assert extract_ipv4s('bad 999.1.1.1 good 10.0.0.1') == ['10.0.0.1']", "assert extract_ipv4s('none') == []"],
         "AssertionError: extract_ipv4s matched invalid octet 999.1.1.1; validate each octet <= 255"),
        ("MTF-19", "regex_parsing", "normalize_whitespace(text: str) -> str",
         "Collapse runs of whitespace (spaces, tabs, newlines) to a single space and strip ends.",
         ["assert normalize_whitespace('  a   b\\t\\nc  ') == 'a b c'"],
         ["assert normalize_whitespace('   ') == ''", "assert normalize_whitespace('x') == 'x'"],
         None),
        ("MTF-20", "regex_parsing", "parse_log_level(line: str) -> str",
         "Extract uppercase log level among DEBUG, INFO, WARN, WARNING, ERROR, CRITICAL from line, or 'UNKNOWN'.",
         ["assert parse_log_level('[ERROR] disk full') == 'ERROR'"],
         ["assert parse_log_level('2026-12-13 INFO started') == 'INFO'", "assert parse_log_level('plain msg') == 'UNKNOWN'"],
         None),
        # --- bugfix_diff_patch (5) ---
        ("MTF-21", "bugfix_diff_patch", "append_item_pure(items: list, value) -> list",
         "Return a new list with value appended without mutating items (and handle items=None as []).",
         ["assert append_item_pure([1, 2], 3) == [1, 2, 3]"],
         ["src=[1]; out=append_item_pure(src, 2); assert out==[1, 2] and src==[1]", "assert append_item_pure(None, 5) == [5]"],
         "AssertionError: append_item_pure mutated caller list or crashed when items is None"),
        ("MTF-22", "bugfix_diff_patch", "safe_int_parse(val, default: int = 0) -> int",
         "Convert val to int, returning default on failure or if val is a bool or None.",
         ["assert safe_int_parse('42') == 42"],
         ["assert safe_int_parse(True, -1) == -1", "assert safe_int_parse('abc', 7) == 7", "assert safe_int_parse(None, 3) == 3"],
         None),
        ("MTF-23", "bugfix_diff_patch", "clamp_float_nan(val: float, lo: float, hi: float, default: float = 0.0) -> float",
         "Clamp val into [lo, hi]; if val is NaN, return default.",
         ["assert clamp_float_nan(0.5, 0.0, 1.0) == 0.5"],
         ["assert clamp_float_nan(float('nan'), 0.0, 1.0, 0.25) == 0.25", "assert clamp_float_nan(-2.0, 0.0, 1.0) == 0.0"],
         "AssertionError: clamp_float_nan(float('nan'), ...) returned nan instead of default; check math.isnan"),
        ("MTF-24", "bugfix_diff_patch", "remove_prefix_exact(text: str, prefix: str) -> str",
         "Remove prefix once from start of text if present (never strip character-set like lstrip).",
         ["assert remove_prefix_exact('pre_value', 'pre_') == 'value'"],
         ["assert remove_prefix_exact('aaa_x', 'a') == 'aa_x'", "assert remove_prefix_exact('hello', '') == 'hello'"],
         None),
        ("MTF-25", "bugfix_diff_patch", "first_non_none(values: list, default=None)",
         "Return the first element in values that is not None (preserve 0, False, ''), or default.",
         ["assert first_non_none([None, 0, 5]) == 0"],
         ["assert first_non_none([None, False, True]) is False", "assert first_non_none([None, None], 'fallback') == 'fallback'"],
         None),
    ]
    out: List[Dict[str, Any]] = []
    for cid, spec, sig, desc, pub, hid, tb in specs:
        out.append({
            "case_id": cid,
            "expected_specialist": spec,
            "allowed_specialists": [spec, "core"] if spec != "core" else ["core"],
            "signature": sig,
            "instruction": f"Route to `{spec}` to implement `def {sig}:` — {desc}",
            "public_tests": pub,
            "hidden_tests": hid,
            "seeded_assertion_traceback": tb,
        })
    return out


MULTI_TURN_FRESH_25_CASES: List[Dict[str, Any]] = _build_fresh_25_cases()


def _build_holdout_v5_25_cases() -> List[Dict[str, Any]]:
    """Build 25 brand-new, frozen independent holdout tasks (MTH-01..25) disjoint from MT and MTF."""
    specs = [
        # --- core (5) ---
        ("MTH-01", "core", "rotate_list_left(items: list, k: int) -> list",
         "Return a new list rotated left by k positions (handle empty list and k > len or negative k without mutating items).",
         ["assert rotate_list_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]"],
         ["src=[1,2,3]; assert rotate_list_left(src, 5) == [3, 1, 2] and src == [1, 2, 3]", "assert rotate_list_left([], 3) == []"],
         "AssertionError: rotate_list_left([], 3) raised ZeroDivisionError or mutated input; guard empty list and use k % len(items)"),
        ("MTH-02", "core", "interleave_lists(a: list, b: list) -> list",
         "Alternately interleave elements from a and b, appending any remaining tail from the longer list.",
         ["assert interleave_lists([1, 3], [2, 4]) == [1, 2, 3, 4]"],
         ["assert interleave_lists([1], [2, 3, 4]) == [1, 2, 3, 4]", "assert interleave_lists([], [9]) == [9]"],
         None),
        ("MTH-03", "core", "partition_even_odd(nums: list) -> tuple",
         "Return (evens, odds) preserving original order of integers in nums.",
         ["assert partition_even_odd([1, 2, 3, 4]) == ([2, 4], [1, 3])"],
         ["assert partition_even_odd([]) == ([], [])", "assert partition_even_odd([-2, -1, 0]) == ([-2, 0], [-1])"],
         "AssertionError: partition_even_odd([]) returned wrong structure; must always return a 2-tuple of lists ([], [])"),
        ("MTH-04", "core", "transpose_matrix(rows: list) -> list",
         "Transpose a rectangular 2D list of lists; return [] if rows is empty or first row is empty.",
         ["assert transpose_matrix([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]"],
         ["assert transpose_matrix([]) == []", "assert transpose_matrix([[1, 2, 3]]) == [[1], [2], [3]]"],
         None),
        ("MTH-05", "core", "count_transitions(seq: list) -> int",
         "Count indices i where seq[i] != seq[i+1]; return 0 if len(seq) < 2.",
         ["assert count_transitions([1, 1, 2, 2, 1]) == 2"],
         ["assert count_transitions([7]) == 0", "assert count_transitions([]) == 0"],
         None),
        # --- data (5) ---
        ("MTH-06", "data", "weighted_average(values: list, weights: list) -> float",
         "Return sum(v*w)/sum(w) as float; return 0.0 if empty, mismatched lengths, or total weight == 0.",
         ["assert weighted_average([10.0, 20.0], [1.0, 3.0]) == 17.5"],
         ["assert weighted_average([10.0], [0.0]) == 0.0", "assert weighted_average([], []) == 0.0"],
         "AssertionError: weighted_average([10.0], [0.0]) raised ZeroDivisionError; return 0.0 when sum(weights) == 0"),
        ("MTH-07", "data", "bucket_histogram(xs: list, width: int) -> dict",
         "Map each x in xs to bucket (x // width) * width and count occurrences; return {} if width <= 0.",
         ["assert bucket_histogram([1, 4, 12], 10) == {0: 2, 10: 1}"],
         ["assert bucket_histogram([5], 0) == {}", "assert bucket_histogram([], 10) == {}"],
         None),
        ("MTH-08", "data", "fill_missing_mean(values: list) -> list",
         "Replace None entries in values with arithmetic mean of non-None floats (or 0.0 if all None), without mutating input.",
         ["assert fill_missing_mean([2.0, None, 4.0]) == [2.0, 3.0, 4.0]"],
         ["src=[None, None]; out=fill_missing_mean(src); assert out==[0.0, 0.0] and src==[None, None]", "assert fill_missing_mean([]) == []"],
         "AssertionError: fill_missing_mean([None, None]) raised ZeroDivisionError; use 0.0 when no non-None values exist"),
        ("MTH-09", "data", "join_records_inner(left: list, right: list, key: str) -> list",
         "Inner-join list of dicts left and right on key, merging right fields over left into new dicts.",
         ["assert join_records_inner([{'id': 1, 'a': 2}], [{'id': 1, 'b': 3}], 'id') == [{'id': 1, 'a': 2, 'b': 3}]"],
         ["assert join_records_inner([{'id': 1}], [{'id': 2}], 'id') == []", "assert join_records_inner([], [{'id': 1}], 'id') == []"],
         None),
        ("MTH-10", "data", "rolling_max(xs: list, window: int) -> list",
         "Return list of maximums for each contiguous window of length window; return [] if window <= 0 or window > len(xs).",
         ["assert rolling_max([1, 3, 2, 5], 2) == [3, 3, 5]"],
         ["assert rolling_max([1, 2], 5) == []", "assert rolling_max([1, 2], 0) == []"],
         None),
        # --- security_sast_hardening (5) ---
        ("MTH-11", "security_sast_hardening", "is_safe_sql_ident(name: str) -> bool",
         "Return True iff name is a non-empty str matching ^[A-Za-z_][A-Za-z0-9_]*$ with no trailing newline.",
         ["assert is_safe_sql_ident('user_id') is True"],
         ["assert is_safe_sql_ident('user_id; DROP TABLE x') is False", "assert is_safe_sql_ident('1abc') is False", "assert is_safe_sql_ident('ok\\n') is False"],
         "AssertionError: is_safe_sql_ident('ok\\n') returned True; use re.fullmatch and reject trailing newline"),
        ("MTH-12", "security_sast_hardening", "strip_control_chars(text: str) -> str",
         "Remove ASCII control characters (ord < 32 or ord == 127) from text.",
         ["assert strip_control_chars('hello\\x00world\\n') == 'helloworld'"],
         ["assert strip_control_chars('a\\tb\\x7fc') == 'abc'", "assert strip_control_chars('clean 123') == 'clean 123'"],
         None),
        ("MTH-13", "security_sast_hardening", "is_safe_archive_member(path: str) -> bool",
         "Return True iff path is non-empty, relative (no leading '/' or drive colon ':'), and has no '..' path segment.",
         ["assert is_safe_archive_member('pkg/mod.py') is True"],
         ["assert is_safe_archive_member('../evil.py') is False", "assert is_safe_archive_member('/etc/hosts') is False", "assert is_safe_archive_member('C:evil.py') is False"],
         "AssertionError: is_safe_archive_member('C:evil.py') returned True; reject ':' as well as leading '/' and '..' segments"),
        ("MTH-14", "security_sast_hardening", "constant_time_eq(a: str, b: str) -> bool",
         "Compare two strings using hmac.compare_digest; return False if either argument is not a str.",
         ["assert constant_time_eq('tok', 'tok') is True"],
         ["assert constant_time_eq('tok', 'bad') is False", "assert constant_time_eq(None, 'tok') is False"],
         None),
        ("MTH-15", "security_sast_hardening", "is_allowed_host(host: str, allowlist: set) -> bool",
         "Return True iff lowercase host matches an entry in allowlist or is a strict subdomain of one (no partial suffix bypass).",
         ["assert is_allowed_host('api.example.com', {'example.com'}) is True"],
         ["assert is_allowed_host('badexample.com', {'example.com'}) is False", "assert is_allowed_host('EXAMPLE.COM', {'example.com'}) is True"],
         None),
        # --- regex_parsing (5) ---
        ("MTH-16", "regex_parsing", "is_hex_color(s: str) -> bool",
         "Return True iff s is a str matching '#' followed by exactly 3 or 6 hex chars [0-9a-fA-F] with no trailing newline.",
         ["assert is_hex_color('#ff00aa') is True"],
         ["assert is_hex_color('#abc\\n') is False", "assert is_hex_color('#12345') is False", "assert is_hex_color(None) is False"],
         "AssertionError: is_hex_color('#abc\\n') returned True or crashed on None; check isinstance(s, str) and use re.fullmatch"),
        ("MTH-17", "regex_parsing", "extract_quoted_strings(text: str) -> list",
         "Return list of double-quoted substrings (without surrounding quotes) in text.",
         ["assert extract_quoted_strings('say \"hi\" and \"bye\"') == ['hi', 'bye']"],
         ["assert extract_quoted_strings('no quotes') == []", "assert extract_quoted_strings('\"\"') == ['']"],
         None),
        ("MTH-18", "regex_parsing", "extract_env_vars(template: str) -> list",
         "Return list of unique variable names matching ${VAR_NAME} ([A-Z_][A-Z0-9_]*) preserving first-seen order.",
         ["assert extract_env_vars('host=${HOST} port=${PORT}') == ['HOST', 'PORT']"],
         ["assert extract_env_vars('${A} ${B} ${A}') == ['A', 'B']", "assert extract_env_vars('${bad}') == []"],
         "AssertionError: extract_env_vars('${A} ${B} ${A}') returned duplicate 'A'; deduplicate while preserving order"),
        ("MTH-19", "regex_parsing", "split_camel_case(ident: str) -> list",
         "Split a camelCase or PascalCase identifier into lowercase words.",
         ["assert split_camel_case('parseHttpHeader') == ['parse', 'http', 'header']"],
         ["assert split_camel_case('Simple') == ['simple']", "assert split_camel_case('') == []"],
         None),
        ("MTH-20", "regex_parsing", "parse_duration_seconds(spec: str) -> int",
         "Parse '<int><unit>' where unit is s, m, or h into total seconds; return -1 if invalid.",
         ["assert parse_duration_seconds('2m') == 120"],
         ["assert parse_duration_seconds('1h') == 3600", "assert parse_duration_seconds('5x') == -1", "assert parse_duration_seconds('10s\\n') == -1"],
         None),
        # --- bugfix_diff_patch (5) ---
        ("MTH-21", "bugfix_diff_patch", "remove_suffix_exact(text: str, suffix: str) -> str",
         "Remove suffix once from end of text if present (never strip character-set like rstrip, handle empty suffix).",
         ["assert remove_suffix_exact('data.json', '.json') == 'data'"],
         ["assert remove_suffix_exact('aaa', 'a') == 'aa'", "assert remove_suffix_exact('hello', '') == 'hello'"],
         "AssertionError: remove_suffix_exact('aaa', 'a') returned '' because rstrip stripped all 'a'; check endswith and slice once"),
        ("MTH-22", "bugfix_diff_patch", "safe_divide_int(a: int, b: int, default: int = 0) -> int",
         "Return integer floor division a // b, or default if b == 0 or either arg is a bool.",
         ["assert safe_divide_int(7, 2) == 3"],
         ["assert safe_divide_int(7, 0, -1) == -1", "assert safe_divide_int(True, 1, -1) == -1"],
         None),
        ("MTH-23", "bugfix_diff_patch", "merge_lists_unique(a: list, b: list) -> list",
         "Return a new list with unique items from a then b preserving first-seen order without mutating a or b.",
         ["assert merge_lists_unique([1, 2], [2, 3]) == [1, 2, 3]"],
         ["la=[1, 1]; lb=[2, 1]; out=merge_lists_unique(la, lb); assert out==[1, 2] and la==[1, 1] and lb==[2, 1]"],
         "AssertionError: merge_lists_unique([1, 1], [2, 1]) kept duplicates from a or mutated la; dedupe both lists in a new list"),
        ("MTH-24", "bugfix_diff_patch", "clamp_percentage(val: float) -> float",
         "Clamp float val into [0.0, 100.0]; return 0.0 if val is NaN.",
         ["assert clamp_percentage(55.5) == 55.5"],
         ["assert clamp_percentage(-10.0) == 0.0", "assert clamp_percentage(150.0) == 100.0", "assert clamp_percentage(float('nan')) == 0.0"],
         None),
        ("MTH-25", "bugfix_diff_patch", "get_dict_bool(d: dict, key: str, default: bool = False) -> bool",
         "Return d[key] only if key exists and value is strictly a bool (not int 1/0 or str); otherwise return default.",
         ["assert get_dict_bool({'flag': True}, 'flag') is True"],
         ["assert get_dict_bool({'flag': 1}, 'flag', False) is False", "assert get_dict_bool({'flag': False}, 'flag', True) is False"],
         None),
    ]
    out: List[Dict[str, Any]] = []
    for cid, spec, sig, desc, pub, hid, tb in specs:
        out.append({
            "case_id": cid,
            "expected_specialist": spec,
            "allowed_specialists": [spec, "core"] if spec != "core" else ["core"],
            "signature": sig,
            "instruction": f"Route to `{spec}` to implement `def {sig}:` — {desc}",
            "public_tests": pub,
            "hidden_tests": hid,
            "seeded_assertion_traceback": tb,
        })
    return out


MULTI_TURN_HOLDOUT_V5_25_CASES: List[Dict[str, Any]] = _build_holdout_v5_25_cases()


def _build_holdout_v9_25_cases() -> List[Dict[str, Any]]:
    """Build 25 brand-new, frozen independent holdout tasks (MTH9-01..25) disjoint from MT, MTF, and MTH."""
    specs = [
        # --- core (5) ---
        ("MTH9-01", "core", "chunk_list(items: list, size: int) -> list",
         "Split items into consecutive sublists of length size; return [] if size <= 0 or items is empty without mutating items.",
         ["assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]"],
         ["src=[1,2,3]; assert chunk_list(src, 0) == [] and src == [1, 2, 3]", "assert chunk_list([], 3) == []"],
         "AssertionError: chunk_list([1, 2, 3], 0) raised ValueError from range step 0; return [] when size <= 0"),
        ("MTH9-02", "core", "run_length_encode(seq: list) -> list",
         "Return list of (value, count) tuples for consecutive equal runs in seq; return [] for empty seq.",
         ["assert run_length_encode(['a', 'a', 'b']) == [('a', 2), ('b', 1)]"],
         ["assert run_length_encode([]) == []", "assert run_length_encode([1, 2, 1]) == [(1, 1), (2, 1), (1, 1)]"],
         None),
        ("MTH9-03", "core", "flatten_one_level(nested: list) -> list",
         "Flatten exactly one level of nested lists (keep non-list elements and deeper sublists intact without mutating input).",
         ["assert flatten_one_level([[1, 2], [3]]) == [1, 2, 3]"],
         ["assert flatten_one_level([1, [2, [3]], []]) == [1, 2, [3]]", "assert flatten_one_level([]) == []"],
         "AssertionError: flatten_one_level([1, [2, [3]], []]) crashed on non-list int 1 or over-flattened [3]; only unpack direct list elements"),
        ("MTH9-04", "core", "find_first_duplicate(items: list)",
         "Return the first item whose second occurrence appears earliest in items, or None if all items are unique.",
         ["assert find_first_duplicate([2, 1, 3, 2, 1]) == 2"],
         ["assert find_first_duplicate([1, 2, 3]) is None", "assert find_first_duplicate([3, 1, 1, 3]) == 1"],
         None),
        ("MTH9-05", "core", "invert_mapping_grouped(d: dict) -> dict",
         "Invert dict d so each value maps to a list of keys that had that value, preserving key insertion order.",
         ["assert invert_mapping_grouped({'a': 1, 'b': 2, 'c': 1}) == {1: ['a', 'c'], 2: ['b']}"],
         ["assert invert_mapping_grouped({}) == {}", "assert invert_mapping_grouped({'x': 0}) == {0: ['x']}"],
         None),
        # --- data (5) ---
        ("MTH9-06", "data", "min_max_normalize(values: list) -> list",
         "Scale numeric values into [0.0, 1.0] as floats; return all 0.0s if max == min, and [] if empty.",
         ["assert min_max_normalize([10.0, 20.0, 30.0]) == [0.0, 0.5, 1.0]"],
         ["assert min_max_normalize([5.0, 5.0]) == [0.0, 0.0]", "assert min_max_normalize([]) == []"],
         "AssertionError: min_max_normalize([5.0, 5.0]) raised ZeroDivisionError when max == min; return [0.0] * len(values)"),
        ("MTH9-07", "data", "group_sum_by_key(records: list, group_key: str, val_key: str) -> dict",
         "Sum numeric val_key per group_key across list of dicts, skipping records missing either key.",
         ["assert group_sum_by_key([{'k': 'a', 'v': 2}, {'k': 'a', 'v': 3}], 'k', 'v') == {'a': 5}"],
         ["assert group_sum_by_key([{'k': 'a'}], 'k', 'v') == {}", "assert group_sum_by_key([], 'k', 'v') == {}"],
         None),
        ("MTH9-08", "data", "median_numeric(values: list) -> float",
         "Return the median as float without mutating values; return 0.0 if values is empty.",
         ["assert median_numeric([3, 1, 2]) == 2.0"],
         ["src=[4, 1, 3, 2]; assert median_numeric(src) == 2.5 and src == [4, 1, 3, 2]", "assert median_numeric([]) == 0.0"],
         "AssertionError: median_numeric([]) crashed or mutated input list; sort a copy and return 0.0 for empty input"),
        ("MTH9-09", "data", "filter_records_eq(records: list, criteria: dict) -> list",
         "Return new list of dicts from records matching every (k, v) pair in criteria.",
         ["assert filter_records_eq([{'a': 1, 'b': 2}, {'a': 1, 'b': 3}], {'a': 1, 'b': 2}) == [{'a': 1, 'b': 2}]"],
         ["assert filter_records_eq([{'a': 1}], {'b': 2}) == []", "assert filter_records_eq([{'a': 1}], {}) == [{'a': 1}]"],
         None),
        ("MTH9-10", "data", "cumulative_sums(nums: list) -> list",
         "Return running cumulative sum list of nums; return [] if nums is empty.",
         ["assert cumulative_sums([1, 2, 3]) == [1, 3, 6]"],
         ["assert cumulative_sums([]) == []", "assert cumulative_sums([-1, 1, 5]) == [-1, 0, 5]"],
         None),
        # --- security_sast_hardening (5) ---
        ("MTH9-11", "security_sast_hardening", "is_safe_http_header_value(val: str) -> bool",
         "Return True iff val is a str containing no CR ('\\r'), LF ('\\n'), or NUL ('\\x00') characters.",
         ["assert is_safe_http_header_value('application/json') is True"],
         ["assert is_safe_http_header_value('ok\\r\\nX-Injected: 1') is False", "assert is_safe_http_header_value('a\\x00b') is False", "assert is_safe_http_header_value(None) is False"],
         "AssertionError: is_safe_http_header_value(None) crashed or allowed NUL byte; check isinstance(val, str) and reject \\r, \\n, and \\x00"),
        ("MTH9-12", "security_sast_hardening", "mask_api_key(key: str) -> str",
         "If key has length <= 4 return '*' * len(key); otherwise mask all but the last 4 characters with '*'.",
         ["assert mask_api_key('sk_test_1234') == '********1234'"],
         ["assert mask_api_key('abcd') == '****'", "assert mask_api_key('') == ''"],
         None),
        ("MTH9-13", "security_sast_hardening", "is_safe_redirect_path(path: str) -> bool",
         "Return True iff path is a str starting with single '/' (not '//'), with no backslash '\\\\' and no '://' scheme.",
         ["assert is_safe_redirect_path('/dashboard/home') is True"],
         ["assert is_safe_redirect_path('//evil.com') is False", "assert is_safe_redirect_path('/\\\\evil.com') is False", "assert is_safe_redirect_path('https://evil.com') is False"],
         "AssertionError: is_safe_redirect_path('//evil.com') or '/\\\\evil.com' returned True; reject '//', '\\\\', and '://'"),
        ("MTH9-14", "security_sast_hardening", "sanitize_filename(name: str) -> str",
         "Replace any character not in [A-Za-z0-9._-] with '_', strip leading dots, and return 'file' if empty.",
         ["assert sanitize_filename('report 2026.pdf') == 'report_2026.pdf'"],
         ["assert sanitize_filename('...hidden') == 'hidden'", "assert sanitize_filename('...') == 'file'"],
         None),
        ("MTH9-15", "security_sast_hardening", "is_within_size_limit(data: bytes, max_bytes: int) -> bool",
         "Return True iff isinstance(data, (bytes, bytearray)) and max_bytes >= 0 and len(data) <= max_bytes.",
         ["assert is_within_size_limit(b'abc', 5) is True"],
         ["assert is_within_size_limit(b'abcdef', 5) is False", "assert is_within_size_limit('abc', 5) is False", "assert is_within_size_limit(b'', -1) is False"],
         None),
        # --- regex_parsing (5) ---
        ("MTH9-16", "regex_parsing", "is_iso_date(s: str) -> bool",
         "Return True iff s is a str matching YYYY-MM-DD (4 digits, 01-12 month, 01-31 day) with no trailing newline.",
         ["assert is_iso_date('2026-12-15') is True"],
         ["assert is_iso_date('2026-13-01') is False", "assert is_iso_date('2026-12-15\\n') is False", "assert is_iso_date(None) is False"],
         "AssertionError: is_iso_date('2026-12-15\\n') returned True or crashed on None; import re, check isinstance(s, str), validate month 01-12 and day 01-31 with fullmatch"),
        ("MTH9-17", "regex_parsing", "extract_hashtags(text: str) -> list",
         "Return list of hashtag words (without '#') matching #[A-Za-z][A-Za-z0-9_]* in order of appearance.",
         ["assert extract_hashtags('Hello #python and #AI_2026!') == ['python', 'AI_2026']"],
         ["assert extract_hashtags('no tags #123') == []", "assert extract_hashtags('#a #b') == ['a', 'b']"],
         None),
        ("MTH9-18", "regex_parsing", "parse_key_value_pairs(line: str) -> dict",
         "Parse whitespace-separated 'key=value' tokens where key matches [A-Za-z_][A-Za-z0-9_]* into a dict, ignoring malformed tokens.",
         ["assert parse_key_value_pairs('a=1 b=two') == {'a': '1', 'b': 'two'}"],
         ["assert parse_key_value_pairs('bad x=10 9bad=2 y=a=b') == {'x': '10', 'y': 'a=b'}", "assert parse_key_value_pairs('') == {}"],
         "AssertionError: parse_key_value_pairs('y=a=b') failed on multiple '='; use split('=', 1) and validate key identifier"),
        ("MTH9-19", "regex_parsing", "extract_ipv4_addresses(text: str) -> list",
         "Return list of valid IPv4 strings (4 dot-separated octets each 0..255) found in text.",
         ["assert extract_ipv4_addresses('host 192.168.1.1 ok') == ['192.168.1.1']"],
         ["assert extract_ipv4_addresses('bad 999.1.1.1 good 10.0.0.1') == ['10.0.0.1']", "assert extract_ipv4_addresses('none') == []"],
         None),
        ("MTH9-20", "regex_parsing", "normalize_whitespace(text: str) -> str",
         "Collapse all consecutive whitespace runs into a single ASCII space and strip leading/trailing whitespace.",
         ["assert normalize_whitespace('  a\\t\\nb   c  ') == 'a b c'"],
         ["assert normalize_whitespace('   ') == ''", "assert normalize_whitespace('x') == 'x'"],
         None),
        # --- bugfix_diff_patch (5) ---
        ("MTH9-21", "bugfix_diff_patch", "remove_prefix_exact(text: str, prefix: str) -> str",
         "Remove prefix once from start of text if present (never strip character-set like lstrip, handle empty prefix).",
         ["assert remove_prefix_exact('unhappy', 'un') == 'happy'"],
         ["assert remove_prefix_exact('aaa', 'a') == 'aa'", "assert remove_prefix_exact('hello', '') == 'hello'"],
         "AssertionError: remove_prefix_exact('aaa', 'a') returned '' because lstrip stripped all 'a'; check startswith and slice once"),
        ("MTH9-22", "bugfix_diff_patch", "safe_list_get(items: list, index: int, default=None)",
         "Return items[index] if -len(items) <= index < len(items) and index is not a bool; otherwise return default.",
         ["assert safe_list_get([10, 20], 1) == 20"],
         ["assert safe_list_get([10, 20], 5, -1) == -1", "assert safe_list_get([10, 20], True, -1) == -1"],
         None),
        ("MTH9-23", "bugfix_diff_patch", "merge_dicts_shallow(base: dict, override: dict) -> dict",
         "Return a new dict merging base and override (override wins) without mutating either input dict.",
         ["assert merge_dicts_shallow({'a': 1}, {'b': 2}) == {'a': 1, 'b': 2}"],
         ["d1={'a': 1}; d2={'a': 2}; out=merge_dicts_shallow(d1, d2); assert out=={'a': 2} and d1=={'a': 1} and d2=={'a': 2}"],
         "AssertionError: merge_dicts_shallow mutated base dict d1 in place; copy into a new dict before updating"),
        ("MTH9-24", "bugfix_diff_patch", "parse_int_strict(text: str, default: int = 0) -> int",
         "Parse base-10 integer string (optional leading +/- with digits only, no surrounding whitespace or floats); return default on invalid or non-str.",
         ["assert parse_int_strict('-42') == -42"],
         ["assert parse_int_strict(' 42 ', -1) == -1", "assert parse_int_strict('3.14', -1) == -1", "assert parse_int_strict(True, -1) == -1"],
         None),
        ("MTH9-25", "bugfix_diff_patch", "dedupe_preserve_order(items: list) -> list",
         "Return a new list with unique elements from items preserving first-seen order without mutating items.",
         ["assert dedupe_preserve_order([3, 1, 3, 2, 1]) == [3, 1, 2]"],
         ["src=[2, 2, 1]; out=dedupe_preserve_order(src); assert out==[2, 1] and src==[2, 2, 1]", "assert dedupe_preserve_order([]) == []"],
         None),
    ]
    out: List[Dict[str, Any]] = []
    for cid, spec, sig, desc, pub, hid, tb in specs:
        out.append({
            "case_id": cid,
            "expected_specialist": spec,
            "allowed_specialists": [spec, "core"] if spec != "core" else ["core"],
            "signature": sig,
            "instruction": f"Route to `{spec}` to implement `def {sig}:` — {desc}",
            "public_tests": pub,
            "hidden_tests": hid,
            "seeded_assertion_traceback": tb,
        })
    return out


MULTI_TURN_HOLDOUT_V9_25_CASES: List[Dict[str, Any]] = _build_holdout_v9_25_cases()


def _build_holdout_v10_25_cases() -> List[Dict[str, Any]]:
    """Build 25 brand-new, frozen independent holdout tasks (MTH10-01..25) disjoint from MT, MTF, MTH, and MTH9."""
    specs = [
        # --- core (5) ---
        ("MTH10-01", "core", "sliding_pairs(items: list) -> list",
         "Return list of adjacent 2-tuples (items[i], items[i+1]) without mutating items; return [] if len(items) < 2.",
         ["assert sliding_pairs([1, 2, 3]) == [(1, 2), (2, 3)]"],
         ["src=[9]; assert sliding_pairs(src) == [] and src == [9]", "assert sliding_pairs([]) == []"],
         "AssertionError: sliding_pairs([9]) raised IndexError or returned wrong value; return [] when len(items) < 2"),
        ("MTH10-02", "core", "split_by_predicate(items: list, predicate) -> tuple",
         "Return (matched, unmatched) lists preserving original order without mutating items.",
         ["assert split_by_predicate([1, 2, 3, 4], lambda x: x > 2) == ([3, 4], [1, 2])"],
         ["assert split_by_predicate([], lambda x: True) == ([], [])", "assert split_by_predicate([0, 1], bool) == ([1], [0])"],
         None),
        ("MTH10-03", "core", "repeat_elements(items: list, times: int) -> list",
         "Return a new list with each element of items repeated times times; return [] if times <= 0 or items is empty.",
         ["assert repeat_elements(['a', 'b'], 2) == ['a', 'a', 'b', 'b']"],
         ["assert repeat_elements([1, 2], 0) == []", "assert repeat_elements([1, 2], -3) == []"],
         "AssertionError: repeat_elements([1, 2], -3) returned non-empty or raised error; return [] whenever times <= 0"),
        ("MTH10-04", "core", "common_elements_ordered(a: list, b: list) -> list",
         "Return unique elements present in both a and b preserving first-seen order in a.",
         ["assert common_elements_ordered([3, 1, 2, 1], [2, 3, 4]) == [3, 2]"],
         ["assert common_elements_ordered([1, 2], [3, 4]) == []", "assert common_elements_ordered([], [1]) == []"],
         None),
        ("MTH10-05", "core", "pad_list_right(items: list, length: int, fill=None) -> list",
         "Return a new list padded on the right with fill up to length (or copy of items if already >= length) without mutating items.",
         ["assert pad_list_right([1, 2], 4, 0) == [1, 2, 0, 0]"],
         ["src=[1, 2, 3]; out=pad_list_right(src, 2, 0); assert out==[1, 2, 3] and src==[1, 2, 3] and out is not src"],
         None),
        # --- data (5) ---
        ("MTH10-06", "data", "moving_average(values: list, window: int) -> list",
         "Return list of float arithmetic means for each contiguous window of length window; return [] if window <= 0 or window > len(values).",
         ["assert moving_average([2.0, 4.0, 6.0], 2) == [3.0, 5.0]"],
         ["assert moving_average([1.0, 2.0], 0) == []", "assert moving_average([1.0, 2.0], 5) == []"],
         "AssertionError: moving_average([1.0, 2.0], 0) raised ZeroDivisionError; return [] when window <= 0 or window > len(values)"),
        ("MTH10-07", "data", "count_by_field(records: list, field: str) -> dict",
         "Count occurrences of each value of field across list of dicts, skipping dicts missing field.",
         ["assert count_by_field([{'t': 'x'}, {'t': 'y'}, {'t': 'x'}], 't') == {'x': 2, 'y': 1}"],
         ["assert count_by_field([{'a': 1}], 't') == {}", "assert count_by_field([], 't') == {}"],
         None),
        ("MTH10-08", "data", "z_scores(values: list) -> list",
         "Return population z-scores (v - mean) / std as floats; return all 0.0s if std == 0, and [] if empty.",
         ["assert z_scores([2.0, 4.0]) == [-1.0, 1.0]"],
         ["assert z_scores([7.0, 7.0, 7.0]) == [0.0, 0.0, 0.0]", "assert z_scores([]) == []"],
         "AssertionError: z_scores([7.0, 7.0, 7.0]) raised ZeroDivisionError when std == 0; return [0.0] * len(values)"),
        ("MTH10-09", "data", "project_fields(records: list, fields: list) -> list",
         "Return new list of dicts containing only keys in fields that exist in each record.",
         ["assert project_fields([{'a': 1, 'b': 2, 'c': 3}], ['a', 'c']) == [{'a': 1, 'c': 3}]"],
         ["assert project_fields([{'a': 1}], ['b']) == [{}]", "assert project_fields([], ['a']) == []"],
         None),
        ("MTH10-10", "data", "percentile_rank(values: list, target: float) -> float",
         "Return fraction (0.0..1.0) of elements in values strictly <= target; return 0.0 if values is empty.",
         ["assert percentile_rank([10, 20, 30, 40], 20) == 0.5"],
         ["assert percentile_rank([], 5.0) == 0.0", "assert percentile_rank([1, 2], 0) == 0.0"],
         None),
        # --- security_sast_hardening (5) ---
        ("MTH10-11", "security_sast_hardening", "is_safe_env_key(key: str) -> bool",
         "Return True iff key is a non-empty str matching ^[A-Z_][A-Z0-9_]*$ with no trailing newline.",
         ["assert is_safe_env_key('API_TOKEN_1') is True"],
         ["assert is_safe_env_key('api_token') is False", "assert is_safe_env_key('OK\\n') is False", "assert is_safe_env_key(None) is False"],
         "AssertionError: is_safe_env_key('OK\\n') returned True or crashed on None; import re, check isinstance(key, str), and use re.fullmatch"),
        ("MTH10-12", "security_sast_hardening", "redact_bearer_token(header: str) -> str",
         "If header is a str starting with 'Bearer ' (case-insensitive), return 'Bearer [REDACTED]'; otherwise return header unchanged.",
         ["assert redact_bearer_token('Bearer secret123') == 'Bearer [REDACTED]'"],
         ["assert redact_bearer_token('bearer abc') == 'Bearer [REDACTED]'", "assert redact_bearer_token('Basic xyz') == 'Basic xyz'"],
         None),
        ("MTH10-13", "security_sast_hardening", "is_safe_subpath(root: str, target: str) -> bool",
         "Return True iff target is a relative str with no leading '/', no drive ':', no NUL, and no '..' segment after normalizing separators.",
         ["assert is_safe_subpath('/srv', 'data/file.txt') is True"],
         ["assert is_safe_subpath('/srv', '../etc/passwd') is False", "assert is_safe_subpath('/srv', 'a\\\\..\\\\b') is False", "assert is_safe_subpath('/srv', '/etc/passwd') is False"],
         "AssertionError: is_safe_subpath('/srv', 'a\\\\..\\\\b') returned True; normalize backslashes to '/' and reject any '..' segment, ':', NUL, or leading '/'"),
        ("MTH10-14", "security_sast_hardening", "escape_html_basic(text: str) -> str",
         "Escape &, <, >, \", and ' to HTML entities (&amp;, &lt;, &gt;, &quot;, &#x27;).",
         ["assert escape_html_basic('<a href=\"x\">a&b</a>') == '&lt;a href=&quot;x&quot;&gt;a&amp;b&lt;/a&gt;'"],
         ["assert escape_html_basic(\"it's\") == 'it&#x27;s'", "assert escape_html_basic('plain') == 'plain'"],
         None),
        ("MTH10-15", "security_sast_hardening", "is_allowed_mime_type(mime: str, allowed: set) -> bool",
         "Strip optional parameters after ';', lowercase and trim whitespace, and check membership in lowercase allowed set; return False for non-str.",
         ["assert is_allowed_mime_type('application/json; charset=utf-8', {'application/json'}) is True"],
         ["assert is_allowed_mime_type('TEXT/HTML; charset=utf-8', {'application/json'}) is False", "assert is_allowed_mime_type(None, {'application/json'}) is False"],
         None),
        # --- regex_parsing (5) ---
        ("MTH10-16", "regex_parsing", "is_semver_core(s: str) -> bool",
         "Return True iff s is a str matching MAJOR.MINOR.PATCH (non-negative integers without leading zeros except '0' itself) and no trailing newline.",
         ["assert is_semver_core('1.2.3') is True"],
         ["assert is_semver_core('01.2.3') is False", "assert is_semver_core('1.2.3\\n') is False", "assert is_semver_core('0.0.1') is True"],
         "AssertionError: is_semver_core('01.2.3') or '1.2.3\\n' returned True; import re, reject leading zeros like '01', and use re.fullmatch"),
        ("MTH10-17", "regex_parsing", "extract_emails_basic(text: str) -> list",
         "Return list of email-like substrings matching [A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,} in order.",
         ["assert extract_emails_basic('contact a@b.com or c.d@x.org.') == ['a@b.com', 'c.d@x.org']"],
         ["assert extract_emails_basic('none here @bad') == []", "assert extract_emails_basic('u@host.io') == ['u@host.io']"],
         None),
        ("MTH10-18", "regex_parsing", "extract_markdown_links(text: str) -> list",
         "Return list of (label, url) tuples from Markdown links [label](url) without nested brackets/parens.",
         ["assert extract_markdown_links('see [docs](https://a.test) and [api](https://b.test)') == [('docs', 'https://a.test'), ('api', 'https://b.test')]"],
         ["assert extract_markdown_links('no links [only]') == []", "assert extract_markdown_links('[x](/p)') == [('x', '/p')]"],
         "AssertionError: extract_markdown_links returned wrong tuple format or missed links; import re and use re.findall(r'\\[([^\\[\\]]+)\\]\\(([^()]+)\\)', text)"),
        ("MTH10-19", "regex_parsing", "snake_to_camel(ident: str) -> str",
         "Convert lower_snake_case identifier to lowerCamelCase, ignoring leading/trailing underscores.",
         ["assert snake_to_camel('parse_http_header') == 'parseHttpHeader'"],
         ["assert snake_to_camel('_leading_val_') == 'leadingVal'", "assert snake_to_camel('') == ''"],
         None),
        ("MTH10-20", "regex_parsing", "extract_integers(text: str) -> list",
         "Return list of signed base-10 ints (optional leading '-') found in text in order of appearance.",
         ["assert extract_integers('temp -5 to 12 deg') == [-5, 12]"],
         ["assert extract_integers('no digits') == []", "assert extract_integers('a-1b2') == [-1, 2]"],
         None),
        # --- bugfix_diff_patch (5) ---
        ("MTH10-21", "bugfix_diff_patch", "replace_last(text: str, old: str, new: str) -> str",
         "Replace only the last occurrence of old in text with new (if old is empty or not found, return text unchanged).",
         ["assert replace_last('a-b-c', '-', ':') == 'a-b:c'"],
         ["assert replace_last('hello', '', 'x') == 'hello'", "assert replace_last('hello', 'z', 'x') == 'hello'"],
         "AssertionError: replace_last('hello', '', 'x') inserted 'x' at end; return text unchanged when old == '' or old not in text"),
        ("MTH10-22", "bugfix_diff_patch", "safe_float_div(a: float, b: float, default: float = 0.0) -> float",
         "Return float a / b, or default if b == 0 or either arg is a bool or NaN.",
         ["assert safe_float_div(5.0, 2.0) == 2.5"],
         ["assert safe_float_div(5.0, 0.0, -1.0) == -1.0", "assert safe_float_div(True, 2.0, -1.0) == -1.0"],
         None),
        ("MTH10-23", "bugfix_diff_patch", "append_unique_copy(items: list, value) -> list",
         "Return a new list with value appended only if not already present (using strict equality + type for bool/int distinction), without mutating items.",
         ["assert append_unique_copy([1, 2], 3) == [1, 2, 3]"],
         ["src=[1, 2]; out=append_unique_copy(src, 2); assert out==[1, 2] and out is not src and src==[1, 2]", "assert append_unique_copy([1], True) == [1, True]"],
         "AssertionError: append_unique_copy([1], True) treated True == 1 as duplicate or mutated src; compare type(x) is type(value) and x == value in a new list"),
        ("MTH10-24", "bugfix_diff_patch", "truncate_ellipsis(text: str, max_len: int) -> str",
         "If len(text) <= max_len return text; if max_len <= 3 return text[:max(0, max_len)]; otherwise return text[:max_len-3] + '...'.",
         ["assert truncate_ellipsis('abcdefgh', 6) == 'abc...'"],
         ["assert truncate_ellipsis('abc', 6) == 'abc'", "assert truncate_ellipsis('abcdef', 2) == 'ab'", "assert truncate_ellipsis('abc', 0) == ''"],
         None),
        ("MTH10-25", "bugfix_diff_patch", "pop_key_copy(d: dict, key: str) -> dict",
         "Return a shallow copy of dict d without key (if present), without mutating d.",
         ["assert pop_key_copy({'a': 1, 'b': 2}, 'a') == {'b': 2}"],
         ["src={'a': 1}; out=pop_key_copy(src, 'a'); assert out=={} and src=={'a': 1}", "assert pop_key_copy({'a': 1}, 'z') == {'a': 1}"],
         None),
    ]
    out: List[Dict[str, Any]] = []
    for cid, spec, sig, desc, pub, hid, tb in specs:
        out.append({
            "case_id": cid,
            "expected_specialist": spec,
            "allowed_specialists": [spec, "core"] if spec != "core" else ["core"],
            "signature": sig,
            "instruction": f"Route to `{spec}` to implement `def {sig}:` — {desc}",
            "public_tests": pub,
            "hidden_tests": hid,
            "seeded_assertion_traceback": tb,
        })
    return out


MULTI_TURN_HOLDOUT_V10_25_CASES: List[Dict[str, Any]] = _build_holdout_v10_25_cases()


def resolve_step2_dispatch(
    parsed: Optional[Mapping[str, Any]],
    allowed_roster: Sequence[str] = ALLOWED_ROSTER,
) -> tuple[bool, Optional[str], str]:
    """Enforce single authoritative `specialist` field and reject explicit conflicts with `arguments.expert`."""
    if not isinstance(parsed, Mapping):
        return False, None, "invalid_json"
    top_spec = str(parsed.get("specialist") or "").strip()
    args_d = parsed.get("arguments") if isinstance(parsed.get("arguments"), Mapping) else {}
    arg_exp = str(args_d.get("expert") or "").strip()
    if top_spec and arg_exp and top_spec != arg_exp:
        return False, None, f"conflict_specialist_vs_expert:{top_spec}!={arg_exp}"
    chosen = top_spec or arg_exp
    if not chosen:
        return False, None, "missing_specialist"
    if chosen not in set(allowed_roster):
        return False, chosen, f"unregistered_specialist:{chosen}"
    return True, chosen, "ok"


ALLOWED_STDLIB_IMPORTS = frozenset({
    "re", "json", "math", "hmac", "hashlib", "collections", "itertools",
    "functools", "heapq", "bisect", "string", "datetime", "decimal",
    "fractions", "statistics", "operator",
})


def extract_source_contract(instruction: str) -> str:
    """Extract the verbatim authoritative source contract after the em-dash separator."""
    raw = (instruction or "").strip()
    for sep in (" — ", "—", " -- "):
        if sep in raw:
            tail = raw.split(sep, 1)[1].strip()
            if tail:
                return tail
    return raw


def resolve_allowlisted_imports(
    parsed: Optional[Mapping[str, Any]],
    *,
    specialist: Optional[str] = None,
    source_contract: str = "",
) -> List[str]:
    """Return sorted allowlisted stdlib module names from controller request + domain/contract hints."""
    mods: set[str] = set()
    if isinstance(parsed, Mapping):
        args = parsed.get("arguments")
        if isinstance(args, Mapping):
            raw_imp = args.get("imports")
            if isinstance(raw_imp, list):
                for item in raw_imp:
                    if isinstance(item, str):
                        m = item.strip()
                        if m.startswith("import "):
                            m = m[7:].strip()
                        if m in ALLOWED_STDLIB_IMPORTS:
                            mods.add(m)
    spec = (specialist or "").strip()
    low_contract = (source_contract or "").lower()
    if spec == "regex_parsing" or "regex" in low_contract:
        mods.add("re")
    if "json" in low_contract:
        mods.add("json")
    if "hmac" in low_contract:
        mods.add("hmac")
    return sorted(mods)


def assemble_deterministic_header(
    source_signature: str,
    guidance: str = "",
    imports: str = "",
    source_contract: str = "",
) -> str:
    """Deterministically compose valid multi-line Python header preserving exact source signature, optional source contract & imports."""
    clean_sig = source_signature.strip()
    if clean_sig.startswith("def "):
        clean_sig = clean_sig[4:].strip()
    if clean_sig.endswith(":"):
        clean_sig = clean_sig[:-1].strip()

    def _norm(txt: str) -> str:
        s = (
            (txt or "")
            .replace("\u2011", "-")
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace('"""', "'")
        )
        return " ".join(s.split()).strip()

    clean_guidance = _norm(guidance)
    clean_contract = _norm(source_contract)
    if clean_contract:
        if clean_guidance and clean_guidance.lower() != clean_contract.lower():
            clean_doc = f"{clean_contract}\n\n    Guidance: {clean_guidance}"
        else:
            clean_doc = clean_contract
    else:
        clean_doc = clean_guidance or f"Implement {clean_sig}."
    prefix = f"{imports.rstrip()}\n\n" if imports.strip() else ""
    return f'{prefix}def {clean_sig}:\n    """{clean_doc}"""'


def select_recovery_candidate(
    *,
    incumbent_code: Optional[str],
    incumbent_route_ok: bool,
    new_code: Optional[str],
    available_checks: Sequence[str],
    verifier_fn: Callable[[str, List[str]], tuple[bool, Optional[str]]],
    public_tests: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Rank route-qualified incumbent and new candidate lexicographically by:
      (ast_valid, original_public_tests_passed, all_available_checks_passed)
    preferring the incumbent on a tie. Never accesses hidden tests.
    """
    import ast as _ast
    import time as _time

    def _is_ast_valid(src: Optional[str]) -> bool:
        if not src or not src.strip():
            return False
        try:
            _ast.parse(src)
            return True
        except SyntaxError:
            return False

    all_checks = [c for c in available_checks if isinstance(c, str) and c.strip()]
    pub_checks = [c for c in (public_tests if public_tests is not None else available_checks) if isinstance(c, str) and c.strip()]
    t0 = _time.perf_counter()

    inc_ast = bool(incumbent_route_ok and _is_ast_valid(incumbent_code))
    inc_pub = False
    inc_all = False
    if inc_ast and incumbent_code:
        inc_pub = verifier_fn(incumbent_code, pub_checks)[0] if pub_checks else True
        if pub_checks == all_checks:
            inc_all = inc_pub
        elif inc_pub:
            inc_all = verifier_fn(incumbent_code, all_checks)[0] if all_checks else True

    new_ast = _is_ast_valid(new_code)
    new_pub = False
    new_all = False
    if new_ast and new_code:
        new_pub = verifier_fn(new_code, pub_checks)[0] if pub_checks else True
        if pub_checks == all_checks:
            new_all = new_pub
        elif new_pub:
            new_all = verifier_fn(new_code, all_checks)[0] if all_checks else True

    overhead_s = round(_time.perf_counter() - t0, 4)

    inc_rank = (int(inc_ast), int(inc_pub), int(inc_all)) if (incumbent_code and incumbent_route_ok) else (-1, -1, -1)
    new_rank = (int(new_ast), int(new_pub), int(new_all)) if new_code else (-1, -1, -1)
    incumbent_eligible = bool(incumbent_code and incumbent_route_ok and inc_all)

    if inc_rank >= new_rank and incumbent_code and incumbent_route_ok:
        selected_code = incumbent_code
        selected_candidate = "incumbent"
        selected_passed_recovery_assertions = inc_all
    else:
        selected_code = new_code
        selected_candidate = "new_recovery_candidate"
        selected_passed_recovery_assertions = new_all

    return {
        "selected_code": selected_code,
        "selected_candidate": selected_candidate,
        "incumbent_eligible": incumbent_eligible,
        "incumbent_rank": list(inc_rank),
        "new_candidate_rank": list(new_rank),
        "new_candidate_avail_checks_passed": bool(new_code and new_all),
        "selected_passed_recovery_assertions": bool(selected_passed_recovery_assertions),
        "verification_overhead_s": overhead_s,
    }


def _is_safe_literal_ast(node: Any) -> bool:
    """Allow ONLY pure Python literals (Constants, unary +/- numbers, and literal containers)."""
    import ast
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (type(None), bool, int, float, str))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) <= 16 and all(_is_safe_literal_ast(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return (
            len(node.keys) <= 16
            and all(k is not None and _is_safe_literal_ast(k) for k in node.keys)
            and all(_is_safe_literal_ast(v) for v in node.values)
        )
    return False


def extract_safe_regression_tests(
    parsed: Optional[Mapping[str, Any]],
    *,
    target_fn_name: Optional[str] = None,
    max_tests: int = 2,
) -> tuple[List[str], int]:
    """Extract up to `max_tests` restricted literal-equality assertions: `assert fn(lit, ...) ==|is lit`.

    Requires a resolved non-empty `target_fn_name`, rejects any optional assertion message
    (`node.msg is not None`), and reconstructs canonical assertion text from the validated AST.
    Returns `(accepted_tests, proposed_count)`.
    """
    import ast
    if not isinstance(parsed, Mapping):
        return [], 0
    args = parsed.get("arguments")
    if not isinstance(args, Mapping):
        return [], 0
    raw_list = args.get("regression_tests")
    if not isinstance(raw_list, list):
        return [], 0
    proposed = len(raw_list)
    if not target_fn_name or not target_fn_name.strip():
        return [], proposed
    clean_target = target_fn_name.strip()
    out: List[str] = []
    for item in raw_list:
        if not isinstance(item, str):
            continue
        stmt = item.strip()
        if not stmt.startswith("assert ") or "\n" in stmt or len(stmt) > 160:
            continue
        try:
            tree = ast.parse(stmt, mode="exec")
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
                continue
            assert_node = tree.body[0]
            if assert_node.msg is not None:
                continue
            test_node = assert_node.test
            if (
                not isinstance(test_node, ast.Compare)
                or len(test_node.ops) != 1
                or len(test_node.comparators) != 1
                or not isinstance(test_node.ops[0], (ast.Eq, ast.Is))
            ):
                continue
            call_node = test_node.left
            if not isinstance(call_node, ast.Call) or not isinstance(call_node.func, ast.Name):
                continue
            if call_node.func.id != clean_target:
                continue
            if not all(_is_safe_literal_ast(a) for a in call_node.args):
                continue
            if not all(kw.arg is not None and _is_safe_literal_ast(kw.value) for kw in call_node.keywords):
                continue
            if not _is_safe_literal_ast(test_node.comparators[0]):
                continue
            reconstructed = ast.unparse(ast.Assert(test=test_node, msg=None))
            out.append(reconstructed)
        except SyntaxError:
            continue
        if len(out) >= max_tests:
            break
    return out, proposed


def _header_token_count(parsed: Mapping[str, Any]) -> int:
    args = parsed.get("arguments") or {}
    hdr = str(args.get("header") or args.get("guidance") or args.get("prefix_code") or "")
    return len(deterministic_tokenize(hdr))


def run_step2_multiturn_benchmark(
    *,
    mode: str,
    live_url: Optional[str] = None,
    model_id: str = "mock-falcon-h1r-7b",
    ncm_url: Optional[str] = None,
    max_tokens: int = 2048,
    timeout_s: float = 180.0,
    contract_mode: str = "legacy",
    matched_context_slope_ok: Optional[bool] = None,
    use_bwrap_verifier: bool = True,
    response_format: Optional[Mapping[str, Any]] = None,
    preserve_source_contract: bool = False,
    explicit_stdlib_imports: bool = False,
    deterministic_regex_import: bool = False,
    retain_incumbent_candidate: bool = False,
    serving_config: Optional[Mapping[str, Any]] = None,
    registry_path: str = "config/registry_v32_15b_27experts.json",
    cases: Optional[Sequence[Mapping[str, Any]]] = None,
    gpu_sampler: Optional[Callable[[], Optional[GpuVramSnapshot]]] = None,
    host_sampler: Optional[Callable[[], Optional[HostRamSample]]] = None,
) -> Dict[str, Any]:
    """Run the 25-prompt multi-turn repository + AssertionError recovery benchmark."""
    active_cases = list(cases or MULTI_TURN_25_CASES)
    if contract_mode == "authoritative_specialist_immutable_signature":
        imp_hint = (
            ' Optional `"imports": ["re", ...]` (allowlisted stdlib module names only) may be included in `arguments`.'
            if explicit_stdlib_imports
            else ""
        )
        system_prompt = (
            "You are an NCM Architect controller. Respond with ONLY a single strict JSON object matching:\n"
            '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
            '"arguments": {"guidance": "<concise 1-sentence implementation docstring under 60 tokens>"}}.\n'
            f"Allowed specialists: {list(ALLOWED_ROSTER)}. "
            "Do NOT rewrite the function signature (the runtime preserves it verbatim)."
            f"{imp_hint} "
            "Do NOT output prose outside the JSON object."
        )
    else:
        system_prompt = (
            "You are an NCM Architect controller. Respond with ONLY a single strict JSON object matching:\n"
            '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
            '"arguments": {"expert": "<expert>", "header": "<python def signature + concise docstring under 80 tokens>"}}.\n'
            f"Allowed specialists: {list(ALLOWED_ROSTER)}. Do not output prose outside the JSON object."
        )

    per_case: List[Dict[str, Any]] = []
    turn1_latencies: List[float] = []
    recovery_latencies: List[float] = []
    ttft_list: List[float] = []
    tttc_list: List[float] = []
    think_chars_list: List[int] = []

    total_turns = 0
    schema_ok_turns = 0
    header_ok_turns = 0
    routing_ok_turns = 0
    turn1_hidden_pass = 0
    turn1_route_qualified_hidden_pass = 0
    recovery_total = 0
    recovery_schema_ok = 0
    recovery_hidden_pass = 0
    incumbent_eligible_count = 0
    incumbent_selected_count = 0
    new_recovery_selected_count = 0
    total_retention_verify_overhead_s = 0.0
    reg_tests_proposed = 0
    reg_tests_accepted = 0
    reg_tests_dispatched = 0
    finish_reason_counts: Dict[str, int] = {}
    structured_output_failures: List[Dict[str, Any]] = []

    def _verify_hidden(cand_code: str, hidden_tests: List[str]) -> tuple[bool, Optional[str]]:
        if mode == "live" and use_bwrap_verifier:
            from benchmarks.wsl_sandboxed_evalplus import verify_python_candidate_bwrap
            vres_b = verify_python_candidate_bwrap(cand_code, hidden_tests)
            ok = bool(vres_b.get("ast_valid") and vres_b.get("tests_passed"))
            return ok, (None if ok else str(vres_b.get("error") or "bwrap_verify_failed")[:200])
        vres = verify_python_candidate(cand_code, hidden_tests)
        ok = bool(vres.ast_valid and vres.tests_passed)
        err = None if ok else str(getattr(vres, "error", None) or getattr(vres, "stderr", None) or f"ast={vres.ast_valid},tests={vres.tests_passed}")[:200]
        return ok, err

    poller_kwargs: Dict[str, Any] = {"interval_s": 0.25}
    if gpu_sampler is not None:
        poller_kwargs["gpu_sampler"] = gpu_sampler
    if host_sampler is not None:
        poller_kwargs["host_sampler"] = host_sampler

    with InFlightTelemetryPoller(**poller_kwargs) as poller:
        for case in active_cases:
            user_t1 = (
                f"CASE_ID: {case['case_id']}\n"
                f"TASK: {case['instruction']}\n"
                f"PUBLIC_SMOKE_TESTS: {json.dumps(case['public_tests'])}\n"
                "Respond with a single strict JSON tool call."
            )
            total_turns += 1

            if mode == "mock":
                raw_t1 = json.dumps({
                    "role": "ncm-delivery",
                    "specialist": case["expected_specialist"],
                    "tool": "ncm_generate_function",
                    "arguments": {
                        "expert": case["expected_specialist"],
                        "header": f"def {case['signature']}:\n    \"\"\"{case['instruction']}\"\"\"",
                    },
                })
                lat1 = 0.35
                think1 = 0
                ttft1, tttc1 = 40.0, 95.0
                fr1 = "stop"
                ctok1 = None
            else:
                assert live_url is not None
                s1 = stream_openai_chat_completion(
                    base_url=live_url,
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_t1},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
                    timeout_s=timeout_s,
                    response_format=response_format,
                )
                raw_t1 = s1["extracted_output"]
                m1 = evaluate_streaming_metrics(s1["timestamps"])
                lat1 = float(m1["decision_latency_s"] or 0.0)
                think1 = int(s1["think_chars"])
                ttft1 = m1["ttft_ms"]
                tttc1 = m1["time_to_tool_call_ms"]
                fr1 = s1.get("finish_reason") or "unknown"
                ctok1 = s1.get("completion_tokens")
            finish_reason_counts[str(fr1)] = finish_reason_counts.get(str(fr1), 0) + 1

            turn1_latencies.append(lat1)
            think_chars_list.append(think1)
            if ttft1 is not None:
                ttft_list.append(ttft1)
            if tttc1 is not None:
                tttc_list.append(tttc1)

            sc1_ok, parsed1, sc1_reason = validate_raw_tool_call_schema(raw_t1)
            if sc1_ok:
                schema_ok_turns += 1
            else:
                structured_output_failures.append({
                    "case_id": case["case_id"],
                    "turn": "turn1",
                    "finish_reason": fr1,
                    "completion_tokens": ctok1,
                    "think_chars": think1,
                    "schema_reason": sc1_reason,
                })
            hdr1_ok = sc1_ok and parsed1 is not None and _header_token_count(parsed1) < 80
            if hdr1_ok:
                header_ok_turns += 1
            pred1 = parsed1.get("specialist") if isinstance(parsed1, dict) else None
            args1 = parsed1.get("arguments") if isinstance(parsed1, dict) and isinstance(parsed1.get("arguments"), dict) else {}
            arg_exp1 = args1.get("expert")
            dispatch1_ok, resolved_spec1, dispatch1_reason = resolve_step2_dispatch(parsed1, ALLOWED_ROSTER)
            src_contract = extract_source_contract(str(case.get("instruction") or "")) if preserve_source_contract else ""
            imp1_mods: List[str] = []
            if contract_mode == "authoritative_specialist_immutable_signature" and sc1_ok and isinstance(parsed1, dict):
                guidance1 = str(args1.get("guidance") or args1.get("header") or case["instruction"])
                if explicit_stdlib_imports:
                    imp1_mods = resolve_allowlisted_imports(
                        parsed1,
                        specialist=resolved_spec1,
                        source_contract=extract_source_contract(str(case.get("instruction") or "")),
                    )
                elif deterministic_regex_import and resolved_spec1 == "regex_parsing":
                    imp1_mods = ["re"]
                imp1_str = "\n".join(f"import {m}" for m in imp1_mods)
                assembled_hdr1 = assemble_deterministic_header(
                    case["signature"], guidance1, imports=imp1_str, source_contract=src_contract
                )
                hdr_prev1 = assembled_hdr1[:320]
            else:
                assembled_hdr1 = str(args1.get("header") or args1.get("prefix_code") or "")
                hdr_prev1 = assembled_hdr1[:320]
            exec1: Optional[str] = None
            code1: Optional[str] = None
            pub1_ok = False
            hidden1_ok = False
            ncm_err1: Optional[str] = None
            hidden_err1: Optional[str] = None
            if sc1_ok and isinstance(parsed1, dict):
                if contract_mode == "authoritative_specialist_immutable_signature" and not dispatch1_ok:
                    ncm_err1 = dispatch1_reason
                elif mode == "live" and ncm_url:
                    try:
                        dispatch_payload1 = dict(parsed1)
                        if contract_mode == "authoritative_specialist_immutable_signature":
                            dispatch_payload1["specialist"] = resolved_spec1
                            dispatch_payload1["arguments"] = {"expert": resolved_spec1, "header": assembled_hdr1}
                        exec1, code1 = _call_live_ncm_execution(
                            ncm_url, dispatch_payload1, case["public_tests"], timeout_s=min(90.0, timeout_s)
                        )
                        if code1:
                            pub1_ok, _ = _verify_hidden(code1, list(case["public_tests"]))
                            hidden1_ok, hidden_err1 = _verify_hidden(code1, list(case["hidden_tests"]))
                        else:
                            hidden_err1 = "empty_ncm_code"
                    except Exception as exc:
                        exec1, pub1_ok, hidden1_ok = None, False, False
                        ncm_err1 = str(exc)[:200]
                else:
                    exec1 = resolved_spec1 if contract_mode == "authoritative_specialist_immutable_signature" else pred1
                    pub1_ok = True
                    hidden1_ok = True
            route1_ok = bool(pred1) and pred1 in set(case["allowed_specialists"]) and exec1 == pred1
            if route1_ok:
                routing_ok_turns += 1
            if hidden1_ok:
                turn1_hidden_pass += 1
                if sc1_ok and route1_ok:
                    turn1_route_qualified_hidden_pass += 1

            rec_entry: Optional[Dict[str, Any]] = None
            if case.get("seeded_assertion_traceback"):
                recovery_total += 1
                total_turns += 1
                tb_prompt = (
                    f"The previous candidate failed verification with:\n{case['seeded_assertion_traceback']}\n"
                    "Emit an updated strict JSON tool call with a refined docstring/guidance addressing this failure"
                    + (
                        ', plus optional `"regression_tests": ["assert ..."]` (1-2 concise assertions derived from the traceback).'
                        if contract_mode == "authoritative_specialist_immutable_signature"
                        else "."
                    )
                )
                if mode == "mock":
                    raw_t2 = raw_t1
                    lat2 = 0.30
                    think2 = 0
                    fr2 = "stop"
                    ctok2 = None
                else:
                    assert live_url is not None
                    s2 = stream_openai_chat_completion(
                        base_url=live_url,
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": raw_t1 or "{}"},
                            {"role": "user", "content": tb_prompt},
                        ],
                        max_tokens=max_tokens,
                        temperature=0.0,
                        timeout_s=timeout_s,
                        response_format=response_format,
                    )
                    raw_t2 = s2["extracted_output"]
                    m2 = evaluate_streaming_metrics(s2["timestamps"])
                    lat2 = float(m2["decision_latency_s"] or 0.0)
                    think2 = int(s2["think_chars"])
                    fr2 = s2.get("finish_reason") or "unknown"
                    ctok2 = s2.get("completion_tokens")
                finish_reason_counts[str(fr2)] = finish_reason_counts.get(str(fr2), 0) + 1
                recovery_latencies.append(lat2)

                sc2_ok, parsed2, sc2_reason = validate_raw_tool_call_schema(raw_t2)
                if sc2_ok:
                    schema_ok_turns += 1
                    recovery_schema_ok += 1
                else:
                    structured_output_failures.append({
                        "case_id": case["case_id"],
                        "turn": "recovery",
                        "finish_reason": fr2,
                        "completion_tokens": ctok2,
                        "think_chars": think2,
                        "schema_reason": sc2_reason,
                    })
                hdr2_ok = sc2_ok and parsed2 is not None and _header_token_count(parsed2) < 80
                if hdr2_ok:
                    header_ok_turns += 1
                pred2 = parsed2.get("specialist") if isinstance(parsed2, dict) else None
                args2 = parsed2.get("arguments") if isinstance(parsed2, dict) and isinstance(parsed2.get("arguments"), dict) else {}
                arg_exp2 = args2.get("expert")
                dispatch2_ok, resolved_spec2, dispatch2_reason = resolve_step2_dispatch(parsed2, ALLOWED_ROSTER)
                imp2_mods: List[str] = []
                if contract_mode == "authoritative_specialist_immutable_signature" and sc2_ok and isinstance(parsed2, dict):
                    guidance2 = str(args2.get("guidance") or args2.get("header") or case["instruction"])
                    if explicit_stdlib_imports:
                        imp2_mods = resolve_allowlisted_imports(
                            parsed2,
                            specialist=resolved_spec2,
                            source_contract=extract_source_contract(str(case.get("instruction") or "")),
                        )
                    elif deterministic_regex_import and resolved_spec2 == "regex_parsing":
                        imp2_mods = ["re"]
                    imp2_str = "\n".join(f"import {m}" for m in imp2_mods)
                    assembled_hdr2 = assemble_deterministic_header(
                        case["signature"], guidance2, imports=imp2_str, source_contract=src_contract
                    )
                    hdr_prev2 = assembled_hdr2[:320]
                else:
                    assembled_hdr2 = str(args2.get("header") or args2.get("prefix_code") or "")
                    hdr_prev2 = assembled_hdr2[:320]
                exec2: Optional[str] = None
                pub2_ok = False
                hidden2_ok = False
                ncm_err2: Optional[str] = None
                hidden_err2: Optional[str] = None
                turn2_reg_proposed = 0
                turn2_reg_accepted = 0
                turn2_reg_dispatched = 0
                incumbent_eligible: Optional[bool] = None
                incumbent_rank: Optional[List[int]] = None
                new_cand_rank: Optional[List[int]] = None
                new_cand_avail_ok: Optional[bool] = None
                selected_passed_rec_asserts: Optional[bool] = None
                selected_candidate = "new_recovery_candidate"
                retention_overhead_s = 0.0
                if sc2_ok and isinstance(parsed2, dict):
                    if contract_mode == "authoritative_specialist_immutable_signature" and not dispatch2_ok:
                        ncm_err2 = dispatch2_reason
                    elif mode == "live" and ncm_url:
                        try:
                            dispatch_payload2 = dict(parsed2)
                            turn2_unit_tests = list(case["public_tests"])
                            target_fn = str(case.get("signature") or "").split("(", 1)[0].replace("def ", "").strip() or None
                            if contract_mode == "authoritative_specialist_immutable_signature":
                                dispatch_payload2["specialist"] = resolved_spec2
                                dispatch_payload2["arguments"] = {"expert": resolved_spec2, "header": assembled_hdr2}
                                accepted_reg, proposed_reg = extract_safe_regression_tests(
                                    parsed2, target_fn_name=target_fn, max_tests=2
                                )
                                turn2_reg_proposed = proposed_reg
                                turn2_reg_accepted = len(accepted_reg)
                                reg_tests_proposed += proposed_reg
                                reg_tests_accepted += len(accepted_reg)
                                turn2_unit_tests.extend(accepted_reg)
                            exec2, code2 = _call_live_ncm_execution(
                                ncm_url, dispatch_payload2, turn2_unit_tests, timeout_s=min(90.0, timeout_s)
                            )
                            if exec2 is not None and turn2_reg_accepted > 0:
                                turn2_reg_dispatched = turn2_reg_accepted
                                reg_tests_dispatched += turn2_reg_accepted
                            final_code2 = code2
                            if retain_incumbent_candidate:
                                sel = select_recovery_candidate(
                                    incumbent_code=code1,
                                    incumbent_route_ok=route1_ok,
                                    new_code=code2,
                                    available_checks=turn2_unit_tests,
                                    public_tests=list(case["public_tests"]),
                                    verifier_fn=_verify_hidden,
                                )
                                final_code2 = sel["selected_code"]
                                selected_candidate = sel["selected_candidate"]
                                incumbent_eligible = sel["incumbent_eligible"]
                                incumbent_rank = sel["incumbent_rank"]
                                new_cand_rank = sel["new_candidate_rank"]
                                new_cand_avail_ok = sel["new_candidate_avail_checks_passed"]
                                selected_passed_rec_asserts = sel["selected_passed_recovery_assertions"]
                                retention_overhead_s = sel["verification_overhead_s"]
                                total_retention_verify_overhead_s += retention_overhead_s
                                if incumbent_eligible:
                                    incumbent_eligible_count += 1
                                if selected_candidate == "incumbent":
                                    incumbent_selected_count += 1
                                else:
                                    new_recovery_selected_count += 1
                            if final_code2:
                                pub2_ok, _ = _verify_hidden(final_code2, list(case["public_tests"]))
                                hidden2_ok, hidden_err2 = _verify_hidden(final_code2, list(case["hidden_tests"]))
                            else:
                                hidden_err2 = "empty_ncm_code"
                        except Exception as exc:
                            exec2, pub2_ok, hidden2_ok = None, False, False
                            ncm_err2 = str(exc)[:200]
                    else:
                        exec2 = resolved_spec2 if contract_mode == "authoritative_specialist_immutable_signature" else pred2
                        pub2_ok = True
                        hidden2_ok = True
                route2_ok = bool(pred2) and pred2 in set(case["allowed_specialists"]) and exec2 == pred2
                if route2_ok:
                    routing_ok_turns += 1
                if sc2_ok and route2_ok and hidden2_ok:
                    recovery_hidden_pass += 1
                rec_entry = {
                    "schema_ok": sc2_ok,
                    "schema_reason": sc2_reason,
                    "header_under_80_tokens": hdr2_ok,
                    "arguments_expert": arg_exp2,
                    "header_preview": hdr_prev2,
                    "header_imports": imp2_mods,
                    "ncm_error": ncm_err2,
                    "hidden_error": hidden_err2,
                    "routing_ok": route2_ok,
                    "public_tests_passed": pub2_ok,
                    "hidden_tests_passed": hidden2_ok,
                    "regression_tests_proposed": turn2_reg_proposed,
                    "regression_tests_accepted": turn2_reg_accepted,
                    "regression_tests_dispatched": turn2_reg_dispatched,
                    "incumbent_eligible": incumbent_eligible,
                    "incumbent_rank": incumbent_rank,
                    "new_candidate_rank": new_cand_rank,
                    "new_candidate_avail_checks_passed": new_cand_avail_ok,
                    "selected_passed_recovery_assertions": selected_passed_rec_asserts,
                    "selected_candidate": selected_candidate,
                    "retention_verify_overhead_s": retention_overhead_s,
                    "finish_reason": fr2,
                    "completion_tokens": ctok2,
                    "think_chars": think2,
                    "latency_s": round(lat2, 4),
                }

            per_case.append({
                "case_id": case["case_id"],
                "expected_specialist": case["expected_specialist"],
                "turn1": {
                    "schema_ok": sc1_ok,
                    "schema_reason": sc1_reason,
                    "header_under_80_tokens": hdr1_ok,
                    "predicted_specialist": pred1,
                    "arguments_expert": arg_exp1,
                    "executed_specialist": exec1,
                    "header_preview": hdr_prev1,
                    "header_imports": imp1_mods,
                    "ncm_error": ncm_err1,
                    "hidden_error": hidden_err1,
                    "routing_ok": route1_ok,
                    "public_tests_passed": pub1_ok,
                    "hidden_tests_passed": hidden1_ok,
                    "finish_reason": fr1,
                    "completion_tokens": ctok1,
                    "latency_s": round(lat1, 4),
                    "think_chars": think1,
                },
                "recovery_turn": rec_entry,
            })

    poll_summary = poller.summary()
    schema_pct = round((schema_ok_turns / max(1, total_turns)) * 100.0, 2)
    header_pct = round((header_ok_turns / max(1, total_turns)) * 100.0, 2)
    routing_pct = round((routing_ok_turns / max(1, total_turns)) * 100.0, 2)
    t1_hidden_pct = round((turn1_hidden_pass / max(1, len(active_cases))) * 100.0, 2)
    rec_schema_pct = round((recovery_schema_ok / max(1, recovery_total)) * 100.0, 2)
    rec_hidden_pct = round((recovery_hidden_pass / max(1, recovery_total)) * 100.0, 2)

    peak_vram_pct = poll_summary.get("in_flight_peak_vram_pct")
    vram_gate_ok = peak_vram_pct is not None and peak_vram_pct <= 85.0
    schema_gate_ok = schema_pct >= 95.0
    recovery_gate_ok = rec_hidden_pct >= 50.0
    slope_gate_ok = bool(matched_context_slope_ok) if matched_context_slope_ok is not None else (mode == "mock")

    return {
        "schema_version": 2,
        "mode": mode,
        "contract_mode": contract_mode,
        "generated_at": _utc_now(),
        "provenance": {
            "model_id": model_id,
            "live_url": live_url,
            "ncm_url": ncm_url,
            "registry_path": registry_path,
            "cases_sha256": canonical_sha256(active_cases),
            "response_format": dict(response_format) if response_format is not None else None,
            "preserve_source_contract": bool(preserve_source_contract),
            "explicit_stdlib_imports": bool(explicit_stdlib_imports),
            "deterministic_regex_import": bool(deterministic_regex_import),
            "retain_incumbent_candidate": bool(retain_incumbent_candidate),
            "serving_config": dict(serving_config or {}),
        },
        "summary": {
            "prompt_count": len(active_cases),
            "total_turns": total_turns,
            "schema_adherence_pct": schema_pct,
            "header_under_80_tokens_pct": header_pct,
            "routing_accuracy_pct": routing_pct,
            "turn1_hidden_pass_count": turn1_hidden_pass,
            "turn1_hidden_pass_pct": t1_hidden_pct,
            "turn1_route_qualified_hidden_pass_count": turn1_route_qualified_hidden_pass,
            "recovery_turn_count": recovery_total,
            "recovery_schema_ok_pct": rec_schema_pct,
            "recovery_hidden_pass_count": recovery_hidden_pass,
            "recovery_hidden_pass_pct": rec_hidden_pct,
            "incumbent_eligible_count": incumbent_eligible_count,
            "incumbent_selected_count": incumbent_selected_count,
            "new_recovery_selected_count": new_recovery_selected_count,
            "total_retention_verify_overhead_s": round(total_retention_verify_overhead_s, 4),
            "regression_tests_proposed_count": reg_tests_proposed,
            "regression_tests_accepted_count": reg_tests_accepted,
            "regression_tests_dispatched_count": reg_tests_dispatched,
            "hidden_verifier_containment": "bwrap_clearenv" if (mode == "live" and use_bwrap_verifier) else "local_python",
            "verification_namespace_contract": "clean_empty_namespace_both_stages" if (mode == "live" and use_bwrap_verifier) else "legacy_stdlib_prelude",
            "finish_reason_counts": finish_reason_counts,
            "structured_output_failure_count": len(structured_output_failures),
            "structured_output_failures": structured_output_failures,
            "mean_think_chars": round(sum(think_chars_list) / max(1, len(think_chars_list)), 1),
            "mean_ttft_ms": round(sum(ttft_list) / len(ttft_list), 2) if ttft_list else None,
            "mean_tttc_ms": round(sum(tttc_list) / len(tttc_list), 2) if tttc_list else None,
        },
        "latency": {
            "turn1": summarize_latency_distribution(turn1_latencies),
            "recovery_turn": summarize_latency_distribution(recovery_latencies),
        },
        "in_flight_telemetry": poll_summary,
        "gates": {
            "schema_adherence_ge_95": schema_gate_ok,
            "in_flight_vram_le_85_pct": vram_gate_ok,
            "recovery_hidden_pass_ge_50": recovery_gate_ok,
            "matched_context_slope_ok": slope_gate_ok,
            "stop_gate_0_passed": bool(schema_gate_ok and vram_gate_ok and recovery_gate_ok and slope_gate_ok),
        },
        "per_case": per_case,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 2: 25-Prompt Multi-Turn Recovery Benchmark.")
    parser.add_argument("--mock-mode", action="store_true")
    parser.add_argument("--live-url", type=str, default=None)
    parser.add_argument("--model", type=str, default="mock-falcon-h1r-7b")
    parser.add_argument("--ncm-url", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--suite", choices=("default25", "fresh25", "holdout_v5", "holdout_v9", "holdout_v10"), default="default25")
    parser.add_argument("--cases-json", type=Path, default=None)
    parser.add_argument("--response-format-json", action="store_true")
    parser.add_argument("--preserve-source-contract", action="store_true")
    parser.add_argument("--explicit-stdlib-imports", action="store_true")
    parser.add_argument("--deterministic-regex-import", action="store_true")
    parser.add_argument("--retain-incumbent-candidate", action="store_true")
    parser.add_argument("--contract-mode", default="legacy")
    parser.add_argument("--matched-context-slope-ok", action="store_true")
    parser.add_argument("--bwrap-verifier", action="store_true")
    parser.add_argument("--serving-config-json", type=str, default=None)
    parser.add_argument("--registry-path", type=str, default="config/registry_v32_15b_27experts.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    suite_map = {
        "default25": MULTI_TURN_25_CASES,
        "fresh25": MULTI_TURN_FRESH_25_CASES,
        "holdout_v5": MULTI_TURN_HOLDOUT_V5_25_CASES,
        "holdout_v9": MULTI_TURN_HOLDOUT_V9_25_CASES,
        "holdout_v10": MULTI_TURN_HOLDOUT_V10_25_CASES,
    }
    selected_cases = json.loads(args.cases_json.read_text(encoding="utf-8")) if args.cases_json else suite_map[args.suite]
    req_response_format = {"type": "json_object"} if args.response_format_json else None
    if args.mock_mode:
        report = run_step2_multiturn_benchmark(
            mode="mock",
            model_id=args.model,
            cases=selected_cases,
            contract_mode=args.contract_mode,
            response_format=req_response_format,
            gpu_sampler=lambda: GpuVramSnapshot(_utc_now(), 9.5, 16.0, "mock_device_telemetry"),
            host_sampler=lambda: HostRamSample(_utc_now(), 14.0, 32.0, 43.75, "mock_host_ram"),
        )
    elif args.live_url and args.model:
        scfg = json.loads(args.serving_config_json) if args.serving_config_json else {}
        report = run_step2_multiturn_benchmark(
            mode="live",
            live_url=args.live_url,
            model_id=args.model,
            ncm_url=args.ncm_url,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            contract_mode=args.contract_mode,
            matched_context_slope_ok=True if args.matched_context_slope_ok else False,
            use_bwrap_verifier=bool(args.bwrap_verifier),
            response_format=req_response_format,
            preserve_source_contract=bool(args.preserve_source_contract),
            explicit_stdlib_imports=bool(args.explicit_stdlib_imports),
            deterministic_regex_import=bool(args.deterministic_regex_import),
            retain_incumbent_candidate=bool(args.retain_incumbent_candidate),
            registry_path=args.registry_path,
            serving_config=scfg,
            cases=selected_cases,
        )
    else:
        parser.error("Pass --mock-mode or both --live-url and --model.")

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["gates"]["stop_gate_0_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
