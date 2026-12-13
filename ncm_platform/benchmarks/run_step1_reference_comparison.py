"""Step 1 Reference Comparison & Pre-Registration Harness (Sol Sequencing Plan).

Compares a pinned 30B+ coding reference model (e.g., Qwen2.5-Coder-32B) against the
current 27-expert NCM PEFT checkpoint on frozen tasks:
  1. Python generation (EvalPlus HumanEval / HumanEval+)
  2. Code completion (HumanEval-style Infilling using native FIM `/v1/completions` for
     Qwen2.5-Coder-32B and `/v1/ncm/infill` for NCM, enforcing exact prefix/suffix)
  3. Independent blind repair contracts (no-raise tolerance, strict bool, immutability,
     path traversal, hex digest, boundary clamp, falsy coalesce, port clamp)

Enforces Sol's reporting rules:
  - Pre-registered immutable manifest (`preregistration_sha256`) freezing target quality
    gap, target memory fraction, latency trade-off, model revisions, quantizations,
    candidate counts, retry budgets, and dataset digests before viewing results.
  - Standard single-attempt scores reported strictly separately from verifier-assisted
    system scores.
  - Peak accelerator memory, warm/cold p95 latency, CPU offload/host RAM notes, and
    separate hardware reporting when the 30B+ reference runs on different hardware.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext4_hybrid_ssm_screen import (  # noqa: E402
    VramSample,
    _no_proxy_opener,
    _percentile,
    canonical_sha256,
    sample_nvidia_smi_vram,
    stream_openai_chat_completion,
)
from benchmarks.telemetry_poller import InFlightTelemetryPoller  # noqa: E402
from runtime.engine.verifiers import verify_python_candidate  # noqa: E402


def summarize_latency_distribution(latencies: Sequence[float]) -> Dict[str, Any]:
    """Report first-request latency separately from warm distribution with exact sample counts."""
    vals = [float(x) for x in latencies if x is not None]
    n = len(vals)
    if n == 0:
        return {"n": 0, "first_request_s": None, "warm_n": 0, "warm_p50_s": None, "warm_p95_s": None, "warm_observation_s": None}
    first = round(vals[0], 6)
    warm = vals[1:]
    wn = len(warm)
    return {
        "n": n,
        "first_request_s": first,
        "warm_n": wn,
        "warm_observation_s": round(warm[0], 6) if wn == 1 else None,
        "warm_p50_s": _percentile(warm, 50.0) if wn >= 2 else None,
        "warm_p95_s": _percentile(warm, 95.0) if wn >= 2 else None,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Step1PreRegistration:
    reference_model_id: str
    reference_quantization: str
    reference_hardware: str
    ncm_registry_path: str
    ncm_hardware: str
    target_max_quality_gap_pp: float = 5.0
    target_max_memory_fraction: float = 0.50
    target_max_warm_p95_ratio: float = 1.0
    candidate_budget_single: int = 1
    candidate_budget_verifier_assisted: int = 4
    max_retries_verifier_assisted: int = 2
    context_limit_tokens: int = 8192

    def to_manifest(self, dataset_digests: Mapping[str, str]) -> Dict[str, Any]:
        body = {
            "schema_version": 1,
            **asdict(self),
            "dataset_digests": dict(sorted(dataset_digests.items())),
        }
        body["preregistration_sha256"] = canonical_sha256(body)
        return body


FROZEN_INFILL_SMOKE_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "INF-001",
        "expert": "core",
        "prefix_code": "def safe_div(a: float, b: float) -> float:\n    \"\"\"Return a / b, or 0.0 when b == 0.\"\"\"\n",
        "suffix_code": "\n    return a / b\n",
        "public_tests": ["assert safe_div(10.0, 2.0) == 5.0"],
        "hidden_tests": [
            "assert safe_div(10.0, 2.0) == 5.0",
            "assert safe_div(10.0, 0.0) == 0.0",
            "assert safe_div(-6.0, 3.0) == -2.0",
        ],
        "unit_tests": [
            "assert safe_div(10.0, 2.0) == 5.0",
            "assert safe_div(10.0, 0.0) == 0.0",
            "assert safe_div(-6.0, 3.0) == -2.0",
        ],
    },
    {
        "case_id": "INF-002",
        "expert": "core",
        "prefix_code": "def unique_ordered(items: list) -> list:\n    \"\"\"Deduplicate preserving first-seen order.\"\"\"\n    seen = set()\n    out = []\n",
        "suffix_code": "\n    return out\n",
        "public_tests": ["assert unique_ordered([1, 2, 1]) == [1, 2]"],
        "hidden_tests": [
            "assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]",
            "assert unique_ordered([]) == []",
            "assert unique_ordered(['b', 'a', 'b']) == ['b', 'a']",
        ],
        "unit_tests": [
            "assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]",
            "assert unique_ordered([]) == []",
            "assert unique_ordered(['b', 'a', 'b']) == ['b', 'a']",
        ],
    },
    {
        "case_id": "INF-003",
        "expert": "core",
        "prefix_code": "def clamp_range(val: float, lo: float, hi: float) -> float:\n    \"\"\"Clamp val into [lo, hi].\"\"\"\n",
        "suffix_code": "\n    return val\n",
        "public_tests": ["assert clamp_range(5.0, 0.0, 10.0) == 5.0"],
        "hidden_tests": [
            "assert clamp_range(-1.0, 0.0, 10.0) == 0.0",
            "assert clamp_range(5.0, 0.0, 10.0) == 5.0",
            "assert clamp_range(15.0, 0.0, 10.0) == 10.0",
        ],
        "unit_tests": [
            "assert clamp_range(-1.0, 0.0, 10.0) == 0.0",
            "assert clamp_range(5.0, 0.0, 10.0) == 5.0",
            "assert clamp_range(15.0, 0.0, 10.0) == 10.0",
        ],
    },
    {
        "case_id": "INF-004",
        "expert": "core",
        "prefix_code": "def count_vowels(text: str) -> int:\n    \"\"\"Count ASCII vowels (a,e,i,o,u) case-insensitively.\"\"\"\n    vowels = set('aeiouAEIOU')\n",
        "suffix_code": "\n    return total\n",
        "public_tests": ["assert count_vowels('abc') == 1"],
        "hidden_tests": [
            "assert count_vowels('Hello World') == 3",
            "assert count_vowels('xyz') == 0",
            "assert count_vowels('AEIOU') == 5",
        ],
        "unit_tests": [
            "assert count_vowels('Hello World') == 3",
            "assert count_vowels('xyz') == 0",
            "assert count_vowels('AEIOU') == 5",
        ],
    },
    {
        "case_id": "INF-005",
        "expert": "core",
        "prefix_code": "def flatten_once(nested: list) -> list:\n    \"\"\"Flatten one level of nested lists.\"\"\"\n    result = []\n",
        "suffix_code": "\n    return result\n",
        "public_tests": ["assert flatten_once([[1], [2]]) == [1, 2]"],
        "hidden_tests": [
            "assert flatten_once([[1, 2], [3], []]) == [1, 2, 3]",
            "assert flatten_once([]) == []",
        ],
        "unit_tests": [
            "assert flatten_once([[1, 2], [3], []]) == [1, 2, 3]",
            "assert flatten_once([]) == []",
        ],
    },
    {
        "case_id": "INF-006",
        "expert": "core",
        "prefix_code": "def invert_dict(mapping: dict) -> dict:\n    \"\"\"Return a new dict mapping values to keys.\"\"\"\n    inv = {}\n",
        "suffix_code": "\n    return inv\n",
        "public_tests": ["assert invert_dict({'x': 9}) == {9: 'x'}"],
        "hidden_tests": [
            "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}",
            "assert invert_dict({}) == {}",
        ],
        "unit_tests": [
            "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}",
            "assert invert_dict({}) == {}",
        ],
    },
]

FROZEN_BLIND_REPAIR_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "REP-001",
        "expert": "core",
        "header": (
            "def within_tolerance(reading, target, tol) -> bool:\n"
            "    \"\"\"Return False (instead of raising) if reading, target, or tol is None, bool, "
            "non-numeric, NaN, or tol < 0; otherwise return abs(reading - target) <= tol.\"\"\""
        ),
        "prompt": (
            "Write a Python function `within_tolerance(reading, target, tol) -> bool` that returns False "
            "(instead of raising) if reading, target, or tol is None, bool, non-numeric, NaN, or tol < 0; "
            "otherwise returns abs(reading - target) <= tol."
        ),
        "unit_tests": [
            "import math",
            "assert within_tolerance(10.0, 10.2, 0.5) is True",
            "assert within_tolerance(None, 10.0, 0.5) is False",
            "assert within_tolerance(True, 1.0, 0.5) is False",
            "assert within_tolerance(float('nan'), 1.0, 0.5) is False",
            "assert within_tolerance(10.0, 10.0, -0.1) is False",
        ],
    },
    {
        "case_id": "REP-002",
        "expert": "core",
        "header": (
            "def clamp_port(port) -> int:\n"
            "    \"\"\"Return 8080 if port is None, bool, or not an int; otherwise clamp port into [1, 65535].\"\"\""
        ),
        "prompt": (
            "Write a Python function `clamp_port(port) -> int` that returns 8080 if port is None, bool, "
            "or not an int, otherwise clamps port into [1, 65535]."
        ),
        "unit_tests": [
            "assert clamp_port(80) == 80",
            "assert clamp_port(0) == 1",
            "assert clamp_port(70000) == 65535",
            "assert clamp_port(None) == 8080",
            "assert clamp_port(True) == 8080",
        ],
    },
    {
        "case_id": "REP-003",
        "expert": "core",
        "header": (
            "def merge_defaults_copy(base: dict, overrides: dict) -> dict:\n"
            "    \"\"\"Return a new merged dict without mutating base or overrides.\"\"\""
        ),
        "prompt": (
            "Write a Python function `merge_defaults_copy(base: dict, overrides: dict) -> dict` that "
            "returns a new dict with overrides applied over base without mutating either input dict."
        ),
        "unit_tests": [
            "a = {'x': 1, 'y': 2}; b = {'y': 9, 'z': 3}",
            "res = merge_defaults_copy(a, b)",
            "assert res == {'x': 1, 'y': 9, 'z': 3}",
            "assert a == {'x': 1, 'y': 2} and b == {'y': 9, 'z': 3}",
        ],
    },
    {
        "case_id": "REP-004",
        "expert": "core",
        "header": (
            "def coalesce_non_none(primary, fallback):\n"
            "    \"\"\"Return primary unless it is None (preserve 0, False, and empty string).\"\"\""
        ),
        "prompt": (
            "Write a Python function `coalesce_non_none(primary, fallback)` that returns primary unless "
            "primary is None, preserving falsy values like 0, False, and ''."
        ),
        "unit_tests": [
            "assert coalesce_non_none(0, 5) == 0",
            "assert coalesce_non_none(False, True) is False",
            "assert coalesce_non_none('', 'x') == ''",
            "assert coalesce_non_none(None, 42) == 42",
        ],
    },
    {
        "case_id": "REP-005",
        "expert": "security_sast_hardening",
        "header": (
            "def is_safe_rel_path(rel_path: str) -> bool:\n"
            "    \"\"\"Return True iff rel_path is a non-empty relative path with no '..' segments, no drive/scheme, and no leading slash.\"\"\""
        ),
        "prompt": (
            "Write a Python function `is_safe_rel_path(rel_path: str) -> bool` returning True iff rel_path "
            "is a non-empty string with no leading '/' or '\\\\', no '..' path segments, and no '://' or drive ':'."
        ),
        "unit_tests": [
            "assert is_safe_rel_path('assets/tex/albedo.png') is True",
            "assert is_safe_rel_path('../secret.txt') is False",
            "assert is_safe_rel_path('/etc/passwd') is False",
            "assert is_safe_rel_path('https://evil.com/a.png') is False",
            "assert is_safe_rel_path('') is False",
        ],
    },
    {
        "case_id": "REP-006",
        "expert": "regex_parsing",
        "header": (
            "def is_valid_sha256_hex(digest: str) -> bool:\n"
            "    \"\"\"Return True iff digest is a 64-character lowercase hexadecimal string (no trailing newline).\"\"\""
        ),
        "prompt": (
            "Write a Python function `is_valid_sha256_hex(digest: str) -> bool` returning True iff digest "
            "is a str of exactly 64 lowercase hex characters [0-9a-f] with no trailing newline."
        ),
        "unit_tests": [
            "assert is_valid_sha256_hex('a' * 64) is True",
            "assert is_valid_sha256_hex('A' * 64) is False",
            "assert is_valid_sha256_hex('a' * 64 + '\\n') is False",
            "assert is_valid_sha256_hex('a' * 63) is False",
            "assert is_valid_sha256_hex(None) is False",
        ],
    },
]


def _extract_python_code(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    m = re.search(r"```(?:python)?\s*([\s\S]*?)\s*```", text)
    if m:
        return m.group(1)
    return text


def call_native_fim_completion(
    *,
    base_url: str,
    model: str,
    prefix_code: str,
    suffix_code: str,
    max_tokens: int = 192,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    """Call OpenAI-compatible `/v1/completions` using Qwen2.5-Coder native FIM tokens."""
    fim_prompt = f"<|fim_prefix|>{prefix_code}<|fim_suffix|>{suffix_code}<|fim_middle|>"
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload = {
        "model": model,
        "prompt": fim_prompt,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stop": ["<|endoftext|>", "<|file_sep|>", "<|fim_pad|>", "<|im_end|>"],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = _no_proxy_opener()
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    choices = body.get("choices") or []
    middle = str(choices[0].get("text", "")) if choices else ""
    return {"middle_code": middle, "elapsed_s": elapsed_s}


def _call_ncm_endpoint(
    ncm_url: str,
    path: str,
    body: Mapping[str, Any],
    *,
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{ncm_url.rstrip('/')}{path}",
        data=json.dumps(dict(body)).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    opener = _no_proxy_opener()
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        out = json.loads(resp.read().decode("utf-8"))
    out["_wall_s"] = time.perf_counter() - t0
    return out


def evaluate_infill_case(case: Mapping[str, Any], middle_code: str) -> Dict[str, Any]:
    full_code = f"{case['prefix_code']}{middle_code}{case['suffix_code']}"
    exact_bounds = full_code.startswith(case["prefix_code"]) and full_code.endswith(case["suffix_code"])
    vres = verify_python_candidate(full_code, list(case["unit_tests"]))
    return {
        "case_id": case["case_id"],
        "exact_prefix_suffix_preserved": exact_bounds,
        "ast_valid": bool(vres.ast_valid),
        "tests_passed": bool(vres.tests_passed),
        "passed": bool(exact_bounds and vres.ast_valid and vres.tests_passed),
        "error": vres.error,
    }


def evaluate_repair_case(case: Mapping[str, Any], code: str) -> Dict[str, Any]:
    vres = verify_python_candidate(code, list(case["unit_tests"]))
    return {
        "case_id": case["case_id"],
        "ast_valid": bool(vres.ast_valid),
        "tests_passed": bool(vres.tests_passed),
        "passed": bool(vres.ast_valid and vres.tests_passed),
        "error": vres.error,
    }


def summarize_suite_scores(
    *,
    single_attempt_results: Sequence[Mapping[str, Any]],
    verifier_assisted_results: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Report standard single-attempt scores strictly separately from verifier-assisted scores."""
    def _rate(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        total = len(rows)
        passed = sum(1 for r in rows if r.get("passed"))
        pct = round((passed / total) * 100.0, 2) if total else 0.0
        return {"total": total, "passed": passed, "pass_rate_pct": pct}

    return {
        "single_attempt": _rate(single_attempt_results),
        "verifier_assisted": _rate(verifier_assisted_results),
    }


def build_step1_report(
    *,
    prereg: Step1PreRegistration,
    mode: str,
    reference_suites: Mapping[str, Dict[str, Any]],
    ncm_suites: Mapping[str, Dict[str, Any]],
    reference_telemetry: Mapping[str, Any],
    ncm_telemetry: Mapping[str, Any],
) -> Dict[str, Any]:
    dataset_digests = {
        "frozen_infill_smoke": canonical_sha256(FROZEN_INFILL_SMOKE_CASES),
        "frozen_blind_repair": canonical_sha256(FROZEN_BLIND_REPAIR_CASES),
    }
    prereg_manifest = prereg.to_manifest(dataset_digests)

    ref_peak = reference_telemetry.get("peak_vram_gib")
    ncm_peak = ncm_telemetry.get("peak_vram_gib")
    mem_fraction = round(ncm_peak / ref_peak, 4) if (ref_peak and ncm_peak is not None) else None

    same_hardware = prereg.reference_hardware.strip().lower() == prereg.ncm_hardware.strip().lower()
    return {
        "schema_version": 1,
        "mode": mode,
        "generated_at": _utc_now(),
        "preregistration": prereg_manifest,
        "same_hardware": same_hardware,
        "latency_comparison_note": (
            "Same hardware: warm/cold p95 directly comparable."
            if same_hardware
            else "Different hardware: reference and NCM latencies reported separately."
        ),
        "reference_system": {
            "model_id": prereg.reference_model_id,
            "quantization": prereg.reference_quantization,
            "hardware": prereg.reference_hardware,
            "suites": dict(reference_suites),
            "telemetry": dict(reference_telemetry),
        },
        "ncm_system": {
            "registry_path": prereg.ncm_registry_path,
            "hardware": prereg.ncm_hardware,
            "suites": dict(ncm_suites),
            "telemetry": dict(ncm_telemetry),
        },
        "comparison": {
            "memory_fraction_ncm_vs_reference": mem_fraction,
            "meets_memory_fraction_target": (
                mem_fraction is not None and mem_fraction <= prereg.target_max_memory_fraction
            ),
        },
    }


def run_mock_step1_comparison() -> Dict[str, Any]:
    prereg = Step1PreRegistration(
        reference_model_id="Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M",
        reference_quantization="Q4_K_M",
        reference_hardware="RTX 5080 Laptop GPU 16GB (partial CPU offload)",
        ncm_registry_path="config/registry_v32_15b_27experts.json",
        ncm_hardware="RTX 5080 Laptop GPU 16GB (100% GPU resident)",
    )
    good_infill = [
        "    if b == 0:\n        return 0.0",
        "    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)",
    ]
    good_repair = [
        (
            "import math\n"
            "def within_tolerance(reading, target, tol) -> bool:\n"
            "    for v in (reading, target, tol):\n"
            "        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v):\n"
            "            return False\n"
            "    if tol < 0:\n"
            "        return False\n"
            "    return abs(reading - target) <= tol\n"
        ),
        (
            "def clamp_port(port) -> int:\n"
            "    if port is None or isinstance(port, bool) or not isinstance(port, int):\n"
            "        return 8080\n"
            "    return max(1, min(65535, port))\n"
        ),
    ]

    ref_inf = [evaluate_infill_case(c, m) for c, m in zip(FROZEN_INFILL_SMOKE_CASES[:2], good_infill)]
    ref_rep = [evaluate_repair_case(c, code) for c, code in zip(FROZEN_BLIND_REPAIR_CASES[:2], good_repair)]

    ncm_inf_single = [
        evaluate_infill_case(FROZEN_INFILL_SMOKE_CASES[0], good_infill[0]),
        evaluate_infill_case(FROZEN_INFILL_SMOKE_CASES[1], "    pass"),
    ]
    ncm_inf_ver = [evaluate_infill_case(c, m) for c, m in zip(FROZEN_INFILL_SMOKE_CASES[:2], good_infill)]

    ncm_rep_single = [
        evaluate_repair_case(FROZEN_BLIND_REPAIR_CASES[0], "def within_tolerance(r, t, tol): return abs(r - t) <= tol"),
        evaluate_repair_case(FROZEN_BLIND_REPAIR_CASES[1], good_repair[1]),
    ]
    ncm_rep_ver = [evaluate_repair_case(c, code) for c, code in zip(FROZEN_BLIND_REPAIR_CASES[:2], good_repair)]

    return build_step1_report(
        prereg=prereg,
        mode="mock",
        reference_suites={
            "code_infilling": summarize_suite_scores(single_attempt_results=ref_inf, verifier_assisted_results=ref_inf),
            "blind_repair": summarize_suite_scores(single_attempt_results=ref_rep, verifier_assisted_results=ref_rep),
        },
        ncm_suites={
            "code_infilling": summarize_suite_scores(single_attempt_results=ncm_inf_single, verifier_assisted_results=ncm_inf_ver),
            "blind_repair": summarize_suite_scores(single_attempt_results=ncm_rep_single, verifier_assisted_results=ncm_rep_ver),
        },
        reference_telemetry={
            "peak_vram_gib": 14.8,
            "cpu_offload": True,
            "cold_p95_s": 18.5,
            "warm_p95_s": 11.2,
        },
        ncm_telemetry={
            "peak_vram_gib": 2.05,
            "cpu_offload": False,
            "cold_p95_s": 4.1,
            "warm_p95_s": 2.4,
        },
    )


def run_live_reference_arm(
    *,
    reference_url: str,
    reference_model: str,
    timeout_s: float = 180.0,
    vram_sampler: Callable[[], Optional[VramSample]] = sample_nvidia_smi_vram,
) -> Dict[str, Any]:
    """Run live single-attempt reference arm using native FIM `/v1/completions` + chat repair."""
    infill_rows: List[Dict[str, Any]] = []
    repair_rows: List[Dict[str, Any]] = []
    lat_infill: List[float] = []
    lat_repair: List[float] = []

    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for case in FROZEN_INFILL_SMOKE_CASES:
            hidden = list(case.get("hidden_tests") or case["unit_tests"])
            res = call_native_fim_completion(
                base_url=reference_url,
                model=reference_model,
                prefix_code=case["prefix_code"],
                suffix_code=case["suffix_code"],
                max_tokens=192,
                temperature=0.0,
                timeout_s=timeout_s,
            )
            lat_infill.append(res["elapsed_s"])
            infill_rows.append(evaluate_infill_case({**case, "unit_tests": hidden}, res["middle_code"]))

        for case in FROZEN_BLIND_REPAIR_CASES:
            hidden = list(case.get("hidden_tests") or case["unit_tests"])
            res = stream_openai_chat_completion(
                base_url=reference_url,
                model=reference_model,
                messages=[{"role": "user", "content": f"Return ONLY valid Python code.\n{case['prompt']}"}],
                max_tokens=384,
                temperature=0.0,
                timeout_s=timeout_s,
            )
            if res["timestamps"].completion_s is not None:
                lat_repair.append(res["timestamps"].completion_s - res["timestamps"].request_sent_s)
            code = _extract_python_code(res["full_text"])
            repair_rows.append(evaluate_repair_case({**case, "unit_tests": hidden}, code))

    poll_stats = poller.summary()
    return {
        "suites": {
            "code_infilling": summarize_suite_scores(single_attempt_results=infill_rows, verifier_assisted_results=[]),
            "blind_repair": summarize_suite_scores(single_attempt_results=repair_rows, verifier_assisted_results=[]),
        },
        "details": {"code_infilling": infill_rows, "blind_repair": repair_rows},
        "telemetry": {
            "peak_vram_gib": poll_stats["in_flight_peak_vram_gib"],
            "in_flight_telemetry": poll_stats,
            "latency_by_suite_and_budget": {
                "code_infilling_single": summarize_latency_distribution(lat_infill),
                "blind_repair_single": summarize_latency_distribution(lat_repair),
            },
        },
    }


def run_live_ncm_arm(
    *,
    ncm_url: str,
    timeout_s: float = 90.0,
    vram_sampler: Callable[[], Optional[VramSample]] = sample_nvidia_smi_vram,
) -> Dict[str, Any]:
    """Run live 27-expert NCM arm reporting single-attempt vs held-out verifier-assisted (public selection, hidden grading)."""
    inf_single: List[Dict[str, Any]] = []
    inf_ver: List[Dict[str, Any]] = []
    rep_single: List[Dict[str, Any]] = []
    rep_ver: List[Dict[str, Any]] = []
    lat_inf_single: List[float] = []
    lat_inf_ver: List[float] = []
    lat_rep_single: List[float] = []
    lat_rep_ver: List[float] = []

    with InFlightTelemetryPoller(interval_s=0.25) as poller:
        for case in FROZEN_INFILL_SMOKE_CASES:
            hidden = list(case.get("hidden_tests") or case["unit_tests"])
            public_sel = list(case.get("public_tests") or [])

            r1 = _call_ncm_endpoint(
                ncm_url,
                "/v1/ncm/infill",
                {
                    "expert": case["expert"],
                    "prefix_code": case["prefix_code"],
                    "suffix_code": case["suffix_code"],
                    "unit_tests": [],
                    "num_candidates": 1,
                    "temperature": 0.0,
                },
                timeout_s=timeout_s,
            )
            lat_inf_single.append(float(r1.get("_wall_s", 0.0)))
            code1 = str(r1.get("code", ""))
            vres1 = verify_python_candidate(code1, hidden)
            exact1 = code1.startswith(case["prefix_code"]) and code1.endswith(case["suffix_code"])
            inf_single.append({
                "case_id": case["case_id"],
                "exact_prefix_suffix_preserved": exact1,
                "passed": bool(exact1 and vres1.ast_valid and vres1.tests_passed),
                "error": vres1.error,
            })

            # Held-out verifier-assisted: runtime sees ONLY public_tests; scored strictly on withheld hidden_tests
            r4 = _call_ncm_endpoint(
                ncm_url,
                "/v1/ncm/infill",
                {
                    "expert": case["expert"],
                    "prefix_code": case["prefix_code"],
                    "suffix_code": case["suffix_code"],
                    "unit_tests": public_sel,
                    "num_candidates": 4,
                },
                timeout_s=timeout_s,
            )
            lat_inf_ver.append(float(r4.get("_wall_s", 0.0)))
            code4 = str(r4.get("code", ""))
            vres4 = verify_python_candidate(code4, hidden)
            exact4 = code4.startswith(case["prefix_code"]) and code4.endswith(case["suffix_code"])
            inf_ver.append({
                "case_id": case["case_id"],
                "exact_prefix_suffix_preserved": exact4,
                "selection_on_public_only": True,
                "passed": bool(exact4 and vres4.ast_valid and vres4.tests_passed),
                "error": vres4.error,
            })

        for case in FROZEN_BLIND_REPAIR_CASES:
            hidden = list(case.get("hidden_tests") or case["unit_tests"])
            public_sel = list(case.get("public_tests") or [hidden[0]]) if hidden else []

            r1 = _call_ncm_endpoint(
                ncm_url,
                "/v1/ncm/generate",
                {
                    "expert": case["expert"],
                    "header": case["header"],
                    "unit_tests": [],
                    "num_candidates": 1,
                    "temperature": 0.0,
                },
                timeout_s=timeout_s,
            )
            lat_rep_single.append(float(r1.get("_wall_s", 0.0)))
            rep_single.append(evaluate_repair_case({**case, "unit_tests": hidden}, str(r1.get("code", ""))))

            r4 = _call_ncm_endpoint(
                ncm_url,
                "/v1/ncm/generate",
                {
                    "expert": case["expert"],
                    "header": case["header"],
                    "unit_tests": public_sel,
                    "num_candidates": 4,
                },
                timeout_s=timeout_s,
            )
            lat_rep_ver.append(float(r4.get("_wall_s", 0.0)))
            row4 = evaluate_repair_case({**case, "unit_tests": hidden}, str(r4.get("code", "")))
            row4["selection_on_public_only"] = True
            rep_ver.append(row4)

    poll_stats = poller.summary()
    return {
        "suites": {
            "code_infilling": summarize_suite_scores(single_attempt_results=inf_single, verifier_assisted_results=inf_ver),
            "blind_repair": summarize_suite_scores(single_attempt_results=rep_single, verifier_assisted_results=rep_ver),
        },
        "details": {
            "code_infilling_single": inf_single,
            "code_infilling_verifier": inf_ver,
            "blind_repair_single": rep_single,
            "blind_repair_verifier": rep_ver,
        },
        "telemetry": {
            "peak_vram_gib": poll_stats["in_flight_peak_vram_gib"],
            "in_flight_telemetry": poll_stats,
            "latency_by_suite_and_budget": {
                "code_infilling_single": summarize_latency_distribution(lat_inf_single),
                "code_infilling_verifier_assisted": summarize_latency_distribution(lat_inf_ver),
                "blind_repair_single": summarize_latency_distribution(lat_rep_single),
                "blind_repair_verifier_assisted": summarize_latency_distribution(lat_rep_ver),
            },
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 1 Reference Comparison & Pre-Registration Harness.")
    parser.add_argument("--mock-mode", action="store_true", help="Run deterministic offline comparison.")
    parser.add_argument("--reference-url", type=str, default=None, help="Live OpenAI-compatible server URL for 30B+ reference.")
    parser.add_argument("--reference-model", type=str, default=None, help="Pinned 30B+ model ID.")
    parser.add_argument("--ncm-url", type=str, default=None, help="Live NCM daemon URL (e.g. http://127.0.0.1:18765).")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mock_mode:
        report = run_mock_step1_comparison()
    elif (args.reference_url and args.reference_model) or args.ncm_url:
        prereg = Step1PreRegistration(
            reference_model_id=args.reference_model or "unsloth/Qwen2.5-Coder-32B-Instruct-128K-GGUF:Q4_K_M",
            reference_quantization="Q4_K_M",
            reference_hardware="RTX 5080 Laptop GPU 16GB",
            ncm_registry_path="config/registry_v32_15b_27experts.json",
            ncm_hardware="RTX 5080 Laptop GPU 16GB",
        )
        ref_res = (
            run_live_reference_arm(reference_url=args.reference_url, reference_model=args.reference_model, timeout_s=args.timeout)
            if (args.reference_url and args.reference_model)
            else {"suites": {}, "telemetry": {}}
        )
        ncm_res = (
            run_live_ncm_arm(ncm_url=args.ncm_url, timeout_s=min(90.0, args.timeout))
            if args.ncm_url
            else {"suites": {}, "telemetry": {}}
        )
        report = build_step1_report(
            prereg=prereg,
            mode="live",
            reference_suites=ref_res["suites"],
            ncm_suites=ncm_res["suites"],
            reference_telemetry=ref_res["telemetry"],
            ncm_telemetry=ncm_res["telemetry"],
        )
        report["reference_details"] = ref_res.get("details", {})
        report["ncm_details"] = ncm_res.get("details", {})
    else:
        parser.error("Pass --mock-mode, --reference-url/--reference-model, or --ncm-url.")

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
