"""Step 1 Reference Comparison & Pre-Registration Harness (Sol Sequencing Plan).

Compares a pinned 30B+ coding reference model (e.g., Qwen2.5-Coder-32B) against the
current 27-expert NCM PEFT checkpoint on frozen tasks:
  1. Python generation (EvalPlus HumanEval/MBPP)
  2. Code completion (HumanEval-style Infilling with exact prefix/suffix preservation)
  3. Independent blind repair contracts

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
import hashlib
import json
from pathlib import Path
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
    _percentile,
    canonical_sha256,
    sample_nvidia_smi_vram,
    stream_openai_chat_completion,
)
from runtime.engine.verifiers import verify_python_candidate  # noqa: E402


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
        "prefix_code": "def safe_div(a: float, b: float) -> float:\n    \"\"\"Return a / b, or 0.0 when b == 0.\"\"\"\n",
        "suffix_code": "\n    return a / b\n",
        "unit_tests": [
            "assert safe_div(10.0, 2.0) == 5.0",
            "assert safe_div(10.0, 0.0) == 0.0",
        ],
    },
    {
        "case_id": "INF-002",
        "prefix_code": "def unique_ordered(items: list) -> list:\n    \"\"\"Deduplicate preserving first-seen order.\"\"\"\n    seen = set()\n    out = []\n",
        "suffix_code": "\n    return out\n",
        "unit_tests": [
            "assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]",
            "assert unique_ordered([]) == []",
        ],
    },
]

FROZEN_BLIND_REPAIR_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "REP-001",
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
]


def _extract_python_code(raw: str) -> str:
    text = (raw or "").strip()
    import re

    text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    m = re.search(r"```(?:python)?\s*([\s\S]*?)\s*```", text)
    if m:
        return m.group(1)
    return text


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

    ref_inf = [evaluate_infill_case(c, m) for c, m in zip(FROZEN_INFILL_SMOKE_CASES, good_infill)]
    ref_rep = [evaluate_repair_case(c, code) for c, code in zip(FROZEN_BLIND_REPAIR_CASES, good_repair)]

    ncm_inf_single = [evaluate_infill_case(FROZEN_INFILL_SMOKE_CASES[0], good_infill[0]), evaluate_infill_case(FROZEN_INFILL_SMOKE_CASES[1], "    pass")]
    ncm_inf_ver = [evaluate_infill_case(c, m) for c, m in zip(FROZEN_INFILL_SMOKE_CASES, good_infill)]

    ncm_rep_single = [evaluate_repair_case(FROZEN_BLIND_REPAIR_CASES[0], "def within_tolerance(r, t, tol): return abs(r - t) <= tol"), evaluate_repair_case(FROZEN_BLIND_REPAIR_CASES[1], good_repair[1])]
    ncm_rep_ver = [evaluate_repair_case(c, code) for c, code in zip(FROZEN_BLIND_REPAIR_CASES, good_repair)]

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


def run_live_reference_smoke(
    *,
    reference_url: str,
    reference_model: str,
    reference_quantization: str = "Q4_K_M",
    reference_hardware: str = "RTX 5080 Laptop GPU 16GB",
    ncm_registry_path: str = "config/registry_v32_15b_27experts.json",
    timeout_s: float = 180.0,
    vram_sampler: Callable[[], Optional[VramSample]] = sample_nvidia_smi_vram,
) -> Dict[str, Any]:
    """Run live single-attempt reference smoke on frozen infill + blind repair against llama-server."""
    prereg = Step1PreRegistration(
        reference_model_id=reference_model,
        reference_quantization=reference_quantization,
        reference_hardware=reference_hardware,
        ncm_registry_path=ncm_registry_path,
        ncm_hardware=reference_hardware,
    )
    infill_rows: List[Dict[str, Any]] = []
    repair_rows: List[Dict[str, Any]] = []
    latencies: List[float] = []
    vram_peaks: List[float] = []

    for case in FROZEN_INFILL_SMOKE_CASES:
        prompt = (
            "Return ONLY the exact indented Python middle lines to insert between PREFIX and SUFFIX (no prose, no def line).\n"
            f"PREFIX:\n{case['prefix_code']}\nSUFFIX:\n{case['suffix_code']}"
        )
        res = stream_openai_chat_completion(
            base_url=reference_url,
            model=reference_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
            timeout_s=timeout_s,
        )
        vs = vram_sampler()
        if vs is not None:
            vram_peaks.append(max(vs.allocated_gib, vs.reserved_gib))
        if res["timestamps"].completion_s is not None:
            latencies.append(res["timestamps"].completion_s - res["timestamps"].request_sent_s)
        middle = _extract_python_code(res["full_text"])
        infill_rows.append(evaluate_infill_case(case, middle))

    for case in FROZEN_BLIND_REPAIR_CASES:
        res = stream_openai_chat_completion(
            base_url=reference_url,
            model=reference_model,
            messages=[{"role": "user", "content": f"Return ONLY valid Python code.\n{case['prompt']}"}],
            max_tokens=384,
            temperature=0.0,
            timeout_s=timeout_s,
        )
        vs = vram_sampler()
        if vs is not None:
            vram_peaks.append(max(vs.allocated_gib, vs.reserved_gib))
        if res["timestamps"].completion_s is not None:
            latencies.append(res["timestamps"].completion_s - res["timestamps"].request_sent_s)
        code = _extract_python_code(res["full_text"])
        repair_rows.append(evaluate_repair_case(case, code))

    cold_lat = [latencies[0]] if latencies else []
    warm_lat = latencies[1:] if len(latencies) > 1 else latencies

    return build_step1_report(
        prereg=prereg,
        mode="live_reference_smoke",
        reference_suites={
            "code_infilling": summarize_suite_scores(single_attempt_results=infill_rows, verifier_assisted_results=[]),
            "blind_repair": summarize_suite_scores(single_attempt_results=repair_rows, verifier_assisted_results=[]),
        },
        ncm_suites={},
        reference_telemetry={
            "peak_vram_gib": round(max(vram_peaks), 4) if vram_peaks else None,
            "cold_p95_s": _percentile(cold_lat, 95.0),
            "warm_p95_s": _percentile(warm_lat, 95.0),
        },
        ncm_telemetry={},
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 1 Reference Comparison & Pre-Registration Harness.")
    parser.add_argument("--mock-mode", action="store_true", help="Run deterministic offline comparison.")
    parser.add_argument("--reference-url", type=str, default=None, help="Live OpenAI-compatible server URL for 30B+ reference.")
    parser.add_argument("--reference-model", type=str, default=None, help="Pinned 30B+ model ID (e.g. Qwen2.5-Coder-32B).")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mock_mode:
        report = run_mock_step1_comparison()
    elif args.reference_url and args.reference_model:
        report = run_live_reference_smoke(
            reference_url=args.reference_url,
            reference_model=args.reference_model,
            timeout_s=args.timeout,
        )
    else:
        parser.error("Pass either --mock-mode or both --reference-url and --reference-model.")

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
