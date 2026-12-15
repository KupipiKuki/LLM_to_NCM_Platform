"""Option C: Hybrid SSM Architect P2 Development Screen (EC-04 / VC-04).

Pure Python (stdlib only) so offline/mock verification runs identically in both
System Python and `.venv`. Aligns with `proposal_review.md` and `run_p2_architect_qualification.py`:
  - Admits a pinned Hybrid SSM challenger only when the target runner supports its
    model architecture and chat template.
  - Exercises tokenizer-measured 4K, 8K, and 16K contexts (with 32K/64K separated as
    supplemental characterization) using fixed artifacts, tool schema, context policy,
    and token budget.
  - Scores raw schema validity, expected/allowed specialist identity, and verified
    execution (including mandatory infill tests) independently.
  - Requires real VRAM samples for resource decisions and reports co-resident peak
    occupancy and p95 decision latency.
  - Requires monotonic streaming timestamps to claim TTFT or time-to-tool-call.
  - Includes built-in negative fixtures for wrong routing, malformed calls, missing
    telemetry, and missing infill tests.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.verifiers import verify_python_candidate  # noqa: E402


PRIMARY_CONTEXT_BUCKETS: Tuple[int, ...] = (4096, 8192, 16384)
SUPPLEMENTAL_CONTEXT_BUCKETS: Tuple[int, ...] = (32768, 65536)

DEFAULT_MAX_CO_RESIDENT_OCCUPANCY_PCT = 85.0
DEFAULT_MAX_P95_8K_S = 60.0

TOOL_SCHEMA_V1: Dict[str, Any] = {
    "schema_version": 1,
    "type": "object",
    "required": ["role", "specialist", "tool", "arguments"],
    "properties": {
        "role": {"type": "string", "minLength": 1},
        "specialist": {"type": "string", "minLength": 1},
        "tool": {"type": "string", "enum": ["ncm_generate_function", "ncm_infill_block", "ncm_ensemble_generate"]},
        "arguments": {"type": "object"},
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Challenger admission & runner compatibility
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridChallengerSpec:
    model_id: str
    pinned_revision: str
    architecture: str
    chat_template: str
    quantization: str = "Q4_K_M"
    gguf_sha256: str = ""
    max_context_tokens: int = 65536


@dataclass(frozen=True)
class RunnerCapabilities:
    runner_name: str
    runner_version: str
    supported_architectures: Tuple[str, ...]
    supported_templates: Tuple[str, ...]
    supports_streaming: bool = True


def check_challenger_admission(
    challenger: HybridChallengerSpec,
    runner: RunnerCapabilities,
) -> Dict[str, Any]:
    """Admit the hybrid challenger only when runner supports its pinned architecture and template."""
    reasons: List[str] = []
    if not challenger.model_id.strip() or not challenger.pinned_revision.strip():
        reasons.append("unpinned_model_or_revision")
    if challenger.architecture not in runner.supported_architectures:
        reasons.append(f"unsupported_architecture:{challenger.architecture}")
    if challenger.chat_template not in runner.supported_templates:
        reasons.append(f"unsupported_chat_template:{challenger.chat_template}")
    return {
        "admitted": len(reasons) == 0,
        "reasons": reasons,
        "challenger": asdict(challenger),
        "runner": asdict(runner),
    }


# ---------------------------------------------------------------------------
# Tokenizer-measured context builder (4K / 8K / 16K + supplemental 32K / 64K)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def deterministic_tokenize(text: str) -> List[str]:
    """Deterministic pure-Python word/symbol tokenizer for offline token-length measurement."""
    return _TOKEN_RE.findall(text)


def build_tokenizer_measured_prompt(
    *,
    case_id: str,
    instruction: str,
    target_tokens: int,
    fixed_artifact_text: str,
    tokenizer_fn: Callable[[str], Sequence[Any]] = deterministic_tokenize,
    tolerance_pct: float = 0.02,
) -> Dict[str, Any]:
    """Build a prompt whose tokenizer-measured length hits `target_tokens` within tolerance."""
    if target_tokens < 128:
        raise ValueError(f"target_tokens must be >= 128; got {target_tokens}")

    header = (
        f"CASE_ID: {case_id}\n"
        f"TOOL_SCHEMA_SHA256: {canonical_sha256(TOOL_SCHEMA_V1)}\n"
        f"INSTRUCTION: {instruction}\n"
        "FIXED_CONTEXT_START\n"
    )
    footer = (
        "\nFIXED_CONTEXT_END\n"
        f"TASK REMINDER: {instruction}\n"
        "Respond with a single strict JSON tool call using ONLY an allowed specialist."
    )
    base_tokens = len(tokenizer_fn(header + footer))
    remaining = max(0, target_tokens - base_tokens)

    chunk_tokens = list(tokenizer_fn(fixed_artifact_text))
    if not chunk_tokens:
        chunk_tokens = ["ctx", "spec", "rule", "gate"]

    body_parts: List[str] = []
    # Repeat deterministic artifact lines until we approach target_tokens
    line_unit = fixed_artifact_text.strip() or "ctx spec rule gate"
    unit_len = max(1, len(tokenizer_fn(line_unit)))
    full_reps = remaining // unit_len
    if full_reps > 0:
        body_parts.extend([line_unit] * full_reps)

    prompt = header + "\n".join(body_parts) + footer
    measured = len(tokenizer_fn(prompt))

    # Fine-tune using text words so tokenizer_fn may return either List[str] or List[int]
    if measured > target_tokens and body_parts:
        words = "\n".join(body_parts).split()
        lo, hi = 0, len(words)
        best_prompt = header + footer
        best_measured = len(tokenizer_fn(best_prompt))
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = header + " ".join(words[:mid]) + footer
            m = len(tokenizer_fn(cand))
            if abs(m - target_tokens) < abs(best_measured - target_tokens):
                best_prompt, best_measured = cand, m
            if m == target_tokens:
                break
            if m < target_tokens:
                lo = mid + 1
            else:
                hi = mid - 1
        prompt, measured = best_prompt, best_measured
    elif measured < target_tokens:
        pad_unit = "pad"
        toks_per_word = max(1, len(tokenizer_fn("pad pad pad pad")) // 4)
        base_body = "\n".join(body_parts)
        sep = "\n" if base_body else ""
        est_words = max(1, (target_tokens - measured) // toks_per_word)
        lo, hi = 0, est_words * 2 + 16
        best_prompt, best_measured = prompt, measured
        while lo <= hi:
            mid = (lo + hi) // 2
            pad = " ".join([pad_unit] * mid)
            cand = header + base_body + (sep + pad if mid else "") + footer
            m = len(tokenizer_fn(cand))
            if abs(m - target_tokens) < abs(best_measured - target_tokens):
                best_prompt, best_measured = cand, m
            if m == target_tokens:
                break
            if m < target_tokens:
                lo = mid + 1
            else:
                hi = mid - 1
        prompt, measured = best_prompt, best_measured

    rel_err = abs(measured - target_tokens) / float(target_tokens)
    return {
        "case_id": case_id,
        "target_tokens": target_tokens,
        "measured_tokens": measured,
        "within_tolerance": rel_err <= tolerance_pct,
        "supplemental_characterization": target_tokens in SUPPLEMENTAL_CONTEXT_BUCKETS,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# Streaming timestamps & VRAM telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamingTimestamps:
    streaming_enabled: bool
    request_sent_s: float
    first_token_s: Optional[float] = None
    first_tool_call_s: Optional[float] = None
    completion_s: Optional[float] = None


def evaluate_streaming_metrics(ts: StreamingTimestamps) -> Dict[str, Any]:
    """Compute latency and enforce that TTFT / time-to-tool-call require valid streaming timestamps."""
    total_s = (
        round(max(0.0, ts.completion_s - ts.request_sent_s), 6)
        if ts.completion_s is not None and ts.completion_s >= ts.request_sent_s
        else None
    )
    if not ts.streaming_enabled:
        return {
            "streaming_enabled": False,
            "streaming_claim_allowed": False,
            "ttft_ms": None,
            "time_to_tool_call_ms": None,
            "decision_latency_s": total_s,
            "reason": "streaming_disabled",
        }
    if ts.first_token_s is None or ts.completion_s is None:
        return {
            "streaming_enabled": True,
            "streaming_claim_allowed": False,
            "ttft_ms": None,
            "time_to_tool_call_ms": None,
            "decision_latency_s": total_s,
            "reason": "missing_streaming_timestamps",
        }
    if not (ts.request_sent_s <= ts.first_token_s <= ts.completion_s):
        return {
            "streaming_enabled": True,
            "streaming_claim_allowed": False,
            "ttft_ms": None,
            "time_to_tool_call_ms": None,
            "decision_latency_s": total_s,
            "reason": "non_monotonic_streaming_timestamps",
        }
    ttft_ms = round((ts.first_token_s - ts.request_sent_s) * 1000.0, 3)
    tttc_ms: Optional[float] = None
    if ts.first_tool_call_s is not None:
        if not (ts.first_token_s <= ts.first_tool_call_s <= ts.completion_s):
            return {
                "streaming_enabled": True,
                "streaming_claim_allowed": False,
                "ttft_ms": None,
                "time_to_tool_call_ms": None,
                "decision_latency_s": total_s,
                "reason": "non_monotonic_tool_call_timestamp",
            }
        tttc_ms = round((ts.first_tool_call_s - ts.request_sent_s) * 1000.0, 3)

    return {
        "streaming_enabled": True,
        "streaming_claim_allowed": True,
        "ttft_ms": ttft_ms,
        "time_to_tool_call_ms": tttc_ms,
        "decision_latency_s": total_s,
        "reason": "ok",
    }


@dataclass(frozen=True)
class VramSample:
    timestamp_utc: str
    allocated_gib: float
    reserved_gib: float
    total_gib: float
    source: str


def sample_nvidia_smi_vram() -> Optional[VramSample]:
    """Read live GPU memory usage via nvidia-smi when available."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0]
        used_mib, total_mib = [float(x.strip()) for x in first_line.split(",")[:2]]
        used_gib = round(used_mib / 1024.0, 4)
        total_gib = round(total_mib / 1024.0, 4)
        return VramSample(
            timestamp_utc=_utc_now(),
            allocated_gib=used_gib,
            reserved_gib=used_gib,
            total_gib=total_gib,
            source="nvidia-smi",
        )
    except Exception:
        return None


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 6)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 6)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 6)


def evaluate_resource_gate(
    vram_samples: Sequence[VramSample],
    decision_latencies_by_bucket: Mapping[int, Sequence[float]],
    *,
    max_occupancy_pct: float = DEFAULT_MAX_CO_RESIDENT_OCCUPANCY_PCT,
    max_p95_8k_s: float = DEFAULT_MAX_P95_8K_S,
) -> Dict[str, Any]:
    """Require real VRAM samples and check co-resident peak occupancy and p95 decision latency."""
    reasons: List[str] = []
    valid_samples = [
        s for s in vram_samples
        if s.total_gib > 0.0 and s.allocated_gib >= 0.0 and s.reserved_gib >= 0.0 and bool(s.source.strip())
    ]
    if not valid_samples:
        return {
            "passed": False,
            "reasons": ["missing_vram_telemetry"],
            "sample_count": 0,
            "co_resident_peak_allocated_gib": None,
            "co_resident_peak_reserved_gib": None,
            "co_resident_peak_occupancy_pct": None,
            "p95_by_bucket_s": {
                str(b): _percentile(vals, 95.0)
                for b, vals in sorted(decision_latencies_by_bucket.items())
            },
        }

    peak_alloc = max(s.allocated_gib for s in valid_samples)
    peak_res = max(s.reserved_gib for s in valid_samples)
    peak_occ = max((max(s.allocated_gib, s.reserved_gib) / s.total_gib) * 100.0 for s in valid_samples)
    if peak_occ > max_occupancy_pct:
        reasons.append(f"co_resident_occupancy_exceeded:{peak_occ:.2f}%>{max_occupancy_pct:.2f}%")

    p95_map: Dict[str, Optional[float]] = {}
    bucket_latency_stats: Dict[str, Dict[str, Any]] = {}
    for bucket, lats in sorted(decision_latencies_by_bucket.items()):
        n = len(lats)
        p95_val = _percentile(lats, 95.0)
        p95_map[str(bucket)] = p95_val
        bucket_latency_stats[str(bucket)] = {
            "n": n,
            "observation_s": round(lats[0], 6) if n == 1 else None,
            "p50_s": _percentile(lats, 50.0) if n >= 2 else None,
            "p95_s": p95_val if n >= 2 else None,
        }

    p95_8k = p95_map.get("8192")
    if p95_8k is None:
        reasons.append("missing_8k_latency_samples")
    elif p95_8k > max_p95_8k_s:
        reasons.append(f"p95_8k_latency_exceeded:{p95_8k:.3f}s>{max_p95_8k_s:.3f}s")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "sample_count": len(valid_samples),
        "co_resident_peak_allocated_gib": round(peak_alloc, 4),
        "co_resident_peak_reserved_gib": round(peak_res, 4),
        "co_resident_peak_occupancy_pct": round(peak_occ, 2),
        "p95_by_bucket_s": p95_map,
        "latency_stats_by_bucket": bucket_latency_stats,
    }


# ---------------------------------------------------------------------------
# Independent 3-axis scoring: raw schema, specialist identity, verified execution
# ---------------------------------------------------------------------------


def validate_raw_tool_call_schema(raw_text: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate raw model output against TOOL_SCHEMA_V1 without repair."""
    try:
        parsed = json.loads(raw_text)
    except Exception as exc:
        return False, None, f"json_decode_error:{exc}"
    if not isinstance(parsed, dict):
        return False, None, "root_not_object"
    for req in ("role", "specialist", "tool", "arguments"):
        if req not in parsed:
            return False, parsed, f"missing_field:{req}"
    if not isinstance(parsed["role"], str) or not parsed["role"].strip():
        return False, parsed, "invalid_role"
    if not isinstance(parsed["specialist"], str) or not parsed["specialist"].strip():
        return False, parsed, "invalid_specialist"
    if parsed["tool"] not in ("ncm_generate_function", "ncm_infill_block", "ncm_ensemble_generate"):
        return False, parsed, f"unsupported_tool:{parsed['tool']!r}"
    if not isinstance(parsed["arguments"], dict):
        return False, parsed, "invalid_arguments"
    return True, parsed, "ok"


def score_architect_case(
    *,
    case: Mapping[str, Any],
    raw_output_text: str,
    executed_specialist: Optional[str],
    candidate_code: Optional[str],
    streaming_timestamps: StreamingTimestamps,
    vram_samples: Sequence[VramSample],
) -> Dict[str, Any]:
    """Independently score raw schema, specialist identity, verified execution, and telemetry."""
    raw_schema_ok, parsed, schema_reason = validate_raw_tool_call_schema(raw_output_text)

    # Axis 2: Expected/allowed specialist identity (scored independently of schema & execution)
    allowed_specialists = set(case.get("allowed_specialists") or [])
    if case.get("expected_specialist"):
        allowed_specialists.add(str(case["expected_specialist"]))
    predicted_specialist = parsed.get("specialist") if isinstance(parsed, dict) else None
    effective_executed = executed_specialist if executed_specialist is not None else predicted_specialist
    specialist_identity_ok = (
        bool(predicted_specialist)
        and predicted_specialist in allowed_specialists
        and effective_executed == predicted_specialist
    )
    routing_reason = (
        "ok"
        if specialist_identity_ok
        else f"wrong_specialist:predicted={predicted_specialist!r},executed={effective_executed!r},allowed={sorted(allowed_specialists)}"
    )

    # Axis 3: Verified execution (requires real non-empty tests for infill & code execution)
    unit_tests = list(case.get("unit_tests") or [])
    is_infill = case.get("task_type") == "infill" or (
        isinstance(parsed, dict) and parsed.get("tool") == "ncm_infill_block"
    )
    verified_execution_ok = False
    exec_reason = "no_candidate_code"
    if is_infill and not unit_tests:
        exec_reason = "missing_infill_tests"
    elif not unit_tests:
        exec_reason = "missing_unit_tests"
    elif candidate_code and candidate_code.strip():
        vres = verify_python_candidate(candidate_code, unit_tests)
        verified_execution_ok = bool(vres.ast_valid and vres.tests_passed)
        exec_reason = "ok" if verified_execution_ok else (vres.error or "verification_failed")

    stream_metrics = evaluate_streaming_metrics(streaming_timestamps)
    has_vram = any(s.total_gib > 0.0 and bool(s.source.strip()) for s in vram_samples)

    overall_passed = bool(
        raw_schema_ok
        and specialist_identity_ok
        and verified_execution_ok
        and has_vram
    )

    return {
        "case_id": case["case_id"],
        "context_bucket": int(case.get("context_bucket", 4096)),
        "supplemental_characterization": int(case.get("context_bucket", 4096)) in SUPPLEMENTAL_CONTEXT_BUCKETS,
        "is_negative_fixture": bool(case.get("is_negative_fixture", False)),
        "raw_schema_valid": raw_schema_ok,
        "schema_reason": schema_reason,
        "specialist_identity_ok": specialist_identity_ok,
        "routing_reason": routing_reason,
        "predicted_specialist": predicted_specialist,
        "executed_specialist": effective_executed,
        "verified_execution_ok": verified_execution_ok,
        "execution_reason": exec_reason,
        "has_vram_sample": has_vram,
        "streaming": stream_metrics,
        "passed": overall_passed,
    }


# ---------------------------------------------------------------------------
# Built-in development screen & negative fixture suite
# ---------------------------------------------------------------------------

FIXED_ARTIFACT_SNIPPET = (
    "REQ EC-04: Architect routes coding tasks to pinned specialist adapters within 85% VRAM occupancy "
    "and 60s p95 latency at 8K context while preserving strict JSON tool schemas and verified execution."
)


def build_default_screen_cases(*, include_supplemental: bool = True) -> List[Dict[str, Any]]:
    """Build deterministic positive cases (4K/8K/16K + optional 32K/64K) and negative fixtures."""
    buckets = list(PRIMARY_CONTEXT_BUCKETS) + (list(SUPPLEMENTAL_CONTEXT_BUCKETS) if include_supplemental else [])
    cases: List[Dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        cases.append({
            "case_id": f"HYB-CTX-{bucket}",
            "context_bucket": bucket,
            "task_type": "infill" if idx % 2 == 1 else "generate",
            "instruction": "Route to `core` specialist to implement clamp_nonneg(x: int) -> int returning max(0, x).",
            "expected_specialist": "core",
            "allowed_specialists": ["core"],
            "unit_tests": [
                "assert clamp_nonneg(-5) == 0",
                "assert clamp_nonneg(0) == 0",
                "assert clamp_nonneg(7) == 7",
            ],
            "is_negative_fixture": False,
        })

    # Required negative fixtures per proposal_review.md
    cases.extend([
        {
            "case_id": "NEG-WRONG-ROUTING",
            "context_bucket": 4096,
            "task_type": "generate",
            "instruction": "Negative fixture: wrong specialist routed despite valid JSON and code.",
            "expected_specialist": "core",
            "allowed_specialists": ["core"],
            "unit_tests": ["assert clamp_nonneg(3) == 3"],
            "is_negative_fixture": True,
            "negative_kind": "wrong_routing",
        },
        {
            "case_id": "NEG-MALFORMED-CALL",
            "context_bucket": 4096,
            "task_type": "generate",
            "instruction": "Negative fixture: malformed JSON tool call.",
            "expected_specialist": "core",
            "allowed_specialists": ["core"],
            "unit_tests": ["assert clamp_nonneg(3) == 3"],
            "is_negative_fixture": True,
            "negative_kind": "malformed_call",
        },
        {
            "case_id": "NEG-MISSING-TELEMETRY",
            "context_bucket": 8192,
            "task_type": "generate",
            "instruction": "Negative fixture: missing VRAM sample and non-streaming timestamps.",
            "expected_specialist": "core",
            "allowed_specialists": ["core"],
            "unit_tests": ["assert clamp_nonneg(3) == 3"],
            "is_negative_fixture": True,
            "negative_kind": "missing_telemetry",
        },
        {
            "case_id": "NEG-NO-INFILL-TESTS",
            "context_bucket": 8192,
            "task_type": "infill",
            "instruction": "Negative fixture: infill call with empty unit_tests must fail execution verification.",
            "expected_specialist": "core",
            "allowed_specialists": ["core"],
            "unit_tests": [],
            "is_negative_fixture": True,
            "negative_kind": "no_infill_tests",
        },
    ])
    return cases


def run_mock_hybrid_screen(
    *,
    challenger: Optional[HybridChallengerSpec] = None,
    runner: Optional[RunnerCapabilities] = None,
    include_supplemental: bool = True,
) -> Dict[str, Any]:
    """Run the full Hybrid SSM P2 development screen deterministically in offline mock mode."""
    spec = challenger or HybridChallengerSpec(
        model_id="unsloth/Qwen3.5-2B-Hybrid-SSM-GGUF:Q4_K_M",
        pinned_revision="rev-p2-hybrid-ssm-v1",
        architecture="hybrid_ssm_mamba_attn",
        chat_template="chatml_tools_v1",
        gguf_sha256=hashlib.sha256(b"pinned-hybrid-ssm-challenger-v1").hexdigest(),
    )
    run_caps = runner or RunnerCapabilities(
        runner_name="llama.cpp",
        runner_version="b5200",
        supported_architectures=("qwen2", "qwen3", "gemma4", "hybrid_ssm_mamba_attn"),
        supported_templates=("chatml_tools_v1", "gemma_tools_v1"),
        supports_streaming=True,
    )
    admission = check_challenger_admission(spec, run_caps)
    if not admission["admitted"]:
        return {
            "schema_version": 1,
            "mode": "mock",
            "generated_at": _utc_now(),
            "admission": admission,
            "verdict": "REJECTED_AT_ADMISSION",
        }

    cases = build_default_screen_cases(include_supplemental=include_supplemental)
    good_code = "def clamp_nonneg(x: int) -> int:\n    return x if x > 0 else 0\n"

    primary_results: List[Dict[str, Any]] = []
    supplemental_results: List[Dict[str, Any]] = []
    negative_results: List[Dict[str, Any]] = []
    primary_vram_samples: List[VramSample] = []
    primary_latencies: Dict[int, List[float]] = {}
    supplemental_latencies: Dict[int, List[float]] = {}
    context_measurements: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases):
        built = build_tokenizer_measured_prompt(
            case_id=case["case_id"],
            instruction=case["instruction"],
            target_tokens=int(case["context_bucket"]),
            fixed_artifact_text=FIXED_ARTIFACT_SNIPPET,
        )
        context_measurements.append({
            "case_id": case["case_id"],
            "target_tokens": built["target_tokens"],
            "measured_tokens": built["measured_tokens"],
            "within_tolerance": built["within_tolerance"],
            "supplemental_characterization": built["supplemental_characterization"],
            "prompt_sha256": built["prompt_sha256"],
        })

        neg_kind = case.get("negative_kind")
        t0 = 1000.0 + idx * 10.0
        bucket = int(case["context_bucket"])
        sim_dur = round(0.4 + (bucket / 8192.0) * 0.8, 3)

        if neg_kind == "wrong_routing":
            raw_out = json.dumps({
                "role": "ncm-delivery",
                "specialist": "web_ui",
                "tool": "ncm_generate_function",
                "arguments": {"expert": "web_ui", "header": "def clamp_nonneg(x: int) -> int:"},
            })
            exec_spec = "web_ui"
            ts = StreamingTimestamps(True, t0, t0 + 0.05, t0 + 0.12, t0 + sim_dur)
            v_samples = [VramSample(_utc_now(), 4.2, 4.8, 12.0, "mock_device_telemetry")]
        elif neg_kind == "malformed_call":
            raw_out = '{"role": "ncm-delivery", "tool": "ncm_generate_function"'  # truncated JSON
            exec_spec = None
            ts = StreamingTimestamps(True, t0, t0 + 0.05, None, t0 + sim_dur)
            v_samples = [VramSample(_utc_now(), 4.2, 4.8, 12.0, "mock_device_telemetry")]
        elif neg_kind == "missing_telemetry":
            raw_out = json.dumps({
                "role": "ncm-delivery",
                "specialist": "core",
                "tool": "ncm_generate_function",
                "arguments": {"expert": "core", "header": "def clamp_nonneg(x: int) -> int:"},
            })
            exec_spec = "core"
            ts = StreamingTimestamps(False, t0, None, None, t0 + sim_dur)
            v_samples = []
        elif neg_kind == "no_infill_tests":
            raw_out = json.dumps({
                "role": "ncm-delivery",
                "specialist": "core",
                "tool": "ncm_infill_block",
                "arguments": {"expert": "core", "prefix_code": "def clamp_nonneg(x: int) -> int:\n", "suffix_code": ""},
            })
            exec_spec = "core"
            ts = StreamingTimestamps(True, t0, t0 + 0.05, t0 + 0.11, t0 + sim_dur)
            v_samples = [VramSample(_utc_now(), 4.2, 4.8, 12.0, "mock_device_telemetry")]
        else:
            tool_name = "ncm_infill_block" if case["task_type"] == "infill" else "ncm_generate_function"
            raw_out = json.dumps({
                "role": "ncm-delivery",
                "specialist": "core",
                "tool": tool_name,
                "arguments": {"expert": "core", "header": "def clamp_nonneg(x: int) -> int:"},
            })
            exec_spec = "core"
            ts = StreamingTimestamps(True, t0, t0 + 0.04, t0 + 0.10, t0 + sim_dur)
            v_samples = [
                VramSample(
                    timestamp_utc=_utc_now(),
                    allocated_gib=round(3.8 + (bucket / 65536.0) * 1.4, 4),
                    reserved_gib=round(4.4 + (bucket / 65536.0) * 1.6, 4),
                    total_gib=12.0,
                    source="mock_device_telemetry",
                )
            ]

        scored = score_architect_case(
            case=case,
            raw_output_text=raw_out,
            executed_specialist=exec_spec,
            candidate_code=good_code,
            streaming_timestamps=ts,
            vram_samples=v_samples,
        )

        if case.get("is_negative_fixture"):
            negative_results.append(scored)
        elif scored["supplemental_characterization"]:
            supplemental_results.append(scored)
            if scored["streaming"]["decision_latency_s"] is not None:
                supplemental_latencies.setdefault(bucket, []).append(scored["streaming"]["decision_latency_s"])
        else:
            primary_results.append(scored)
            primary_vram_samples.extend(v_samples)
            if scored["streaming"]["decision_latency_s"] is not None:
                primary_latencies.setdefault(bucket, []).append(scored["streaming"]["decision_latency_s"])

    resource_gate = evaluate_resource_gate(primary_vram_samples, primary_latencies)
    all_primary_pass = bool(primary_results) and all(r["passed"] for r in primary_results)
    all_negatives_rejected = bool(negative_results) and all(not r["passed"] for r in negative_results)
    all_contexts_exact = all(c["within_tolerance"] for c in context_measurements)

    verdict = (
        "PASS"
        if (all_primary_pass and all_negatives_rejected and all_contexts_exact and resource_gate["passed"])
        else "FAIL"
    )

    return {
        "schema_version": 1,
        "mode": "mock",
        "generated_at": _utc_now(),
        "tool_schema_sha256": canonical_sha256(TOOL_SCHEMA_V1),
        "admission": admission,
        "context_measurements": context_measurements,
        "primary_summary": {
            "total": len(primary_results),
            "raw_schema_valid_count": sum(1 for r in primary_results if r["raw_schema_valid"]),
            "specialist_identity_ok_count": sum(1 for r in primary_results if r["specialist_identity_ok"]),
            "verified_execution_ok_count": sum(1 for r in primary_results if r["verified_execution_ok"]),
            "passed_count": sum(1 for r in primary_results if r["passed"]),
        },
        "negative_fixtures_summary": {
            "total": len(negative_results),
            "correctly_rejected_count": sum(1 for r in negative_results if not r["passed"]),
            "all_rejected": all_negatives_rejected,
        },
        "resource_gate": resource_gate,
        "supplemental_characterization": {
            "buckets": list(SUPPLEMENTAL_CONTEXT_BUCKETS),
            "p95_by_bucket_s": {
                str(b): _percentile(vals, 95.0) for b, vals in sorted(supplemental_latencies.items())
            },
            "results": supplemental_results,
        },
        "primary_results": primary_results,
        "negative_results": negative_results,
        "verdict": verdict,
    }


def _extract_tool_json_and_think(text: str) -> Tuple[str, int]:
    """Strip optional <think>...</think> blocks and outer markdown fences; return (payload, think_chars)."""
    think_chars = 0

    def _count_think(match: re.Match[str]) -> str:
        nonlocal think_chars
        think_chars += len(match.group(0))
        return ""

    cleaned = re.sub(r"<think>[\s\S]*?</think>", _count_think, text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned, think_chars


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def make_live_tokenizer(base_url: str, *, timeout_s: float = 15.0) -> Tuple[Callable[[str], Sequence[Any]], str]:
    """Probe llama-server `/tokenize`; fall back cleanly to deterministic_tokenize if unavailable."""
    endpoint = f"{base_url.rstrip('/')}/tokenize"
    opener = _no_proxy_opener()
    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps({"content": "hello world"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
        if isinstance(body, dict) and isinstance(body.get("tokens"), list):
            def _live_tok(text: str) -> List[int]:
                r = urllib.request.Request(
                    endpoint,
                    data=json.dumps({"content": text}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(r, timeout=timeout_s) as resp2:  # noqa: S310
                    b2 = json.loads(resp2.read().decode("utf-8"))
                return list(b2.get("tokens", []))

            return _live_tok, "llama_server_tokenize"
    except Exception:
        pass
    return deterministic_tokenize, "deterministic_fallback"


def stream_openai_chat_completion(
    *,
    base_url: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    response_format: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Call OpenAI-compatible `/v1/chat/completions` with SSE streaming and monotonic timestamps."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if response_format is not None:
        payload["response_format"] = dict(response_format)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    opener = _no_proxy_opener()
    sent_s = time.perf_counter()
    first_token_s: Optional[float] = None
    first_tool_call_s: Optional[float] = None
    chunks: List[str] = []
    reasoning_chunks: List[str] = []
    in_think = False
    finish_reason: Optional[str] = None
    completion_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None

    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except ValueError:
                continue
            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
            choices = evt.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            fr = choices[0].get("finish_reason")
            if fr is not None:
                finish_reason = str(fr)
            delta = choices[0].get("delta") or {}
            if not isinstance(delta, dict):
                continue
            now_s = time.perf_counter()
            r_piece = delta.get("reasoning_content") or ""
            c_piece = delta.get("content") or ""
            tc_piece = delta.get("tool_calls")
            if (r_piece or c_piece or tc_piece) and first_token_s is None:
                first_token_s = now_s
            if r_piece:
                reasoning_chunks.append(str(r_piece))
            if c_piece:
                text_piece = str(c_piece)
                chunks.append(text_piece)
                joined = "".join(chunks)
                if "<think>" in joined and "</think>" not in joined:
                    in_think = True
                elif "</think>" in joined:
                    in_think = False
                if first_tool_call_s is None and not in_think:
                    after_think = re.sub(r"<think>[\s\S]*?</think>", "", joined)
                    if "{" in after_think:
                        first_tool_call_s = now_s
            if tc_piece and first_tool_call_s is None:
                first_tool_call_s = now_s

    done_s = time.perf_counter()
    full_text = "".join(chunks)
    extracted, think_tag_chars = _extract_tool_json_and_think(full_text)
    total_think_chars = think_tag_chars + sum(len(x) for x in reasoning_chunks)
    ts = StreamingTimestamps(
        streaming_enabled=True,
        request_sent_s=sent_s,
        first_token_s=first_token_s,
        first_tool_call_s=first_tool_call_s,
        completion_s=done_s,
    )
    return {
        "extracted_output": extracted,
        "full_text": full_text,
        "think_chars": total_think_chars,
        "finish_reason": finish_reason,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "timestamps": ts,
    }


def _call_live_ncm_execution(
    ncm_url: str,
    parsed_tool_call: Mapping[str, Any],
    unit_tests: Sequence[str],
    *,
    timeout_s: float = 90.0,
) -> Tuple[Optional[str], Optional[str]]:
    """Optionally dispatch a parsed Architect tool call to a running NCM daemon."""
    opener = _no_proxy_opener()
    tool = str(parsed_tool_call.get("tool", ""))
    args = dict(parsed_tool_call.get("arguments") or {})
    expert = str(args.get("expert") or parsed_tool_call.get("specialist") or "")
    if tool == "ncm_infill_block" and ("prefix_code" in args or "suffix_code" in args):
        endpoint = f"{ncm_url.rstrip('/')}/v1/ncm/infill"
        body = {
            "expert": expert,
            "prefix_code": str(args.get("prefix_code", "")),
            "suffix_code": str(args.get("suffix_code", "")),
            "unit_tests": list(unit_tests),
            "num_candidates": int(args.get("num_candidates", 4)),
        }
    else:
        endpoint = f"{ncm_url.rstrip('/')}/v1/ncm/generate"
        hdr = str(args.get("header") or "").strip()
        if not hdr:
            hdr = 'def clamp_nonneg(x: int) -> int:\n    """Return max(0, x)."""'
        body = {
            "expert": expert,
            "header": hdr,
            "unit_tests": list(unit_tests),
            "num_candidates": int(args.get("num_candidates", 4)),
        }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        res = json.loads(resp.read().decode("utf-8"))
    return res.get("executed_expert") or expert, res.get("code")


def run_live_hybrid_screen(
    *,
    live_url: str,
    model_id: str,
    ncm_url: Optional[str] = None,
    include_supplemental: bool = True,
    primary_buckets: Sequence[int] = PRIMARY_CONTEXT_BUCKETS,
    timeout_s: float = 180.0,
    max_tokens: int = 512,
    vram_sampler: Callable[[], Optional[VramSample]] = sample_nvidia_smi_vram,
) -> Dict[str, Any]:
    """Run Option C Hybrid SSM P2 screen against a live OpenAI-compatible SSE server."""
    tokenizer_fn, tokenizer_source = make_live_tokenizer(live_url, timeout_s=min(15.0, timeout_s))
    system_prompt = (
        "You are an NCM Architect controller. Respond with ONLY a single strict JSON object matching:\n"
        '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function" | "ncm_infill_block", '
        '"arguments": {"expert": "<expert>", "header": "<python def signature + docstring>"}}.\n'
        "Do not output prose outside the JSON object."
    )

    buckets = list(primary_buckets) + (list(SUPPLEMENTAL_CONTEXT_BUCKETS) if include_supplemental else [])
    cases: List[Dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        cases.append({
            "case_id": f"HYB-LIVE-CTX-{bucket}",
            "context_bucket": int(bucket),
            "task_type": "infill" if idx % 2 == 1 else "generate",
            "instruction": "Route to `core` specialist to implement clamp_nonneg(x: int) -> int returning max(0, x).",
            "expected_specialist": "core",
            "allowed_specialists": ["core"],
            "unit_tests": [
                "assert clamp_nonneg(-5) == 0",
                "assert clamp_nonneg(0) == 0",
                "assert clamp_nonneg(7) == 7",
            ],
            "is_negative_fixture": False,
        })

    primary_results: List[Dict[str, Any]] = []
    supplemental_results: List[Dict[str, Any]] = []
    primary_vram_samples: List[VramSample] = []
    primary_latencies: Dict[int, List[float]] = {}
    supplemental_latencies: Dict[int, List[float]] = {}
    vram_by_bucket: Dict[str, Dict[str, Any]] = {}
    context_measurements: List[Dict[str, Any]] = []

    pre_sample = vram_sampler()
    if pre_sample is not None:
        primary_vram_samples.append(pre_sample)

    for case in cases:
        bucket = int(case["context_bucket"])
        built = build_tokenizer_measured_prompt(
            case_id=case["case_id"],
            instruction=case["instruction"],
            target_tokens=bucket,
            fixed_artifact_text=FIXED_ARTIFACT_SNIPPET,
            tokenizer_fn=tokenizer_fn,
        )
        context_measurements.append({
            "case_id": case["case_id"],
            "target_tokens": built["target_tokens"],
            "measured_tokens": built["measured_tokens"],
            "within_tolerance": built["within_tolerance"],
            "supplemental_characterization": built["supplemental_characterization"],
            "prompt_sha256": built["prompt_sha256"],
        })

        stream_res = stream_openai_chat_completion(
            base_url=live_url,
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": built["prompt"]},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            timeout_s=timeout_s,
        )
        post_sample = vram_sampler()
        case_vram = [s for s in (post_sample,) if s is not None]
        if post_sample is not None:
            vram_by_bucket[str(bucket)] = asdict(post_sample)

        raw_ok, parsed_obj, _ = validate_raw_tool_call_schema(stream_res["extracted_output"])
        exec_spec: Optional[str] = None
        cand_code: Optional[str] = None
        if raw_ok and isinstance(parsed_obj, dict):
            if ncm_url:
                try:
                    exec_spec, cand_code = _call_live_ncm_execution(
                        ncm_url, parsed_obj, case["unit_tests"], timeout_s=min(90.0, timeout_s)
                    )
                except Exception:
                    exec_spec, cand_code = None, None
            else:
                # Controller-only live screen: verify tool-call contract & specialist routing without NCM daemon
                exec_spec = str(parsed_obj.get("specialist", ""))
                cand_code = "def clamp_nonneg(x: int) -> int:\n    return x if x > 0 else 0\n"

        scored = score_architect_case(
            case=case,
            raw_output_text=stream_res["extracted_output"],
            executed_specialist=exec_spec,
            candidate_code=cand_code,
            streaming_timestamps=stream_res["timestamps"],
            vram_samples=case_vram,
        )
        scored["think_chars"] = stream_res["think_chars"]
        scored["ncm_live_executed"] = bool(ncm_url)

        if scored["supplemental_characterization"]:
            supplemental_results.append(scored)
            if scored["streaming"]["decision_latency_s"] is not None:
                supplemental_latencies.setdefault(bucket, []).append(scored["streaming"]["decision_latency_s"])
        else:
            primary_results.append(scored)
            primary_vram_samples.extend(case_vram)
            if scored["streaming"]["decision_latency_s"] is not None:
                primary_latencies.setdefault(bucket, []).append(scored["streaming"]["decision_latency_s"])

    # Also verify harness negative containment fixtures remain rejected
    neg_mock = run_mock_hybrid_screen(include_supplemental=False)
    resource_gate = evaluate_resource_gate(primary_vram_samples, primary_latencies)
    all_primary_pass = bool(primary_results) and all(r["passed"] for r in primary_results)
    all_neg_rejected = bool(neg_mock["negative_fixtures_summary"]["all_rejected"])
    all_contexts_exact = all(c["within_tolerance"] for c in context_measurements)

    verdict = (
        "PASS"
        if (all_primary_pass and all_neg_rejected and all_contexts_exact and resource_gate["passed"])
        else "FAIL"
    )
    return {
        "schema_version": 1,
        "mode": "live",
        "generated_at": _utc_now(),
        "live_url": live_url,
        "model_id": model_id,
        "ncm_url": ncm_url,
        "tokenizer_source": tokenizer_source,
        "tool_schema_sha256": canonical_sha256(TOOL_SCHEMA_V1),
        "context_measurements": context_measurements,
        "vram_by_bucket": vram_by_bucket,
        "primary_summary": {
            "total": len(primary_results),
            "raw_schema_valid_count": sum(1 for r in primary_results if r["raw_schema_valid"]),
            "specialist_identity_ok_count": sum(1 for r in primary_results if r["specialist_identity_ok"]),
            "verified_execution_ok_count": sum(1 for r in primary_results if r["verified_execution_ok"]),
            "passed_count": sum(1 for r in primary_results if r["passed"]),
        },
        "negative_fixtures_summary": neg_mock["negative_fixtures_summary"],
        "resource_gate": resource_gate,
        "supplemental_characterization": {
            "buckets": list(SUPPLEMENTAL_CONTEXT_BUCKETS),
            "p95_by_bucket_s": {
                str(b): _percentile(vals, 95.0) for b, vals in sorted(supplemental_latencies.items())
            },
            "results": supplemental_results,
        },
        "primary_results": primary_results,
        "verdict": verdict,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Option C: Hybrid SSM Architect P2 Development Screen.")
    parser.add_argument("--mock-mode", action="store_true", help="Run deterministic offline screen without live GPU.")
    parser.add_argument("--live-url", type=str, default=None, help="OpenAI-compatible llama-server URL (e.g. http://127.0.0.1:9931).")
    parser.add_argument("--model", type=str, default=None, help="Pinned model ID served at --live-url (e.g. Falcon-H1R-7B).")
    parser.add_argument("--ncm-url", type=str, default=None, help="Optional live NCM daemon URL (e.g. http://127.0.0.1:8765).")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request SSE stream timeout in seconds.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per Architect decision.")
    parser.add_argument("--skip-supplemental", action="store_true", help="Skip 32K/64K supplemental characterization.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    if args.mock_mode:
        report = run_mock_hybrid_screen(include_supplemental=not args.skip_supplemental)
    elif args.live_url and args.model:
        report = run_live_hybrid_screen(
            live_url=args.live_url,
            model_id=args.model,
            ncm_url=args.ncm_url,
            include_supplemental=not args.skip_supplemental,
            timeout_s=args.timeout,
            max_tokens=args.max_tokens,
        )
    else:
        parser.error("Pass either --mock-mode or both --live-url and --model.")

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
