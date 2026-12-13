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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
    footer = "\nFIXED_CONTEXT_END\nRespond with a single strict JSON tool call."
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

    # Fine-tune to exact token count
    if measured < target_tokens:
        deficit = target_tokens - measured
        pad = " ".join(f"tok{i % 97}" for i in range(deficit))
        prompt = header + "\n".join(body_parts) + ("\n" if body_parts else "") + pad + footer
        measured = len(tokenizer_fn(prompt))
    elif measured > target_tokens:
        # Trim tokens from the padded body only (never truncating instruction or footer)
        all_body_toks = list(tokenizer_fn("\n".join(body_parts)))
        keep = max(0, len(all_body_toks) - (measured - target_tokens))
        prompt = header + " ".join(all_body_toks[:keep]) + footer
        measured = len(tokenizer_fn(prompt))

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
    for bucket, lats in sorted(decision_latencies_by_bucket.items()):
        p95_map[str(bucket)] = _percentile(lats, 95.0)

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Option C: Hybrid SSM Architect P2 Development Screen.")
    parser.add_argument("--mock-mode", action="store_true", help="Run deterministic offline screen without live GPU.")
    parser.add_argument("--skip-supplemental", action="store_true", help="Skip 32K/64K supplemental characterization.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    if not args.mock_mode:
        parser.error("Live GPU mode requires an admitted pinned GGUF challenger; pass --mock-mode for offline verification.")

    report = run_mock_hybrid_screen(include_supplemental=not args.skip_supplemental)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
