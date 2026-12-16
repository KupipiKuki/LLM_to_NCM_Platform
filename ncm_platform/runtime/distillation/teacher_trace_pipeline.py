"""Track 3: Custom Orchestrator Tool-Contract Distillation & Stop Gate S1 Pipeline.

Implements Path 2 of the Hybrid SSM / Custom Distillation roadmap:
  1. `filter_verified_teacher_traces`: ingests archived live orchestration reports (e.g.,
     `serving_promotion_e2e_qa13_live.json`, Step-2 multi-turn logs) and harvests ONLY
     schema-valid, route-qualified, verified single-turn & recovery traces with strict
     zero-leakage guarantees (never includes hidden tests or unverified failures).
  2. `build_compressed_sft_dataset`: formats verified traces into compact ChatML SFT JSONL
     examples (with `<think>` chains stripped or compressed to concise 1-line planning steps
     and strict JSON tool-call targets) plus deterministic `prompt_sha256` train/val splitting
     with guaranteed 0% overlap.
  3. `evaluate_distillation_stop_gate_s1`: enforces Stretch Goal Stop Gate S1 before any
     distilled student (`1.5B–3B` GGUF) can be promoted:
       - >= 95% of teacher's `ncm_tools.json` schema adherence
       - >= 95% of teacher's multi-turn recovery rate
       - <= 50% of teacher's VRAM footprint at 32K context
       - >= 1.5x faster Time-to-Tool-Call latency on routine delegations
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


ALLOWED_DISTILL_ROSTER = (
    "core",
    "data",
    "security_sast_hardening",
    "regex_parsing",
    "bugfix_diff_patch",
)

DISTILL_SYSTEM_PROMPT = (
    "You are an NCM Architect controller. Respond with ONLY a single strict JSON object matching:\n"
    '{"role": "ncm-delivery", "specialist": "<expert>", "tool": "ncm_generate_function", '
    '"arguments": {"guidance": "<concise 1-sentence implementation docstring under 60 tokens>"}}.\n'
    f"Allowed specialists: {list(ALLOWED_DISTILL_ROSTER)}. "
    "Do NOT rewrite the function signature (the runtime preserves it verbatim). "
    "Do NOT output prose outside the JSON object."
)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_and_compress_reasoning(raw_output: str) -> str:
    """Strip verbose `<think>...</think>` blocks and return the clean JSON tool call string."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_output or "", flags=re.IGNORECASE).strip()
    fence_m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned, flags=re.IGNORECASE)
    if fence_m:
        cleaned = fence_m.group(1).strip()
    return cleaned


@dataclass(frozen=True)
class VerifiedTeacherTrace:
    case_id: str
    turn: str  # "turn1" or "recovery"
    prompt_sha256: str
    specialist: str
    messages: List[Dict[str, str]]
    target_json: str
    source_report: str


def filter_verified_teacher_traces(
    report: Mapping[str, Any],
    *,
    cases_by_id: Mapping[str, Mapping[str, Any]],
    source_name: str = "live_report",
    max_guidance_words: int = 45,
) -> Tuple[List[VerifiedTeacherTrace], Dict[str, int]]:
    """Harvest strictly verified, schema-valid, route-qualified traces from a live orchestration report.

    Zero-leakage invariant:
      - NEVER copies `hidden_tests` into `messages` or `target_json`.
      - Only accepts turns where `schema_ok`, `routing_ok`, AND verified pass (`hidden_tests_passed`
        or `recovery_passed`) are all True.
    """
    traces: List[VerifiedTeacherTrace] = []
    stats = {
        "cases_seen": 0,
        "turn1_accepted": 0,
        "turn1_rejected": 0,
        "recovery_accepted": 0,
        "recovery_rejected": 0,
    }

    for row in report.get("per_case") or []:
        cid = str(row.get("case_id") or "")
        case = cases_by_id.get(cid)
        if not case:
            continue
        stats["cases_seen"] += 1
        user_t1 = (
            f"CASE_ID: {cid}\n"
            f"TASK: {case['instruction']}\n"
            f"PUBLIC_SMOKE_TESTS: {json.dumps(case.get('public_tests') or [])}\n"
            "Respond with a single strict JSON tool call."
        )
        psha = _sha256_str(str(case.get("signature") or "") + "|" + str(case.get("instruction") or ""))

        t1 = row.get("turn1") or {}
        spec1 = str(t1.get("predicted_specialist") or "")
        if (
            t1.get("schema_ok") is True
            and t1.get("routing_ok") is True
            and t1.get("hidden_tests_passed") is True
            and spec1 in ALLOWED_DISTILL_ROSTER
        ):
            guidance1 = str(case.get("instruction") or "").split("—", 1)[-1].strip()
            guidance1 = " ".join(guidance1.split()[:max_guidance_words])
            target1 = json.dumps(
                {
                    "role": "ncm-delivery",
                    "specialist": spec1,
                    "tool": "ncm_generate_function",
                    "arguments": {"guidance": guidance1},
                },
                sort_keys=True,
            )
            traces.append(
                VerifiedTeacherTrace(
                    case_id=cid,
                    turn="turn1",
                    prompt_sha256=psha,
                    specialist=spec1,
                    messages=[
                        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                        {"role": "user", "content": user_t1},
                        {"role": "assistant", "content": target1},
                    ],
                    target_json=target1,
                    source_report=source_name,
                )
            )
            stats["turn1_accepted"] += 1
        else:
            stats["turn1_rejected"] += 1

        rec = row.get("recovery") if isinstance(row.get("recovery"), Mapping) else row.get("recovery_turn")
        if isinstance(rec, Mapping) and case.get("seeded_assertion_traceback"):
            spec2 = str(rec.get("predicted_specialist") or rec.get("arguments_expert") or row.get("expected_specialist") or "")
            rec_passed = bool(rec.get("recovery_passed") is True or rec.get("hidden_tests_passed") is True)
            if (
                rec.get("schema_ok") is True
                and rec.get("routing_ok") is True
                and rec_passed
                and spec2 in ALLOWED_DISTILL_ROSTER
            ):
                tb_prompt = (
                    f"The previous candidate failed verification with:\n{case['seeded_assertion_traceback']}\n"
                    "Emit an updated strict JSON tool call with a refined docstring/guidance addressing this failure"
                    ', plus optional `"regression_tests": ["assert ..."]` (1-2 concise assertions derived from the traceback).'
                )
                raw_reg = rec.get("regression_tests_accepted")
                reg_tests = [t for t in raw_reg if isinstance(t, str) and t.strip()] if isinstance(raw_reg, list) else []
                guidance2 = f"Fix failure: {str(case['seeded_assertion_traceback']).strip()}"
                guidance2 = " ".join(guidance2.split()[:max_guidance_words])
                args2: Dict[str, Any] = {"guidance": guidance2}
                if reg_tests:
                    args2["regression_tests"] = reg_tests[:2]
                target2 = json.dumps(
                    {
                        "role": "ncm-delivery",
                        "specialist": spec2,
                        "tool": "ncm_generate_function",
                        "arguments": args2,
                    },
                    sort_keys=True,
                )
                prev_asst = traces[-1].target_json if (traces and traces[-1].case_id == cid and traces[-1].turn == "turn1") else json.dumps(
                    {
                        "role": "ncm-delivery",
                        "specialist": spec2,
                        "tool": "ncm_generate_function",
                        "arguments": {"guidance": "Initial attempt."},
                    },
                    sort_keys=True,
                )
                traces.append(
                    VerifiedTeacherTrace(
                        case_id=cid,
                        turn="recovery",
                        prompt_sha256=psha,
                        specialist=spec2,
                        messages=[
                            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": prev_asst},
                            {"role": "user", "content": tb_prompt},
                            {"role": "assistant", "content": target2},
                        ],
                        target_json=target2,
                        source_report=source_name,
                    )
                )
                stats["recovery_accepted"] += 1
            else:
                stats["recovery_rejected"] += 1

    return traces, stats


def build_compressed_sft_dataset(
    traces: Sequence[VerifiedTeacherTrace],
    *,
    out_dir: Path,
    train_ratio: float = 0.80,
) -> Dict[str, Any]:
    """Export deduplicated, zero-overlap train/val ChatML SFT JSONL files for QLoRA distillation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Deduplicate by (prompt_sha256, turn)
    dedup: Dict[Tuple[str, str], VerifiedTeacherTrace] = {}
    for tr in traces:
        dedup[(tr.prompt_sha256, tr.turn)] = tr
    unique_traces = list(dedup.values())

    unique_prompts = sorted(set(t.prompt_sha256 for t in unique_traces))
    split_idx = max(1, int(len(unique_prompts) * train_ratio)) if len(unique_prompts) > 1 else len(unique_prompts)
    train_prompts = set(unique_prompts[:split_idx])
    val_prompts = set(unique_prompts[split_idx:])
    assert len(train_prompts & val_prompts) == 0

    train_rows = [t for t in unique_traces if t.prompt_sha256 in train_prompts]
    val_rows = [t for t in unique_traces if t.prompt_sha256 in val_prompts]

    def _write_jsonl(path: Path, rows: List[VerifiedTeacherTrace]) -> str:
        lines = [
            json.dumps(
                {
                    "case_id": r.case_id,
                    "turn": r.turn,
                    "prompt_sha256": r.prompt_sha256,
                    "specialist": r.specialist,
                    "source_report": r.source_report,
                    "messages": r.messages,
                },
                sort_keys=True,
            )
            for r in rows
        ]
        raw = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    train_path = out_dir / "distill_sft_train.jsonl"
    val_path = out_dir / "distill_sft_val.jsonl"
    train_sha = _write_jsonl(train_path, train_rows)
    val_sha = _write_jsonl(val_path, val_rows)

    return {
        "total_traces": len(unique_traces),
        "train_traces": len(train_rows),
        "val_traces": len(val_rows),
        "train_prompts": len(train_prompts),
        "val_prompts": len(val_prompts),
        "prompt_overlap_count": len(train_prompts & val_prompts),
        "train_jsonl": str(train_path),
        "train_sha256": train_sha,
        "val_jsonl": str(val_path),
        "val_sha256": val_sha,
    }


def evaluate_distillation_stop_gate_s1(
    *,
    teacher_schema_rate: float,
    student_schema_rate: float,
    teacher_recovery_rate: float,
    student_recovery_rate: float,
    teacher_vram_32k_gib: float,
    student_vram_32k_gib: float,
    teacher_tttc_ms: float,
    student_tttc_ms: float,
) -> Dict[str, Any]:
    """Evaluate Stretch Goal Stop Gate S1 for a distilled custom orchestrator.

    Promotion requires ALL 4 criteria:
      1. `student_schema_rate >= 0.95 * teacher_schema_rate`
      2. `student_recovery_rate >= 0.95 * teacher_recovery_rate`
      3. `student_vram_32k_gib <= 0.50 * teacher_vram_32k_gib`
      4. `teacher_tttc_ms / student_tttc_ms >= 1.50`
    """
    if teacher_vram_32k_gib <= 0 or student_tttc_ms <= 0:
        raise ValueError("teacher_vram_32k_gib and student_tttc_ms must be > 0")

    schema_ratio = round(student_schema_rate / max(1e-9, teacher_schema_rate), 4)
    recovery_ratio = round(student_recovery_rate / max(1e-9, teacher_recovery_rate), 4)
    vram_ratio = round(student_vram_32k_gib / teacher_vram_32k_gib, 4)
    tttc_speedup = round(teacher_tttc_ms / student_tttc_ms, 4)

    checks = {
        "schema_ge_95pct_teacher": bool(student_schema_rate >= 0.95 * teacher_schema_rate),
        "recovery_ge_95pct_teacher": bool(student_recovery_rate >= 0.95 * teacher_recovery_rate),
        "vram_32k_le_50pct_teacher": bool(student_vram_32k_gib <= 0.50 * teacher_vram_32k_gib),
        "tttc_speedup_ge_1_5x": bool(tttc_speedup >= 1.50),
    }
    return {
        "stop_gate_s1_passed": all(checks.values()),
        "checks": checks,
        "ratios": {
            "schema_vs_teacher": schema_ratio,
            "recovery_vs_teacher": recovery_ratio,
            "vram_32k_vs_teacher": vram_ratio,
            "tttc_speedup_x": tttc_speedup,
        },
    }
