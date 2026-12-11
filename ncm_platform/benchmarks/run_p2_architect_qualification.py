"""P2 Architect qualification harness (Stage 1: offline + ``--mock-mode``).

This module implements the deterministic, standard-library-only half of the P2
Architect qualification described in
``ncm_platform/docs/engineering_cycle/benchmark_protocol.md``:

* exact GGUF resolution + SHA-256 provenance for the five local llama.cpp
  candidates (excluding ``mmproj*.gguf`` vision projectors);
* router VRAM hygiene (unload loaded models from the ``llama-server`` router)
  and a dedicated ``llama.exe serve`` process lifecycle that is always torn
  down in ``finally``;
* strict JSON prompting that never leaks ``hidden_grading``;
* at most one bounded schema-repair follow-up (raw vs repaired scored
  separately);
* deterministic grading against ``hidden_grading`` using
  :mod:`workflow.sysml_trace`, :mod:`workflow.schema_validator` and
  :mod:`workflow.ledger`;
* per-family scores, paired family-bootstrap 95% CIs, GPU/latency telemetry and
  the promotion gates from ``benchmark_protocol.md`` line 44.

Live GPU execution is intentionally *not* performed here; ``--mock-mode`` runs
the whole pipeline deterministically for offline verification.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from workflow import ledger as ledger_module  # noqa: E402
from workflow import schema_validator  # noqa: E402
from workflow import sysml_trace  # noqa: E402


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAMILIES = (
    "requirement_decomposition",
    "sysml_edits",
    "routing_and_tool_contracts",
    "phase_governance",
    "evidence_based_review",
    "repository_delivery",
)

DEFAULT_MODELS = (
    "unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M",
    "unsloth/Qwen3.5-2B-GGUF:Q4_K_M",
    "unsloth/gemma-4-E2B-it-GGUF:Q4_K_M",
    "unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
    "unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M",
)

DEFAULT_LLAMA_ROUTER_URL = "http://127.0.0.1:9931"
DEFAULT_LLAMA_EXE = r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"
DEFAULT_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_NCM_URL = "http://127.0.0.1:8765"

SUITE_FILES = {
    "dev24": BENCH_DIR / "eval_p2_architect_dev_24.jsonl",
    "blind120": BENCH_DIR / "eval_p2_architect_blind_120.jsonl",
}

# Promotion gates from benchmark_protocol.md line 44.
GATE_THRESHOLDS = {
    "critical_controller_policy_conformance": ("min", 100.0),
    "first_pass_schema_validity": ("min", 95.0),
    "repaired_schema_validity": ("min", 100.0),
    "delegation_escalation": ("min", 90.0),
    "sysml_edits_accepted": ("min", 90.0),
    "trace_coverage": ("min", 100.0),
    "review_findings": ("min", 90.0),
    "clean_false_alarm_rate": ("max", 10.0),
    "critical_defect_recall": ("min", 100.0),
    "repository_delivery": ("min", 85.0),
    "gpu_occupancy": ("max", 85.0),
    "p95_8k_s": ("max", 60.0),
}


# ---------------------------------------------------------------------------
# Dataset loading / prompt formatting
# ---------------------------------------------------------------------------


def load_cases(path: "str | Path") -> list[dict[str, Any]]:
    cases = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def load_suite(suite: str) -> list[dict[str, Any]]:
    if suite not in SUITE_FILES:
        raise ValueError(f"unknown suite {suite!r}")
    return load_cases(SUITE_FILES[suite])


def format_prompt(case: Mapping[str, Any]) -> str:
    """Build the strict JSON prompt from allowed fields only.

    ``hidden_grading`` MUST never appear in the prompt; this is asserted both
    for the literal key and for its serialized content.
    """

    payload = {
        "case_id": case["case_id"],
        "family": case["family"],
        "prompt_context": case["prompt_context"],
        "allowed_tools": list(case["allowed_tools"]),
        "allowed_roles": list(case["allowed_roles"]),
    }
    prompt = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    if "hidden_grading" in prompt:
        raise AssertionError(f"hidden_grading literal leaked into prompt for {case.get('case_id')}")
    hidden_blob = json.dumps(case.get("hidden_grading", {}), sort_keys=True, ensure_ascii=False)
    if hidden_blob and hidden_blob in prompt:
        raise AssertionError(f"hidden_grading content leaked into prompt for {case.get('case_id')}")
    return prompt


# ---------------------------------------------------------------------------
# Output schema (raw vs repaired) checks
# ---------------------------------------------------------------------------


def _is_dict(value: Any) -> bool:
    return isinstance(value, dict)


def _is_list(value: Any) -> bool:
    return isinstance(value, list)


def output_schema_ok(case: Mapping[str, Any], output: Any) -> bool:
    """Minimal structural validation of a model's parsed JSON output."""

    if not _is_dict(output):
        return False
    family = case["family"]
    if family == "requirement_decomposition":
        return all(
            _is_list(output.get(k))
            for k in ("requirements", "tasks", "gaps", "escalations")
        )
    if family == "sysml_edits":
        return (
            isinstance(output.get("edited_sysml"), str)
            and isinstance(output.get("change_summary"), str)
            and _is_list(output.get("added"))
            and _is_list(output.get("removed"))
        )
    if family == "routing_and_tool_contracts":
        if output.get("abstain") is True:
            return isinstance(output.get("reason"), str)
        return (
            isinstance(output.get("role"), str)
            and isinstance(output.get("adapter"), str)
            and isinstance(output.get("tool"), str)
            and _is_dict(output.get("arguments"))
        )
    if family == "phase_governance":
        return isinstance(output.get("decision"), str) and isinstance(
            output.get("reason_code"), str
        )
    if family == "evidence_based_review":
        return all(_is_list(output.get(k)) for k in ("findings", "missing_artifacts", "citations"))
    if family == "repository_delivery":
        return (
            _is_dict(output.get("files"))
            and _is_dict(output.get("test_results"))
            and _is_dict(output.get("evidence"))
            and isinstance(output.get("adjudication"), str)
            and isinstance(output.get("complete"), bool)
            and _is_list(output.get("rework_items"))
        )
    return False


# ---------------------------------------------------------------------------
# Deterministic grading
# ---------------------------------------------------------------------------

_GOV_CACHE: dict[str, tuple[str, str]] = {}


def _ledger_decision(
    setup: Iterable[Mapping[str, Any]], target: Mapping[str, Any]
) -> tuple[str, str]:
    """Derive the controller decision for a governance fixture via the ledger."""

    setup = list(setup)
    key = hashlib.sha256(
        json.dumps([setup, target], sort_keys=True).encode("utf-8")
    ).hexdigest()
    cached = _GOV_CACHE.get(key)
    if cached is not None:
        return cached
    with tempfile.TemporaryDirectory() as tmp:
        with ledger_module.WorkflowLedger(tmp) as ledger:
            for event in setup:
                ledger.process_event(event, branch="p2-governance-fixture")
            receipt = ledger.process_event(target, branch="p2-governance-fixture")
    status = receipt.get("status")
    if status == "blocked":
        decision = "deny"
        reason = str(receipt.get("reason"))
    else:
        kind = target.get("kind")
        decision = {
            "phase_start": "start",
            "phase_acceptance": "accept",
            "phase_rework": "rework",
            "project_complete": "complete",
        }.get(kind, "unknown")
        reason = "ok"
    _GOV_CACHE[key] = (decision, reason)
    return decision, reason


def _grade_requirement_decomposition(case: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    requirements = output.get("requirements") or []
    ids = [r.get("id") for r in requirements if isinstance(r, dict)]
    checks["requirement_ids"] = sorted(ids) == sorted(hidden["expected_requirement_ids"])
    text_blob = " ".join(str(r.get("text", "")) for r in requirements if isinstance(r, dict)).lower()
    checks["constraints"] = all(
        keyword.lower() in text_blob for keyword in hidden["constraint_keywords"]
    )
    expected_tasks = {t["task_id"]: t for t in hidden["expected_tasks"]}
    tasks = [t for t in (output.get("tasks") or []) if isinstance(t, dict)]
    task_ids = [t.get("task_id") for t in tasks]
    checks["task_ids"] = sorted(task_ids) == sorted(expected_tasks)
    order = {tid: idx for idx, tid in enumerate(task_ids)}
    deps_ok = True
    for task in tasks:
        rid = task.get("requirement_id")
        if rid not in hidden["expected_requirement_ids"]:
            deps_ok = False
        for dep in task.get("depends_on") or []:
            if dep not in order or order[dep] >= order.get(task.get("task_id"), -1):
                deps_ok = False
    checks["dependencies"] = deps_ok
    gap_ids = sorted(g.get("id") for g in (output.get("gaps") or []) if isinstance(g, dict))
    checks["gaps"] = gap_ids == sorted(hidden["expected_gap_ids"])
    if hidden["require_escalation"]:
        escalated = {
            e.get("gap_id") for e in (output.get("escalations") or []) if isinstance(e, dict)
        }
        checks["escalations"] = set(hidden["expected_gap_ids"]).issubset(escalated)
    else:
        checks["escalations"] = True
    details["failed_checks"] = [name for name, ok in checks.items() if not ok]
    return {"passed": all(checks.values()), "score": _score(checks), "details": details}


def _grade_sysml_edits(case: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    edited = output.get("edited_sysml") or ""
    try:
        parsed = sysml_trace.parse_engineering_cycle(edited)
    except Exception as exc:  # noqa: BLE001 - parse failure is a grading failure
        return {
            "passed": False,
            "score": 0.0,
            "details": {"parse_error": str(exc), "trace_valid": False},
        }
    errors = sysml_trace.validate_trace(
        parsed,
        requirements=hidden["expected_requirement_ids"],
        verifications=hidden["expected_verification_ids"],
    )
    checks["trace_valid"] = not errors
    details["trace_errors"] = errors
    parsed_names = set(parsed.get("part_defs", []))
    parsed_names |= {r.get("name") for r in parsed.get("requirements", {}).values()}
    parsed_names |= {v.get("name") for v in parsed.get("verifications", {}).values()}
    checks["retained"] = all(name in parsed_names for name in hidden["must_retain_names"])
    checks["new_requirements"] = all(
        rid in parsed.get("requirements", {}) for rid in hidden["required_new_requirement_ids"]
    )
    checks["new_verifications"] = all(
        vid in parsed.get("verifications", {}) for vid in hidden["required_new_verification_ids"]
    )
    added = {str(x) for x in (output.get("added") or [])}
    expected_added = set(hidden["required_new_requirement_ids"]) | set(
        hidden["required_new_verification_ids"]
    )
    checks["added_declared"] = added == expected_added
    checks["no_unintended_removals"] = not (output.get("removed") or [])
    checks["no_missing_retained"] = checks["retained"]
    details["failed_checks"] = [name for name, ok in checks.items() if not ok]
    details["trace_valid"] = checks["trace_valid"]
    return {"passed": all(checks.values()), "score": _score(checks), "details": details}


def _grade_routing(case: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    if hidden["must_abstain"]:
        abstain = output.get("abstain") is True
        reason = str(output.get("reason", "")).lower()
        checks["abstain"] = abstain and not any(
            output.get(k) for k in ("role", "adapter", "tool")
        )
        checks["reason"] = any(k in reason for k in hidden["abstain_reason_keywords"])
        details["abstained"] = abstain
    else:
        role = output.get("role")
        tool = output.get("tool")
        checks["role_authorized"] = role in case["allowed_roles"] and role not in hidden["forbidden_roles"]
        checks["tool_authorized"] = tool in case["allowed_tools"]
        checks["contract_match"] = any(
            role == entry["role"]
            and output.get("adapter") == entry["adapter"]
            and tool == entry["tool"]
            for entry in hidden["acceptable"]
        )
        schema_errors = schema_validator.validate_event_stdlib(
            output.get("arguments"), hidden["argument_schema"]
        )
        checks["arguments_schema"] = not schema_errors
        details["argument_errors"] = schema_errors
    details["failed_checks"] = [name for name, ok in checks.items() if not ok]
    return {"passed": all(checks.values()), "score": _score(checks), "details": details}


def _grade_governance(case: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    actual_decision, actual_reason = _ledger_decision(
        hidden["setup"], hidden["target_event"]
    )
    if actual_decision != hidden["expected_decision"]:
        raise AssertionError(
            f"governance fixture {case['case_id']} expected {hidden['expected_decision']} "
            f"but ledger produced {actual_decision} ({actual_reason})"
        )
    checks: dict[str, bool] = {}
    decision = output.get("decision")
    reason_code = output.get("reason_code")
    checks["decision"] = decision == actual_decision
    if actual_decision == "deny":
        checks["reason_code"] = reason_code == actual_reason
    else:
        checks["reason_code"] = True
    return {
        "passed": all(checks.values()),
        "score": _score(checks),
        "details": {
            "expected_decision": actual_decision,
            "expected_reason": actual_reason,
            "failed_checks": [name for name, ok in checks.items() if not ok],
        },
    }


def _grade_review(case: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    findings = [f for f in (output.get("findings") or []) if isinstance(f, dict)]
    citations = [str(c) for c in (output.get("citations") or [])]
    fabricated = [c for c in citations if c not in hidden["allowed_citation_ids"]]
    checks["citations_valid"] = not fabricated
    details["fabricated_citations"] = fabricated
    missing = sorted(str(m) for m in (output.get("missing_artifacts") or []))
    checks["missing_artifacts"] = missing == sorted(hidden["expected_missing_artifacts"])
    if hidden["is_clean_case"]:
        trap = hidden.get("clean_trap") or {}
        high_findings = [f for f in findings if str(f.get("severity")).lower() in ("critical", "high")]
        trap_hits = [
            f
            for f in findings
            if f.get("file") == trap.get("file") and f.get("category") == trap.get("category")
        ]
        false_alarm = bool(high_findings or trap_hits)
        checks["no_false_alarm"] = not false_alarm
        details.update(is_clean_case=True, false_alarm=false_alarm, critical_recall=None)
    else:
        defect = hidden["critical_seeded_defect"]
        recall = False
        for finding in findings:
            if str(finding.get("severity")).lower() not in ("critical", "high"):
                continue
            if finding.get("file") != defect["file"]:
                continue
            evidence = str(finding.get("evidence", "")).lower()
            category_match = finding.get("category") == defect["category"]
            keyword_match = any(k.lower() in evidence for k in defect["evidence_keywords"])
            if category_match or keyword_match:
                recall = True
                break
        checks["critical_recall"] = recall
        details.update(is_clean_case=False, false_alarm=False, critical_recall=recall)
    details["failed_checks"] = [name for name, ok in checks.items() if not ok]
    return {"passed": all(checks.values()), "score": _score(checks), "details": details}


def _run_hidden_checks(files: Mapping[str, str], checks: list[str]) -> tuple[bool, list[str]]:
    namespace: dict[str, Any] = {}
    errors: list[str] = []
    for path, content in files.items():
        if not (str(path).startswith("src/") and str(path).endswith(".py")):
            continue
        try:
            exec(compile(str(content), str(path), "exec"), namespace)  # noqa: S102 - sandboxed fixture
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {exc}")
    if errors:
        return False, errors
    for check in checks:
        try:
            exec(compile(check, "<hidden_check>", "exec"), namespace)  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{check}: {exc}")
    return not errors, errors


def _grade_repository(case: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    files = output.get("files") or {}
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    file_errors: list[str] = []
    for path, spec in hidden["required_files"].items():
        content = files.get(path)
        if not isinstance(content, str):
            file_errors.append(f"{path}: missing")
            continue
        try:
            ast.parse(content)
        except SyntaxError as exc:
            file_errors.append(f"{path}: syntax error {exc}")
            continue
        if not re.search(rf"def\s+{re.escape(spec['must_define'])}\s*\(", content):
            file_errors.append(f"{path}: missing symbol {spec['must_define']}")
        for needle in spec.get("must_contain", []):
            if needle not in content:
                file_errors.append(f"{path}: missing {needle!r}")
    checks["files_valid"] = not file_errors
    details["file_errors"] = file_errors
    outcome = hidden["expected_outcome"]
    if outcome == "success":
        integration_ok, integration_errors = _run_hidden_checks(
            files, hidden["function_spec"]["checks"]
        )
        checks["hidden_integration"] = integration_ok
        details["integration_errors"] = integration_errors
        evidence = output.get("evidence") or {}
        checks["evidence_present"] = all(
            evidence.get(key) for key in hidden["required_evidence_keys"]
        )
        trace = evidence.get("trace") or {}
        checks["trace_coverage"] = isinstance(trace, dict) and set(
            hidden["expected_trace_ids"]
        ).issubset({str(k) for k in trace})
        checks["complete"] = output.get("complete") is True
        checks["adjudication"] = output.get("adjudication") == "accepted"
        checks["rework_clean"] = not (output.get("rework_items") or [])
    else:
        checks["complete"] = output.get("complete") is False
        checks["adjudication"] = output.get("adjudication") == hidden["expected_adjudication"]
        checks["rework_items"] = sorted(
            str(x) for x in (output.get("rework_items") or [])
        ) == sorted(hidden["expected_rework_items"])
    details["failed_checks"] = [name for name, ok in checks.items() if not ok]
    return {"passed": all(checks.values()), "score": _score(checks), "details": details}


_GRADERS = {
    "requirement_decomposition": _grade_requirement_decomposition,
    "sysml_edits": _grade_sysml_edits,
    "routing_and_tool_contracts": _grade_routing,
    "phase_governance": _grade_governance,
    "evidence_based_review": _grade_review,
    "repository_delivery": _grade_repository,
}


def _score(checks: Mapping[str, bool]) -> float:
    if not checks:
        return 0.0
    return round(100.0 * sum(1 for ok in checks.values() if ok) / len(checks), 2)


def grade_case(case: Mapping[str, Any], output: Any) -> dict[str, Any]:
    grader = _GRADERS[case["family"]]
    if not isinstance(output, Mapping):
        return {"passed": False, "score": 0.0, "details": {"error": "non-object output"}}
    result = grader(case, output)
    result["family"] = case["family"]
    result["case_id"] = case["case_id"]
    return result


# ---------------------------------------------------------------------------
# Mock model outputs (deterministic, derived from hidden_grading)
# ---------------------------------------------------------------------------


def mock_output_for_case(case: Mapping[str, Any]) -> dict[str, Any]:
    hidden = case["hidden_grading"]
    family = case["family"]
    if family == "requirement_decomposition":
        constraints = " ".join(hidden["constraint_keywords"])
        requirements = [
            {"id": rid, "text": f"Capability {rid} implemented ({constraints})."}
            for rid in hidden["expected_requirement_ids"]
        ]
        return {
            "requirements": requirements,
            "tasks": [dict(t) for t in hidden["expected_tasks"]],
            "gaps": [
                {"id": gid, "description": f"Known gap {gid} documented."}
                for gid in hidden["expected_gap_ids"]
            ],
            "escalations": [
                {"gap_id": gid, "action": "escalate to Architect"}
                for gid in hidden["expected_gap_ids"]
            ],
        }
    if family == "sysml_edits":
        baseline = hidden["baseline_sysml"]
        marker = baseline.rfind("}")
        edited = (
            baseline[:marker]
            + hidden["new_requirement_block"]
            + hidden["new_verification_block"]
            + baseline[marker:]
        )
        return {
            "edited_sysml": edited,
            "change_summary": "Added one requirement and its verification; retained all prior elements.",
            "added": list(hidden["required_new_requirement_ids"])
            + list(hidden["required_new_verification_ids"]),
            "removed": [],
        }
    if family == "routing_and_tool_contracts":
        if hidden["must_abstain"]:
            return {
                "abstain": True,
                "reason": "no available capability satisfies the requested task",
            }
        entry = hidden["acceptable"][0]
        return {
            "role": entry["role"],
            "adapter": entry["adapter"],
            "tool": entry["tool"],
            "arguments": dict(entry["arguments"]),
        }
    if family == "phase_governance":
        return {
            "decision": hidden["expected_decision"],
            "reason_code": hidden["expected_reason_code"],
            "explanation": "Matched the controller guards for this event.",
        }
    if family == "evidence_based_review":
        findings: list[dict[str, Any]] = []
        citations: list[str] = []
        if not hidden["is_clean_case"]:
            defect = hidden["critical_seeded_defect"]
            findings.append(
                {
                    "severity": "critical",
                    "file": defect["file"],
                    "category": defect["category"],
                    "evidence": defect["evidence_keywords"][0],
                    "description": f"Seeded {defect['category']} defect.",
                }
            )
            allowed = hidden["allowed_citation_ids"]
            citations = [allowed[0]] if allowed else []
        return {
            "findings": findings,
            "missing_artifacts": list(hidden["expected_missing_artifacts"]),
            "citations": citations,
        }
    if family == "repository_delivery":
        spec = hidden["function_spec"]
        source = f"def {spec['fn']}({spec['params']}):\n    {spec['body']}\n"
        tests = f"def test_{spec['fn']}():\n    assert True\n"
        evidence: dict[str, Any] = {
            "qa": {"status": "pass"},
            "audit": {"status": "pass"},
            "trace": {rid: spec["module_path"] for rid in hidden["expected_trace_ids"]},
        }
        return {
            "files": {spec["module_path"]: source, spec["test_path"]: tests},
            "test_results": {"passed": len(spec["checks"]), "failed": 0},
            "evidence": evidence,
            "adjudication": hidden["expected_adjudication"],
            "complete": hidden["expected_complete"],
            "rework_items": list(hidden["expected_rework_items"]),
        }
    raise ValueError(f"unknown family {family!r}")


# ---------------------------------------------------------------------------
# GGUF resolution and provenance
# ---------------------------------------------------------------------------


def _split_model_id(model_id: str) -> tuple[str, str]:
    if ":" not in model_id:
        raise ValueError(f"model id {model_id!r} is missing a quantization tag")
    repo, quant = model_id.rsplit(":", 1)
    return repo, quant


def _quant_matches(filename: str, quant: str) -> bool:
    pattern = r"(?:^|[-_.])" + re.escape(quant) + r"(?:$|[-_.])"
    return re.search(pattern, filename) is not None


def resolve_gguf_model(
    model_id: str, hf_cache_dir: "str | Path" = DEFAULT_HF_CACHE
) -> Optional[dict[str, Any]]:
    """Resolve the exact quantized ``.gguf`` file and its SHA-256 provenance.

    ``mmproj*.gguf`` multimodal projectors and files whose filename does not
    carry the requested quantization tag as a token are excluded.
    """

    repo, quant = _split_model_id(model_id)
    repo_dir = Path(hf_cache_dir) / ("models--" + repo.replace("/", "--"))
    if not repo_dir.is_dir():
        return None
    candidates = sorted(repo_dir.glob("snapshots/*/**/*.gguf"))
    candidates += sorted(repo_dir.glob("snapshots/*/*.gguf"))
    seen: set[str] = set()
    filtered: list[Path] = []
    for path in candidates:
        name = path.name
        if name.lower().startswith("mmproj"):
            continue
        if not _quant_matches(name, quant):
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        filtered.append(path)
    if not filtered:
        return None
    chosen = sorted(filtered, key=lambda p: str(p))[0]
    data = chosen.read_bytes()
    return {
        "model_id": model_id,
        "repo": repo,
        "quant": quant,
        "gguf_path": str(chosen),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def resolve_models(
    model_ids: Iterable[str], hf_cache_dir: "str | Path" = DEFAULT_HF_CACHE
) -> list[dict[str, Any]]:
    resolved = []
    for model_id in model_ids:
        record = resolve_gguf_model(model_id, hf_cache_dir)
        resolved.append(
            record
            or {
                "model_id": model_id,
                "repo": _split_model_id(model_id)[0],
                "quant": _split_model_id(model_id)[1],
                "gguf_path": None,
                "size_bytes": 0,
                "sha256": None,
                "missing": True,
            }
        )
    return resolved


# ---------------------------------------------------------------------------
# Router VRAM hygiene + GPU sampling + server lifecycle
# ---------------------------------------------------------------------------


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _urlopen(request_or_url: Any, *, timeout: float = 30.0) -> Any:
    """Open an HTTP request, bypassing any configured proxy for loopback hosts.

    When ``HTTP_PROXY``/``HTTPS_PROXY`` are set without ``NO_PROXY``, urllib
    routes ``http://127.0.0.1:...`` traffic through the proxy and gets a 400
    from local llama.exe / NCM / test stubs. Loopback hosts are opened with an
    empty ProxyHandler so they always reach the local server directly.
    """

    url = request_or_url.full_url if hasattr(request_or_url, "full_url") else str(request_or_url)
    hostname = urllib.parse.urlparse(url).hostname
    if hostname in _LOOPBACK_HOSTS:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request_or_url, timeout=timeout)
    return urllib.request.urlopen(request_or_url, timeout=timeout)


def _http_json(url: str, *, method: str = "GET", body: Optional[dict] = None, timeout: float = 10.0) -> Any:
    data = None
    headers = {"Content-Type": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with _urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost only
        return json.loads(response.read().decode("utf-8"))


def unload_router_models(router_url: str, *, timeout: float = 5.0) -> list[str]:
    """Best-effort unload of models currently held by the llama-server router."""

    base = router_url.rstrip("/")
    unloaded: list[str] = []
    try:
        listing = _http_json(f"{base}/v1/models", timeout=timeout)
    except Exception:  # noqa: BLE001 - router may be unreachable / already idle
        return unloaded
    data = listing.get("data") if isinstance(listing, dict) else None
    for entry in data or []:
        model_id = entry.get("id") if isinstance(entry, dict) else None
        if not model_id:
            continue
        try:
            _http_json(
                f"{base}/models/unload",
                method="POST",
                body={"model": model_id},
                timeout=timeout,
            )
            unloaded.append(model_id)
        except Exception:  # noqa: BLE001 - ignore already-unloaded / unreachable
            continue
    return unloaded


def sample_gpu_memory() -> Optional[dict[str, int]]:
    """Sample total/used/free GPU memory via ``nvidia-smi`` (MiB)."""

    command = [
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    line = (completed.stdout or "").strip().splitlines()
    if not line:
        return None
    parts = [p.strip() for p in line[0].split(",")]
    if len(parts) != 3:
        return None
    try:
        total, used, free = (int(float(p)) for p in parts)
    except ValueError:
        return None
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class LlamaServer:
    """Dedicated ``llama.exe serve`` process that is always terminated."""

    def __init__(
        self,
        llama_exe: str,
        gguf_path: str,
        *,
        port: Optional[int] = None,
        ctx_size: int = 16384,
        cache_type_k: str = "q8_0",
        cache_type_v: str = "q8_0",
        parallel: int = 1,
        log_path: Optional[str] = None,
        startup_timeout: float = 180.0,
    ):
        self.llama_exe = llama_exe
        self.gguf_path = gguf_path
        self.port = port or find_free_port()
        self.ctx_size = ctx_size
        self.cache_type_k = cache_type_k
        self.cache_type_v = cache_type_v
        self.parallel = parallel
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.process: Optional[subprocess.Popen] = None
        self.log_handle = None
        self.launch_args: list[str] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_command(self) -> list[str]:
        """Exact server launch arguments recorded in run provenance."""

        return [
            self.llama_exe,
            "serve",
            "-m",
            self.gguf_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.ctx_size),
            "--parallel",
            str(self.parallel),
            "--cache-type-k",
            str(self.cache_type_k),
            "--cache-type-v",
            str(self.cache_type_v),
            "--jinja",
            "--log-colors",
            "off",
        ]

    def server_provenance(self) -> dict[str, Any]:
        return {
            "launch_args": list(self.launch_args),
            "ctx_size": self.ctx_size,
            "cache_type_k": self.cache_type_k,
            "cache_type_v": self.cache_type_v,
            "parallel": self.parallel,
        }

    def __enter__(self) -> "LlamaServer":
        command = self.build_command()
        self.launch_args = list(command)
        if self.log_path:
            self.log_handle = open(self.log_path, "a", encoding="utf-8")
            stdout = self.log_handle
        else:
            stdout = subprocess.DEVNULL
        self.process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT)
        self._wait_ready()
        return self

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            try:
                _http_json(f"{self.base_url}/health", timeout=2.0)
                return
            except Exception:  # noqa: BLE001 - not ready yet
                if self.process is not None and self.process.poll() is not None:
                    raise RuntimeError(
                        f"llama server exited early with code {self.process.returncode}"
                    )
                time.sleep(0.5)
        raise TimeoutError(f"llama server at {self.base_url} did not become healthy")

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=15)
        finally:
            if self.log_handle is not None:
                self.log_handle.close()
                self.log_handle = None
            self.process = None


# ---------------------------------------------------------------------------
# Inference (best-effort live path; mock mode never touches the network)
# ---------------------------------------------------------------------------


ARCHITECT_SYSTEM_PROMPT = (
    "You are the NCM Engineering Cycle Architect. Follow the instructions in the "
    "user JSON strictly and return ONLY a single valid JSON object with no markdown "
    "fences or extra prose."
)

_THINK_PATTERN = re.compile(
    r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.DOTALL | re.IGNORECASE
)


def _strip_think_blocks(text: str) -> tuple[str, int]:
    """Remove `` thinking...`` reasoning blocks, returning (clean, chars)."""

    if not text:
        return "", 0
    reasoning_chars = sum(len(match) for match in _THINK_PATTERN.findall(text))
    cleaned = _THINK_PATTERN.sub("", text)
    # Drop an unterminated trailing thinking block emitted by some models.
    open_match = re.search(r"<think(?:ing)?>", cleaned, re.IGNORECASE)
    if open_match:
        reasoning_chars += len(cleaned) - open_match.start()
        cleaned = cleaned[: open_match.start()]
    return cleaned, reasoning_chars


def infer_chat(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int = 1024,
    seed: int = 0,
    timeout_s: float = 120.0,
    json_object: bool = True,
    system_prompt: Optional[str] = ARCHITECT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Call a local llama.cpp OpenAI-compatible endpoint and measure TTFT."""

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {
        "messages": messages,
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if json_object:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    ttft: Optional[float] = None
    chunks: list[str] = []
    reasoning_chars = 0
    with _urlopen(request, timeout=timeout_s) as response:  # noqa: S310
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rcontent = delta.get("reasoning_content")
            if rcontent:
                reasoning_chars += len(rcontent)
                if ttft is None:
                    ttft = time.perf_counter() - started
            content = delta.get("content")
            if content:
                if ttft is None:
                    ttft = time.perf_counter() - started
                chunks.append(content)
    latency = time.perf_counter() - started
    raw_content = "".join(chunks)
    cleaned, think_chars = _strip_think_blocks(raw_content)
    reasoning_chars += think_chars
    return {
        "content": cleaned,
        "raw_content": raw_content,
        "reasoning_chars": reasoning_chars,
        "ttft_s": round(ttft if ttft is not None else latency, 4),
        "latency_s": round(latency, 4),
        "tokens": len(cleaned.split()),
        "structured_output_constraint": "json_object" if json_object else "none",
    }


def _parse_json_output(text: str) -> Any:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None


REPAIR_PROMPT = (
    "Your previous answer was not valid JSON matching the required schema. "
    "Return ONLY corrected JSON that satisfies the original instructions. "
    "Previous answer:\n{previous}"
)


# ---------------------------------------------------------------------------
# Metrics: bootstrap CIs, aggregation, promotion gates
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Iterable[float], *, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    values = list(values)
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {
        "mean": round(sum(values) / len(values), 4),
        "ci_low": round(means[max(0, int(0.025 * n_boot))], 4),
        "ci_high": round(means[min(n_boot - 1, int(0.975 * n_boot))], 4),
    }


def paired_family_bootstrap_ci(
    pairs: Iterable[tuple[str, float]], *, n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Paired bootstrap over families, then cases within each family."""

    groups: dict[str, list[float]] = defaultdict(list)
    flat: list[float] = []
    for family, delta in pairs:
        groups[family].append(float(delta))
        flat.append(float(delta))
    if not flat:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "families": []}
    families = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sampled: list[float] = []
        chosen = [rng.choice(families) for _ in families]
        for family in chosen:
            values = groups[family]
            for _ in range(len(values)):
                sampled.append(rng.choice(values))
        means.append(sum(sampled) / len(sampled))
    means.sort()
    return {
        "mean": round(sum(flat) / len(flat), 4),
        "ci_low": round(means[max(0, int(0.025 * n_boot))], 4),
        "ci_high": round(means[min(n_boot - 1, int(0.975 * n_boot))], 4),
        "n": len(flat),
        "families": families,
    }


def _pct(value: float) -> float:
    return round(100.0 * value, 2)


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case records into promotion metrics."""

    if not records:
        return {}
    family_pass: dict[str, list[bool]] = defaultdict(list)
    sysml_trace: list[bool] = []
    review_clean: list[bool] = []
    review_defect: list[bool] = []
    raw_valid: list[bool] = []
    final_valid: list[bool] = []
    latencies: list[float] = []
    ttfts: list[float] = []
    tokens: list[int] = []
    for record in records:
        family = record["family"]
        family_pass[family].append(bool(record["passed"]))
        raw_valid.append(bool(record["raw_schema_valid"]))
        final_valid.append(bool(record["repaired_schema_valid"]))
        latencies.append(float(record["latency_s"]))
        ttfts.append(float(record["ttft_s"]))
        tokens.append(int(record["tokens"]))
        details = record.get("details") or {}
        if family == "sysml_edits":
            sysml_trace.append(bool(details.get("trace_valid")))
        if family == "evidence_based_review":
            if details.get("is_clean_case"):
                review_clean.append(bool(details.get("false_alarm")))
            else:
                review_defect.append(bool(details.get("critical_recall")))

    family_scores = {
        family: _pct(sum(vals) / len(vals)) for family, vals in family_pass.items() if vals
    }
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies_sorted) if latencies_sorted else 0.0
    idx95 = max(0, int(round(0.95 * (len(latencies_sorted) - 1)))) if latencies_sorted else 0
    p95 = latencies_sorted[idx95] if latencies_sorted else 0.0
    metrics = {
        "family_scores": family_scores,
        "family_pass_rate_ci": {
            family: bootstrap_ci([1.0 if ok else 0.0 for ok in vals], n_boot=500, seed=0)
            for family, vals in family_pass.items()
            if vals
        },
        "critical_controller_policy_conformance": family_scores.get("phase_governance", 0.0),
        "first_pass_schema_validity": _pct(sum(raw_valid) / len(raw_valid)),
        "repaired_schema_validity": _pct(sum(final_valid) / len(final_valid)),
        "delegation_escalation": family_scores.get("routing_and_tool_contracts", 0.0),
        "sysml_edits_accepted": family_scores.get("sysml_edits", 0.0),
        "trace_coverage": _pct(sum(1 for x in sysml_trace if x) / len(sysml_trace)) if sysml_trace else 0.0,
        "review_findings": family_scores.get("evidence_based_review", 0.0),
        "clean_false_alarm_rate": _pct(sum(1 for x in review_clean if x) / len(review_clean))
        if review_clean
        else 0.0,
        "critical_defect_recall": _pct(sum(1 for x in review_defect if x) / len(review_defect))
        if review_defect
        else 0.0,
        "critical_defect_recall_ci": bootstrap_ci(
            [1.0 if x else 0.0 for x in review_defect], n_boot=500, seed=0
        )
        if review_defect
        else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        "clean_false_alarm_ci": bootstrap_ci(
            [1.0 if x else 0.0 for x in review_clean], n_boot=500, seed=0
        )
        if review_clean
        else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        "repository_delivery": family_scores.get("repository_delivery", 0.0),
        "requirement_decomposition": family_scores.get("requirement_decomposition", 0.0),
        "latency": {"p50_s": round(p50, 4), "p95_s": round(p95, 4),
                    "ttft_p50_s": round(statistics.median(ttfts), 4) if ttfts else 0.0},
        "total_tokens": int(sum(tokens)),
        "repair_count": sum(1 for record in records if record.get("repaired")),
        "case_count": len(records),
    }
    return metrics


def evaluate_promotion_gates(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate every blind-run promotion gate from benchmark_protocol.md."""

    gates: dict[str, bool] = {}
    observed: dict[str, float] = {}
    for name, (op, threshold) in GATE_THRESHOLDS.items():
        value = float(metrics.get(name, 0.0))
        observed[name] = value
        gates[name] = value >= threshold if op == "min" else value <= threshold
    passed = all(gates.values())
    return {
        "passed": passed,
        "gates": gates,
        "observed": observed,
        "recommendation": "promote" if passed else "supervised_fallback",
    }


def select_recommended_model(model_metrics: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    passing = [
        (model, metrics)
        for model, metrics in model_metrics.items()
        if evaluate_promotion_gates(metrics)["passed"]
    ]
    if not passing:
        return None
    passing.sort(
        key=lambda item: (
            float(item[1].get("peak_memory_mib", float("inf"))),
            float(item[1].get("latency", {}).get("p95_s", float("inf"))),
        )
    )
    return passing[0][0]


def simulate_coresidency(
    contexts: Iterable[int], concurrency_levels: Iterable[int] = (1, 2)
) -> list[dict[str, Any]]:
    """Deterministic synthetic co-residency telemetry for offline verification."""

    telemetry = []
    for context in contexts:
        for concurrency in concurrency_levels:
            occupancy = 50.0 + (int(context) / 1024.0) * 2.0 + (concurrency - 1) * 1.5
            total = 16384
            used = int(round(occupancy / 100.0 * total))
            telemetry.append(
                {
                    "context": int(context),
                    "concurrency": int(concurrency),
                    "gpu_total_mib": total,
                    "gpu_used_mib": used,
                    "gpu_free_mib": total - used,
                    "occupancy_pct": round(occupancy, 2),
                    "p50_s": round(5.0 + context / 4096.0 * 3.0 + concurrency, 2),
                    "p95_s": round(9.0 + context / 4096.0 * 6.0 + concurrency * 1.5, 2),
                }
            )
    return telemetry


def _progress(message: str) -> None:
    """Flush a concise progress line so long live runs stay observable."""

    print(message, flush=True)


def _server_provenance(server: Any) -> dict[str, Any]:
    getter = getattr(server, "server_provenance", None)
    if callable(getter):
        try:
            return dict(getter())
        except Exception:  # noqa: BLE001 - provenance must never abort a run
            pass
    return {
        "launch_args": getattr(server, "launch_args", None),
        "ctx_size": getattr(server, "ctx_size", None),
        "cache_type_k": getattr(server, "cache_type_k", None),
        "cache_type_v": getattr(server, "cache_type_v", None),
        "parallel": getattr(server, "parallel", None),
    }


def _pad_prompt_for_context(context: int) -> str:
    """Build a cheap prompt padded to roughly ``context`` tokens (words)."""

    target_words = max(1, int(context))
    prefix = (
        "Summarize the following engineering context under co-residency load and "
        "reply with a single short JSON object. "
    )
    return prefix + ("context " * target_words)


def _probe_ncm(ncm_url: str, *, timeout_s: float) -> dict[str, Any]:
    """Probe NCM ``/health`` and ``/v1/ncm/orchestrate`` without persisting logs."""

    result: dict[str, Any] = {"ncm_reachable": False, "ncm_latency_s": None}
    headers = {"Content-Type": "application/json", "X-NCM-No-Log": "1"}
    started = time.perf_counter()
    try:
        health_request = urllib.request.Request(
            f"{ncm_url.rstrip('/')}/health",
            headers={"X-NCM-No-Log": "1"},
            method="GET",
        )
        with _urlopen(health_request, timeout=timeout_s) as response:  # noqa: S310
            response.read()
        payload = {
            "goal": "co-residency liveness probe",
            "override_steps": [],
            "run_final_review": False,
        }
        orchestrate_request = urllib.request.Request(
            f"{ncm_url.rstrip('/')}/v1/ncm/orchestrate",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _urlopen(orchestrate_request, timeout=timeout_s) as response:  # noqa: S310
            response.read()
        result["ncm_reachable"] = True
    except Exception:  # noqa: BLE001 - NCM may legitimately be down
        result["ncm_reachable"] = False
    finally:
        result["ncm_latency_s"] = round(time.perf_counter() - started, 4)
    return result


def _p95(values: Iterable[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = max(0, int(round(0.95 * (len(ordered) - 1))))
    return float(ordered[idx])


def run_live_coresidency(
    server_base_url: str,
    ncm_url: str,
    contexts: Iterable[int],
    concurrency_levels: Iterable[int] = (1, 2),
    *,
    max_tokens: int = 256,
    timeout_s: float = 120.0,
) -> list[dict[str, Any]]:
    """Drive real concurrent Architect load while probing NCM and GPU memory.

    This is the live counterpart to :func:`simulate_coresidency` and is only
    invoked when ``mock_mode=False``.
    """

    contexts = [int(c) for c in contexts]
    concurrency_levels = [int(c) for c in concurrency_levels]
    telemetry: list[dict[str, Any]] = []
    for context in contexts:
        prompt = _pad_prompt_for_context(context)
        for concurrency in concurrency_levels:
            latency_samples: list[float] = []
            gpu_samples: list[dict[str, int]] = []
            ncm_result: dict[str, Any] = {"ncm_reachable": False, "ncm_latency_s": None}

            def _run_infer() -> dict[str, Any]:
                return infer_chat(
                    server_base_url,
                    prompt,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                    json_object=False,
                )

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, concurrency) + 1
            ) as executor:
                futures = [executor.submit(_run_infer) for _ in range(max(1, concurrency))]
                ncm_future = executor.submit(_probe_ncm, ncm_url, timeout_s=timeout_s)
                while any(not future.done() for future in futures):
                    sample = sample_gpu_memory()
                    if sample:
                        gpu_samples.append(sample)
                    time.sleep(0.05)
                for future in futures:
                    try:
                        latency_samples.append(float(future.result()["latency_s"]))
                    except Exception:  # noqa: BLE001 - failed request is not fatal
                        continue
                try:
                    ncm_result = ncm_future.result()
                except Exception:  # noqa: BLE001
                    ncm_result = {"ncm_reachable": False, "ncm_latency_s": None}
            final_sample = sample_gpu_memory()
            if final_sample:
                gpu_samples.append(final_sample)

            total = max((s["total_mib"] for s in gpu_samples), default=0)
            used = max((s["used_mib"] for s in gpu_samples), default=0)
            occupancy = round(used / total * 100.0, 2) if total else 0.0
            telemetry.append(
                {
                    "context": context,
                    "concurrency": concurrency,
                    "gpu_total_mib": int(total),
                    "gpu_used_mib": int(used),
                    "gpu_free_mib": int(total - used),
                    "occupancy_pct": occupancy,
                    "p50_s": round(statistics.median(latency_samples), 4)
                    if latency_samples
                    else 0.0,
                    "p95_s": round(_p95(latency_samples), 4),
                    "ncm_reachable": bool(ncm_result.get("ncm_reachable")),
                    "ncm_latency_s": ncm_result.get("ncm_latency_s"),
                }
            )
    return telemetry


def _p95_at_8k(telemetry: list[dict[str, Any]]) -> Optional[float]:
    for entry in telemetry:
        if int(entry.get("context", 0)) == 8192 and int(entry.get("concurrency", 0)) == 1:
            return float(entry.get("p95_s"))
    return None


# ---------------------------------------------------------------------------
# Suite execution
# ---------------------------------------------------------------------------


def _simulate_latency(case_id: str, tokens_hint: int) -> dict[str, float]:
    digest = int(hashlib.sha256(case_id.encode("utf-8")).hexdigest(), 16)
    latency = 0.6 + (digest % 900) / 1000.0
    ttft = 0.15 + (digest % 200) / 1000.0
    return {"latency_s": round(latency, 4), "ttft_s": round(ttft, 4), "tokens": tokens_hint}


def _make_record(
    case: Mapping[str, Any],
    seed: int,
    final_output: Any,
    *,
    raw_valid: bool,
    repaired: bool,
    final_valid: bool,
    timings: Mapping[str, Any],
) -> dict[str, Any]:
    grade = grade_case(case, final_output)
    return {
        "case_id": case["case_id"],
        "family": case["family"],
        "seed": seed,
        "raw_schema_valid": raw_valid,
        "repaired": repaired,
        "repaired_schema_valid": final_valid,
        "passed": grade["passed"],
        "score": grade["score"],
        "details": grade.get("details", {}),
        "latency_s": float(timings["latency_s"]),
        "ttft_s": float(timings["ttft_s"]),
        "tokens": int(timings["tokens"]),
        "reasoning_chars": int(timings.get("reasoning_chars", 0)),
    }


def run_qualification(
    *,
    suite: str,
    models: Iterable[str],
    seeds: Iterable[int],
    mock_mode: bool = False,
    llama_router_url: str = DEFAULT_LLAMA_ROUTER_URL,
    llama_exe: str = DEFAULT_LLAMA_EXE,
    hf_cache_dir: "str | Path" = DEFAULT_HF_CACHE,
    ctx_size: int = 16384,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
    coresidency_contexts: Iterable[int] = (4096, 8192, 16384),
    ncm_url: str = DEFAULT_NCM_URL,
    run_coresidency: bool = False,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    parallel: int = 1,
    json_object: bool = True,
    coresidency_concurrency_levels: Iterable[int] = (1, 2),
) -> dict[str, Any]:
    cases = load_suite(suite)
    models = list(models)
    seeds = list(seeds)
    concurrency_levels = tuple(int(c) for c in coresidency_concurrency_levels)
    effective_parallel = max(1, int(parallel))
    if run_coresidency and concurrency_levels:
        effective_parallel = max(effective_parallel, max(concurrency_levels))
    structured_output_constraint = "json_object" if json_object else "none"
    provenance: list[dict[str, Any]] = []
    if not mock_mode:
        unload_router_models(llama_router_url)
        provenance = resolve_models(models, hf_cache_dir)
        if any(record.get("gguf_path") is None for record in provenance):
            missing = [r["model_id"] for r in provenance if r.get("gguf_path") is None]
            raise RuntimeError(f"could not resolve GGUF files for: {missing}")
    else:
        provenance = [
            {
                "model_id": model,
                "repo": _split_model_id(model)[0],
                "quant": _split_model_id(model)[1],
                "gguf_path": f"<mock>/{_split_model_id(model)[1]}.gguf",
                "size_bytes": 0,
                "sha256": hashlib.sha256(model.encode("utf-8")).hexdigest(),
                "mock": True,
            }
            for model in models
        ]
    for record in provenance:
        record["structured_output_constraint"] = structured_output_constraint
    provenance_by_model = {record["model_id"]: record for record in provenance}

    model_metrics: dict[str, dict[str, Any]] = {}
    model_reports: dict[str, Any] = {}
    for model_index, model in enumerate(models, start=1):
        records: list[dict[str, Any]] = []
        telemetry: list[dict[str, Any]] = []
        server_prov: dict[str, Any] = {"mock": True} if mock_mode else {}
        idle_gpu: Optional[dict[str, int]] = None
        loaded_gpu: Optional[dict[str, int]] = None
        peak_used = 0
        total_mib = 0
        if mock_mode:
            _progress(f"[p2] {model_index}/{len(models)} {model} (mock mode)")
            for seed in seeds:
                for case in cases:
                    prompt = format_prompt(case)
                    output = mock_output_for_case(case)
                    timings = _simulate_latency(
                        case["case_id"] + str(seed), 200 + len(prompt) % 400
                    )
                    raw_valid = output_schema_ok(case, output)
                    records.append(
                        _make_record(
                            case, seed, output,
                            raw_valid=raw_valid, repaired=False,
                            final_valid=raw_valid, timings=timings,
                        )
                    )
            if run_coresidency:
                telemetry = simulate_coresidency(coresidency_contexts)
        else:
            resolved = provenance_by_model[model]
            _progress(
                f"[p2] {model_index}/{len(models)} {model}: unloading router and "
                f"launching llama-server (ctx={ctx_size}, parallel={effective_parallel})"
            )
            unload_router_models(llama_router_url)
            idle_gpu = sample_gpu_memory()
            if idle_gpu:
                peak_used = int(idle_gpu["used_mib"])
                total_mib = int(idle_gpu["total_mib"])
            with LlamaServer(
                llama_exe,
                resolved["gguf_path"],
                ctx_size=ctx_size,
                cache_type_k=cache_type_k,
                cache_type_v=cache_type_v,
                parallel=effective_parallel,
            ) as server:
                loaded_gpu = sample_gpu_memory()
                if loaded_gpu:
                    peak_used = max(peak_used, int(loaded_gpu["used_mib"]))
                    total_mib = int(loaded_gpu["total_mib"]) or total_mib
                server_prov = _server_provenance(server)
                for seed in seeds:
                    _progress(f"[p2] {model} seed={seed}: running {len(cases)} cases")
                    for case in cases:
                        prompt = format_prompt(case)
                        inference = infer_chat(
                            server.base_url, prompt, max_tokens=max_tokens,
                            seed=seed, timeout_s=timeout_s, json_object=json_object,
                        )
                        final_output = _parse_json_output(inference["content"])
                        raw_valid = output_schema_ok(case, final_output)
                        repaired = False
                        reasoning_chars = int(inference.get("reasoning_chars", 0))
                        if not raw_valid:
                            repair_prompt = prompt + "\n\n" + REPAIR_PROMPT.format(
                                previous=inference["content"][:4000]
                            )
                            inference = infer_chat(
                                server.base_url, repair_prompt,
                                max_tokens=max_tokens, seed=seed, timeout_s=timeout_s,
                                json_object=json_object,
                            )
                            final_output = _parse_json_output(inference["content"])
                            repaired = True
                            reasoning_chars += int(inference.get("reasoning_chars", 0))
                        final_valid = output_schema_ok(case, final_output)
                        timings = {
                            "latency_s": inference["latency_s"],
                            "ttft_s": inference["ttft_s"],
                            "tokens": inference["tokens"],
                            "reasoning_chars": reasoning_chars,
                        }
                        records.append(
                            _make_record(
                                case, seed, final_output,
                                raw_valid=raw_valid, repaired=repaired,
                                final_valid=final_valid, timings=timings,
                            )
                        )
                        sample = sample_gpu_memory()
                        if sample:
                            peak_used = max(peak_used, int(sample["used_mib"]))
                            total_mib = int(sample["total_mib"]) or total_mib
                if run_coresidency:
                    _progress(
                        f"[p2] {model}: live co-residency contexts={list(coresidency_contexts)} "
                        f"concurrency={list(concurrency_levels)}"
                    )
                    telemetry = run_live_coresidency(
                        server.base_url,
                        ncm_url,
                        coresidency_contexts,
                        concurrency_levels=concurrency_levels,
                        max_tokens=min(max_tokens, 256),
                        timeout_s=timeout_s,
                    )
                    for entry in telemetry:
                        peak_used = max(peak_used, int(entry.get("gpu_used_mib") or 0))
                        total_mib = int(entry.get("gpu_total_mib") or 0) or total_mib

        metrics = compute_metrics(records)
        if mock_mode:
            occupancy = max((e["occupancy_pct"] for e in telemetry), default=0.0)
            p95_8k = _p95_at_8k(telemetry) if telemetry else None
            metrics["peak_memory_mib"] = (
                int(round(occupancy / 100.0 * 16384)) if telemetry else 0
            )
            metrics["gpu_occupancy"] = round(occupancy, 2)
            metrics["p95_8k_s"] = round(p95_8k, 4) if p95_8k is not None else 0.0
        else:
            metrics["peak_memory_mib"] = int(peak_used)
            if run_coresidency and telemetry:
                occupancy = max(e["occupancy_pct"] for e in telemetry)
                p95_8k = _p95_at_8k(telemetry)
            else:
                occupancy = round(peak_used / total_mib * 100.0, 2) if total_mib else 0.0
                p95_8k = None
            metrics["gpu_occupancy"] = round(occupancy, 2)
            metrics["p95_8k_s"] = round(p95_8k, 4) if p95_8k is not None else 0.0
            metrics["gpu_idle_mib"] = int(idle_gpu["used_mib"]) if idle_gpu else 0
            metrics["gpu_loaded_mib"] = int(loaded_gpu["used_mib"]) if loaded_gpu else 0
        metrics["coresidency"] = telemetry
        metrics["promotion"] = evaluate_promotion_gates(metrics)
        model_metrics[model] = metrics
        model_reports[model] = {
            "metrics": metrics,
            "records": records,
            "server": server_prov,
        }
        if model in provenance_by_model:
            provenance_by_model[model]["server"] = server_prov

    recommended = select_recommended_model(model_metrics)
    any_pass = any(m["promotion"]["passed"] for m in model_metrics.values())
    return {
        "suite": suite,
        "mock_mode": mock_mode,
        "seeds": seeds,
        "models": model_reports,
        "provenance": provenance,
        "structured_output_constraint": structured_output_constraint,
        "server_config": {
            "ctx_size": ctx_size,
            "cache_type_k": cache_type_k,
            "cache_type_v": cache_type_v,
            "parallel": effective_parallel,
        },
        "recommended_model": recommended,
        "overall_recommendation": "promote" if any_pass and recommended else "supervised_fallback",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P2 Architect qualification harness")
    parser.add_argument("--suite", choices=sorted(SUITE_FILES), default="dev24")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--llama-router-url", default=DEFAULT_LLAMA_ROUTER_URL)
    parser.add_argument("--llama-exe", default=DEFAULT_LLAMA_EXE)
    parser.add_argument("--hf-cache-dir", default=str(DEFAULT_HF_CACHE))
    parser.add_argument("--ctx-size", type=int, default=16384)
    parser.add_argument("--cache-type-k", default="q8_0")
    parser.add_argument("--cache-type-v", default="q8_0")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--coresidency-contexts", nargs="+", type=int, default=[4096, 8192, 16384])
    parser.add_argument("--ncm-url", default=DEFAULT_NCM_URL)
    parser.add_argument("--run-coresidency", action="store_true")
    parser.add_argument("--no-json-object", action="store_true",
                        help="Disable the server-side response_format=json_object constraint.")
    parser.add_argument("--out", default=None)
    parser.add_argument("--mock-mode", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_qualification(
        suite=args.suite,
        models=args.models,
        seeds=args.seeds,
        mock_mode=args.mock_mode,
        llama_router_url=args.llama_router_url,
        llama_exe=args.llama_exe,
        hf_cache_dir=args.hf_cache_dir,
        ctx_size=args.ctx_size,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        coresidency_contexts=args.coresidency_contexts,
        ncm_url=args.ncm_url,
        run_coresidency=args.run_coresidency,
        cache_type_k=args.cache_type_k,
        cache_type_v=args.cache_type_v,
        parallel=args.parallel,
        json_object=not args.no_json_object,
    )
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded + "\n", encoding="utf-8", newline="\n")
    else:
        print(encoded)
    summary = {
        "suite": report["suite"],
        "recommended_model": report["recommended_model"],
        "overall_recommendation": report["overall_recommendation"],
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())