"""Pure-Python SysML v2 parser, EC/VC trace extractor and coverage checker.

``sysmlv2tool`` is *not* installed on the delivery host.  The parser in this
module is a deliberately small, deterministic standard-library reader for the
subset of SysML v2 syntax used by ``EngineeringCycle.sysml``.  The optional
``run_optional_sysmlv2tool`` wrapper probes for the external OMG tool and
honestly reports ``sysmlv2tool_available: False`` when it cannot be found; it
never fabricates an external validation run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


class SysMLParseError(ValueError):
    """Raised when the model cannot be interpreted by the pure parser."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_PACKAGE_RE = re.compile(r"^\s*package\s+(\w+)\s*\{", re.MULTILINE)
_PART_DEF_RE = re.compile(r"^\s*part\s+def\s+(\w+)", re.MULTILINE)
_ITEM_DEF_RE = re.compile(r"^\s*item\s+def\s+(\w+)", re.MULTILINE)
_ATTRIBUTE_DEF_RE = re.compile(r"^\s*attribute\s+def\s+(\w+)", re.MULTILINE)
_ATTRIBUTE_RE = re.compile(r"^\s*attribute\s+(\w+)\s*:\s*(\w+)", re.MULTILINE)
_PART_USAGE_RE = re.compile(r"^\s*part\s+(\w+)\s*:\s*(\w+)", re.MULTILINE)
_STATE_DEF_RE = re.compile(
    r"^\s*state\s+def\s+(\w+)\s*\{(?P<body>.*?)^\s*\}\s*$",
    re.MULTILINE | re.DOTALL,
)
_STATE_RE = re.compile(r"^\s*state\s+(\w+)\s*;", re.MULTILINE)
_TRANSITION_RE = re.compile(
    r"^\s*transition\s+(\w+)\s+first\s+(\w+)\s+accept\s+(\w+)\s+then\s+(\w+)\s*;",
    re.MULTILINE,
)
_INITIAL_RE = re.compile(r"^\s*first\s+(\w+)\s+then\s+(\w+)\s*;", re.MULTILINE)
_ACTION_DEF_RE = re.compile(
    r"^\s*action\s+def\s+(\w+)\s*\{(?P<body>.*?)^\s*\}\s*$",
    re.MULTILINE | re.DOTALL,
)
_ACTION_RE = re.compile(r"^\s*action\s+(\w+)\s*;", re.MULTILINE)
_ACTION_ORDER_RE = re.compile(r"^\s*first\s+(\w+)\s+then\s+(\w+)\s*;", re.MULTILINE)
_REQUIREMENT_RE = re.compile(
    r"^\s*requirement\s+<'(?P<id>[^']+)'>\s+(?P<name>\w+)\s*\{(?P<body>.*?)^\s*\}\s*$",
    re.MULTILINE | re.DOTALL,
)
_VERIFICATION_RE = re.compile(
    r"^\s*verification\s+def\s+<'(?P<id>[^']+)'>\s+(?P<name>\w+)\s*\{(?P<body>.*?)^\s*\}\s*$",
    re.MULTILINE | re.DOTALL,
)
_SUBJECT_RE = re.compile(r"subject\s+\w+\s*:\s*(\w+)")
_OBJECTIVE_RE = re.compile(r"objective\s*\{\s*verify\s+(\w+)\s*;", re.DOTALL)
_DOC_RE = re.compile(r"doc\s*/\*(.*?)\*/", re.DOTALL)


def _read_model(text_or_path: "str | Path") -> str:
    if isinstance(text_or_path, Path):
        return text_or_path.read_text(encoding="utf-8-sig")
    if isinstance(text_or_path, str) and "\n" not in text_or_path and text_or_path.endswith(
        (".sysml",)
    ):
        candidate = Path(text_or_path)
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8-sig")
    return text_or_path


def _ordered_chain(pairs: Iterable[tuple[str, str]]) -> list[str]:
    successor = {source: target for source, target in pairs}
    predecessor = {target: source for source, target in pairs}
    if not successor:
        return []
    starts = [source for source in successor if source not in predecessor]
    if not starts:
        # Cycle fallback: preserve declaration order.
        return list(dict.fromkeys([item for pair in pairs for item in pair]))
    ordered: list[str] = []
    current = starts[0]
    seen: set[str] = set()
    while current is not None and current not in seen:
        ordered.append(current)
        seen.add(current)
        current = successor.get(current)
    for source, target in pairs:
        for name in (source, target):
            if name not in ordered:
                ordered.append(name)
    return ordered


def parse_engineering_cycle(text_or_path: "str | Path") -> dict[str, Any]:
    """Parse the engineering-cycle SysML model into a plain-Python graph."""

    text = _read_model(text_or_path)
    if not text.strip():
        raise SysMLParseError("empty SysML model")

    packages = _PACKAGE_RE.findall(text)
    part_defs = list(dict.fromkeys(_PART_DEF_RE.findall(text)))
    item_defs = list(dict.fromkeys(_ITEM_DEF_RE.findall(text)))
    attribute_defs = list(dict.fromkeys(_ATTRIBUTE_DEF_RE.findall(text)))
    part_usages = [
        {"name": name, "type": type_name} for name, type_name in _PART_USAGE_RE.findall(text)
    ]

    states: dict[str, list[str]] = {}
    transitions: list[dict[str, Any]] = []
    initial_states: dict[str, list[str]] = {}
    for match in _STATE_DEF_RE.finditer(text):
        def_name = match.group(1)
        body = match.group("body")
        state_names = list(dict.fromkeys(_STATE_RE.findall(body)))
        states[def_name] = state_names
        initial_states[def_name] = list(dict.fromkeys(_INITIAL_RE.findall(body)))
        for name, source, accept, target in _TRANSITION_RE.findall(body):
            transitions.append(
                {
                    "name": name,
                    "state_def": def_name,
                    "source": source,
                    "accept": accept,
                    "target": target,
                }
            )

    actions: dict[str, list[str]] = {}
    action_orderings: dict[str, list[tuple[str, str]]] = {}
    action_sequences: dict[str, list[str]] = {}
    for match in _ACTION_DEF_RE.finditer(text):
        def_name = match.group(1)
        body = match.group("body")
        ordered_actions = list(dict.fromkeys(_ACTION_RE.findall(body)))
        pairs = _ACTION_ORDER_RE.findall(body)
        actions[def_name] = ordered_actions
        action_orderings[def_name] = pairs
        sequence = _ordered_chain(pairs)
        for action in ordered_actions:
            if action not in sequence:
                sequence.append(action)
        action_sequences[def_name] = sequence

    requirements: dict[str, dict[str, Any]] = {}
    requirement_by_name: dict[str, str] = {}
    for match in _REQUIREMENT_RE.finditer(text):
        req_id = match.group("id")
        name = match.group("name")
        body = match.group("body")
        subject_match = _SUBJECT_RE.search(body)
        doc_match = _DOC_RE.search(body)
        requirements[req_id] = {
            "id": req_id,
            "name": name,
            "subject": subject_match.group(1) if subject_match else None,
            "doc": " ".join(doc_match.group(1).split()) if doc_match else None,
        }
        requirement_by_name[name] = req_id

    verifications: dict[str, dict[str, Any]] = {}
    links: dict[str, str] = {}
    for match in _VERIFICATION_RE.finditer(text):
        ver_id = match.group("id")
        name = match.group("name")
        body = match.group("body")
        subject_match = _SUBJECT_RE.search(body)
        objective_match = _OBJECTIVE_RE.search(body)
        verifies_name = objective_match.group(1) if objective_match else None
        requirement_id = requirement_by_name.get(verifies_name) if verifies_name else None
        if requirement_id:
            links[ver_id] = requirement_id
        verifications[ver_id] = {
            "id": ver_id,
            "name": name,
            "subject": subject_match.group(1) if subject_match else None,
            "verifies": verifies_name,
            "requirement_id": requirement_id,
        }

    model_bytes = text.encode("utf-8")
    return {
        "packages": packages,
        "part_defs": part_defs,
        "item_defs": item_defs,
        "attribute_defs": attribute_defs,
        "attribute_usages": [
            {"name": name, "type": type_name}
            for name, type_name in _ATTRIBUTE_RE.findall(text)
        ],
        "part_usages": part_usages,
        "states": states,
        "initial_states": initial_states,
        "transitions": transitions,
        "actions": actions,
        "action_orderings": action_orderings,
        "action_sequences": action_sequences,
        "requirements": requirements,
        "verifications": verifications,
        "links": links,
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }


def parse_model_file(path: "str | Path") -> dict[str, Any]:
    return parse_engineering_cycle(Path(path))


def extract_trace_graph(text_or_path: "str | Path") -> dict[str, Any]:
    """Return the requirement -> verification link graph plus both maps."""

    parsed = parse_engineering_cycle(text_or_path)
    return {
        "requirements": parsed["requirements"],
        "verifications": parsed["verifications"],
        "links": parsed["links"],
        "reverse_links": {ec: vc for vc, ec in parsed["links"].items()},
    }


def validate_trace(
    parsed: Mapping[str, Any],
    *,
    requirements: Optional[Iterable[str]] = None,
    verifications: Optional[Iterable[str]] = None,
) -> list[str]:
    """Check expected EC/VC ids, objectives and one-to-one links."""

    expected_requirements = list(requirements or [f"EC-{i:02d}" for i in range(1, 8)])
    expected_verifications = list(verifications or [f"VC-{i:02d}" for i in range(1, 8)])
    errors: list[str] = []
    links = parsed.get("links", {})
    for req_id in expected_requirements:
        if req_id not in parsed.get("requirements", {}):
            errors.append(f"missing requirement {req_id}")
    for ver_id in expected_verifications:
        if ver_id not in parsed.get("verifications", {}):
            errors.append(f"missing verification {ver_id}")
        if ver_id not in links:
            errors.append(f"verification {ver_id} has no requirement objective link")
    for req_id in expected_requirements:
        matching = [vc for vc, ec in links.items() if ec == req_id]
        if len(matching) != 1:
            errors.append(f"requirement {req_id} has {len(matching)} verification links")
    return errors


# ---------------------------------------------------------------------------
# Coverage: phase inventory + harness fixture
# ---------------------------------------------------------------------------


def default_harness_fixture() -> list[dict[str, str]]:
    """Deterministic requirement -> task -> check fixture for EC/VC 01..07."""

    fixture = []
    for index in range(1, 8):
        fixture.append(
            {
                "task_id": f"TASK-P1-{index:02d}",
                "requirement_id": f"EC-{index:02d}",
                "verification_id": f"VC-{index:02d}",
                "check_id": f"CHECK-VC-{index:02d}",
                "runner": "pytest",
                "status": "pass",
            }
        )
    return fixture


def _coverage_pct(covered: int, required: int) -> float:
    if required == 0:
        return 100.0
    return round(100.0 * covered / required, 2)


def verify_task_coverage(
    parsed: Mapping[str, Any], tasks: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """Check each task maps to a real linked EC/VC pair."""

    links = parsed.get("links", {})
    requirements = parsed.get("requirements", {})
    verifications = parsed.get("verifications", {})
    tasks = list(tasks)
    valid_tasks: list[str] = []
    errors: list[str] = []
    covered_pairs: set[tuple[str, str]] = set()
    for task in tasks:
        task_id = str(task.get("task_id", "<unknown>"))
        requirement_id = task.get("requirement_id")
        verification_id = task.get("verification_id")
        if requirement_id not in requirements:
            errors.append(f"task {task_id} references unknown requirement {requirement_id!r}")
            continue
        if verification_id not in verifications:
            errors.append(f"task {task_id} references unknown verification {verification_id!r}")
            continue
        if links.get(verification_id) != requirement_id:
            errors.append(
                f"task {task_id} verification {verification_id} does not trace to "
                f"{requirement_id}"
            )
            continue
        valid_tasks.append(task_id)
        covered_pairs.add((requirement_id, verification_id))
    return {
        "task_count": len(tasks),
        "valid_task_ids": valid_tasks,
        "covered_pairs": sorted(covered_pairs),
        "errors": errors,
        "ok": not errors,
    }


def verify_inventory_coverage(
    inventory: Mapping[str, Any],
    parsed: Mapping[str, Any],
    tasks: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Require 100% EC -> VC -> task (check) coverage for every inventory phase."""

    links = parsed.get("links", {})
    tasks = list(tasks)
    task_links: dict[str, set[str]] = {}
    for task in tasks:
        requirement_id = task.get("requirement_id")
        verification_id = task.get("verification_id")
        if requirement_id and verification_id:
            task_links.setdefault(requirement_id, set()).add(verification_id)

    phase_reports: dict[str, Any] = {}
    missing_all: list[str] = []
    total_required = 0
    total_covered = 0
    for phase in inventory.get("phases", []):
        phase_id = phase.get("id", "<unknown>")
        requirements = list(phase.get("requirements", []))
        checks = list(phase.get("checks", []))
        required_pairs = [(req, "VC-" + req.split("-", 1)[1]) for req in requirements]
        missing: list[str] = []
        covered = 0
        for requirement_id, verification_id in required_pairs:
            total_required += 1
            if verification_id not in checks:
                missing.append(f"{phase_id}:{verification_id} not in phase checks")
                continue
            if links.get(verification_id) != requirement_id:
                missing.append(
                    f"{phase_id}:{verification_id} does not link to {requirement_id}"
                )
                continue
            if verification_id not in task_links.get(requirement_id, set()):
                missing.append(f"{phase_id}:{requirement_id}->{verification_id} has no task")
                continue
            covered += 1
            total_covered += 1
        phase_reports[phase_id] = {
            "required_pairs": [f"{req}->{vc}" for req, vc in required_pairs],
            "covered": covered,
            "required": len(required_pairs),
            "coverage_pct": _coverage_pct(covered, len(required_pairs)),
            "missing": missing,
            "ok": not missing,
        }
        missing_all.extend(missing)

    return {
        "phases": phase_reports,
        "required": total_required,
        "covered": total_covered,
        "coverage_pct": _coverage_pct(total_covered, total_required),
        "missing": missing_all,
        "ok": not missing_all,
    }


def check_full_coverage(
    inventory: Mapping[str, Any],
    parsed: Mapping[str, Any],
    tasks: Optional[Iterable[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Combine model trace validation, task coverage and inventory coverage."""

    tasks = list(tasks) if tasks is not None else default_harness_fixture()
    trace_errors = validate_trace(parsed)
    task_report = verify_task_coverage(parsed, tasks)
    inventory_report = verify_inventory_coverage(inventory, parsed, tasks)
    return {
        "trace_errors": trace_errors,
        "task_coverage": task_report,
        "inventory_coverage": inventory_report,
        "coverage_pct": inventory_report["coverage_pct"],
        "ok": not trace_errors and task_report["ok"] and inventory_report["ok"],
    }


# ---------------------------------------------------------------------------
# Optional external OMG SysML v2 tool wrapper
# ---------------------------------------------------------------------------


def run_optional_sysmlv2tool(
    model_path: Optional["str | Path"] = None, *, timeout: int = 30
) -> dict[str, Any]:
    """Probe for ``sysmlv2tool`` and, if found, invoke it.

    Returns a machine-readable record.  When neither an executable nor an
    importable Python module exists the result is explicitly
    ``{"sysmlv2tool_available": False, "invoked": False}``.  The pure-Python
    parser result is always available separately.
    """

    executable = shutil.which("sysmlv2tool")
    module_spec = None
    try:
        module_spec = importlib.util.find_spec("sysmlv2tool")
    except (ImportError, ValueError):
        module_spec = None

    result: dict[str, Any] = {
        "sysmlv2tool_available": False,
        "invoked": False,
        "executable": executable,
        "python_module_available": module_spec is not None,
        "parser": "pure-python-stdlib",
        "returncode": None,
        "stdout": None,
        "stderr": None,
        "model_path": str(model_path) if model_path is not None else None,
        "notes": [],
    }
    if executable is None and module_spec is None:
        result["notes"].append(
            "sysmlv2tool is not installed on this host; no OMG tool execution was "
            "performed or fabricated."
        )
        return result

    result["sysmlv2tool_available"] = True
    command = [executable] if executable else [__import__("sys").executable, "-m", "sysmlv2tool"]
    if model_path is not None:
        command.extend(["--validate", str(model_path)])
    else:
        command.append("--version")
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        result.update(
            invoked=True,
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result["notes"].append(f"sysmlv2tool invocation failed: {exc}")
    return result


__all__ = [
    "SysMLParseError",
    "parse_engineering_cycle",
    "parse_model_file",
    "extract_trace_graph",
    "validate_trace",
    "default_harness_fixture",
    "verify_task_coverage",
    "verify_inventory_coverage",
    "check_full_coverage",
    "run_optional_sysmlv2tool",
]