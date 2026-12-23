"""Versioned I/O contracts shared by skill intake, corpus admission and prompting."""

from collections.abc import Mapping
import hashlib
import json


VERSION = "ncm-io/1"
EDGE_CASES = ("missing", "empty", "none", "nan")
POLICIES = {"accept", "reject", "normalize", "not_applicable"}


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def validate_io_contract(contract, *, require_verified=False):
    """Check explicit applicability and coverage. Verifier evidence is reviewed upstream."""
    contract = _mapping(contract, "io_contract")
    if contract.get("standard") != VERSION:
        raise ValueError(f"io_contract.standard must be {VERSION}")
    _text(contract.get("interface"), "interface")
    environment = _mapping(contract.get("environment"), "environment")
    _text(environment.get("runtime"), "environment.runtime")
    dependencies = _mapping(environment.get("dependencies"), "environment.dependencies")
    for package, version in dependencies.items():
        _text(package, "dependency name")
        _text(version, f"version of {package}")
    _text(contract.get("errors"), "errors")
    required = {("interface", "normal")}
    declared = {"interface": {"normal"}}
    for direction in ("inputs", "outputs"):
        ports = contract.get(direction)
        if not isinstance(ports, list) or not ports:
            raise ValueError(f"{direction} must name at least one port (use a no-value port where applicable)")
        for port in ports:
            port = _mapping(port, direction)
            name = _text(port.get("name"), f"{direction}.name")
            target = f"{direction}.{name}"
            if target in declared:
                raise ValueError(f"duplicate port {target}")
            for field in ("type", "shape", "units"):
                _text(port.get(field), f"{target}.{field}")
            handling = _mapping(port.get("handling"), f"{target}.handling")
            if set(handling) != set(EDGE_CASES):
                raise ValueError(f"{target}.handling must specify missing, empty, none and nan")
            declared[target] = {"type", "shape", "units"}
            required.add((target, "type"))
            if port["shape"] != "not_applicable":
                required.add((target, "shape"))
            if port["units"] not in {"unitless", "not_applicable"}:
                required.add((target, "units"))
            for case in EDGE_CASES:
                rule = _mapping(handling[case], f"{target}.{case}")
                policy = _text(rule.get("policy"), f"{target}.{case}.policy")
                if policy not in POLICIES:
                    raise ValueError(f"{target}.{case} has an unsupported policy")
                _text(rule.get("behavior"), f"{target}.{case}.behavior")
                if policy != "not_applicable":
                    declared[target].add(case)
                    required.add((target, case))
    verification = _mapping(contract.get("verification"), "verification")
    status = verification.get("status")
    if status not in ("planned", "passed"):
        raise ValueError("verification.status must be planned or passed")
    if require_verified and status != "passed":
        raise ValueError("new training inputs require a passed I/O verification record")
    _text(verification.get("verifier"), "verification.verifier")
    _text(verification.get("evidence"), "verification.evidence")
    checks = verification.get("checks")
    if not isinstance(checks, list):
        raise ValueError("verification.checks must be a list")
    covered = set()
    for check in checks:
        check = _mapping(check, "verification check")
        target = _text(check.get("target"), "check.target")
        scenario = _text(check.get("scenario"), "check.scenario")
        if scenario not in declared.get(target, ()):
            raise ValueError(f"check names an unknown or inapplicable case: {target}.{scenario}")
        _text(check.get("test"), "check.test")
        covered.add((target, scenario))
    if required - covered:
        missing = ", ".join(f"{target}.{case}" for target, case in sorted(required - covered))
        raise ValueError(f"missing I/O verification coverage: {missing}")
    return contract


def io_contract_digest(contract):
    raw = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_training_io(record, *, require_verified=True):
    contract = validate_io_contract(record.get("io_contract"), require_verified=require_verified)
    excerpt = _text(contract.get("prompt_contract"), "prompt_contract")
    if excerpt not in record.get("header", ""):
        raise ValueError("the model-visible header must include prompt_contract verbatim")
    return contract


def format_io_contract(contract):
    """Render task obligations without asserting verifier results or including test inputs."""
    validate_io_contract(contract)
    lines = []
    for direction in ("inputs", "outputs"):
        for port in contract[direction]:
            details = [f"{port['name']} has type {port['type']}, shape {port['shape']}, and units {port['units']}."]
            details.extend(
                f"{case} {port['handling'][case]['policy']} ({port['handling'][case]['behavior']})"
                for case in EDGE_CASES if port["handling"][case]["policy"] != "not_applicable"
            )
            lines.append(f"{direction.capitalize()} " + ". ".join(detail.rstrip(".") for detail in details) + ".")
    lines.append(f"Errors or status. {contract['errors']}")
    return "\n".join(lines)
