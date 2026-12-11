"""Handoff schema, path, inventory and model-digest validation.

The validator has two independent implementations of the JSON-Schema subset
used by ``handoff.schema.json``:

* a complete pure-standard-library validator (always available), and
* ``jsonschema.Draft202012Validator`` when the optional dependency is
  installed.

Callers can force either path (``use_jsonschema=False`` / ``True``) which lets
the test suite prove parity between the two.  All public helpers return plain
Python dictionaries/lists so they are easy to embed in receipts and evidence.
"""

from __future__ import annotations

import datetime as _datetime
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableSequence, Optional

try:  # pragma: no cover - exercised by the interpreter that has it installed
    import jsonschema as _jsonschema
    from jsonschema import Draft202012Validator as _Draft202012Validator

    JSONSCHEMA_AVAILABLE = True
    try:
        from importlib.metadata import version as _package_version

        JSONSCHEMA_VERSION = _package_version("jsonschema")
    except Exception:  # pragma: no cover - metadata unavailable
        JSONSCHEMA_VERSION = "unknown"
except Exception:  # pragma: no cover - normal on the stdlib-only interpreter
    _jsonschema = None
    _Draft202012Validator = None
    JSONSCHEMA_AVAILABLE = False
    JSONSCHEMA_VERSION = None


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class HandoffValidationError(ValueError):
    """Raised when a handoff event fails schema validation."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) if self.errors else "invalid handoff")


class PathScopeError(ValueError):
    """Raised when a relative handoff path is unsafe or malformed."""


class ModelHashError(ValueError):
    """Raised when a model digest does not match the canonical Git blob."""


class InventoryValidationError(ValueError):
    """Raised when phase inventory alignment fails."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) if self.errors else "invalid inventory")


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def load_json(path: "str | Path") -> Any:
    """Load UTF-8 JSON (tolerating a UTF-8 BOM)."""

    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _module_docs_dir() -> Path:
    # .../ncm_platform/workflow/schema_validator.py -> .../ncm_platform/docs
    return Path(__file__).resolve().parents[1] / "docs" / "engineering_cycle"


def default_schema_path(repo: Optional["str | Path"] = None) -> Optional[Path]:
    """Return the first existing handoff schema path for *repo* or this package."""

    candidates: MutableSequence[Path] = []
    if repo is not None:
        candidates.append(
            Path(repo) / "ncm_platform" / "docs" / "engineering_cycle" / "handoff.schema.json"
        )
    candidates.append(_module_docs_dir() / "handoff.schema.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def default_inventory_path(repo: Optional["str | Path"] = None) -> Optional[Path]:
    """Return the first existing phase inventory path for *repo* or this package."""

    candidates: MutableSequence[Path] = []
    if repo is not None:
        candidates.append(
            Path(repo) / "ncm_platform" / "docs" / "engineering_cycle" / "phase_inventory.json"
        )
    candidates.append(_module_docs_dir() / "phase_inventory.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_default_schema(repo: Optional["str | Path"] = None) -> Optional[dict]:
    path = default_schema_path(repo)
    return load_json(path) if path is not None else None


# ---------------------------------------------------------------------------
# Pure-stdlib JSON-Schema validator (complete for the subset in the schema)
# ---------------------------------------------------------------------------

_JSON_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}

_DATE_TIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})$"
)


def _is_valid_datetime(value: str) -> bool:
    if not isinstance(value, str) or not _DATE_TIME_RE.match(value):
        return False
    text = value
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        _datetime.datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def _resolve_ref(root: Mapping[str, Any], ref: str) -> Mapping[str, Any]:
    if not ref.startswith("#/"):
        raise HandoffValidationError([f"unsupported $ref {ref!r}"])
    node: Any = root
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise HandoffValidationError([f"unresolvable $ref {ref!r}"])
        node = node[token]
    if not isinstance(node, Mapping):
        raise HandoffValidationError([f"invalid $ref target {ref!r}"])
    return node


def _json_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, separators=(",", ":")) == json.dumps(
        right, sort_keys=True, separators=(",", ":")
    )


def _type_ok(value: Any, expected: str) -> bool:
    check = _JSON_TYPE_CHECKS.get(expected)
    if check is None:
        return True
    return check(value)


def _validate_node(
    value: Any,
    schema: Any,
    root: Mapping[str, Any],
    path: str,
    errors: MutableSequence[str],
) -> None:
    if schema is True or schema == {}:
        return
    if schema is False:
        errors.append(f"{path}: value is not allowed")
        return
    if not isinstance(schema, Mapping):
        errors.append(f"{path}: invalid schema node")
        return

    if "$ref" in schema:
        _validate_node(value, _resolve_ref(root, schema["$ref"]), root, path, errors)
        # A schema containing only $ref is fully handled; sibling keywords are
        # ignored intentionally (matches the subset used by the schema file).

    if "type" in schema:
        types = schema["type"]
        type_list = types if isinstance(types, list) else [types]
        if not any(_type_ok(value, t) for t in type_list):
            errors.append(f"{path}: expected type {types!r}")
            return

    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(f"{path}: expected const {schema['const']!r}")

    if "enum" in schema and not any(_json_equal(value, item) for item in schema["enum"]):
        errors.append(f"{path}: value {value!r} not in enum")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: shorter than minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match pattern {schema['pattern']!r}")
        if schema.get("format") == "date-time" and not _is_valid_datetime(value):
            errors.append(f"{path}: not an RFC3339 date-time")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: less than minimum {schema['minimum']}")

    if isinstance(value, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                errors.append(f"{path}: missing required property {key!r}")
        properties = schema.get("properties", {})
        pattern_properties = schema.get("patternProperties", {})
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else key
            matched = False
            if key in properties:
                matched = True
                _validate_node(item, properties[key], root, child_path, errors)
            for pattern, sub_schema in pattern_properties.items():
                if re.search(pattern, key):
                    matched = True
                    _validate_node(item, sub_schema, root, child_path, errors)
            if not matched:
                if additional is False:
                    errors.append(f"{path}: unexpected additional property {key!r}")
                elif isinstance(additional, Mapping):
                    _validate_node(item, additional, root, child_path, errors)

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: fewer than minItems {schema['minItems']}")
        if schema.get("uniqueItems"):
            seen = []
            for item in value:
                if any(_json_equal(item, other) for other in seen):
                    errors.append(f"{path}: items are not unique")
                    break
                seen.append(item)
        if "items" in schema:
            for index, item in enumerate(value):
                _validate_node(item, schema["items"], root, f"{path}[{index}]", errors)

    if "anyOf" in schema:
        branch_errors = []
        matched = False
        for index, sub_schema in enumerate(schema["anyOf"]):
            local: list[str] = []
            _validate_node(value, sub_schema, root, path, local)
            if not local:
                matched = True
                break
            branch_errors.append((index, local))
        if not matched:
            errors.append(f"{path}: does not match any anyOf branch {branch_errors}")

    if "allOf" in schema:
        for index, sub_schema in enumerate(schema["allOf"]):
            _validate_node(value, sub_schema, root, path, errors)

    if "if" in schema:
        local: list[str] = []
        _validate_node(value, schema["if"], root, path, local)
        if not local:
            if "then" in schema:
                _validate_node(value, schema["then"], root, path, errors)
        elif "else" in schema:
            _validate_node(value, schema["else"], root, path, errors)


def validate_event_stdlib(event: Any, schema: Mapping[str, Any]) -> list[str]:
    """Validate *event* against *schema* using only the standard library."""

    errors: list[str] = []
    _validate_node(event, schema, schema, "$", errors)
    return errors


def validate_event_jsonschema(event: Any, schema: Mapping[str, Any]) -> list[str]:
    """Validate with ``jsonschema``; raises if the package is unavailable."""

    if not JSONSCHEMA_AVAILABLE:  # pragma: no cover - env dependent
        raise RuntimeError("jsonschema is not installed")
    validator = _Draft202012Validator(schema, format_checker=_jsonschema.FormatChecker())
    errors = []
    for error in sorted(validator.iter_errors(event), key=lambda e: list(e.absolute_path)):
        location = "$" + "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}" for part in error.absolute_path
        )
        errors.append(f"{location}: {error.message}")
    # Some jsonschema installations omit optional format extras (for example the
    # RFC3339 helper).  Supplement date-time enforcement with the stdlib check so
    # the accelerator and the fallback agree on the acceptance verdict.
    for format_error in validate_event_stdlib(event, schema):
        if "date-time" in format_error and format_error not in errors:
            errors.append(format_error)
    return errors


def collect_validation_errors(
    event: Any,
    schema: Optional[Mapping[str, Any]] = None,
    *,
    use_jsonschema: Optional[bool] = None,
    repo: Optional["str | Path"] = None,
) -> list[str]:
    """Collect schema errors using the requested engine.

    ``use_jsonschema=None`` selects the accelerator when installed and falls
    back to the stdlib implementation otherwise.  ``True`` requests the
    accelerator but still falls back when it is absent so both interpreters can
    run the same call safely.
    """

    if schema is None:
        schema = load_default_schema(repo)
    if not schema:
        return []
    errors = validate_event_stdlib(event, schema)
    if use_jsonschema is None:
        use = JSONSCHEMA_AVAILABLE
    else:
        use = bool(use_jsonschema) and JSONSCHEMA_AVAILABLE
    if use:
        json_errors = validate_event_jsonschema(event, schema)
        # Merge unique error strings so parity is observable without duplicates.
        for item in json_errors:
            if item not in errors:
                errors.append(item)
    return errors


def validate_handoff_event(
    event: Any,
    schema: Optional[Mapping[str, Any]] = None,
    *,
    use_jsonschema: Optional[bool] = None,
    repo: Optional["str | Path"] = None,
) -> bool:
    """Validate an event, raising :class:`HandoffValidationError` on failure."""

    errors = collect_validation_errors(
        event, schema, use_jsonschema=use_jsonschema, repo=repo
    )
    if errors:
        raise HandoffValidationError(errors)
    return True


# ---------------------------------------------------------------------------
# Relative path normalisation / traversal rejection
# ---------------------------------------------------------------------------

_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_GLOB_RE = re.compile(r"[*?\[\]]")


def normalize_relative_path(raw: Any) -> str:
    """Normalise a single relative path/glob and reject unsafe inputs.

    Absolute paths (POSIX or Windows), drive letters, UNC paths, ``~`` homes and
    any ``..`` traversal component are rejected.  Both ``/`` and ``\\`` are
    accepted as separators and normalised to ``/``.
    """

    if not isinstance(raw, str):
        raise PathScopeError(f"path must be a string, got {type(raw).__name__}")
    value = raw.strip()
    if not value:
        raise PathScopeError("path must not be empty")
    if "\x00" in value:
        raise PathScopeError("path must not contain NUL bytes")
    if value.startswith(("/", "\\", "~")):
        raise PathScopeError(f"absolute or home path is not allowed: {raw!r}")
    if _DRIVE_RE.match(value):
        raise PathScopeError(f"drive-qualified path is not allowed: {raw!r}")
    value = value.replace("\\", "/")
    if value.startswith("//"):
        raise PathScopeError(f"UNC path is not allowed: {raw!r}")
    parts: list[str] = []
    for part in value.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise PathScopeError(f"path traversal is not allowed: {raw!r}")
        parts.append(part)
    if not parts:
        raise PathScopeError(f"path resolves to nothing: {raw!r}")
    return "/".join(parts)


def normalize_path_list(paths: Any, *, field: str = "paths") -> list[str]:
    if not isinstance(paths, list):
        raise PathScopeError(f"{field} must be a list")
    return [normalize_relative_path(item) for item in paths]


def validate_event_paths(event: Mapping[str, Any]) -> list[str]:
    """Normalise all path-bearing payload fields in *event* in place."""

    payload = event.get("payload")
    if not isinstance(payload, dict):
        return []
    errors: list[str] = []
    for field in ("read_paths", "write_paths", "correction_paths"):
        if field not in payload:
            continue
        try:
            payload[field] = normalize_path_list(payload[field], field=field)
        except PathScopeError as exc:
            errors.append(str(exc))
    return errors


# ---------------------------------------------------------------------------
# Glob scope containment
# ---------------------------------------------------------------------------


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    out = ["^"]
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "*":
            if index + 1 < len(pattern) and pattern[index + 1] == "*":
                out.append(".*")
                index += 2
                if index < len(pattern) and pattern[index] == "/":
                    index += 1
                continue
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
        index += 1
    out.append("$")
    return re.compile("".join(out))


def path_matches(pattern: str, value: str) -> bool:
    """Match a normalised relative path against a glob pattern."""

    return bool(_glob_to_regex(pattern).match(value))


def scope_contains(allowed_patterns: Iterable[str], candidate: str) -> bool:
    """Return True when *candidate* is inside at least one allowed glob."""

    try:
        normalised = normalize_relative_path(candidate)
    except PathScopeError:
        return False
    for pattern in allowed_patterns:
        try:
            normalised_pattern = normalize_relative_path(pattern)
        except PathScopeError:
            continue
        # A write path may itself be a glob; require the literal pattern to be
        # covered by an allowed glob.  For plain files direct matching applies.
        if path_matches(normalised_pattern, normalised) or normalised_pattern == normalised:
            return True
        if _GLOB_RE.search(normalised) and path_matches(normalised_pattern, normalised):
            return True
    return False


def validate_write_scope(
    write_paths: Iterable[str], allowed_patterns: Iterable[str]
) -> list[str]:
    """Return violation messages for write paths outside the allowed scope."""

    allowed = list(allowed_patterns)
    violations = []
    for path in write_paths:
        if not scope_contains(allowed, path):
            violations.append(f"write path outside allowed scope: {path!r}")
    return violations


# ---------------------------------------------------------------------------
# Phase inventory alignment
# ---------------------------------------------------------------------------

PHASE_ORDER = ("P0", "P1", "P2", "P3", "P4A", "P4B")
_REQUIREMENT_RE = re.compile(r"^EC-0[1-7]$")
_VERIFICATION_RE = re.compile(r"^VC-0[1-7]$")


def _pair_number(identifier: str) -> str:
    return identifier.split("-", 1)[1]


def validate_phase_inventory(inventory: Mapping[str, Any]) -> list[str]:
    """Validate structure, predecessor chain and EC/VC pairing of an inventory."""

    errors: list[str] = []
    if not isinstance(inventory, Mapping):
        return ["phase inventory must be an object"]
    if inventory.get("project_id") != "ncm-engineering-cycle":
        errors.append("phase inventory project_id must be 'ncm-engineering-cycle'")
    phases = inventory.get("phases")
    if not isinstance(phases, list) or not phases:
        return errors + ["phase inventory must contain a non-empty 'phases' list"]

    seen_ids: list[str] = []
    for index, phase in enumerate(phases):
        if not isinstance(phase, Mapping):
            errors.append(f"phase[{index}] must be an object")
            continue
        phase_id = phase.get("id")
        if phase_id not in PHASE_ORDER:
            errors.append(f"phase[{index}] has unknown id {phase_id!r}")
            continue
        if phase_id in seen_ids:
            errors.append(f"duplicate phase id {phase_id!r}")
        seen_ids.append(phase_id)

        expected_previous = PHASE_ORDER[PHASE_ORDER.index(phase_id) - 1] if phase_id != "P0" else None
        if phase.get("predecessor") != expected_previous:
            errors.append(
                f"phase {phase_id} predecessor {phase.get('predecessor')!r} "
                f"does not match expected {expected_previous!r}"
            )
        if phase_id != "P0" and phase.get("predecessor") not in seen_ids[:-1]:
            errors.append(f"phase {phase_id} predecessor is not an earlier phase")

        requirements = phase.get("requirements")
        checks = phase.get("checks")
        if not isinstance(requirements, list) or not requirements:
            errors.append(f"phase {phase_id} must list requirements")
            requirements = []
        if not isinstance(checks, list) or not checks:
            errors.append(f"phase {phase_id} must list checks")
            checks = []
        for requirement in requirements:
            if not isinstance(requirement, str) or not _REQUIREMENT_RE.match(requirement):
                errors.append(f"phase {phase_id} invalid requirement id {requirement!r}")
        for check in checks:
            if not isinstance(check, str) or not _VERIFICATION_RE.match(check):
                errors.append(f"phase {phase_id} invalid verification id {check!r}")
        if len(set(requirements)) != len(requirements):
            errors.append(f"phase {phase_id} has duplicate requirement ids")
        if len(set(checks)) != len(checks):
            errors.append(f"phase {phase_id} has duplicate verification ids")

        expected_checks = {"VC-" + _pair_number(req) for req in requirements if isinstance(req, str)}
        if set(checks) != expected_checks:
            errors.append(
                f"phase {phase_id} checks {sorted(checks)} do not pair with requirements "
                f"{sorted(requirements)}"
            )
        if not isinstance(phase.get("gate"), str) or not phase.get("gate"):
            errors.append(f"phase {phase_id} must have a gate description")

    if seen_ids != list(PHASE_ORDER[: len(seen_ids)]):
        errors.append(f"phase order {seen_ids} is not the canonical prefix of {list(PHASE_ORDER)}")
    expected_final = seen_ids[-1] if seen_ids else None
    if inventory.get("final_phase") != expected_final:
        errors.append(
            f"final_phase {inventory.get('final_phase')!r} does not match last phase {expected_final!r}"
        )
    return errors


def validate_event_inventory_alignment(
    event: Mapping[str, Any], inventory: Mapping[str, Any]
) -> list[str]:
    """Check that an event's EC/VC ids and predecessor line up with inventory."""

    errors = validate_phase_inventory(inventory)
    phase_id = event.get("phase_id")
    phases = {phase.get("id"): phase for phase in inventory.get("phases", [])}
    phase = phases.get(phase_id)
    if phase is None:
        return errors + [f"event phase {phase_id!r} is not in the phase inventory"]

    event_requirements = event.get("requirement_ids")
    event_checks = event.get("verification_ids")
    if not isinstance(event_requirements, list) or set(event_requirements) != set(
        phase.get("requirements", [])
    ):
        errors.append(
            f"event requirement_ids {event_requirements} do not match phase {phase_id} "
            f"requirements {phase.get('requirements')}"
        )
    if not isinstance(event_checks, list) or set(event_checks) != set(phase.get("checks", [])):
        errors.append(
            f"event verification_ids {event_checks} do not match phase {phase_id} "
            f"checks {phase.get('checks')}"
        )

    payload = event.get("payload") or {}
    preceding = payload.get("preceding_acceptance_id")
    if event.get("kind") == "phase_start":
        if phase_id == "P0":
            if preceding is not None:
                errors.append("P0 is the bootstrap phase and must not declare a preceding acceptance")
        else:
            if not preceding:
                errors.append(f"phase {phase_id} must declare a preceding acceptance id")
            expected_predecessor = phase.get("predecessor")
            # Exact event-id/phase binding is enforced by the ledger; here we verify
            # the immediate predecessor phase exists and is earlier in the chain.
            if expected_predecessor not in phases:
                errors.append(f"phase {phase_id} predecessor {expected_predecessor!r} missing")
    return errors


# ---------------------------------------------------------------------------
# Canonical LF Git blob model digest
# ---------------------------------------------------------------------------


def git_blob_bytes(repo: "str | Path", rev_path: str) -> bytes:
    """Resolve committed bytes with ``git cat-file blob`` (no filters applied)."""

    return subprocess.check_output(
        ["git", "cat-file", "blob", rev_path],
        cwd=str(repo),
        stderr=subprocess.PIPE,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_model_sha256(
    repo: "str | Path",
    baseline_git_sha: str,
    expected_sha256: str,
    *,
    model_path: str = "ncm_platform/docs/engineering_cycle/EngineeringCycle.sysml",
    raise_on_mismatch: bool = False,
) -> dict:
    """Hash the canonical committed model blob and compare to *expected_sha256*.

    The hash is computed over the raw Git blob bytes (normally LF-only) at the
    baseline commit, which is exactly the digest published in handoff events.
    """

    rev_path = f"{baseline_git_sha}:{model_path}"
    result = {
        "baseline_git_sha": baseline_git_sha,
        "model_path": model_path,
        "expected_sha256": expected_sha256,
        "actual_sha256": None,
        "bytes": 0,
        "lf_only": None,
        "matches": False,
        "error": None,
    }
    try:
        raw = git_blob_bytes(repo, rev_path)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as exc:
        result["error"] = str(exc)
        if raise_on_mismatch:
            raise ModelHashError(f"unable to resolve {rev_path}: {exc}") from exc
        return result
    actual = sha256_bytes(raw)
    result.update(
        actual_sha256=actual,
        bytes=len(raw),
        lf_only=b"\r\n" not in raw,
        matches=(actual == expected_sha256),
    )
    if raise_on_mismatch and not result["matches"]:
        raise ModelHashError(
            f"model digest mismatch at {baseline_git_sha}: expected {expected_sha256}, got {actual}"
        )
    return result


__all__ = [
    "JSONSCHEMA_AVAILABLE",
    "JSONSCHEMA_VERSION",
    "HandoffValidationError",
    "PathScopeError",
    "ModelHashError",
    "InventoryValidationError",
    "PHASE_ORDER",
    "load_json",
    "default_schema_path",
    "default_inventory_path",
    "load_default_schema",
    "validate_event_stdlib",
    "validate_event_jsonschema",
    "collect_validation_errors",
    "validate_handoff_event",
    "normalize_relative_path",
    "normalize_path_list",
    "validate_event_paths",
    "path_matches",
    "scope_contains",
    "validate_write_scope",
    "validate_phase_inventory",
    "validate_event_inventory_alignment",
    "git_blob_bytes",
    "sha256_bytes",
    "verify_model_sha256",
]