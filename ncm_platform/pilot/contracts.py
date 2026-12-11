"""Pure-Python typed contracts for Pilot Increment 1 (P4A).

All request and response types validate strictly with the Python standard
library so core service handlers run identically in minimal System Python
and full ``.venv`` environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Mapping, Optional

CONTRACT_VERSION = "p4a-pilot/1.0.0"

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def validate_sha256_hex(digest: Any, *, field_name: str = "sha256") -> str:
    """Validate and return a lowercase 64-character SHA-256 hex digest."""
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise ValueError(
            f"{field_name} must be a lowercase 64-char hex digest, got {digest!r}"
        )
    return digest


def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_mapping(payload: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{name} payload must be a JSON object")
    return payload


@dataclass(frozen=True)
class GateEvaluateRequest:
    """Request contract for ``POST /v1/pilot/evaluate-gate``."""

    event_path: Optional[str] = None
    event: Optional[Dict[str, Any]] = None
    phase_id: Optional[str] = None
    repo_root: Optional[str] = None
    check_inventory_alignment: bool = True

    def __post_init__(self) -> None:
        has_path = self.event_path is not None
        has_event = self.event is not None
        if has_path == has_event:
            raise ValueError(
                "GateEvaluateRequest requires exactly one of 'event_path' or 'event'"
            )
        if has_path:
            _require_non_empty_str(self.event_path, field_name="event_path")
        if has_event and not isinstance(self.event, Mapping):
            raise ValueError("'event' must be a JSON object")
        if self.phase_id is not None:
            _require_non_empty_str(self.phase_id, field_name="phase_id")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "GateEvaluateRequest":
        data = _require_mapping(payload, name="GateEvaluateRequest")
        raw_event = data.get("event")
        event_copy = dict(raw_event) if isinstance(raw_event, Mapping) else raw_event
        return cls(
            event_path=data.get("event_path"),
            event=event_copy,
            phase_id=data.get("phase_id"),
            repo_root=data.get("repo_root"),
            check_inventory_alignment=bool(data.get("check_inventory_alignment", True)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateEvaluateResponse:
    """Response contract for ``POST /v1/pilot/evaluate-gate``."""

    valid: bool
    phase_id: Optional[str]
    event_id: Optional[str]
    kind: Optional[str]
    schema_errors: List[str] = field(default_factory=list)
    path_errors: List[str] = field(default_factory=list)
    inventory_errors: List[str] = field(default_factory=list)
    error_count: int = 0
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactEntrySpec:
    """Single artifact digest expectation for ``VerifyArtifactsRequest``."""

    path: str
    expected_sha256: str
    expected_bytes: Optional[int] = None
    normalize_lf: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.path, field_name="path")
        validate_sha256_hex(self.expected_sha256, field_name="expected_sha256")
        if self.expected_bytes is not None:
            if isinstance(self.expected_bytes, bool) or not isinstance(
                self.expected_bytes, int
            ) or self.expected_bytes < 0:
                raise ValueError("expected_bytes must be a non-negative integer")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ArtifactEntrySpec":
        data = _require_mapping(payload, name="ArtifactEntrySpec")
        return cls(
            path=data.get("path", ""),
            expected_sha256=data.get("expected_sha256", ""),
            expected_bytes=data.get("expected_bytes"),
            normalize_lf=bool(data.get("normalize_lf", True)),
        )


@dataclass(frozen=True)
class VerifyArtifactsRequest:
    """Request contract for ``POST /v1/pilot/verify-artifacts``."""

    artifacts: List[ArtifactEntrySpec]
    repo_root: Optional[str] = None
    allow_missing: bool = False

    def __post_init__(self) -> None:
        if not self.artifacts:
            raise ValueError("artifacts list must not be empty")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "VerifyArtifactsRequest":
        data = _require_mapping(payload, name="VerifyArtifactsRequest")
        raw_items = data.get("artifacts")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("'artifacts' must be a non-empty list")
        specs = [ArtifactEntrySpec.from_mapping(item) for item in raw_items]
        return cls(
            artifacts=specs,
            repo_root=data.get("repo_root"),
            allow_missing=bool(data.get("allow_missing", False)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactCheckResult:
    """Per-artifact verification result."""

    path: str
    exists: bool
    sha256_actual: Optional[str]
    expected_sha256: str
    sha256_match: bool
    bytes_actual: Optional[int]
    expected_bytes: Optional[int]
    bytes_match: bool
    ok: bool
    error: Optional[str] = None


@dataclass(frozen=True)
class VerifyArtifactsResponse:
    """Response contract for ``POST /v1/pilot/verify-artifacts``."""

    all_ok: bool
    checked_count: int
    passed_count: int
    failed_count: int
    results: List[ArtifactCheckResult] = field(default_factory=list)
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceRequest:
    """Request contract for ``POST /v1/pilot/trace``."""

    repo_root: Optional[str] = None
    sysml_path: Optional[str] = None
    inventory_path: Optional[str] = None
    phase_id: Optional[str] = None
    probe_external_tool: bool = False

    def __post_init__(self) -> None:
        if self.phase_id is not None:
            _require_non_empty_str(self.phase_id, field_name="phase_id")

    @classmethod
    def from_mapping(cls, payload: Optional[Mapping[str, Any]]) -> "TraceRequest":
        if payload is None:
            return cls()
        data = _require_mapping(payload, name="TraceRequest")
        return cls(
            repo_root=data.get("repo_root"),
            sysml_path=data.get("sysml_path"),
            inventory_path=data.get("inventory_path"),
            phase_id=data.get("phase_id"),
            probe_external_tool=bool(data.get("probe_external_tool", False)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceResponse:
    """Response contract for ``POST /v1/pilot/trace``."""

    ok: bool
    coverage_pct: float
    trace_errors: List[str] = field(default_factory=list)
    task_coverage_ok: bool = False
    inventory_coverage_ok: bool = False
    missing_requirements: List[str] = field(default_factory=list)
    missing_verifications: List[str] = field(default_factory=list)
    phase_trace: Optional[Dict[str, Any]] = None
    sysmlv2tool_available: bool = False
    notes: List[str] = field(default_factory=list)
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HealthResponse:
    """Response contract for ``GET /v1/pilot/health``."""

    status: str
    service: str
    pure_python_ready: bool
    fastapi_available: bool
    default_repo_root: str
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
