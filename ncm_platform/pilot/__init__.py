"""Pilot Increment 1 (P4A): Telemetry & Release-Gate Ledger Service.

Provides deterministic, stdlib-first contracts and handlers for:
- ``/v1/pilot/health``
- ``/v1/pilot/evaluate-gate``
- ``/v1/pilot/verify-artifacts``
- ``/v1/pilot/trace``

Reuses ``workflow.schema_validator``, ``workflow.sysml_trace``, and
``training.specialist_factory.canonical_lf_sha256`` directly while lazily
exposing a FastAPI application factory via ``create_pilot_app()``.
"""

from pilot.contracts import (
    CONTRACT_VERSION,
    ArtifactCheckResult,
    ArtifactEntrySpec,
    GateEvaluateRequest,
    GateEvaluateResponse,
    HealthResponse,
    TraceRequest,
    TraceResponse,
    VerifyArtifactsRequest,
    VerifyArtifactsResponse,
    validate_sha256_hex,
)
from pilot.service import (
    canonical_lf_sha256,
    create_pilot_app,
    handle_evaluate_gate,
    handle_health,
    handle_trace,
    handle_verify_artifacts,
)

__version__ = "0.1.0"

__all__ = [
    "CONTRACT_VERSION",
    "__version__",
    "ArtifactCheckResult",
    "ArtifactEntrySpec",
    "GateEvaluateRequest",
    "GateEvaluateResponse",
    "HealthResponse",
    "TraceRequest",
    "TraceResponse",
    "VerifyArtifactsRequest",
    "VerifyArtifactsResponse",
    "validate_sha256_hex",
    "canonical_lf_sha256",
    "create_pilot_app",
    "handle_evaluate_gate",
    "handle_health",
    "handle_trace",
    "handle_verify_artifacts",
]
