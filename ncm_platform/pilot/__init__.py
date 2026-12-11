"""Pilot Increment 2 (P4B): Telemetry & Release-Gate Ledger + CLI/Data Pipeline.

Provides deterministic, stdlib-first contracts, HTTP handlers, and CLI/data
pipeline extensions for:
- ``/v1/pilot/health``
- ``/v1/pilot/evaluate-gate``
- ``/v1/pilot/verify-artifacts``
- ``/v1/pilot/trace``
- CLI & pipeline helpers (``ingest_telemetry_jsonl``, ``build_evidence_bundle``,
  ``verify_closeout_readiness``, ``cli_main``)
"""

from pilot.cli import main as cli_main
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
from pilot.pipeline import (
    RETAINED_REGISTRY_LF_SHA256,
    build_evidence_bundle,
    ingest_telemetry_jsonl,
    verify_closeout_readiness,
)
from pilot.service import (
    canonical_lf_sha256,
    create_pilot_app,
    handle_evaluate_gate,
    handle_health,
    handle_trace,
    handle_verify_artifacts,
)

__version__ = "0.2.0"

__all__ = [
    "CONTRACT_VERSION",
    "RETAINED_REGISTRY_LF_SHA256",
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
    "ingest_telemetry_jsonl",
    "build_evidence_bundle",
    "verify_closeout_readiness",
    "cli_main",
]
