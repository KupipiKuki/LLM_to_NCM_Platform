"""Opt-in Visual Foundations package (CPU-first procedural PBR -> editable GLB pilot)."""

from runtime.visual.contracts import (
    ALLOWED_MEDIA_TYPES,
    OUTCOME_CODES,
    PORTFOLIO_CLUSTERS,
    VISUAL_CONTRACT_SCHEMA_VERSION,
    VISUAL_CPU_PILOT_PROFILE,
    VISUAL_PROFILE_ENV,
    BackendCapability,
    CapacitySpec,
    VisualBackendRegistry,
    build_portfolio_candidates,
    is_visual_profile_enabled,
)
from runtime.visual.intake import build_visual_release_manifest, validate_intake_record
from runtime.visual.job_manager import ArtifactStore, VisualJobManager
from runtime.visual.pbr_glb_worker import build_editable_pbr_glb, generate_procedural_pbr_maps
from runtime.visual.verifiers import verify_glb_bytes, verify_pbr_bundle, verify_png_bytes

__all__ = [
    "ALLOWED_MEDIA_TYPES",
    "OUTCOME_CODES",
    "PORTFOLIO_CLUSTERS",
    "VISUAL_CONTRACT_SCHEMA_VERSION",
    "VISUAL_CPU_PILOT_PROFILE",
    "VISUAL_PROFILE_ENV",
    "BackendCapability",
    "CapacitySpec",
    "VisualBackendRegistry",
    "build_portfolio_candidates",
    "is_visual_profile_enabled",
    "ArtifactStore",
    "VisualJobManager",
    "generate_procedural_pbr_maps",
    "build_editable_pbr_glb",
    "verify_png_bytes",
    "verify_pbr_bundle",
    "verify_glb_bytes",
    "validate_intake_record",
    "build_visual_release_manifest",
]
