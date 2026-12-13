"""Opt-in Visual Foundations contracts, portfolio catalog, and backend registry wrapper.

Pure Python (stdlib only). Preserves incumbent text/OpenAI/MCP compatibility when the
visual profile is disabled (`NCM_VISUAL_PROFILE` unset or falsy).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


VISUAL_CONTRACT_SCHEMA_VERSION = 1
VISUAL_PROFILE_ENV = "NCM_VISUAL_PROFILE"
VISUAL_CPU_PILOT_PROFILE = "visual_cpu_pilot"

ALLOWED_MEDIA_TYPES = frozenset({
    "image/png",
    "model/gltf-binary",
    "application/vnd.ncm.pbr-bundle+json",
    "application/json",
})

OUTCOME_CODES = frozenset({
    "ok",
    "unsupported_capability",
    "capacity_unavailable",
    "deadline_exceeded",
    "execution_failed",
    "verification_failed",
    "rejected_media",
    "digest_mismatch",
    "dependency_failed",
    "cancelled",
    "worker_exit",
    "restart_interrupted",
    "idempotency_conflict",
})

# Five visual capability clusters and 94 candidate role IDs retained as non-routable
# portfolio candidates until individually qualified in later waves.
PORTFOLIO_CLUSTERS: Tuple[Tuple[str, str, int], ...] = (
    ("3d_textures_materials", "TEX", 18),
    ("3d_geometry", "GEO", 20),
    ("animated_characters", "ANI", 20),
    ("2d_gaming", "SPR", 18),
    ("graphic_design", "GFX", 18),
)


def is_visual_profile_enabled(override: Optional[bool] = None) -> bool:
    """Return True only when the opt-in visual profile is explicitly enabled."""
    if override is not None:
        return bool(override)
    raw = os.environ.get(VISUAL_PROFILE_ENV, "").strip().lower()
    return raw in ("1", "true", "yes", "on", VISUAL_CPU_PILOT_PROFILE)


def build_portfolio_candidates() -> List[Dict[str, Any]]:
    """Build the 94 portfolio candidate descriptors across the 5 visual clusters."""
    candidates: List[Dict[str, Any]] = []
    for cluster, prefix, count in PORTFOLIO_CLUSTERS:
        for idx in range(1, count + 1):
            candidates.append({
                "role_id": f"{prefix}-{idx:02d}",
                "cluster": cluster,
                "status": "portfolio_candidate",
                "routable": False,
            })
    return candidates


def canonical_json_sha256(payload: Any) -> str:
    """Deterministic SHA-256 over canonical JSON (sorted keys, UTF-8, LF)."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class CapacitySpec:
    resident_vram_mb: int = 0
    peak_vram_mb: int = 0
    host_ram_mb: int = 128
    scratch_mb: int = 32
    max_concurrency: int = 1
    load_latency_ms: int = 5


@dataclass(frozen=True)
class BackendCapability:
    capability_id: str
    backend_id: str
    modality: str
    operations: Tuple[str, ...]
    input_media_types: Tuple[str, ...]
    output_media_types: Tuple[str, ...]
    version: str
    verifier_id: str
    supported_profiles: Tuple[str, ...]
    capacity: CapacitySpec = field(default_factory=CapacitySpec)
    routable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["operations"] = list(self.operations)
        d["input_media_types"] = list(self.input_media_types)
        d["output_media_types"] = list(self.output_media_types)
        d["supported_profiles"] = list(self.supported_profiles)
        return d


class VisualBackendRegistry:
    """Compatible backend registry wrapper spanning text and opt-in visual backends.

    Wraps an optional text runtime registry (duck-typed; no torch import required) so
    text discovery remains untouched while opt-in visual capabilities expose typed
    contracts, capacity declarations, and portfolio candidate metadata.
    """

    def __init__(
        self,
        *,
        text_registry: Optional[Any] = None,
        visual_profile_enabled: Optional[bool] = None,
        registry_version: str = "3.3.0-visual-foundations",
    ) -> None:
        self.text_registry = text_registry
        self.visual_profile_enabled = is_visual_profile_enabled(visual_profile_enabled)
        self.registry_version = registry_version
        self._backends: Dict[str, BackendCapability] = {}
        self._portfolio_candidates: List[Dict[str, Any]] = build_portfolio_candidates()
        self._register_defaults()

    def _register_defaults(self) -> None:
        # Compatible text runtime wrapper
        self.register(
            BackendCapability(
                capability_id="text.ncm.code",
                backend_id="ncm_text_peft_runtime",
                modality="text",
                operations=("generate", "infill", "ensemble", "orchestrate"),
                input_media_types=("application/json", "text/plain"),
                output_media_types=("application/json", "text/plain"),
                version=self.registry_version,
                verifier_id="python_sandbox_verifier_v1",
                supported_profiles=("default", VISUAL_CPU_PILOT_PROFILE),
                capacity=CapacitySpec(resident_vram_mb=0, peak_vram_mb=0, host_ram_mb=256, max_concurrency=4),
                routable=True,
            )
        )
        # CPU-first visual pilot capabilities (only routable when visual profile is enabled)
        self.register(
            BackendCapability(
                capability_id="TEX-01-procedural-pbr",
                backend_id="cpu_procedural_pbr_worker",
                modality="raster",
                operations=("generate_pbr_bundle",),
                input_media_types=("application/json",),
                output_media_types=("application/vnd.ncm.pbr-bundle+json", "image/png"),
                version="1.0.0",
                verifier_id="independent_pbr_png_verifier_v1",
                supported_profiles=(VISUAL_CPU_PILOT_PROFILE,),
                capacity=CapacitySpec(
                    resident_vram_mb=0,
                    peak_vram_mb=0,
                    host_ram_mb=64,
                    scratch_mb=16,
                    max_concurrency=1,
                    load_latency_ms=2,
                ),
                routable=True,
            )
        )
        self.register(
            BackendCapability(
                capability_id="GEO-01-pbr-glb-bind",
                backend_id="cpu_pbr_glb_binder_worker",
                modality="geometry",
                operations=("bind_pbr_to_glb",),
                input_media_types=("application/vnd.ncm.pbr-bundle+json", "application/json"),
                output_media_types=("model/gltf-binary",),
                version="1.0.0",
                verifier_id="independent_glb_structure_verifier_v1",
                supported_profiles=(VISUAL_CPU_PILOT_PROFILE,),
                capacity=CapacitySpec(
                    resident_vram_mb=0,
                    peak_vram_mb=0,
                    host_ram_mb=64,
                    scratch_mb=16,
                    max_concurrency=1,
                    load_latency_ms=2,
                ),
                routable=True,
            )
        )

    def register(self, cap: BackendCapability) -> None:
        self._backends[cap.capability_id] = cap

    def resolve(self, capability_id: str, *, profile: Optional[str] = None) -> Optional[BackendCapability]:
        cap = self._backends.get(capability_id)
        if cap is None or not cap.routable:
            return None
        active_profile = profile or (VISUAL_CPU_PILOT_PROFILE if self.visual_profile_enabled else "default")
        if active_profile not in cap.supported_profiles:
            return None
        return cap

    def list_capabilities(self, *, include_portfolio: bool = True) -> Dict[str, Any]:
        active_profile = VISUAL_CPU_PILOT_PROFILE if self.visual_profile_enabled else "default"
        routable_caps = [
            cap.to_dict()
            for cap in self._backends.values()
            if cap.routable and active_profile in cap.supported_profiles
        ]
        text_experts: List[str] = []
        if self.text_registry is not None and hasattr(self.text_registry, "experts"):
            text_experts = list(getattr(self.text_registry, "experts", {}).keys())
        result: Dict[str, Any] = {
            "schema_version": VISUAL_CONTRACT_SCHEMA_VERSION,
            "registry_version": self.registry_version,
            "visual_profile_enabled": self.visual_profile_enabled,
            "active_profile": active_profile,
            "routable_capabilities": routable_caps,
            "text_experts": text_experts,
        }
        if include_portfolio:
            result["portfolio_cluster_count"] = len(PORTFOLIO_CLUSTERS)
            result["portfolio_candidate_count"] = len(self._portfolio_candidates)
            result["portfolio_candidates"] = list(self._portfolio_candidates)
        return result
