"""Offline & Live Evaluation Harness for Extension #2: Two-Tier On-Demand Specialists."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional
import urllib.request

_BENCH_DIR = Path(__file__).resolve().parent
_NCM_ROOT = _BENCH_DIR.parent
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.two_tier import TwoTierSpecialistCoordinator  # noqa: E402
from training.specialist_factory import canonical_lf_sha256  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_post_json(url: str, payload: Mapping[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(dict(payload)).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _create_mock_workspace(stage_dir: Path) -> Dict[str, Path]:
    base_reg = stage_dir / "base_registry.json"
    base_reg.write_text(
        json.dumps(
            {
                "runtime_version": "3.2.0",
                "max_vram_gb": 2.5,
                "pools": {
                    "pool_coder_15b": {
                        "enabled": True,
                        "backend": "hf_lora",
                        "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        "seq_len": 512,
                    }
                },
                "experts": {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ad_dir = stage_dir / "mock_adapter_v1"
    ad_dir.mkdir(parents=True, exist_ok=True)
    (ad_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}\n', encoding="utf-8")
    (ad_dir / "adapter_model.safetensors").write_bytes(b"MOCK_WEIGHTS_V1")
    return {"base_registry": base_reg, "adapter_dir": ad_dir}


def run_eval(
    *,
    live_url: Optional[str] = None,
    base_registry: Optional[Path] = None,
    candidate_adapter_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
    stage_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    owns_tmp = stage_dir is None
    tmp_ctx = tempfile.TemporaryDirectory() if owns_tmp else None
    resolved_stage = Path(tmp_ctx.name) if tmp_ctx is not None else Path(stage_dir)
    resolved_stage.mkdir(parents=True, exist_ok=True)

    try:
        if live_url is None and base_registry is None:
            mock_ws = _create_mock_workspace(resolved_stage)
            eff_registry = mock_ws["base_registry"]
            eff_adapter = candidate_adapter_dir or mock_ws["adapter_dir"]
        else:
            assert base_registry is not None, "base_registry required in live mode"
            eff_registry = Path(base_registry).resolve()
            pkg_root = eff_registry.parent.parent if eff_registry.parent.name == "config" else eff_registry.parent
            if candidate_adapter_dir is not None:
                eff_adapter = Path(candidate_adapter_dir).resolve()
            else:
                raw_reg = json.loads(eff_registry.read_text(encoding="utf-8"))
                core_rel = ((raw_reg.get("experts") or {}).get("core") or {}).get("adapter_path") or "checkpoints/coder_15b_instruct/adapters/core"
                eff_adapter = (pkg_root / core_rel).resolve()

        base_sha = canonical_lf_sha256(eff_registry)
        coord = TwoTierSpecialistCoordinator(resolved_stage / "coord_state", eff_registry)

        # 1. Register approved doc v1 & verify Tier-1 retrieval
        doc_v1 = coord.doc_store.register_doc(
            "spec_auth_token",
            "1.0.0",
            "Signed Artifact Verification Spec",
            "Require strict 64-char lowercase hex SHA-256 digests and staged registry isolation.",
            approved=True,
            tags=["security", "sha256"],
        )
        t1_res = coord.resolve_specialist("topic_auth_hex", "lowercase hex sha256 digest", top_k=1)
        assert t1_res["tier"] == "tier1_retrieval"
        assert t1_res["hits"] and t1_res["hits"][0]["content_sha256"] == doc_v1["content_sha256"]

        # 2. Log demand/quality telemetry with deliberate duplicate event_id + immutable gap proposal check
        ev1 = coord.watcher.record_event("evt-01", "topic_auth_hex", "spec_auth_token", doc_v1["content_sha256"], success=False, quality_score=0.35)
        ev1_dup = coord.watcher.record_event("evt-01", "topic_auth_hex", "spec_auth_token", doc_v1["content_sha256"], success=False, quality_score=0.35)
        ev2 = coord.watcher.record_event("evt-02", "topic_auth_hex", "spec_auth_token", doc_v1["content_sha256"], success=False, quality_score=0.40)
        ev3 = coord.watcher.record_event("evt-03", "topic_auth_hex", "spec_auth_token", doc_v1["content_sha256"], success=True, quality_score=0.60)
        assert ev1["recorded"] is True and ev1_dup["duplicate"] is True
        assert coord.watcher.get_event_count("topic_auth_hex") == 3

        prop1 = coord.watcher.evaluate_capability_gap("topic_auth_hex", "spec_auth_token", coord.doc_store, min_events=3)
        prop2 = coord.watcher.evaluate_capability_gap("topic_auth_hex", "spec_auth_token", coord.doc_store, min_events=3)
        assert prop1 is not None and prop2 is not None
        assert prop1["proposal_id"] == prop2["proposal_id"]
        assert prop1["proposal_sha256"] == prop2["proposal_sha256"]
        assert prop2["reused"] is True

        # 3. Verify unapproved Architect gate & failing reload callback leave zero orphans
        unapproved_rejected = False
        try:
            coord.promote_specialist(
                topic_id="topic_auth_hex",
                proposal_id=prop1["proposal_id"],
                adapter_id="two_tier_staged_pilot",
                adapter_version="1.0.0",
                adapter_dir=eff_adapter,
                doc_id="spec_auth_token",
                bound_doc_sha256=doc_v1["content_sha256"],
                qa_evidence_sha256="a" * 64,
                audit_evidence_sha256="b" * 64,
                architect_approved=False,
                gates_passed=True,
            )
        except PermissionError:
            unapproved_rejected = True

        reload_fail_rejected = False
        try:
            coord.promote_specialist(
                topic_id="topic_auth_hex",
                proposal_id=prop1["proposal_id"],
                adapter_id="two_tier_staged_pilot",
                adapter_version="1.0.0",
                adapter_dir=eff_adapter,
                doc_id="spec_auth_token",
                bound_doc_sha256=doc_v1["content_sha256"],
                qa_evidence_sha256="a" * 64,
                audit_evidence_sha256="b" * 64,
                architect_approved=True,
                gates_passed=True,
                reload_callback=lambda _p: (_ for _ in ()).throw(RuntimeError("simulated_reload_failure")),
            )
        except RuntimeError:
            reload_fail_rejected = True
        assert len(list((resolved_stage / "coord_state" / "versions").iterdir())) == 0
        assert len(coord.list_promotion_history()) == 0

        # 4. Promote specialist (wire live POST /v1/ncm/reload if live_url set)
        def _live_reload_cb(reg_path: Path) -> Dict[str, Any]:
            assert live_url is not None
            return _http_post_json(f"{live_url.rstrip('/')}/v1/ncm/reload", {"registry_path": str(reg_path.resolve())})

        cb: Optional[Callable[[Path], Mapping[str, Any]]] = _live_reload_cb if live_url else None
        promo = coord.promote_specialist(
            topic_id="topic_auth_hex",
            proposal_id=prop1["proposal_id"],
            adapter_id="two_tier_staged_pilot",
            adapter_version="1.0.0",
            adapter_dir=eff_adapter,
            doc_id="spec_auth_token",
            bound_doc_sha256=doc_v1["content_sha256"],
            qa_evidence_sha256="a" * 64,
            audit_evidence_sha256="b" * 64,
            architect_approved=True,
            gates_passed=True,
            reload_callback=cb,
        )

        live_promo_check: Dict[str, Any] = {}
        if live_url:
            h_after = _http_get_json(f"{live_url.rstrip('/')}/health")
            g_after = _http_post_json(
                f"{live_url.rstrip('/')}/v1/ncm/generate",
                {
                    "expert": "two_tier_staged_pilot",
                    "header": 'def staged_check(x: int) -> int:\n    """Return x + 1."""\n',
                    "unit_tests": ["assert staged_check(4) == 5"],
                    "num_candidates": 2,
                    "enable_branching": False,
                },
            )
            live_promo_check = {
                "loaded_experts_count": len(h_after.get("loaded_experts", [])),
                "has_staged_expert": "two_tier_staged_pilot" in (h_after.get("loaded_experts") or []),
                "generate_ast_valid": bool(g_after.get("ast_valid")),
                "generate_tests_passed": bool(g_after.get("tests_passed")),
            }

        # 5. Concurrent reads during live doc update -> invalidation check
        read_errors: List[str] = []
        observed_tiers: set[str] = set()
        stop_evt = threading.Event()

        def _reader() -> None:
            while not stop_evt.is_set():
                r = coord.resolve_specialist("topic_auth_hex", "lowercase hex sha256 digest")
                tier = r["tier"]
                observed_tiers.add(tier)
                if tier == "tier2_adapter" and r.get("stale_adapter_invalidated"):
                    read_errors.append("mixed_stale_tier2")
                if tier == "tier1_retrieval" and not r.get("hits"):
                    read_errors.append("empty_tier1_hits")

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_reader) for _ in range(4)]
            doc_v2 = coord.doc_store.register_doc(
                "spec_auth_token",
                "2.0.0",
                "Signed Artifact Verification Spec v2",
                "Require strict 64-char lowercase hex SHA-256 digests without trailing newline and immutable backups.",
                approved=True,
                tags=["security", "sha256", "v2"],
            )
            stop_evt.set()
            for f in futs:
                f.result()

        post_doc_res = coord.resolve_specialist("topic_auth_hex", "trailing newline hex sha256")
        assert post_doc_res["tier"] == "tier1_retrieval"
        assert post_doc_res["stale_adapter_invalidated"] is True
        assert post_doc_res["invalidation_reason"] == "doc_sha256_changed"
        assert post_doc_res["hits"][0]["version"] == "2.0.0"
        assert post_doc_res["hits"][0]["content_sha256"] == doc_v2["content_sha256"]

        # 6. Atomic rollback back to base registry (and live daemon reload rollback)
        rb = coord.rollback_to_previous(reload_callback=cb)
        assert rb["active_registry_sha256"] == base_sha
        live_rollback_check: Dict[str, Any] = {}
        if live_url:
            h_rb = _http_get_json(f"{live_url.rstrip('/')}/health")
            live_rollback_check = {
                "loaded_experts_count": len(h_rb.get("loaded_experts", [])),
                "registry_sha256": h_rb.get("registry_sha256"),
                "exact_base_sha_restored": h_rb.get("registry_sha256") == base_sha,
                "staged_expert_removed": "two_tier_staged_pilot" not in (h_rb.get("loaded_experts") or []),
            }

        report = {
            "schema_version": 1,
            "mode": "live" if live_url else "mock",
            "generated_at": _utc_now(),
            "gates": {
                "tier1_initial_hit_v1": t1_res["hits"][0]["version"] == "1.0.0",
                "duplicate_demand_deduplicated": ev1["recorded"] and ev1_dup["duplicate"],
                "immutable_proposal_receipt": prop1["proposal_sha256"] == prop2["proposal_sha256"],
                "unapproved_promotion_rejected": unapproved_rejected,
                "failed_reload_zero_orphans": reload_fail_rejected,
                "concurrent_reads_consistent": not read_errors,
                "stale_adapter_invalidated_on_doc_v2": post_doc_res["stale_adapter_invalidated"]
                and post_doc_res["hits"][0]["version"] == "2.0.0",
                "rollback_exact_sha_preserved": rb["active_registry_sha256"] == base_sha,
            },
            "promotion": promo,
            "rollback": rb,
            "live_promo_check": live_promo_check,
            "live_rollback_check": live_rollback_check,
            "observed_concurrent_tiers": sorted(observed_tiers),
        }
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Extension #2: Two-Tier On-Demand Specialists.")
    parser.add_argument("--mock-mode", action="store_true", help="Run offline mock lifecycle check")
    parser.add_argument("--live-url", type=str, default=None, help="Live NCM daemon base URL for reload/rollback checks")
    parser.add_argument("--base-registry", type=str, default=None, help="Base registry path for live mode")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    live = None if args.mock_mode else args.live_url
    rep = run_eval(
        live_url=live,
        base_registry=Path(args.base_registry) if args.base_registry else None,
        out_path=Path(args.out) if args.out else None,
    )
    print(json.dumps({"gates": rep["gates"], "live_promo_check": rep["live_promo_check"], "live_rollback_check": rep["live_rollback_check"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
