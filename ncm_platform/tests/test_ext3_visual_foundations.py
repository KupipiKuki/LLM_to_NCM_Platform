"""Offline unit, containment, compatibility, and E2E tests for Option B (Visual Foundations)."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict

from runtime.server.mcp_bridge import MCP_TOOLS, get_mcp_tools, handle_tool_call
from runtime.visual import (
    PORTFOLIO_CLUSTERS,
    VisualBackendRegistry,
    VisualJobManager,
    build_editable_pbr_glb,
    build_visual_release_manifest,
    generate_procedural_pbr_maps,
    is_visual_profile_enabled,
    verify_glb_bytes,
    verify_png_bytes,
)


class _StdlibVisualClient:
    """Pure-Python REST contract adapter used when FastAPI is not installed (e.g., System Python)."""

    class _Resp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> Any:
            return self._payload

    def __init__(self, mgr: VisualJobManager) -> None:
        self.mgr = mgr

    def get(self, url: str) -> "_StdlibVisualClient._Resp":
        if url.startswith("/v1/ncm/visual/capabilities"):
            inc = "include_portfolio=false" not in url.lower()
            return self._Resp(200, self.mgr.registry.list_capabilities(include_portfolio=inc))
        if url.startswith("/v1/ncm/visual/jobs/"):
            jid = url.rsplit("/", 1)[-1]
            job = self.mgr.get_job(jid)
            return self._Resp(200, job) if job else self._Resp(404, {"detail": "not found"})
        if url.startswith("/v1/ncm/visual/artifacts/"):
            aid = url.rsplit("/", 1)[-1]
            art = self.mgr.get_artifact(aid)
            return self._Resp(200, art) if art else self._Resp(404, {"detail": "not found"})
        return self._Resp(404, {"detail": "not found"})

    def post(self, url: str, json: Dict[str, Any] | None = None) -> "_StdlibVisualClient._Resp":
        body = dict(json or {})
        if url == "/v1/ncm/visual/jobs":
            return self._Resp(
                200,
                self.mgr.submit_job(
                    capability_id=body["capability_id"],
                    inputs=body.get("inputs"),
                    depends_on=body.get("depends_on"),
                    expected_outputs=body.get("expected_outputs"),
                    constraints=body.get("constraints"),
                    deadline_s=float(body.get("deadline_s", 30.0)),
                    idempotency_key=body.get("idempotency_key"),
                    seed=body.get("seed", 42),
                    run_async=bool(body.get("run_async", False)),
                ),
            )
        if url.startswith("/v1/ncm/visual/jobs/") and url.endswith("/cancel"):
            jid = url.split("/")[-2]
            try:
                return self._Resp(200, self.mgr.cancel_job(jid))
            except KeyError:
                return self._Resp(404, {"detail": "not found"})
        return self._Resp(404, {"detail": "not found"})


def _make_visual_test_client(state_dir: Path, worker_hooks: Dict[str, Any] | None = None) -> tuple[Any, VisualJobManager]:
    reg = VisualBackendRegistry(visual_profile_enabled=True)
    mgr = VisualJobManager(state_dir, registry=reg, worker_hooks=worker_hooks)
    try:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from runtime.server.api_visual_route import create_visual_router

        app = FastAPI()
        app.include_router(create_visual_router(get_visual_manager=lambda: mgr))
        return TestClient(app), mgr
    except ImportError:
        return _StdlibVisualClient(mgr), mgr


def test_profile_off_compatibility_and_portfolio_catalog(monkeypatch) -> None:
    monkeypatch.delenv("NCM_VISUAL_PROFILE", raising=False)
    assert is_visual_profile_enabled() is False

    reg = VisualBackendRegistry(visual_profile_enabled=False)
    assert reg.resolve("text.ncm.code") is not None
    assert reg.resolve("TEX-01-procedural-pbr") is None
    assert reg.resolve("GEO-01-pbr-glb-bind") is None

    listing = reg.list_capabilities(include_portfolio=True)
    assert listing["visual_profile_enabled"] is False
    assert listing["portfolio_cluster_count"] == 5
    assert len(PORTFOLIO_CLUSTERS) == 5
    assert listing["portfolio_candidate_count"] == 94
    assert all(c["routable"] is False for c in listing["portfolio_candidates"])

    # MCP discovery unchanged when profile is off
    off_tools = get_mcp_tools(visual_profile_enabled=False)
    assert [t["name"] for t in off_tools] == [t["name"] for t in MCP_TOOLS]
    err_resp = handle_tool_call("ncm_visual_discover", {}, visual_profile_enabled=False)
    assert err_resp["isError"] is True
    assert "disabled" in err_resp["content"][0]["text"].lower()


def test_texture_to_glb_e2e_over_rest_and_mcp(tmp_path: Path) -> None:
    client, mgr = _make_visual_test_client(tmp_path / "visual_state")

    # 1. REST discovery
    disc = client.get("/v1/ncm/visual/capabilities")
    assert disc.status_code == 200
    disc_data = disc.json()
    assert disc_data["visual_profile_enabled"] is True
    routable_ids = {c["capability_id"] for c in disc_data["routable_capabilities"]}
    assert {"text.ncm.code", "TEX-01-procedural-pbr", "GEO-01-pbr-glb-bind"}.issubset(routable_ids)

    # 2. REST Step 1: Procedural PBR bundle
    r1 = client.post(
        "/v1/ncm/visual/jobs",
        json={
            "capability_id": "TEX-01-procedural-pbr",
            "inputs": {"width": 16, "height": 16, "material_preset": "brushed_steel"},
            "seed": 101,
            "idempotency_key": "pbr-e2e-101",
        },
    )
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["state"] == "succeeded"
    assert j1["outcome_code"] == "ok"
    assert j1["requested_identity"] == "TEX-01-procedural-pbr"
    assert j1["resolved_identity"] == "TEX-01-procedural-pbr"
    assert j1["executed_identity"] == "TEX-01-procedural-pbr"
    assert j1["artifact_id"]

    # 3. REST Step 2: Bind verified PBR bundle onto editable GLB via DAG dependency
    r2 = client.post(
        "/v1/ncm/visual/jobs",
        json={
            "capability_id": "GEO-01-pbr-glb-bind",
            "inputs": {"mesh_preset": "unit_cube", "material_name": "steel_cube"},
            "depends_on": [j1["job_id"]],
            "constraints": {"max_triangles": 1000},
            "seed": 101,
            "idempotency_key": "glb-e2e-101",
        },
    )
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2["state"] == "succeeded"
    assert j2["outcome_code"] == "ok"
    art2_resp = client.get(f"/v1/ncm/visual/artifacts/{j2['artifact_id']}")
    assert art2_resp.status_code == 200
    art2 = art2_resp.json()
    assert art2["media_type"] == "model/gltf-binary"
    assert art2["verification_disposition"] == "verified"

    # Independent GLB importer check on published binary
    glb_path = mgr.artifact_store.resolve_authorized_path(art2["authorized_ref"])
    glb_check = verify_glb_bytes(glb_path.read_bytes())
    assert glb_check["ok"] is True
    assert glb_check["triangle_count"] == 12
    assert glb_check["vertex_count"] == 24
    assert glb_check["embedded_image_count"] == 3

    # 4. Same typed contract over MCP bridge (with visual profile enabled)
    on_tools = get_mcp_tools(visual_profile_enabled=True)
    assert "ncm_visual_submit_job" in {t["name"] for t in on_tools}

    mcp_disc = handle_tool_call("ncm_visual_discover", {"include_portfolio": False}, visual_profile_enabled=True, http_client=client)
    assert mcp_disc["isError"] is False

    mcp_pbr = handle_tool_call(
        "ncm_visual_submit_job",
        {
            "capability_id": "TEX-01-procedural-pbr",
            "inputs": {"width": 16, "height": 16, "material_preset": "terracotta_tile"},
            "seed": 202,
            "idempotency_key": "mcp-pbr-202",
        },
        visual_profile_enabled=True,
        http_client=client,
    )
    assert mcp_pbr["isError"] is False
    mcp_j1 = json.loads(mcp_pbr["content"][0]["text"])
    assert mcp_j1["state"] == "succeeded"

    mcp_glb = handle_tool_call(
        "ncm_visual_submit_job",
        {
            "capability_id": "GEO-01-pbr-glb-bind",
            "inputs": {"mesh_preset": "unit_quad"},
            "depends_on": [mcp_j1["job_id"]],
            "seed": 202,
            "idempotency_key": "mcp-glb-202",
        },
        visual_profile_enabled=True,
        http_client=client,
    )
    assert mcp_glb["isError"] is False
    mcp_j2 = json.loads(mcp_glb["content"][0]["text"])
    assert mcp_j2["state"] == "succeeded"

    mcp_art = handle_tool_call(
        "ncm_visual_get_artifact",
        {"artifact_id": mcp_j2["artifact_id"]},
        visual_profile_enabled=True,
        http_client=client,
    )
    assert mcp_art["isError"] is False
    mcp_art_data = json.loads(mcp_art["content"][0]["text"])
    assert mcp_art_data["verification_disposition"] == "verified"


def test_negative_containment_rejected_media_digest_mismatch_and_unsupported(tmp_path: Path) -> None:
    # Unsupported portfolio candidate & unknown capability
    mgr = VisualJobManager(tmp_path / "s1")
    r_unsup = mgr.submit_job(capability_id="ANI-05")
    assert r_unsup["state"] == "rejected"
    assert r_unsup["outcome_code"] == "unsupported_capability"

    # Rejected media type
    def _bad_media_hook(ctx: Dict[str, Any], _ev: threading.Event) -> Dict[str, Any]:
        return {
            "media_type": "application/x-msdownload",
            "primary_filename": "payload.exe",
            "primary_bytes": b"MZ_NOT_ALLOWED",
        }

    mgr_media = VisualJobManager(tmp_path / "s2", worker_hooks={"TEX-01-procedural-pbr": _bad_media_hook})
    r_media = mgr_media.submit_job(capability_id="TEX-01-procedural-pbr")
    assert r_media["state"] == "failed"
    assert r_media["outcome_code"] == "rejected_media"
    assert r_media["artifact_id"] is None

    # Digest mismatch
    def _bad_digest_hook(ctx: Dict[str, Any], _ev: threading.Event) -> Dict[str, Any]:
        return {
            "media_type": "application/json",
            "primary_filename": "meta.json",
            "primary_bytes": b'{"ok":true}',
            "expected_sha256": "0" * 64,
        }

    mgr_dig = VisualJobManager(tmp_path / "s3", worker_hooks={"TEX-01-procedural-pbr": _bad_digest_hook})
    r_dig = mgr_dig.submit_job(capability_id="TEX-01-procedural-pbr")
    assert r_dig["state"] == "failed"
    assert r_dig["outcome_code"] == "digest_mismatch"
    assert r_dig["artifact_id"] is None


def test_independent_glb_verifier_rejects_external_uri_and_nan_geometry() -> None:
    out = generate_procedural_pbr_maps(seed=7, width=16, height=16)
    files = out["files"]
    assert verify_png_bytes(files["albedo"], expected_width=16, expected_height=16, check_tile_seam=True)["ok"] is True

    valid_glb = build_editable_pbr_glb(
        albedo_png=files["albedo"],
        normal_png=files["normal"],
        roughness_png=files["roughness"],
    )
    assert verify_glb_bytes(valid_glb)["ok"] is True

    # Tamper JSON chunk to inject external URI
    json_len, _ = struct.unpack("<II", valid_glb[12:20])
    gltf = json.loads(valid_glb[20 : 20 + json_len].decode("utf-8"))
    gltf["images"][0]["uri"] = "https://evil.example/albedo.png"
    bad_json = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    while len(bad_json) % 4:
        bad_json.append(0x20)
    bin_part = valid_glb[20 + json_len :]
    bad_total = 12 + 8 + len(bad_json) + len(bin_part)
    bad_uri_glb = struct.pack("<4sII", b"glTF", 2, bad_total) + struct.pack("<II", len(bad_json), 0x4E4F534A) + bytes(bad_json) + bin_part
    uri_res = verify_glb_bytes(bad_uri_glb)
    assert uri_res["ok"] is False
    assert any("uri" in e.lower() for e in uri_res["errors"])

    # Tamper BIN chunk first float32 POSITION coordinate to NaN
    bin_offset = 20 + json_len + 8
    tampered = bytearray(valid_glb)
    tampered[bin_offset : bin_offset + 4] = struct.pack("<f", float("nan"))
    nan_res = verify_glb_bytes(bytes(tampered))
    assert nan_res["ok"] is False
    assert any("non-finite" in e.lower() for e in nan_res["errors"])


def test_idempotency_replay_and_failed_dependency_blocks_descendant_only(tmp_path: Path) -> None:
    call_count = {"n": 0}
    orig_mgr = VisualJobManager(tmp_path / "idem")
    j_first = orig_mgr.submit_job(
        capability_id="TEX-01-procedural-pbr",
        inputs={"width": 16, "height": 16},
        seed=55,
        idempotency_key="idem-key-55",
    )
    j_replay = orig_mgr.submit_job(
        capability_id="TEX-01-procedural-pbr",
        inputs={"width": 16, "height": 16},
        seed=55,
        idempotency_key="idem-key-55",
    )
    assert j_first["state"] == "succeeded"
    assert j_replay["replayed"] is True
    assert j_replay["job_id"] == j_first["job_id"]
    assert j_replay["artifact_id"] == j_first["artifact_id"]

    j_conflict = orig_mgr.submit_job(
        capability_id="TEX-01-procedural-pbr",
        inputs={"width": 32, "height": 32},
        seed=55,
        idempotency_key="idem-key-55",
    )
    assert j_conflict["outcome_code"] == "idempotency_conflict"

    # Failed dependency blocks descendant while independent sibling succeeds
    def _crash_once(ctx: Dict[str, Any], _ev: threading.Event) -> Dict[str, Any]:
        call_count["n"] += 1
        if ctx["inputs"].get("force_crash"):
            raise RuntimeError("simulated worker crash")
        out = generate_procedural_pbr_maps(seed=9, width=16, height=16)
        meta = out["bundle_meta"]
        files = out["files"]
        return {
            "media_type": "application/vnd.ncm.pbr-bundle+json",
            "primary_filename": "pbr_bundle.json",
            "primary_bytes": json.dumps(meta).encode("utf-8"),
            "constituent_files": {
                k: (meta["maps"][k]["filename"], files[k], dict(meta["maps"][k]))
                for k in ("albedo", "normal", "roughness")
            },
        }

    mgr = VisualJobManager(tmp_path / "dag", worker_hooks={"TEX-01-procedural-pbr": _crash_once})
    failed_parent = mgr.submit_job(capability_id="TEX-01-procedural-pbr", inputs={"force_crash": True})
    assert failed_parent["state"] == "failed"
    assert failed_parent["outcome_code"] == "worker_exit"

    blocked_child = mgr.submit_job(
        capability_id="GEO-01-pbr-glb-bind",
        inputs={"mesh_preset": "unit_quad"},
        depends_on=[failed_parent["job_id"]],
    )
    assert blocked_child["state"] == "blocked"
    assert blocked_child["outcome_code"] == "dependency_failed"

    sibling = mgr.submit_job(capability_id="TEX-01-procedural-pbr", inputs={"force_crash": False})
    assert sibling["state"] == "succeeded"
    assert sibling["artifact_id"] is not None


def test_cancellation_keeps_reservation_until_worker_exits_and_restart_blocks_stale_publish(tmp_path: Path) -> None:
    started = threading.Event()
    release_worker = threading.Event()

    def _slow_hook(ctx: Dict[str, Any], cancel_ev: threading.Event) -> Dict[str, Any]:
        started.set()
        release_worker.wait(timeout=5.0)
        return {
            "media_type": "application/json",
            "primary_filename": "late.json",
            "primary_bytes": b'{"late":true}',
        }

    mgr = VisualJobManager(tmp_path / "cancel_state", worker_hooks={"TEX-01-procedural-pbr": _slow_hook})
    running = mgr.submit_job(capability_id="TEX-01-procedural-pbr", run_async=True)
    assert started.wait(timeout=3.0)
    assert mgr.is_reserved(running["job_id"]) is True

    # Cancel while worker is still executing -> reservation MUST remain held!
    cancelling = mgr.cancel_job(running["job_id"])
    assert cancelling["state"] == "cancelling"
    assert mgr.is_reserved(running["job_id"]) is True

    # Competing job on same max_concurrency=1 backend must see capacity_unavailable while cancelled worker still runs
    competing = mgr.submit_job(capability_id="TEX-01-procedural-pbr")
    assert competing["state"] == "rejected"
    assert competing["outcome_code"] == "capacity_unavailable"

    # Now let cancelled worker exit -> reservation releases and state becomes cancelled with no artifact
    release_worker.set()
    done = mgr.wait_for_job(running["job_id"], timeout_s=5.0)
    assert done is not None
    assert done["state"] == "cancelled"
    assert done["artifact_id"] is None
    assert mgr.is_reserved(running["job_id"]) is False

    # Restart recovery: simulate an in-flight job from prior epoch, then start new manager on same state_dir
    started2 = threading.Event()
    release2 = threading.Event()

    def _hang_for_restart(ctx: Dict[str, Any], _ev: threading.Event) -> Dict[str, Any]:
        started2.set()
        release2.wait(timeout=5.0)
        return {
            "media_type": "application/json",
            "primary_filename": "zombie.json",
            "primary_bytes": b'{"zombie":true}',
        }

    restart_dir = tmp_path / "restart_state"
    mgr_epoch1 = VisualJobManager(restart_dir, worker_hooks={"TEX-01-procedural-pbr": _hang_for_restart})
    j_inflight = mgr_epoch1.submit_job(capability_id="TEX-01-procedural-pbr", run_async=True)
    assert started2.wait(timeout=3.0)

    # Manager restarts (new epoch) while old worker is still alive
    mgr_epoch2 = VisualJobManager(restart_dir)
    reconciled = mgr_epoch2.get_job(j_inflight["job_id"])
    assert reconciled is not None
    assert reconciled["state"] == "failed"
    assert reconciled["outcome_code"] == "restart_interrupted"
    assert reconciled["artifact_id"] is None

    # Now let the stale Epoch 1 worker finish and attempt to publish -> MUST NOT overwrite or publish!
    release2.set()
    mgr_epoch1.wait_for_job(j_inflight["job_id"], timeout_s=5.0)
    after_stale = mgr_epoch2.get_job(j_inflight["job_id"])
    assert after_stale is not None
    assert after_stale["state"] == "failed"
    assert after_stale["outcome_code"] == "restart_interrupted"
    assert after_stale["artifact_id"] is None


def test_visual_source_intake_rights_lineage_and_grouped_split_guard() -> None:
    h1 = hashlib.sha256(b"raw-1").hexdigest()
    h2 = hashlib.sha256(b"norm-1").hexdigest()
    good_tex = {
        "source_id": "procedural_cpu_v1",
        "asset_id": "steel_001_albedo",
        "source_revision": "rev-1",
        "creator": "ncm-visual-cpu-pilot",
        "rights_evidence": "CC0-1.0-procedural-generated",
        "permitted_uses": ["training", "evaluation", "redistribution"],
        "raw_sha256": h1,
        "normalized_sha256": h2,
        "transformation_lineage": [{"step": "generate_pbr", "tool_version": "1.0.0"}],
        "modality_metadata": {"media_type": "image/png", "color_space": "sRGB"},
        "related_group_id": "grp_steel_001",
        "split": "train",
        "structural_verification_ok": True,
    }
    good_glb = {
        **good_tex,
        "asset_id": "steel_001_mesh",
        "modality_metadata": {"media_type": "model/gltf-binary"},
    }
    bad_rights = {**good_tex, "asset_id": "bad_rights_01", "related_group_id": "grp_bad_r", "rights_evidence": "restricted-nc"}
    bad_lineage = {**good_tex, "asset_id": "bad_lineage_01", "related_group_id": "grp_bad_l", "transformation_lineage": []}
    leaked_a = {**good_tex, "asset_id": "leak_tex", "related_group_id": "grp_leak", "split": "train"}
    leaked_b = {**good_glb, "asset_id": "leak_glb", "related_group_id": "grp_leak", "split": "eval"}

    manifest = build_visual_release_manifest(
        [good_tex, good_glb, bad_rights, bad_lineage, leaked_a, leaked_b],
        release_id="visual-pilot-rel-001",
        legacy_replay=True,
    )
    assert manifest["accepted_count"] == 2
    assert manifest["quarantined_count"] == 4
    assert manifest["leaked_group_count"] == 1
    assert manifest["leaked_groups"] == ["grp_leak"]
    assert len(manifest["manifest_sha256"]) == 64


def test_windows_sqlite_cleanup_three_iterations() -> None:
    for idx in range(3):
        with tempfile.TemporaryDirectory(prefix=f"ncm_vis_win_{idx}_") as tmpdir:
            mgr = VisualJobManager(Path(tmpdir))
            j1 = mgr.submit_job(capability_id="TEX-01-procedural-pbr", inputs={"width": 16, "height": 16}, seed=idx)
            assert j1["state"] == "succeeded"
            j2 = mgr.submit_job(capability_id="GEO-01-pbr-glb-bind", depends_on=[j1["job_id"]], seed=idx)
            assert j2["state"] == "succeeded"


def test_hardening_cancellation_race_liveness_and_constituent_quarantine(tmp_path: Path) -> None:
    # 1. Cancellation race liveness: if cancel_job flips to 'cancelling' right before terminal publish,
    # try_publish_terminal(..., state='succeeded') must refuse publication AND finalize the row to 'cancelled'.
    started = threading.Event()
    release = threading.Event()

    def _race_hook(ctx: Dict[str, Any], _ev: threading.Event) -> Dict[str, Any]:
        started.set()
        release.wait(timeout=5.0)
        return {
            "media_type": "application/json",
            "primary_filename": "race.json",
            "primary_bytes": b'{"race":true}',
        }

    mgr = VisualJobManager(tmp_path / "race_state", worker_hooks={"TEX-01-procedural-pbr": _race_hook})
    running = mgr.submit_job(capability_id="TEX-01-procedural-pbr", run_async=True)
    assert started.wait(timeout=3.0)
    mgr.cancel_job(running["job_id"])

    # Directly simulate worker attempting to publish 'succeeded' after row flipped to 'cancelling'
    with mgr._connect() as conn:
        row = conn.execute("SELECT run_token FROM visual_jobs WHERE job_id = ?", (running["job_id"],)).fetchone()
        run_token = row["run_token"]
    published = mgr.try_publish_terminal(
        job_id=running["job_id"],
        run_token=run_token,
        executed_identity="TEX-01-procedural-pbr",
        state="succeeded",
        outcome_code="ok",
        artifact_manifest={"artifact_id": "art_should_not_publish"},
    )
    assert published is False
    final_job = mgr.get_job(running["job_id"])
    assert final_job is not None
    assert final_job["state"] == "cancelled"
    assert final_job["artifact_id"] is None
    release.set()
    mgr.wait_for_job(running["job_id"], timeout_s=5.0)

    # 2. Constituent rejection must consistently move staged files to quarantine
    def _bad_constituent_hook(ctx: Dict[str, Any], _ev: threading.Event) -> Dict[str, Any]:
        return {
            "media_type": "application/vnd.ncm.pbr-bundle+json",
            "primary_filename": "pbr_bundle.json",
            "primary_bytes": b'{"maps":{}}',
            "constituent_files": {
                "albedo": ("albedo.png", b"tampered", {"media_type": "image/png", "sha256": "0" * 64}),
            },
        }

    mgr_q = VisualJobManager(tmp_path / "quarantine_state", worker_hooks={"TEX-01-procedural-pbr": _bad_constituent_hook})
    bad_job = mgr_q.submit_job(capability_id="TEX-01-procedural-pbr")
    assert bad_job["state"] == "failed"
    assert bad_job["outcome_code"] == "digest_mismatch"
    assert len(list(mgr_q.artifact_store.quarantine_dir.iterdir())) == 1
