"""Offline test suite for Extension #2: Two-Tier On-Demand Specialists."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_ext2_two_tier_eval import run_eval  # noqa: E402
from runtime.two_tier import TwoTierSpecialistCoordinator  # noqa: E402
from training.specialist_factory import canonical_lf_sha256  # noqa: E402


def _setup_workspace(ws: Path) -> tuple[Path, Path, Path]:
    base_reg = ws / "base_registry.json"
    base_reg.write_text(
        json.dumps(
            {
                "runtime_version": "3.2.0",
                "max_vram_gb": 2.5,
                "pools": {"pool_coder_15b": {"enabled": True, "backend": "hf_lora", "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "seq_len": 512}},
                "experts": {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ad1 = ws / "adapter_w1"
    ad2 = ws / "adapter_w2"
    for d, payload in ((ad1, b"WEIGHTS_ALPHA_1"), (ad2, b"WEIGHTS_BETA_2")):
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}\n', encoding="utf-8")
        (d / "adapter_model.safetensors").write_bytes(payload)
    return base_reg, ad1, ad2


def test_distinct_weight_digests_and_doc_update_invalidation(tmp_path: Path) -> None:
    base_reg, ad1, ad2 = _setup_workspace(tmp_path)
    coord = TwoTierSpecialistCoordinator(tmp_path / "state", base_reg)

    # Identical adapter_config.json with differing weights must yield distinct digests
    d1 = coord.compute_adapter_content_digest(ad1)
    d2 = coord.compute_adapter_content_digest(ad2)
    assert d1 != d2

    # Unapproved doc must never surface in retrieval
    coord.doc_store.register_doc("doc_x", "0.9.0", "Draft", "draft secret pattern", approved=False)
    assert coord.doc_store.get_active_doc("doc_x") is None
    assert coord.doc_store.retrieve("draft secret pattern") == []

    # Approved doc v1 + duplicate demand dedup + immutable proposal
    doc1 = coord.doc_store.register_doc("doc_x", "1.0.0", "Validation Spec v1", "Verify strict SHA256 hex digest length.")
    assert coord.watcher.record_event("e1", "topic_x", "doc_x", doc1["content_sha256"], success=False, quality_score=0.3)["recorded"] is True
    assert coord.watcher.record_event("e1", "topic_x", "doc_x", doc1["content_sha256"], success=False, quality_score=0.3)["duplicate"] is True
    coord.watcher.record_event("e2", "topic_x", "doc_x", doc1["content_sha256"], success=False, quality_score=0.4)
    coord.watcher.record_event("e3", "topic_x", "doc_x", doc1["content_sha256"], success=False, quality_score=0.5)

    p1 = coord.watcher.evaluate_capability_gap("topic_x", "doc_x", coord.doc_store, min_events=3)
    p2 = coord.watcher.evaluate_capability_gap("topic_x", "doc_x", coord.doc_store, min_events=3)
    assert p1 is not None and p2 is not None
    assert p1["proposal_id"] == p2["proposal_id"]
    assert p1["proposal_sha256"] == p2["proposal_sha256"]
    assert p1["doc_to_lora_enabled"] is False
    assert p2["reused"] is True

    # Promote Tier-2 adapter bound to doc1
    promo = coord.promote_specialist(
        topic_id="topic_x",
        proposal_id=p1["proposal_id"],
        adapter_id="spec_x",
        adapter_version="1.0.0",
        adapter_dir=ad1,
        doc_id="doc_x",
        bound_doc_sha256=doc1["content_sha256"],
        qa_evidence_sha256="a" * 64,
        audit_evidence_sha256="b" * 64,
        architect_approved=True,
        gates_passed=True,
    )
    assert promo["artifact_sha256"] == d1

    t2 = coord.resolve_specialist("topic_x", "strict SHA256 hex")
    assert t2["tier"] == "tier2_adapter"
    assert t2["stale_adapter_invalidated"] is False
    assert t2["artifact_sha256"] == d1

    # Update doc_x -> v2: immediate stale-adapter invalidation + fresh Tier-1 v2 hit
    doc2 = coord.doc_store.register_doc("doc_x", "2.0.0", "Validation Spec v2", "Verify strict SHA256 hex digest with trailing newline rejection.")
    inv = coord.resolve_specialist("topic_x", "trailing newline hex digest")
    assert inv["tier"] == "tier1_retrieval"
    assert inv["stale_adapter_invalidated"] is True
    assert inv["invalidation_reason"] == "doc_sha256_changed"
    assert inv["hits"][0]["version"] == "2.0.0"
    assert inv["hits"][0]["content_sha256"] == doc2["content_sha256"]


def test_promotion_boundaries_leave_zero_orphans_and_rollback_preserves_sha(tmp_path: Path, monkeypatch) -> None:
    base_reg, ad1, ad2 = _setup_workspace(tmp_path)
    base_sha = canonical_lf_sha256(base_reg)
    coord = TwoTierSpecialistCoordinator(tmp_path / "state", base_reg)
    doc1 = coord.doc_store.register_doc("doc_b", "1.0.0", "Boundary Spec", "Clamp retries cleanly.")
    for i in range(3):
        coord.watcher.record_event(f"ev_{i}", "topic_b", "doc_b", doc1["content_sha256"], success=False, quality_score=0.2)
    prop = coord.watcher.evaluate_capability_gap("topic_b", "doc_b", coord.doc_store, min_events=3)
    assert prop is not None

    # Boundary 1: Unapproved Architect & bad hex64 digests
    with pytest.raises(PermissionError):
        coord.promote_specialist(
            topic_id="topic_b",
            proposal_id=prop["proposal_id"],
            adapter_id="spec_b",
            adapter_version="1.0.0",
            adapter_dir=ad1,
            doc_id="doc_b",
            bound_doc_sha256=doc1["content_sha256"],
            qa_evidence_sha256="a" * 64,
            audit_evidence_sha256="b" * 64,
            architect_approved=False,
            gates_passed=True,
        )
    with pytest.raises(ValueError, match="qa_evidence_sha256"):
        coord.promote_specialist(
            topic_id="topic_b",
            proposal_id=prop["proposal_id"],
            adapter_id="spec_b",
            adapter_version="1.0.0",
            adapter_dir=ad1,
            doc_id="doc_b",
            bound_doc_sha256=doc1["content_sha256"],
            qa_evidence_sha256=("a" * 64) + "\n",
            audit_evidence_sha256="b" * 64,
            architect_approved=True,
            gates_passed=True,
        )

    # Boundary 2: Stale doc SHA binding
    with pytest.raises(ValueError, match="stale_doc_binding"):
        coord.promote_specialist(
            topic_id="topic_b",
            proposal_id=prop["proposal_id"],
            adapter_id="spec_b",
            adapter_version="1.0.0",
            adapter_dir=ad1,
            doc_id="doc_b",
            bound_doc_sha256="0" * 64,
            qa_evidence_sha256="a" * 64,
            audit_evidence_sha256="b" * 64,
            architect_approved=True,
            gates_passed=True,
        )

    # Boundary 3: Missing weights file
    no_weights = tmp_path / "no_weights"
    no_weights.mkdir()
    (no_weights / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        coord.promote_specialist(
            topic_id="topic_b",
            proposal_id=prop["proposal_id"],
            adapter_id="spec_b",
            adapter_version="1.0.0",
            adapter_dir=no_weights,
            doc_id="doc_b",
            bound_doc_sha256=doc1["content_sha256"],
            qa_evidence_sha256="a" * 64,
            audit_evidence_sha256="b" * 64,
            architect_approved=True,
            gates_passed=True,
        )

    # Boundary 4: Reload callback failure cleans up staged folder completely (zero orphans)
    with pytest.raises(RuntimeError, match="boom"):
        coord.promote_specialist(
            topic_id="topic_b",
            proposal_id=prop["proposal_id"],
            adapter_id="spec_b",
            adapter_version="1.0.0",
            adapter_dir=ad1,
            doc_id="doc_b",
            bound_doc_sha256=doc1["content_sha256"],
            qa_evidence_sha256="a" * 64,
            audit_evidence_sha256="b" * 64,
            architect_approved=True,
            gates_passed=True,
            reload_callback=lambda _p: (_ for _ in ()).throw(RuntimeError("boom")),
        )

    assert list((tmp_path / "state" / "versions").iterdir()) == []
    assert coord.list_promotion_history() == []
    assert coord.get_pointer_snapshot()["active_registry_sha256"] == base_sha

    def fail_after_pointer_write(conn, pointer):
        original_write_pointer(conn, pointer)
        raise OSError("fixture pointer write failure")

    original_write_pointer = coord._write_pointer
    with monkeypatch.context() as patch:
        patch.setattr(coord, "_write_pointer", fail_after_pointer_write)
        with pytest.raises(OSError, match="fixture pointer write failure"):
            coord.promote_specialist(
                topic_id="topic_b",
                proposal_id=prop["proposal_id"],
                adapter_id="spec_b",
                adapter_version="1.0.0",
                adapter_dir=ad1,
                doc_id="doc_b",
                bound_doc_sha256=doc1["content_sha256"],
                qa_evidence_sha256="a" * 64,
                audit_evidence_sha256="b" * 64,
                architect_approved=True,
                gates_passed=True,
            )

    reopened = TwoTierSpecialistCoordinator(tmp_path / "state", base_reg)
    assert reopened.get_pointer_snapshot()["pointer_generation"] == 0
    assert Path(reopened.get_pointer_snapshot()["active_registry_path"]).is_file()
    assert reopened.list_promotion_history() == []
    assert reopened.watcher.get_proposal(prop["proposal_id"])["status"] == "pending_architect_review"
    assert list((tmp_path / "state" / "versions").iterdir()) == []

    # Promote v1 then v2, then rollback to v1 and back to base
    p_v1 = coord.promote_specialist(
        topic_id="topic_b",
        proposal_id=prop["proposal_id"],
        adapter_id="spec_b",
        adapter_version="1.0.0",
        adapter_dir=ad1,
        doc_id="doc_b",
        bound_doc_sha256=doc1["content_sha256"],
        qa_evidence_sha256="a" * 64,
        audit_evidence_sha256="b" * 64,
        architect_approved=True,
        gates_passed=True,
    )
    _ = coord.promote_specialist(
        topic_id="topic_b",
        proposal_id=prop["proposal_id"],
        adapter_id="spec_b",
        adapter_version="2.0.0",
        adapter_dir=ad2,
        doc_id="doc_b",
        bound_doc_sha256=doc1["content_sha256"],
        qa_evidence_sha256="c" * 64,
        audit_evidence_sha256="d" * 64,
        architect_approved=True,
        gates_passed=True,
    )
    rb1 = coord.rollback_to_previous()
    assert rb1["active_registry_sha256"] == p_v1["staged_registry_sha256"]
    assert coord.resolve_specialist("topic_b", "clamp")["adapter_version"] == "1.0.0"

    rb0 = coord.rollback_to_previous()
    assert rb0["active_registry_sha256"] == base_sha
    assert coord.resolve_specialist("topic_b", "clamp")["tier"] == "tier1_retrieval"


def test_concurrent_readers_and_competing_promotions_never_mix_versions(tmp_path: Path) -> None:
    base_reg, ad1, ad2 = _setup_workspace(tmp_path)
    coord = TwoTierSpecialistCoordinator(tmp_path / "state", base_reg)
    doc = coord.doc_store.register_doc("doc_c", "1.0.0", "Concurrent Spec", "Concurrent safety spec.")
    for i in range(3):
        coord.watcher.record_event(f"ce_{i}", "topic_c", "doc_c", doc["content_sha256"], success=False, quality_score=0.2)
    prop = coord.watcher.evaluate_capability_gap("topic_c", "doc_c", coord.doc_store, min_events=3)
    assert prop is not None

    d1 = coord.compute_adapter_content_digest(ad1)
    d2 = coord.compute_adapter_content_digest(ad2)
    expected_pairs = {("1.0.0", d1), ("2.0.0", d2)}
    stop_evt = threading.Event()
    inconsistent: list[dict] = []

    def _reader() -> None:
        while not stop_evt.is_set():
            snap = coord.resolve_specialist("topic_c", "Concurrent safety")
            if snap["tier"] == "tier2_adapter":
                pair = (snap["adapter_version"], snap["artifact_sha256"])
                if pair not in expected_pairs:
                    inconsistent.append(snap)

    def _promoter(ver: str, ad_dir: Path) -> int:
        time.sleep(0.01)
        res = coord.promote_specialist(
            topic_id="topic_c",
            proposal_id=prop["proposal_id"],
            adapter_id="spec_c",
            adapter_version=ver,
            adapter_dir=ad_dir,
            doc_id="doc_c",
            bound_doc_sha256=doc["content_sha256"],
            qa_evidence_sha256="e" * 64,
            audit_evidence_sha256="f" * 64,
            architect_approved=True,
            gates_passed=True,
        )
        return int(res["pointer_generation"])

    with ThreadPoolExecutor(max_workers=6) as ex:
        readers = [ex.submit(_reader) for _ in range(4)]
        w1 = ex.submit(_promoter, "1.0.0", ad1)
        w2 = ex.submit(_promoter, "2.0.0", ad2)
        gens = sorted([w1.result(), w2.result()])
        stop_evt.set()
        for r in readers:
            r.result()

    assert inconsistent == []
    assert gens == [1, 2]


def test_fixture_evaluator_rejects_live_reload(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="cannot be used against a live daemon"):
        run_eval(live_url="http://127.0.0.1:1", stage_dir=stage)
    assert not stage.exists()


def test_windows_sqlite_cleanup_3_of_3_and_mock_e2e(tmp_path: Path) -> None:
    # Repeat 3 full lifecycles inside TemporaryDirectory() to guarantee zero Windows SQLite handle leaks
    for idx in range(3):
        with tempfile.TemporaryDirectory() as d:
            rep = run_eval(out_path=Path(d) / f"ext2_mock_{idx}.json", stage_dir=Path(d) / "stage")
            assert all(rep["gates"].values()), f"Iteration {idx} failed gates: {rep['gates']}"

    out_json = tmp_path / "ext2_e2e.json"
    rep_main = run_eval(out_path=out_json, stage_dir=tmp_path / "stage_e2e")
    assert out_json.is_file()
    assert all(rep_main["gates"].values())
