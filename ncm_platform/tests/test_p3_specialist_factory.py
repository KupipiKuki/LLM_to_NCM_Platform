"""Offline unit & integration tests for Phase P3 specialist factory, replay, and OPEN-P2-AUTO-ROUTER."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_NCM_ROOT = _TESTS_DIR.parent
_BENCH_DIR = _NCM_ROOT / "benchmarks"
for _p in (str(_NCM_ROOT), str(_BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.run_p3_specialist_qualification import (  # noqa: E402
    build_project_sme_request,
    build_repo_sme_training_records,
    build_sme_retrieval_kb,
    grade_sme_case,
    run_mock_qualification,
    summarize_sme_stage,
)
from runtime.engine.loader import NCMModelRegistry  # noqa: E402
from runtime.engine.mixture_orchestrator import MixtureOfSpecialistsOrchestrator  # noqa: E402
from runtime.engine.verifiers import verify_task_planner_candidate  # noqa: E402
from runtime.telemetry.knowledge_db import NCMKnowledgeDB  # noqa: E402
from training import run_continual_replay as replay_mod  # noqa: E402
from training.specialist_factory import (  # noqa: E402
    PINNED_HARVESTER_COMMIT,
    AdapterRegistryManager,
    RetrievalBackedSMEHelper,
    canonical_lf_sha256,
    promote_and_freeze_corpus,
    validate_specialist_request,
    verify_harvester_release,
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_synthetic_harvester_release(root: Path, *, tamper: bool = False, blocked: bool = False) -> Path:
    rel = root / "R-SYNTH"
    (rel / "corpus" / "python").mkdir(parents=True, exist_ok=True)
    (rel / "evidence").mkdir(parents=True, exist_ok=True)
    (rel / "metadata").mkdir(parents=True, exist_ok=True)

    train_rec = {
        "domain": "python",
        "header": "def synth_add(x, y):\n    \"\"\"Add ints.\"\"\"",
        "full_code": "def synth_add(x, y):\n    \"\"\"Add ints.\"\"\"\n    return x + y",
        "unit_tests": [],
        "source_dataset": "synth/approved_python",
    }
    (rel / "corpus" / "python" / "train.jsonl").write_text(json.dumps(train_rec) + "\n", encoding="utf-8")
    (rel / "MANIFEST.json").write_text(
        json.dumps(
            {
                "generation_id": "R-SYNTH",
                "status": "PROMOTION_APPROVED",
                "code": {"release_revision": "abc123", "repo_head_at_approval": "def456"},
                "corpus": {"categories": {"python": {"rows": 1, "views": {"train": {"rows": 1}}}}},
            }
        ),
        encoding="utf-8",
    )
    (rel / "evidence" / "export_gate_report.json").write_text(
        json.dumps(
            {
                "categories": {
                    "python": {
                        "view_failures": [],
                        "contributors": [
                            {
                                "dataset_id": "synth/approved_python",
                                "verdict": "BLOCKED" if blocked else "ALLOWED",
                                "reason": "TEST",
                                "state_license": "mit",
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (rel / "metadata" / "config_effective.yaml").write_text("freshness_strategy: passthrough\n", encoding="utf-8")

    files_to_sum = [
        "corpus/python/train.jsonl",
        "MANIFEST.json",
        "evidence/export_gate_report.json",
        "metadata/config_effective.yaml",
    ]
    sums = []
    for rp in files_to_sum:
        digest = _sha_bytes((rel / rp).read_bytes())
        if tamper and rp == "MANIFEST.json":
            digest = "0" * 64
        sums.append(f"{digest}  {rp}")
    (rel / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return rel


def test_validate_specialist_request_valid_and_rejections() -> None:
    req = build_project_sme_request()
    assert validate_specialist_request(req)["valid"] is True

    bad_blind = build_project_sme_request()
    bad_blind["promotion_criteria"]["min_blind_cases"] = 12
    res_blind = validate_specialist_request(bad_blind)
    assert res_blind["valid"] is False
    assert any("min_blind_cases" in e for e in res_blind["errors"])

    bad_trigger = build_project_sme_request()
    bad_trigger["failure_families"] = ["only_one"]
    bad_trigger["critical_acceptance_need"] = False
    res_trig = validate_specialist_request(bad_trigger)
    assert res_trig["valid"] is False
    assert any("failure_families" in e for e in res_trig["errors"])


def test_verify_harvester_release_valid_tamper_and_blocked(tmp_path: Path) -> None:
    ok_rel = _build_synthetic_harvester_release(tmp_path / "ok")
    res = verify_harvester_release(ok_rel, category="python")
    assert res["sha256sums_verified"] == 4
    assert res["sha256sums_mismatches"] == 0
    assert res["contributors_allowed"] == 1
    assert res["contributors_blocked"] == 0
    assert res["passthrough_freshness_caveat"] is True
    assert res["pinned_harvester_commit"] == PINNED_HARVESTER_COMMIT

    tampered = _build_synthetic_harvester_release(tmp_path / "tamper", tamper=True)
    with pytest.raises(ValueError, match="SHA256SUMS"):
        verify_harvester_release(tampered, category="python")

    blocked = _build_synthetic_harvester_release(tmp_path / "blocked", blocked=True)
    with pytest.raises(ValueError, match="Export gate check failed"):
        verify_harvester_release(blocked, category="python")


def test_promote_and_freeze_corpus_quarantine_leakage_and_lineage(tmp_path: Path) -> None:
    blind_path = _BENCH_DIR / "eval_p3_sme_blind_36.jsonl"
    first_blind = json.loads(blind_path.read_text(encoding="utf-8").splitlines()[0])

    harv = tmp_path / "harv.jsonl"
    harv_rows = [
        {"domain": "python", "header": "def ok_h(x):", "full_code": "def ok_h(x):\n    return x + 1", "source_dataset": "approved/src"},
        {"domain": "python", "header": "def bad_syn(x):", "full_code": "def bad_syn(x):\n    return (", "source_dataset": "approved/src"},
        {"domain": "python", "header": "def bad_src(x):", "full_code": "def bad_src(x):\n    return x", "source_dataset": "unapproved/src"},
        {"domain": "python", "header": first_blind["header"], "full_code": first_blind["header"] + "\n    assert True", "source_dataset": "approved/src"},
    ]
    harv.write_text("\n".join(json.dumps(r) for r in harv_rows) + "\n", encoding="utf-8")

    # Also pass duplicate sibling records sharing a lineage_group to ensure group split invariance.
    repo_recs = build_repo_sme_training_records()
    out_dir = tmp_path / "frozen"
    manifest = promote_and_freeze_corpus(
        legacy_replay=True,
        harvester_jsonl=harv,
        repo_sme_records=repo_recs,
        held_out_paths=[blind_path],
        out_dir=out_dir,
        allowed_harvester_sources={"approved/src"},
        max_harvester_rows=10,
        seed=42,
    )
    assert manifest["held_out_leakage_after_freeze"] == 0
    assert manifest["train_dev_overlap"] == 0
    assert manifest["eos_and_mask_alignment_verified"] is True
    assert manifest["stats"]["leakage_dropped"] >= 1
    assert manifest["stats"]["quarantined_syntax"] >= 1
    assert manifest["stats"]["quarantined_provenance"] >= 1
    assert Path(manifest["files"]["train"]["path"]).is_file()
    assert Path(manifest["files"]["quarantine"]["path"]).is_file()


def test_adapter_lifecycle_atomic_staging_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_reg = _NCM_ROOT / "config" / "registry_v32_15b_27experts.json"
    base_sha_before = canonical_lf_sha256(base_reg)

    adapter_dir = tmp_path / "sme_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    staged_reg = tmp_path / "staged_registry.json"
    man_path = tmp_path / "candidate_manifest.json"
    man = AdapterRegistryManager.stage_candidate_registry(
        base_reg, staged_reg,
        adapter_id="project_sme_qa",
        adapter_version="1.0.0",
        adapter_dir=adapter_dir,
        manifest_path=man_path,
    )
    assert man["state"] == "candidate"
    assert man["previous_registry_sha256"] == base_sha_before
    # Base immutable registry untouched
    assert canonical_lf_sha256(base_reg) == base_sha_before
    assert "project_sme_qa" in json.loads(staged_reg.read_text(encoding="utf-8"))["experts"]

    # Illegal skip candidate -> accepted raises ValueError
    with pytest.raises(ValueError, match="Illegal adapter state transition"):
        AdapterRegistryManager.transition_state(
            man_path, "accepted", qa_evidence_sha256="a" * 64, audit_evidence_sha256="b" * 64, architect_approved=True, gates_passed=True
        )

    AdapterRegistryManager.transition_state(man_path, "shadow")
    # shadow -> accepted without QA/Audit/Architect raises PermissionError
    with pytest.raises(PermissionError, match="missing required sign-offs"):
        AdapterRegistryManager.transition_state(man_path, "accepted", architect_approved=False, gates_passed=True)

    # HTTP loopback rollback verification via lightweight stdlib HTTPServer
    state = {"registry_sha256": man["staged_registry_sha256"], "experts": ["core", "project_sme_qa"]}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            target = Path(body["registry_path"])
            state["registry_sha256"] = canonical_lf_sha256(target)
            state["experts"] = ["core"]
            resp = json.dumps({"status": "reloaded", "registry_sha256": state["registry_sha256"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def do_GET(self):
            resp = json.dumps({"status": "ok", "ready": True, "registry_sha256": state["registry_sha256"], "loaded_experts": state["experts"], "memory_gib": 1.99}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        rb = AdapterRegistryManager.verify_rollback(
            f"http://127.0.0.1:{server.server_address[1]}",
            previous_registry_path=base_reg,
            expected_previous_sha256=base_sha_before,
            candidate_adapter_id="project_sme_qa",
        )
        assert rb["rollback_verified"] is True
        assert rb["candidate_removed"] is True
        assert rb["actual_registry_sha256"] == base_sha_before
    finally:
        server.shutdown()
        server.server_close()

    # Verify NCMModelRegistry.reload_from_path atomically reverts registry_path on load error
    reg = NCMModelRegistry(str(base_reg), device="cpu")
    orig_path = reg.registry_path
    orig_pkg_root = reg.package_root
    monkeypatch.setattr(reg, "load_all", lambda skip_missing_experts=False: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        reg.reload_from_path(str(staged_reg))
    assert reg.registry_path == orig_path
    assert reg.package_root == orig_pkg_root


def test_continual_replay_default_staged_only_never_reloads_or_clobbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kb.db"
    db = NCMKnowledgeDB(str(db_path))
    db.log_invocation(
        expert="unit_test_synth",
        pool_id="pool_coder_15b",
        header="# Pytest: Test f(x)\ndef test_f():",
        code="# Pytest: Test f(x)\ndef test_f():\n    assert 1 == 1",
        ast_valid=True,
        tests_passed=True,
        error=None,
        entropy_score=0.1,
        branched_to=None,
        latency_ms=10.0,
        unit_tests=["assert True"],
    )
    prod_dir = tmp_path / "prod_adapter"
    prod_dir.mkdir(parents=True, exist_ok=True)
    sentinel = prod_dir / "adapter_config.json"
    sentinel.write_text('{"sentinel": "untouched"}', encoding="utf-8")

    staged_dir = tmp_path / "staged_v2"
    base_train = tmp_path / "base_train.jsonl"
    base_train.write_text("", encoding="utf-8")

    def _fake_dedup(input_files, output_jsonl, held_out_benchmarks=None):
        Path(output_jsonl).write_text('{"header":"h","full_code":"h\\n    pass"}\n', encoding="utf-8")
        return {"kept": 1}

    monkeypatch.setattr(replay_mod, "dedup_and_validate_jsonl", _fake_dedup)
    called_out: List[Path] = []
    monkeypatch.setattr(
        replay_mod,
        "train_lora_specialist",
        lambda **kw: called_out.append(Path(kw["output_dir"])) or {"loss": 0.1},
    )

    summary = replay_mod.run_continual_replay(
        expert="unit_test_synth",
        db_path=db_path,
        base_train_jsonl=base_train,
        adapter_out_dir=prod_dir,
        staged_output_dir=staged_dir,
    )
    assert summary["status"] == "staged"
    assert summary["staged_only"] is True
    assert summary["live_reload_bypassed"] is True
    assert summary["daemon_reloaded"] is False
    assert called_out == [staged_dir]
    assert sentinel.read_text(encoding="utf-8") == '{"sentinel": "untouched"}'
    assert (staged_dir / "replay_manifest.json").is_file()


def test_open_p2_auto_router_and_dynamic_valid_experts() -> None:
    class _Engine:
        def __init__(self, fail_planner: bool = False) -> None:
            experts = {"task_planner_router", "regex_parsing", "structured_data_extract", "data", "core", "project_sme_qa"}
            self.registry = SimpleNamespace(
                experts={k: SimpleNamespace(name=k) for k in experts},
                get_expert=lambda name: self.registry.experts[name],
            )
            self.planner_calls = 0
            self.fail_planner = fail_planner

        def pack_header_condition(self, expert_name: str, header: str, num_candidates: int = 1):
            return SimpleNamespace(prompt_text=header, expert_name=expert_name)

        def generate_candidates(self, expert_name: str, cond_tokens, unit_tests=None, temperature=None, enable_branching=True):
            if expert_name == "task_planner_router":
                self.planner_calls += 1
                if self.fail_planner:
                    return SimpleNamespace(code="NOT_VALID_JSON", ast_valid=False, tests_passed=False, error="bad", latency_ms=1.0)
                dag = {"steps": [{"id": "s1", "expert": "project_sme_qa", "depends_on": [], "subtask": "SME checks"}]}
                return SimpleNamespace(code=f"# Plan DAG:\n{json.dumps(dag)}", ast_valid=True, tests_passed=True, error=None, latency_ms=1.0)
            return SimpleNamespace(code=cond_tokens.prompt_text + "\n    return 1", ast_valid=True, tests_passed=True, error=None, latency_ms=1.0)

    eng = _Engine()
    orch = MixtureOfSpecialistsOrchestrator(eng)
    expected = [
        ("[api_slugify] Implement `def slugify(text):` replacing non-alphanumeric runs.", "regex_parsing"),
        ("[cli_parse_kv] Implement `def parse_kv(line):` parsing ';'-separated 'key=value' pairs.", "structured_data_extract"),
        ("[cli_summarize_rows] Implement `def summarize_rows(rows):` returning count, total and mean.", "data"),
        ("[api_paginate] Implement `def paginate(items, page, size):` returning slice.", "core"),
    ]
    for goal, want_expert in expected:
        steps, raw, valid, err = orch.plan_goal(goal)
        assert valid is True and err is None
        assert len(steps) == 1
        assert steps[0]["expert"] == want_expert
    assert eng.planner_calls == 0

    # Multi-step goal still invokes task_planner_router and accepts 28th specialist
    steps_multi, _, valid_multi, _ = orch.plan_goal("Run SME checks then audit the output with pytest")
    assert eng.planner_calls == 1
    assert valid_multi is True
    assert steps_multi[0]["expert"] == "project_sme_qa"

    # Planner failure falls back deterministically instead of hard-failing
    fail_orch = MixtureOfSpecialistsOrchestrator(_Engine(fail_planner=True))
    fb_steps, _, fb_valid, fb_err = fail_orch.plan_goal("Build FastAPI service endpoint then add pytest tests")
    assert fb_valid is True and fb_err is None
    assert len(fb_steps) == 1

    # verify_task_planner_candidate accepts custom valid_experts
    ver_default = verify_task_planner_candidate(json.dumps({"steps": [{"id": "s1", "expert": "project_sme_qa", "depends_on": [], "subtask": "x"}]}))
    assert ver_default.tests_passed is False
    ver_custom = verify_task_planner_candidate(
        json.dumps({"steps": [{"id": "s1", "expert": "project_sme_qa", "depends_on": [], "subtask": "x"}]}),
        valid_experts={"project_sme_qa"},
    )
    assert ver_custom.tests_passed is True


def test_eval_p3_sme_blind_36_integrity_and_mock_e2e(tmp_path: Path) -> None:
    blind_path = _BENCH_DIR / "eval_p3_sme_blind_36.jsonl"
    cases = [json.loads(ln) for ln in blind_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(cases) == 36
    assert len({c["id"] for c in cases}) == 36
    assert len({c["fn_name"] for c in cases}) == 36

    fam_counts: Dict[str, int] = {}
    for c in cases:
        fam_counts[c["family"]] = fam_counts.get(c["family"], 0) + 1
    assert fam_counts == {
        "contract_boundary_oracle": 9,
        "defect_injection_detection": 9,
        "provenance_and_gate_audit": 9,
        "regression_and_rollback_checks": 9,
    }
    clean_controls = [c for c in cases if c.get("is_clean_control")]
    assert len(clean_controls) == 3
    for c in cases:
        if not c.get("is_clean_control"):
            assert c.get("buggy_impl") and c["buggy_impl"] != c["reference_code"]

    train_recs = build_repo_sme_training_records()
    train_hdrs = {r["header"] for r in train_recs}
    assert not (train_hdrs & {c["header"] for c in cases})

    # Verify RetrievalBackedSMEHelper adds non-empty pattern prefix cleanly
    helper = RetrievalBackedSMEHelper(build_sme_retrieval_kb())
    aug, hits = helper.augment_header(cases[0]["header"], f"{cases[0]['family']} {cases[0]['header']}")
    assert len(hits) >= 1 and "Grounded SME Reference Patterns" in aug

    # Full offline --mock-mode E2E run
    out_json = tmp_path / "mock_p3.json"
    rep = run_mock_qualification(
        blind_path=blind_path,
        base_registry=_NCM_ROOT / "config" / "registry_v32_15b_27experts.json",
        harvester_release=None,
        out_path=out_json,
        stage_root=tmp_path / "stage",
        seed=301,
    )
    assert out_json.is_file()
    assert rep["corpus_manifest"]["held_out_leakage_after_freeze"] == 0
    assert rep["rollback"]["rollback_verified"] is True
    assert rep["verdict"]["recommendation"] in {
        "candidate_qualified_for_boundary_promotion",
        "retrieval_sufficient_retain_adapter",
        "evidence_based_retention",
    }
