"""Regression suite covering P0 & P1 NCM remediation fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import httpx
from peft import LoraConfig, TaskType, get_peft_model
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import benchmarks.compare_models_pareto as pareto_mod
import benchmarks.run_local_validation as val_mod
import benchmarks.stress_concurrent_runtime as stress_mod
from runtime.engine.inference import GenerationResponse, HFTextCondition, NCMInferenceEngine
from runtime.engine.loader import CheckpointParityError, NCMModelRegistry
from runtime.engine.mixture_orchestrator import MixtureOfSpecialistsOrchestrator
from runtime.engine.verifiers import verify_python_candidate, verify_typescript_candidate
from runtime.server.api import create_app
from scripts.verify_artifacts_manifest import build_manifest, verify_manifest
from tests._test_helpers import build_synthetic_test_tokenizer, load_or_build_test_tokenizer


def _create_tiny_hf_workspace(ws: Path) -> tuple[Path, Path, Path, Path]:
    base_dir = ws / "base"
    ad_core = ws / "ad_core"
    ad_math = ws / "ad_math"
    base_dir.mkdir(parents=True, exist_ok=True)
    tok = load_or_build_test_tokenizer(ROOT_DIR)
    tok.save_pretrained(str(base_dir))
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    Qwen2ForCausalLM(cfg).save_pretrained(str(base_dir))
    for ad_dir in (ad_core, ad_math):
        pm = get_peft_model(
            Qwen2ForCausalLM(cfg),
            LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
        )
        pm.save_pretrained(str(ad_dir))
    reg_path = ws / "registry.json"
    reg_cfg = {
        "runtime_version": "3.2.0",
        "max_vram_gb": 1.5,
        "knowledge_db_path": str(ws / "k.db"),
        "pools": {"p": {"enabled": True, "backend": "hf_lora", "base_model": str(base_dir), "seq_len": 128}},
        "experts": {
            "core": {"enabled": True, "pool": "p", "adapter_path": str(ad_core), "verifier": "python_ast_exec", "default_temperature": 0.0},
            "math_pot": {"enabled": True, "pool": "p", "adapter_path": str(ad_math), "verifier": "python_ast_exec", "default_temperature": 0.0},
        },
    }
    reg_path.write_text(json.dumps(reg_cfg), encoding="utf-8")
    return base_dir, ad_core, ad_math, reg_path


def test_p0_pool_lock_serializes_mixed_adapters_and_base_model(tmp_path: Path) -> None:
    _, _, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    reg = NCMModelRegistry(str(reg_path), device="cpu")
    reg.load_all()
    engine = NCMInferenceEngine(reg)
    pool = reg.pools["p"]
    hf_model = pool.hf_model
    orig_generate = hf_model.generate

    concurrency_counter = {"cur": 0, "max": 0, "mismatches": 0}
    counter_lock = threading.Lock()
    expected_tls = threading.local()

    def _wrapped_generate(*args: Any, **kwargs: Any) -> Any:
        with counter_lock:
            concurrency_counter["cur"] += 1
            concurrency_counter["max"] = max(concurrency_counter["max"], concurrency_counter["cur"])
        time.sleep(0.01)
        want = getattr(expected_tls, "adapter", None)
        if want is not None and getattr(hf_model, "active_adapter", None) != want:
            concurrency_counter["mismatches"] += 1
        try:
            return orig_generate(*args, **kwargs)
        finally:
            with counter_lock:
                concurrency_counter["cur"] -= 1

    hf_model.generate = _wrapped_generate  # type: ignore[method-assign]

    def _worker(idx: int) -> str:
        mode = idx % 3
        if mode == 0:
            expected_tls.adapter = "core"
            r = engine.openai_complete("ncm-core", "def f(x):", max_tokens=2, temperature=0.0)
            return r["resolved_expert"]
        if mode == 1:
            expected_tls.adapter = "math_pot"
            r = engine.openai_complete("ncm-math_pot", "def solve():", max_tokens=2, temperature=0.0)
            return r["resolved_expert"]
        expected_tls.adapter = None
        r = engine.openai_complete("ncm-base", "Question: 1+1? Answer: 2", max_tokens=2, temperature=0.0)
        return r["resolved_expert"]

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_worker, range(18)))

    assert concurrency_counter["max"] == 1
    assert concurrency_counter["mismatches"] == 0
    assert results[:3] == ["core", "math_pot", "base"]


def test_p0_atomic_reload_rollback_and_missing_adapter_readiness(tmp_path: Path) -> None:
    _, ad_core, ad_math, reg_path = _create_tiny_hf_workspace(tmp_path)
    reg = NCMModelRegistry(str(reg_path), device="cpu")
    reg.load_all()
    assert set(reg.experts.keys()) == {"core", "math_pot"}

    # 1. load_all with missing adapter preserves previous known-good registry
    bad_cfg = json.loads(reg_path.read_text(encoding="utf-8"))
    bad_cfg["experts"]["math_pot"]["adapter_path"] = str(tmp_path / "does_not_exist")
    reg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        reg.load_all(skip_missing_experts=False)
    assert set(reg.experts.keys()) == {"core", "math_pot"}

    # 2. skip_missing_experts excludes missing adapter and marks /health unready
    reg.load_all(skip_missing_experts=True)
    assert set(reg.experts.keys()) == {"core"}
    assert "math_pot" in reg.missing_experts

    app = create_app(registry_path=str(reg_path), knowledge_db_path=str(tmp_path / "k.db"), skip_missing_experts=True)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["ready"] is False
        assert "math_pot" in h["missing_experts"]
        assert "math_pot" not in h["loaded_experts"]

    # 3. load_single_expert VRAM violation rolls back adapter & registry
    good_cfg = json.loads(reg_path.read_text(encoding="utf-8"))
    good_cfg["experts"]["math_pot"]["adapter_path"] = str(ad_math)
    reg_path.write_text(json.dumps(good_cfg), encoding="utf-8")
    reg.load_all()
    assert set(reg.experts.keys()) == {"core", "math_pot"}

    over_cfg = json.loads(reg_path.read_text(encoding="utf-8"))
    over_cfg["max_vram_gb"] = 1e-6
    over_cfg["experts"]["core"]["adapter_path"] = str(ad_math)
    reg_path.write_text(json.dumps(over_cfg), encoding="utf-8")
    with pytest.raises(CheckpointParityError):
        reg.load_single_expert("core")
    assert reg.experts["core"].adapter_path == ad_core
    assert float(reg.raw_registry["max_vram_gb"]) == 1.5


def test_p0_reload_admin_token_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    monkeypatch.setenv("NCM_ADMIN_TOKEN", "audit-secret-99")
    app = create_app(registry_path=str(reg_path), knowledge_db_path=str(tmp_path / "k.db"))
    with TestClient(app) as client:
        assert client.post("/v1/ncm/reload").status_code == 403
        assert client.post("/v1/ncm/reload", headers={"X-NCM-Admin-Token": "wrong"}).status_code == 403
        ok_hdr = client.post("/v1/ncm/reload", headers={"X-NCM-Admin-Token": "audit-secret-99"})
        assert ok_hdr.status_code == 200
        ok_bearer = client.post("/v1/ncm/reload", headers={"Authorization": "Bearer audit-secret-99"})
        assert ok_bearer.status_code == 200


def test_p0_verifier_clean_env_and_temp_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCM_SECRET_AUDIT_KEY", "super-secret-value")
    py_code = (
        "import os\n"
        "def check_iso():\n"
        "    return (os.environ.get('NCM_SECRET_AUDIT_KEY', 'CLEAN'), os.getcwd())\n"
    )
    res_py = verify_python_candidate(
        py_code,
        unit_tests=[
            "val, wd = check_iso()\nassert val == 'CLEAN'\nassert 'ncm_platform' not in wd.lower()",
        ],
    )
    assert res_py.ast_valid and res_py.tests_passed, res_py.error

    ts_code = (
        "// TypeScript: check clean env isolation\n"
        "function envSecret(): string {\n"
        "  return process.env.NCM_SECRET_AUDIT_KEY ?? 'CLEAN';\n"
        "}\n"
    )
    res_ts = verify_typescript_candidate(ts_code, unit_tests=["assert.strictEqual(envSecret(), 'CLEAN');"])
    assert res_ts.ast_valid and res_ts.tests_passed, res_ts.error


def test_p1_orchestrator_blocking_review_and_integration_gating() -> None:
    class _BlockingMockEngine:
        def __init__(self, review_verdict: str = "PASS") -> None:
            self.review_verdict = review_verdict
            self.executed_steps: List[str] = []
            self.registry = SimpleNamespace(
                experts={k: SimpleNamespace(name=k, pool_id="p") for k in ("core", "fastapi_backend", "unit_test_synth", "code_review_critique")}
            )

        def pack_header_condition(self, expert_name: str, header: str, num_candidates: int = 1) -> HFTextCondition:
            return HFTextCondition(prompt_text=header, prefix_text=header, num_candidates=num_candidates)

        def generate_candidates(
            self,
            expert_name: str,
            cond_tokens: HFTextCondition,
            unit_tests: List[str] | None = None,
            temperature: float | None = None,
            enable_branching: bool = True,
            required_selectors: List[str] | None = None,
        ) -> GenerationResponse:
            prompt = cond_tokens.prompt_text
            self.executed_steps.append(expert_name)
            if "FAIL_STEP" in prompt:
                return GenerationResponse("def broken(): pass", True, False, "AssertionError: boom", 0.1, None, 1.0, 0, "p", expert_name)
            if expert_name == "code_review_critique":
                payload = {"verdict": self.review_verdict, "severity": "HIGH" if self.review_verdict == "FAIL" else "NONE", "issues": ([{"category": "bug", "detail": "bad", "fix": "fix"}] if self.review_verdict == "FAIL" else [])}
                return GenerationResponse(f"{prompt}\n{json.dumps(payload)}", True, True, None, 0.1, None, 1.0, 0, "p", expert_name)
            return GenerationResponse(f"{prompt}\n    return x + 1", True, True, None, 0.1, None, 1.0, 0, "p", expert_name)

    # 1. Failed s1 blocks dependent s2 while independent s3 still runs
    eng1 = _BlockingMockEngine()
    orch1 = MixtureOfSpecialistsOrchestrator(eng1)
    out1 = orch1.execute_goal(
        goal="Mixed DAG",
        override_steps=[
            {"id": "s1", "expert": "core", "depends_on": [], "subtask": "Step 1"},
            {"id": "s2", "expert": "fastapi_backend", "depends_on": ["s1"], "subtask": "Dependent Step 2"},
            {"id": "s3", "expert": "unit_test_synth", "depends_on": [], "subtask": "Independent Step 3"},
        ],
        step_prompt_overrides={
            "s1": "FAIL_STEP",
            "s3": "def test_ok():\n    xs = [1]\n    assert len(xs) == 1\n    assert xs[0] == 1",
        },
        max_retries_per_step=1,
    )
    assert out1.success is False
    by_id = {r.step_id: r for r in out1.step_results}
    assert by_id["s1"].status == "failed"
    assert by_id["s2"].status == "blocked" and by_id["s2"].blocked_by == ["s1"]
    assert by_id["s3"].status == "passed"
    assert "fastapi_backend" not in eng1.executed_steps

    # 2. Final review FAIL forces overall success=False even if step passed
    eng2 = _BlockingMockEngine(review_verdict="FAIL")
    orch2 = MixtureOfSpecialistsOrchestrator(eng2)
    out2 = orch2.execute_goal(
        goal="Single step with FAIL review",
        override_steps=[{"id": "s1", "expert": "core", "depends_on": [], "subtask": "Add one"}],
        step_prompt_overrides={"s1": "def inc(x):"},
        run_final_review=True,
    )
    assert out2.review_verdict == "FAIL"
    assert out2.success is False

    # 3. Integration tests gate overall success + max_steps limit enforced
    eng3 = _BlockingMockEngine(review_verdict="PASS")
    orch3 = MixtureOfSpecialistsOrchestrator(eng3)
    out_int_ok = orch3.execute_goal(
        goal="Single step integration pass",
        override_steps=[{"id": "s1", "expert": "core", "depends_on": [], "subtask": "Add one"}],
        step_prompt_overrides={"s1": "def inc(x):"},
        integration_tests=["assert inc(4) == 5"],
    )
    assert out_int_ok.integration_executed is True and out_int_ok.integration_passed is True
    assert out_int_ok.success is True

    out_int_fail = orch3.execute_goal(
        goal="Single step integration fail",
        override_steps=[{"id": "s1", "expert": "core", "depends_on": [], "subtask": "Add one"}],
        step_prompt_overrides={"s1": "def inc(x):"},
        integration_tests=["assert inc(4) == 999"],
    )
    assert out_int_fail.integration_executed is True and out_int_fail.integration_passed is False
    assert out_int_fail.success is False

    out_too_many = orch3.execute_goal(
        goal="Too many steps",
        override_steps=[{"id": f"s{i}", "expert": "core", "depends_on": [], "subtask": f"Sub {i}"} for i in range(4)],
        max_steps=2,
    )
    assert out_too_many.plan_valid is False and out_too_many.success is False


def test_p1_pareto_preserves_v250_clean_tokenizer_and_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v250_sentinel = tmp_path / "v250_benchmark_and_pareto_report.json"
    v250_sentinel.write_text('{"sentinel": "keep-v250"}', encoding="utf-8")
    monkeypatch.setattr(pareto_mod, "RESULTS_DIR", tmp_path)

    pareto_mod.build_pareto_report(ROOT_DIR / "config" / "registry_v32_15b_27experts.json")
    assert json.loads(v250_sentinel.read_text(encoding="utf-8")) == {"sentinel": "keep-v250"}
    assert (tmp_path / "v320_benchmark_and_pareto_report.json").exists()

    # Clean-clone synthetic tokenizer round-trip
    syn_tok = build_synthetic_test_tokenizer()
    tok_dir = tmp_path / "syn_tok"
    syn_tok.save_pretrained(str(tok_dir))
    reloaded = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    assert len(reloaded) >= 100 and reloaded.eos_token_id is not None
    assert len(reloaded("def add(a, b): return a + b")["input_ids"]) > 0

    # Artifact manifest round-trip
    _, _, _, reg_path = _create_tiny_hf_workspace(tmp_path / "mws")
    manifest = build_manifest(reg_path, ROOT_DIR)
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    check = verify_manifest(m_path, ROOT_DIR)
    assert check["checked_artifacts"] > 0
    assert check["sha256_mismatches"] == []
    assert check["missing_files"] == []


def test_corrupt_same_path_replacement_preserves_live_adapter(tmp_path: Path) -> None:
    _, ad_core, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    reg = NCMModelRegistry(str(reg_path), device="cpu")
    reg.load_all()
    engine = NCMInferenceEngine(reg)
    cond = engine.pack_header_condition("core", "def add_two(a, b):", num_candidates=1)
    before = engine.generate_candidates("core", cond, temperature=0.0, enable_branching=False)
    assert before.executed_expert == "core"

    # Overwrite the exact same adapter directory on disk with corrupt bytes
    (ad_core / "adapter_config.json").write_text("{corrupt-json", encoding="utf-8")
    (ad_core / "adapter_model.safetensors").write_bytes(b"corrupted-safetensors-payload")

    with pytest.raises(Exception):
        reg.load_single_expert("core")

    assert "core" in reg.experts
    assert "core" in getattr(reg.pools["p"].hf_model, "peft_config", {})
    assert "__ncm_stage_core" not in getattr(reg.pools["p"].hf_model, "peft_config", {})
    after = engine.generate_candidates("core", cond, temperature=0.0, enable_branching=False)
    assert after.executed_expert == "core"


def test_concurrent_requests_during_failing_reload(tmp_path: Path) -> None:
    _, ad_core, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    app = create_app(registry_path=str(reg_path), knowledge_db_path=str(tmp_path / "k.db"))
    with TestClient(app) as client:
        # Corrupt same-path core adapter on disk so every reload fails while serving continues
        (ad_core / "adapter_model.safetensors").write_bytes(b"bad-weights")
        stop_evt = threading.Event()
        gen_statuses: List[int] = []
        gen_experts: List[str | None] = []
        reload_statuses: List[int] = []

        def _req_worker() -> None:
            while not stop_evt.is_set():
                r = client.post(
                    "/v1/ncm/generate",
                    headers={"X-NCM-No-Log": "1"},
                    json={"expert": "core", "header": "def f(x):", "unit_tests": [], "num_candidates": 1, "temperature": 0.0, "enable_branching": False},
                )
                gen_statuses.append(r.status_code)
                if r.status_code == 200:
                    gen_experts.append(r.json().get("executed_expert"))

        def _reload_worker() -> None:
            for _ in range(4):
                rs = client.post("/v1/ncm/reload", json={"expert": "core"})
                reload_statuses.append(rs.status_code)
                rf = client.post("/v1/ncm/reload")
                reload_statuses.append(rf.status_code)
                time.sleep(0.01)
            stop_evt.set()

        t1 = threading.Thread(target=_req_worker)
        t2 = threading.Thread(target=_req_worker)
        tr = threading.Thread(target=_reload_worker)
        t1.start()
        t2.start()
        tr.start()
        tr.join(timeout=30)
        stop_evt.set()
        t1.join(timeout=30)
        t2.join(timeout=30)

        assert reload_statuses and all(code == 400 for code in reload_statuses)
        assert len(gen_statuses) >= 4
        assert all(code == 200 for code in gen_statuses)
        assert all(exp == "core" for exp in gen_experts)


def test_budget_rejection_load_all_and_single_expert(tmp_path: Path) -> None:
    _, ad_core, ad_math, reg_path = _create_tiny_hf_workspace(tmp_path)
    reg = NCMModelRegistry(str(reg_path), device="cpu")
    reg.load_all()
    engine = NCMInferenceEngine(reg)

    # Lower VRAM cap below loaded footprint and test load_single_expert + load_all both reject without disrupting live adapters
    over_cfg = json.loads(reg_path.read_text(encoding="utf-8"))
    over_cfg["max_vram_gb"] = 1e-6
    over_cfg["experts"]["core"]["adapter_path"] = str(ad_math)
    reg_path.write_text(json.dumps(over_cfg), encoding="utf-8")

    with pytest.raises(CheckpointParityError):
        reg.load_single_expert("core")
    assert reg.experts["core"].adapter_path == ad_core
    assert float(reg.raw_registry["max_vram_gb"]) == 1.5
    assert "__ncm_stage_core" not in getattr(reg.pools["p"].hf_model, "peft_config", {})

    with pytest.raises(CheckpointParityError):
        reg.load_all()
    assert reg.experts["core"].adapter_path == ad_core
    assert float(reg.raw_registry["max_vram_gb"]) == 1.5
    cond = engine.pack_header_condition("core", "def ok(x):", num_candidates=1)
    assert engine.generate_candidates("core", cond, temperature=0.0, enable_branching=False).executed_expert == "core"


def test_stress_harness_rejects_all_4xx_and_missing_adapter(tmp_path: Path) -> None:
    _, _, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    item_gen = stress_mod._build_workload({"core", "scimath", "sql_analytics"})[0]
    item_comp = {"kind": "completions", "endpoint": "/v1/completions", "expected_expert": "core", "payload": {"model": "ncm-auto", "prompt": "def f(x):"}}

    # 1. All-4xx workload must fail Gate #2
    def _post_404(ep: str, hdrs: Dict[str, str], payload: Dict[str, Any]) -> httpx.Response:
        return httpx.Response(status_code=404, json={"detail": "not found"})

    r_404 = [stress_mod._send_one("http://unused", item_gen, post_fn=_post_404) for _ in range(4)]
    stage_404 = stress_mod.summarize_stage(1, len(r_404), 0.1, r_404, {"memory_gib": 0.1, "cuda_peak_allocated_gib": 0.0, "cuda_peak_reserved_gib": 0.0})
    rep_404 = stress_mod.summarize_stress_results(
        [stage_404],
        {"memory_gib": 0.1, "cuda_peak_allocated_gib": 0.0, "cuda_peak_reserved_gib": 0.0},
        1.5,
        {"zero_pollution": True},
        reg_path,
    )
    assert rep_404["gate_passed"] is False
    assert rep_404["total_4xx"] == 4
    assert rep_404["total_non_200"] == 4

    # 2. Missing server-reported executed_expert must count as wrong_adapter (no fallback to expected_expert)
    def _post_missing_exe(ep: str, hdrs: Dict[str, str], payload: Dict[str, Any]) -> httpx.Response:
        return httpx.Response(status_code=200, json={"code": "pass"})

    r_missing = stress_mod._send_one("http://unused", item_gen, post_fn=_post_missing_exe)
    assert r_missing["wrong_adapter"] is True
    assert r_missing["ok"] is False

    # 3. Wrong ncm_resolved_expert on /v1/completions must count as wrong_adapter
    def _post_wrong_comp(ep: str, hdrs: Dict[str, str], payload: Dict[str, Any]) -> httpx.Response:
        return httpx.Response(status_code=200, json={"ncm_resolved_expert": "sql_analytics", "choices": [{"text": "pass"}]})

    r_comp_wrong = stress_mod._send_one("http://unused", item_comp, post_fn=_post_wrong_comp)
    assert r_comp_wrong["wrong_adapter"] is True

    # 4. Live /health CUDA fields + /v1/completions ncm_resolved_expert
    app = create_app(registry_path=str(reg_path), knowledge_db_path=str(tmp_path / "k2.db"))
    with TestClient(app) as client:
        h = client.get("/health").json()
        for key in ("cuda_allocated_gib", "cuda_reserved_gib", "cuda_peak_allocated_gib", "cuda_peak_reserved_gib"):
            assert key in h and isinstance(h[key], float)
        comp_resp = client.post(
            "/v1/completions",
            headers={"X-NCM-No-Log": "1"},
            json={"model": "ncm-auto", "prompt": "def square(x: int) -> int:\n", "max_tokens": 4, "temperature": 0.0},
        )
        assert comp_resp.status_code == 200
        assert comp_resp.json().get("ncm_resolved_expert") == "core"


def test_manifest_strict_rejects_incomplete_inventory_and_gate3_profile(tmp_path: Path) -> None:
    base_dir, ad_core, _, reg_path = _create_tiny_hf_workspace(tmp_path)

    # Complete inventory succeeds under strict=True
    m_ok = build_manifest(reg_path, ROOT_DIR, strict=True)
    assert m_ok["complete"] is True
    assert m_ok["missing_artifacts"] == []

    # Missing adapter weight rejects under strict=True
    (ad_core / "adapter_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete artifact inventory"):
        build_manifest(reg_path, ROOT_DIR, strict=True)

    # Missing base weight also rejects under strict=True
    (base_dir / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete artifact inventory"):
        build_manifest(reg_path, ROOT_DIR, strict=True)
    m_inc = build_manifest(reg_path, ROOT_DIR, strict=False)
    assert m_inc["complete"] is False
    assert len(m_inc["missing_artifacts"]) >= 2
    inc_path = tmp_path / "incomplete_manifest.json"
    inc_path.write_text(json.dumps(m_inc), encoding="utf-8")
    assert verify_manifest(inc_path, ROOT_DIR)["ok"] is False

    # Gate #3 CLI, stage plan, blinded DAG suite schema, and criteria evaluator
    assert val_mod.profile_stage_plan("gate3_matched") == [
        "pytest",
        "eval_compact_14_experts",
        "eval_expanded_20_experts",
        "eval_preview_27_experts",
        "zero_pollution",
    ]
    args = val_mod.build_arg_parser().parse_args(["--profile", "gate3_matched"])
    assert args.profile == "gate3_matched"

    dag_path = ROOT_DIR / "benchmarks" / "eval_v33_blinded_dag_suite.jsonl"
    assert dag_path.exists()
    dag_rows = [json.loads(ln) for ln in dag_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r.get("kind") == "end_to_end" and r.get("blinded_integration_tests") for r in dag_rows)
    assert any(r.get("kind") == "failed_dependency_blocking" and r.get("expected_blocked_by") for r in dag_rows)

    def _syn_variant(lbl: str, e100: int, n60: int, w2a: int, w2b: int, he_plus: float, mb_plus: float, vram: float, cap: float, dag_ok: bool) -> Dict[str, Any]:
        return {
            "label": lbl,
            "memory_gb": vram,
            "vram_cap_gb": cap,
            "existing_specialists_100": {"passed": e100, "tasks": 100},
            "new_specialists_60": {"passed": n60, "tasks": 60},
            "wave2_specialists_70": {"passed": w2a, "tasks": 70, "per_task": [{"id": "W1", "passed": w2a >= 50}, {"id": "W2", "passed": True}]},
            "wave2_specialists_70_blind": {"passed": w2b, "tasks": 70, "per_task": [{"id": "W1", "passed": w2b >= 45}]},
            "humaneval": {"modes": {"ncm_ensemble_zero_leak": {"plus_pct": he_plus}}},
            "mbpp": {"modes": {"ncm_ensemble_zero_leak": {"plus_pct": mb_plus}}},
            "blinded_dag_suite": {"tasks": 8, "passed": 8 if dag_ok else 6},
        }

    pass_variants = [
        _syn_variant("compact_14_experts", 97, 30, 12, 10, 81.0, 74.0, 1.46, 1.50, False),
        _syn_variant("expanded_20_experts", 99, 55, 18, 15, 82.0, 75.0, 1.98, 2.50, False),
        _syn_variant("preview_27_experts", 99, 55, 58, 48, 81.5, 75.5, 1.99, 2.50, True),
    ]
    g3_ok = val_mod.evaluate_gate3_criteria(pass_variants, {"zero_pollution": True})
    assert g3_ok["gate3_passed"] is True

    # Regression > 2.0 pp on HE+ must fail Gate #3
    fail_variants = [
        _syn_variant("compact_14_experts", 97, 30, 12, 10, 81.0, 74.0, 1.46, 1.50, False),
        _syn_variant("expanded_20_experts", 99, 55, 18, 15, 82.0, 75.0, 1.98, 2.50, False),
        _syn_variant("preview_27_experts", 99, 55, 58, 48, 79.0, 75.5, 1.99, 2.50, True),
    ]
    g3_bad = val_mod.evaluate_gate3_criteria(fail_variants, {"zero_pollution": True})
    assert g3_bad["gate3_passed"] is False
    assert g3_bad["checks"]["humaneval_plus_regression_le_2pp"] is False

    # Orchestrate stress check enforces per-step executed_expert + separate outcome assertions
    item_orch = {"kind": "orchestrate", "endpoint": "/v1/ncm/orchestrate", "expected_expert": "orchestrate", "payload": {"goal": "x"}}
    res_orch_ok = stress_mod._send_one(
        "http://unused",
        item_orch,
        post_fn=lambda ep, hdr, pl: httpx.Response(
            200,
            json={
                "plan_valid": True,
                "success": True,
                "step_results": [{"step_id": "s1", "expert": "core", "executed_expert": "core", "status": "passed"}],
                "experts_used": ["task_planner_router", "core"],
            },
        ),
    )
    assert res_orch_ok["ok"] is True and res_orch_ok["wrong_adapter"] is False and res_orch_ok["outcome_failed"] is False
    res_orch_empty = stress_mod._send_one(
        "http://unused",
        item_orch,
        post_fn=lambda ep, hdr, pl: httpx.Response(200, json={"plan_valid": True, "success": True, "step_results": [], "experts_used": []}),
    )
    assert res_orch_empty["ok"] is False and res_orch_empty["wrong_adapter"] is True
    res_orch_failed_step = stress_mod._send_one(
        "http://unused",
        item_orch,
        post_fn=lambda ep, hdr, pl: httpx.Response(
            200,
            json={
                "plan_valid": True,
                "success": False,
                "step_results": [{"step_id": "s1", "expert": "core", "executed_expert": "core", "status": "failed"}],
                "experts_used": ["task_planner_router", "core"],
            },
        ),
    )
    assert res_orch_failed_step["ok"] is False and res_orch_failed_step["wrong_adapter"] is False and res_orch_failed_step["outcome_failed"] is True
    res_orch_wrong_step_exp = stress_mod._send_one(
        "http://unused",
        item_orch,
        post_fn=lambda ep, hdr, pl: httpx.Response(
            200,
            json={
                "plan_valid": True,
                "success": True,
                "step_results": [{"step_id": "s1", "expert": "core", "executed_expert": "sql_analytics", "status": "passed"}],
                "experts_used": ["task_planner_router", "sql_analytics"],
            },
        ),
    )
    assert res_orch_wrong_step_exp["ok"] is False and res_orch_wrong_step_exp["wrong_adapter"] is True
    stage_fail = stress_mod.summarize_stage(
        1,
        1,
        0.1,
        [res_orch_failed_step],
        {"memory_gib": 0.1, "cuda_peak_allocated_gib": 0.0, "cuda_peak_reserved_gib": 0.0},
    )
    rep_fail = stress_mod.summarize_stress_results(
        [stage_fail],
        {"memory_gib": 0.1, "cuda_peak_allocated_gib": 0.0, "cuda_peak_reserved_gib": 0.0},
        1.5,
        {"zero_pollution": True},
        reg_path,
    )
    assert rep_fail["gate_passed"] is False and rep_fail["total_outcome_failures"] == 1

    # blinded_dag profile & CLI flag registered
    assert val_mod.profile_stage_plan("blinded_dag") == ["pytest", "eval_v33_blinded_dag", "zero_pollution"]
    assert val_mod.build_arg_parser().parse_args(["--profile", "blinded_dag"]).profile == "blinded_dag"


def test_deterministic_seed_generate_and_ensemble(tmp_path: Path) -> None:
    _, _, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    app = create_app(registry_path=str(reg_path), knowledge_db_path=str(tmp_path / "k_seed.db"))
    with TestClient(app) as client:
        g1 = client.post(
            "/v1/ncm/generate",
            headers={"X-NCM-No-Log": "1"},
            json={"expert": "core", "header": "def f(x: int) -> int:", "num_candidates": 2, "temperature": 0.7, "seed": 4242, "enable_branching": False},
        )
        g2 = client.post(
            "/v1/ncm/generate",
            headers={"X-NCM-No-Log": "1"},
            json={"expert": "core", "header": "def f(x: int) -> int:", "num_candidates": 2, "temperature": 0.7, "seed": 4242, "enable_branching": False},
        )
        assert g1.status_code == 200 and g2.status_code == 200
        assert g1.json()["code"] == g2.json()["code"]

        e1 = client.post(
            "/v1/ncm/ensemble",
            headers={"X-NCM-No-Log": "1"},
            json={"header": "def add(a, b):", "experts": ["core", "math_pot"], "candidates_per_expert": 2, "temperature": 0.6, "max_iterations": 1, "seed": 777},
        )
        e2 = client.post(
            "/v1/ncm/ensemble",
            headers={"X-NCM-No-Log": "1"},
            json={"header": "def add(a, b):", "experts": ["core", "math_pot"], "candidates_per_expert": 2, "temperature": 0.6, "max_iterations": 1, "seed": 777},
        )
        assert e1.status_code == 200 and e2.status_code == 200
        assert e1.json()["best_code"] == e2.json()["best_code"]
