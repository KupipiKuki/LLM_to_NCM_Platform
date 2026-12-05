"""Regression suite covering compact-tier (`main`, 1.50 GiB) P0 hardening backports."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, List

from fastapi.testclient import TestClient
from peft import LoraConfig, TaskType, get_peft_model
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import CheckpointParityError, NCMModelRegistry
from runtime.engine.verifiers import verify_python_candidate
from runtime.server.api import create_app
from tests._test_helpers import load_or_build_test_tokenizer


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
        "runtime_version": "2.6.0",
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


def test_compact_pool_lock_serializes_mixed_adapters(tmp_path: Path) -> None:
    _, _, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    reg = NCMModelRegistry(str(reg_path), device="cpu")
    reg.load_all()
    engine = NCMInferenceEngine(reg)
    hf_model = reg.pools["p"].hf_model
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
            return engine.openai_complete("ncm-core", "def f(x):", max_tokens=2, temperature=0.0)["resolved_expert"]
        if mode == 1:
            expected_tls.adapter = "math_pot"
            return engine.openai_complete("ncm-math_pot", "def solve():", max_tokens=2, temperature=0.0)["resolved_expert"]
        expected_tls.adapter = None
        return engine.openai_complete("ncm-base", "Question: 1+1? Answer: 2", max_tokens=2, temperature=0.0)["resolved_expert"]

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_worker, range(18)))

    assert concurrency_counter["max"] == 1
    assert concurrency_counter["mismatches"] == 0
    assert results[:3] == ["core", "math_pot", "base"]


def test_compact_corrupt_same_path_reload_and_budget_rejection(tmp_path: Path) -> None:
    _, ad_core, ad_math, reg_path = _create_tiny_hf_workspace(tmp_path)
    reg = NCMModelRegistry(str(reg_path), device="cpu")
    reg.load_all()
    engine = NCMInferenceEngine(reg)

    # 1. Budget rejection preserves live state on both load_single_expert & load_all
    over_cfg = json.loads(reg_path.read_text(encoding="utf-8"))
    over_cfg["max_vram_gb"] = 1e-6
    over_cfg["experts"]["core"]["adapter_path"] = str(ad_math)
    reg_path.write_text(json.dumps(over_cfg), encoding="utf-8")
    with pytest.raises(CheckpointParityError):
        reg.load_single_expert("core")
    with pytest.raises(CheckpointParityError):
        reg.load_all()
    assert reg.experts["core"].adapter_path == ad_core
    assert float(reg.raw_registry["max_vram_gb"]) == 1.5

    # Restore valid budget and corrupt same-path disk replacement
    ok_cfg = json.loads(reg_path.read_text(encoding="utf-8"))
    ok_cfg["max_vram_gb"] = 1.5
    ok_cfg["experts"]["core"]["adapter_path"] = str(ad_core)
    reg_path.write_text(json.dumps(ok_cfg), encoding="utf-8")

    (ad_core / "adapter_config.json").write_text("{corrupt", encoding="utf-8")
    (ad_core / "adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(Exception):
        reg.load_single_expert("core")
    assert "core" in reg.experts
    cond = engine.pack_header_condition("core", "def ok(x):", num_candidates=1)
    assert engine.generate_candidates("core", cond, temperature=0.0, enable_branching=False).executed_expert == "core"


def test_compact_concurrent_requests_during_reload_and_admin_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ad_core, _, reg_path = _create_tiny_hf_workspace(tmp_path)
    monkeypatch.setenv("NCM_ADMIN_TOKEN", "compact-secret")
    app = create_app(registry_path=str(reg_path), knowledge_db_path=str(tmp_path / "k.db"))
    with TestClient(app) as client:
        assert client.post("/v1/ncm/reload").status_code == 403
        assert client.post("/v1/ncm/reload", headers={"X-NCM-Admin-Token": "wrong"}).status_code == 403
        assert client.post("/v1/ncm/reload", headers={"X-NCM-Admin-Token": "compact-secret"}).status_code == 200

        h = client.get("/health").json()
        assert h["ready"] is True
        for k in ("cuda_allocated_gib", "cuda_reserved_gib", "cuda_peak_allocated_gib", "cuda_peak_reserved_gib"):
            assert k in h
        c = client.post(
            "/v1/completions",
            headers={"X-NCM-No-Log": "1"},
            json={"model": "ncm-auto", "prompt": "def f(x):\n", "max_tokens": 4, "temperature": 0.0},
        )
        assert c.status_code == 200 and c.json().get("ncm_resolved_expert") == "core"

        # Now corrupt ad_core on disk and hammer /v1/ncm/generate concurrently during failing reloads
        (ad_core / "adapter_model.safetensors").write_bytes(b"bad")
        stop_evt = threading.Event()
        gen_codes: List[int] = []
        rel_codes: List[int] = []

        def _req() -> None:
            while not stop_evt.is_set():
                r = client.post(
                    "/v1/ncm/generate",
                    headers={"X-NCM-No-Log": "1"},
                    json={"expert": "core", "header": "def g(x):", "unit_tests": [], "num_candidates": 1, "temperature": 0.0, "enable_branching": False},
                )
                gen_codes.append(r.status_code)

        def _rel() -> None:
            for _ in range(3):
                rs = client.post("/v1/ncm/reload", headers={"X-NCM-Admin-Token": "compact-secret"}, json={"expert": "core"})
                rel_codes.append(rs.status_code)
                time.sleep(0.01)
            stop_evt.set()

        t1 = threading.Thread(target=_req)
        t2 = threading.Thread(target=_rel)
        t1.start()
        t2.start()
        t2.join(timeout=30)
        stop_evt.set()
        t1.join(timeout=30)
        assert rel_codes and all(code == 400 for code in rel_codes)
        assert gen_codes and all(code == 200 for code in gen_codes)


def test_compact_verifier_clean_env_and_temp_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCM_SECRET_COMPACT", "secret-val")
    code = "import os\ndef f(): return (os.environ.get('NCM_SECRET_COMPACT', 'CLEAN'), os.getcwd())\n"
    res = verify_python_candidate(
        code,
        unit_tests=["v, wd = f()\nassert v == 'CLEAN'\nassert 'ncm_platform' not in wd.lower()"],
    )
    assert res.ast_valid and res.tests_passed, res.error
