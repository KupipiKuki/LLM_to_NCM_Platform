from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.run_local_validation import _registry_max_vram_gb
from runtime.engine.loader import LatentPoolSpec, NCMModelRegistry
from runtime.engine.models import NCMConfig
from training.train_all_v30_15b_25gb import build_v30_specs


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_v30_registry_schema_and_experts_match_baseline() -> None:
    base_reg = json.loads((ROOT_DIR / "config" / "registry.json").read_text(encoding="utf-8"))
    v30_reg = json.loads((ROOT_DIR / "config" / "registry_v30_15b_25gb.json").read_text(encoding="utf-8"))

    assert v30_reg["runtime_version"] == "3.0.0"
    assert float(v30_reg["max_vram_gb"]) == 2.5

    pool = v30_reg["pools"]["pool_coder_15b"]
    assert pool["enabled"] is True
    assert pool["backend"] == "hf_lora"
    assert pool["quantization"] == "4bit"
    assert pool["adapter_dtype"] == "bfloat16"
    assert pool["base_model"] == "checkpoints/coder_15b_instruct/base"

    base_experts = base_reg["experts"]
    v30_experts = v30_reg["experts"]
    assert set(v30_experts.keys()) == set(base_experts.keys())
    assert len(v30_experts) == 14

    py_core_fallback_experts = {"algo_competitive", "data", "scimath", "grid"}
    for name, base_meta in base_experts.items():
        meta = v30_experts[name]
        assert meta["enabled"] is True
        assert meta["pool"] == "pool_coder_15b"
        assert meta["verifier"] == base_meta["verifier"]
        expected_fallback = "core" if name in py_core_fallback_experts else base_meta["fallback_expert"]
        assert meta["fallback_expert"] == expected_fallback
        assert meta["adapter_path"] == f"checkpoints/coder_15b_instruct/adapters/{name}"

    assert _registry_max_vram_gb(ROOT_DIR / "config" / "registry_v30_15b_25gb.json") == 2.5


def test_v30_batch_trainer_specs_cover_all_experts_with_existing_corpora() -> None:
    v30_reg = json.loads((ROOT_DIR / "config" / "registry_v30_15b_25gb.json").read_text(encoding="utf-8"))
    specs = build_v30_specs(ROOT_DIR)
    spec_names = [sp["expert"] for sp in specs]

    assert len(specs) == 14
    assert len(set(spec_names)) == 14
    assert set(spec_names) == set(v30_reg["experts"].keys())

    for sp in specs:
        assert sp["inputs"], f"Expected non-empty inputs for {sp['expert']}"
        if (ROOT_DIR / "data" / "train_v5").exists():
            for p in sp["inputs"]:
                assert p.exists(), f"Missing dataset file for {sp['expert']}: {p}"


def test_loader_memory_footprint_counts_bnb_quant_state() -> None:
    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = torch.zeros(1024, dtype=torch.uint8)
            p = torch.nn.Parameter(w, requires_grad=False)
            p.quant_state = SimpleNamespace(
                absmax=torch.zeros(64, dtype=torch.float32),  # 256 B
                code=torch.zeros(16, dtype=torch.float32),    # 64 B
                offset=torch.zeros(1, dtype=torch.float32),   # 4 B
                state2=SimpleNamespace(
                    absmax=torch.zeros(8, dtype=torch.float32),  # 32 B
                    code=torch.zeros(16, dtype=torch.float32),   # 64 B
                ),
            )
            self.register_parameter("weight", p)

    reg = NCMModelRegistry(str(ROOT_DIR / "config" / "registry_v30_15b_25gb.json"), device="cpu")
    dummy = _DummyModel()
    cfg = NCMConfig(domain_name="pool_coder_15b", seq_len=512, vocab_size=100, scales=(2, 4), dim=64)
    reg.pools["pool_coder_15b"] = LatentPoolSpec(
        pool_id="pool_coder_15b",
        tokenizer=None,
        tokenizer_sha256="hf_pretrained",
        vq_model=None,
        vq_sha256="hf_pretrained",
        vq_config=cfg,
        backend="hf_lora",
        hf_model=dummy,
    )
    expected_bytes = 1024 + 256 + 64 + 4 + 32 + 64
    assert abs(reg.get_memory_footprint_gb() - (expected_bytes / (1024 ** 3))) < 1e-12


def test_maybe_cast_adapter_dtype_only_casts_lora_params() -> None:
    class _DummyPeft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.lora_A_default = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.lora_B_default = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

    m = _DummyPeft()
    NCMModelRegistry._maybe_cast_adapter_dtype(m, "bfloat16")
    assert m.base_weight.dtype == torch.float32
    assert m.lora_A_default.dtype == torch.bfloat16
    assert m.lora_B_default.dtype == torch.bfloat16


def test_dynamic_vram_ceiling_in_health_and_signoff_gates(tmp_path: Path, monkeypatch) -> None:
    import inspect
    from fastapi.testclient import TestClient

    from qaqc import run_signoff_gate4_gate5 as signoff_mod
    from runtime.server.api import create_app

    # 1. /health reports max_vram_gb from registry
    reg_file = tmp_path / "dummy_25gb_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "runtime_version": "3.0.0",
                "max_vram_gb": 2.5,
                "pools": {},
                "experts": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("NCM_BENCHMARK_MODE", "1")
    app = create_app(registry_path=str(reg_file), knowledge_db_path=str(tmp_path / "dummy.db"))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["max_vram_gb"] == 2.5

    # 2. Gate 4/5 sign-off accepts dynamic max_vram_gb and no longer hardcodes < 1.50
    sig = inspect.signature(signoff_mod.run_signoff)
    assert "max_vram_gb" in sig.parameters
    src = (ROOT_DIR / "qaqc" / "run_signoff_gate4_gate5.py").read_text(encoding="utf-8")
    assert "mem_after < 1.50" not in src
    gate3_src = (ROOT_DIR / "qaqc" / "run_qaqc_gates.py").read_text(encoding="utf-8")
    assert "reg.get_memory_footprint_gb() < 1.5" not in gate3_src
