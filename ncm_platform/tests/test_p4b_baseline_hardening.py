"""Regression suite verifying P4B closeout baseline hardening (P4B-F5, P4B-F4, P4B-F1/F2/F3)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

from peft import LoraConfig, TaskType, get_peft_model
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_p3_specialist_qualification import build_sme_retrieval_kb  # noqa: E402
from benchmarks.run_p4b_pilot_increment import (  # noqa: E402
    compact_ast_safe_sme_header,
    load_blind_18,
)
from runtime.engine.loader import CheckpointParityError, NCMModelRegistry  # noqa: E402
from runtime.engine.mixture_orchestrator import (  # noqa: E402
    MixtureOfSpecialistsOrchestrator,
    _extract_explicit_fn_signature,
    _is_single_function_goal,
    _route_single_function_expert,
)
from tests._test_helpers import load_or_build_test_tokenizer  # noqa: E402
from training.specialist_factory import RetrievalBackedSMEHelper  # noqa: E402


def _build_tiny_hf_registry(ws: Path) -> Dict[str, Path]:
    base_dir = ws / "base"
    ad_core = ws / "ad_core"
    ad_math = ws / "ad_math"
    ad_regex = ws / "ad_regex"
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
    for ad_dir in (ad_core, ad_math, ad_regex):
        pm = get_peft_model(
            Qwen2ForCausalLM(cfg),
            LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
        )
        pm.save_pretrained(str(ad_dir))

    reg_path = ws / "registry.json"
    reg_cfg = {
        "runtime_version": "3.2.0",
        "max_vram_gb": 1.5,
        "pools": {"p": {"enabled": True, "backend": "hf_lora", "base_model": str(base_dir), "seq_len": 128}},
        "experts": {
            "core": {"enabled": True, "pool": "p", "adapter_path": str(ad_core), "verifier": "python_ast_exec", "default_temperature": 0.0},
            "math_pot": {"enabled": True, "pool": "p", "adapter_path": str(ad_math), "verifier": "python_ast_exec", "default_temperature": 0.0},
        },
    }
    reg_path.write_text(json.dumps(reg_cfg), encoding="utf-8")
    return {
        "base": base_dir,
        "ad_core": ad_core,
        "ad_math": ad_math,
        "ad_regex": ad_regex,
        "registry": reg_path,
    }


def test_p4b_f5_in_place_hf_lora_reload_reuses_backbone_and_handles_diffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _build_tiny_hf_registry(tmp_path)
    reg = NCMModelRegistry(str(paths["registry"]), device="cpu")

    pool_load_calls = 0
    orig_load_hf = reg._load_hf_lora_pool

    def _counted_load_hf(pool_id: str, pool_cfg: Dict[str, Any]):
        nonlocal pool_load_calls
        pool_load_calls += 1
        return orig_load_hf(pool_id, pool_cfg)

    monkeypatch.setattr(reg, "_load_hf_lora_pool", _counted_load_hf)
    reg.load_all()
    assert pool_load_calls == 1
    first_pool = reg.pools["p"]
    first_hf_model = first_pool.hf_model
    assert set(reg.experts.keys()) == {"core", "math_pot"}

    # Staged identical-backbone probe + rollback back to original must reuse the live backbone (zero secondary backbone load)
    staged_path = tmp_path / "staged_probe.json"
    staged_cfg = json.loads(paths["registry"].read_text(encoding="utf-8"))
    staged_cfg["p4b_staged_probe"] = True
    staged_path.write_text(json.dumps(staged_cfg), encoding="utf-8")

    res_staged = reg.reload_from_path(str(staged_path))
    assert pool_load_calls == 1
    assert reg.pools["p"] is first_pool
    assert reg.pools["p"].hf_model is first_hf_model
    assert res_staged["loaded_experts"] == ["core", "math_pot"]

    res_rollback = reg.reload_from_path(str(paths["registry"]))
    assert pool_load_calls == 1
    assert reg.pools["p"].hf_model is first_hf_model
    assert res_rollback["loaded_experts"] == ["core", "math_pot"]

    # Diff reload adding regex_parsing and removing math_pot reuses pool + updates mounted PEFT adapters
    diff_path = tmp_path / "diff_registry.json"
    diff_cfg = json.loads(paths["registry"].read_text(encoding="utf-8"))
    diff_cfg["experts"] = {
        "core": diff_cfg["experts"]["core"],
        "regex_parsing": {
            "enabled": True,
            "pool": "p",
            "adapter_path": str(paths["ad_regex"]),
            "verifier": "python_ast_exec",
            "default_temperature": 0.0,
        },
    }
    diff_path.write_text(json.dumps(diff_cfg), encoding="utf-8")
    res_diff = reg.reload_from_path(str(diff_path))
    assert pool_load_calls == 1
    assert reg.pools["p"].hf_model is first_hf_model
    assert res_diff["loaded_experts"] == ["core", "regex_parsing"]
    assert set(reg.pools["p"].hf_model.peft_config.keys()) == {"core", "regex_parsing"}

    # Same-path adapter corruption must still be caught by content digest without mutating live adapters
    (paths["ad_regex"] / "adapter_model.safetensors").write_bytes(b"corrupted-weights")
    with pytest.raises(Exception):
        reg.load_all()
    assert reg.pools["p"].hf_model is first_hf_model
    assert set(reg.experts.keys()) == {"core", "regex_parsing"}
    assert set(reg.pools["p"].hf_model.peft_config.keys()) == {"core", "regex_parsing"}

    # VRAM budget violation during in-place reload must reject before mutating live adapters
    over_path = tmp_path / "over_budget.json"
    over_cfg = json.loads(paths["registry"].read_text(encoding="utf-8"))
    over_cfg["max_vram_gb"] = 1e-6
    over_path.write_text(json.dumps(over_cfg), encoding="utf-8")
    with pytest.raises(CheckpointParityError):
        reg.reload_from_path(str(over_path))
    assert reg.registry_path == diff_path.resolve()
    assert set(reg.experts.keys()) == {"core", "regex_parsing"}


def test_p4b_f4_sme_retrieval_precision_and_clean_control_abstention() -> None:
    helper = RetrievalBackedSMEHelper(build_sme_retrieval_kb())
    cases = [c for c in load_blind_18() if c["family"] == "pilot_sme_ast_safe"]
    assert len(cases) == 6

    hits_by_id: Dict[str, List[str]] = {}
    for case in cases:
        hdr, hits = compact_ast_safe_sme_header(case, helper)
        hits_by_id[case["id"]] = hits
        if case.get("is_clean_control"):
            assert hits == [], f"Clean control {case['id']} must abstain from SME hints"
            assert hdr == case["header"]
        elif hits:
            assert hdr.startswith("# Hint: ")
            assert hdr.endswith(case["header"])

    # Defect cases with domain overlap retrieve relevant SME patterns cleanly
    assert hits_by_id["P4B-SME-01"] in (["SME-PAT-PROVENANCE"], ["SME-PAT-ROLLBACK"])
    assert hits_by_id["P4B-SME-02"] == ["SME-PAT-BOUNDARY"]
    assert hits_by_id["P4B-SME-05"] == []
    assert hits_by_id["P4B-SME-06"] == []

    # Direct string heuristic check when explicit clean control tag is in query/header
    assert helper.is_clean_control_query("# Pytest: verify helper (clean control).") is True
    assert helper.is_clean_control_query("def clean_p4b_fn():") is True
    raw_hdr = "# Pytest: Test clean helper (clean control).\ndef test_clean_helper():"
    out_hdr, out_hits = helper.augment_header_compact(raw_hdr, raw_hdr)
    assert out_hits == []
    assert out_hdr == raw_hdr

    # Unrelated generic query below threshold abstains rather than injecting noisy hints
    weak_hdr = "# Pytest: Test format_greeting(name).\ndef test_format_greeting():"
    out_weak, weak_hits = helper.augment_header_compact(weak_hdr, "pilot_sme_ast_safe format_greeting", min_score=0.15)
    assert weak_hits == []
    assert out_weak == weak_hdr


def test_p4b_f1_orchestrator_single_fn_signatures_routing_and_tag_hygiene() -> None:
    cases = [c for c in load_blind_18() if c["family"] != "pilot_sme_ast_safe"]
    assert len(cases) == 12

    avail = {
        "task_planner_router",
        "core",
        "regex_parsing",
        "structured_data_extract",
        "security_sast_hardening",
        "bugfix_diff_patch",
        "data",
        "scimath",
        "code_review_critique",
    }

    class _SpyEngine:
        def __init__(self) -> None:
            self.planner_calls = 0

        class _Reg:
            experts = {name: SimpleNamespace(pool_id="p") for name in avail}

        registry = _Reg()

        def pack_header_condition(self, expert_name: str, header: str, num_candidates: int = 1):
            return SimpleNamespace(expert=expert_name, prompt_text=header)

        def generate_candidates(self, expert_name: str, cond_tokens, unit_tests=None, temperature=None, enable_branching=True):
            if expert_name == "task_planner_router":
                self.planner_calls += 1
            return SimpleNamespace(code=cond_tokens.prompt_text, ast_valid=True, tests_passed=True, error=None, latency_ms=1.0)

    eng = _SpyEngine()
    orch = MixtureOfSpecialistsOrchestrator(eng)

    for case in cases:
        goal = case["goal"]
        fn_name = case["fn_name"]
        assert _is_single_function_goal(goal) is True, f"Expected single-fn routing for {case['id']}"

        sig = _extract_explicit_fn_signature("", goal)
        assert sig is not None, f"Failed to extract signature for {case['id']}"
        assert sig[0] == fn_name, f"{case['id']}: got {sig[0]!r}, expected {fn_name!r}"

        steps, raw_plan, valid, err = orch.plan_goal(goal)
        assert valid is True and err is None
        assert len(steps) == 1
        assert "single_function_deterministic" in raw_plan

        routed_exp = steps[0]["expert"]
        prompt = orch.build_step_prompt(steps[0], {}, {}, goal)
        assert f"[{case['id']}]" not in prompt, f"Benchmark ID leaked into prompt for {case['id']}"
        assert f"def {fn_name}(" in prompt, f"Signature def missing from prompt for {case['id']}"

        if case["id"] in ("P4B-CLI-05", "P4B-RWR-04"):
            assert routed_exp == "regex_parsing"
        elif case["id"] == "P4B-CLI-02":
            assert routed_exp == "structured_data_extract"
            assert "import json" in prompt
        elif case["id"] in ("P4B-RWR-02", "P4B-RWR-06"):
            assert routed_exp == "security_sast_hardening"
        if case["id"] == "P4B-CLI-04":
            assert "import hashlib" in prompt
        if case["id"] == "P4B-RWR-06":
            assert "from pathlib import Path, PureWindowsPath" in prompt

    assert eng.planner_calls == 0

    # Multi-step goals must still invoke task_planner_router
    assert _is_single_function_goal("Define OrderItem(sku: str) then build POST /orders FastAPI endpoint and review") is False
    _ = orch.plan_goal("Define OrderItem(sku: str) then build POST /orders FastAPI endpoint and review")
    assert eng.planner_calls == 1
    assert _route_single_function_expert("Write a pandas helper def summarize_rows(rows):", avail) == "data"
