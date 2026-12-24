"""Focused regression tests for fail-closed anchor verification and generation telemetry."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import torch

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from benchmarks.run_backbone_pilot_eval import load_cases
from benchmarks.run_role_qualification_eval import (
    build_role_scratch_registry,
    validate_anchor_cases,
    verify_role_reload,
)
from runtime.engine.inference import GenerationResponse, HFTextCondition, NCMInferenceEngine
from runtime.engine.loader import ExpertSpec


def test_validate_anchor_cases_fails_on_empty_and_filtered_files(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("[]\n", encoding="utf-8")
    loaded_empty = load_cases(empty_file, "core")
    assert loaded_empty == []
    with pytest.raises(ValueError, match="empty or missing anchor_cases"):
        validate_anchor_cases("core", loaded_empty)

    wrong_domain = tmp_path / "wrong_domain.json"
    wrong_domain.write_text(
        json.dumps([{"id": "X-1", "domain": "data", "header": "def f():", "public_unit_tests": ["assert True"]}]),
        encoding="utf-8",
    )
    loaded_filtered = load_cases(wrong_domain, "core")
    assert loaded_filtered == []
    with pytest.raises(ValueError, match="empty or missing anchor_cases"):
        validate_anchor_cases("core", loaded_filtered)

    no_tests = [{"id": "C-1", "domain": "core", "header": "def f():", "public_unit_tests": []}]
    with pytest.raises(ValueError, match="0 runnable cases"):
        validate_anchor_cases("core", no_tests)


def test_verify_role_reload_requires_nonempty_anchor_and_checks_anchor_identity() -> None:
    class _FakeModel:
        peft_config = {"algo_competitive": {}, "core": {}}

    class _FakeRegistry:
        registry_path = Path("fake_registry.json")

        def __init__(self) -> None:
            self.model = _FakeModel()
            self.pools = {"qual_pool": SimpleNamespace(hf_model=self.model)}

        def reload_from_path(self, _path: Path) -> None:
            return None

    class _FakeEngine:
        def __init__(self, post_anchor_expert: str) -> None:
            self.calls: List[str] = []
            self.post_anchor_expert = post_anchor_expert

        def pack_header_condition(self, _dom: str, header: str, num_candidates: int = 1) -> HFTextCondition:
            return HFTextCondition(prompt_text=header, prefix_text=header, num_candidates=num_candidates)

        def generate_candidates(self, dom: str, _cond: Any, **_kwargs: Any) -> GenerationResponse:
            self.calls.append(dom)
            # Second call to anchor happens post-reload
            executed = dom
            if dom == "core" and self.calls.count("core") >= 2:
                executed = self.post_anchor_expert
            return GenerationResponse(
                code="def f():\n    return 1\n",
                ast_valid=True,
                tests_passed=True,
                error=None,
                entropy_score=0.0,
                branched_to=None,
                latency_ms=1.0,
                candidate_index=0,
                pool_id="qual_pool",
                executed_expert=executed,
            )

    role_cases = [{"id": "A-1", "domain": "algo_competitive", "header": "def f():", "public_unit_tests": ["assert True"]}]
    anchor_cases = [{"id": "C-1", "domain": "core", "header": "def g():", "public_unit_tests": ["assert True"]}]

    # Fail closed when anchor_cases is empty
    with pytest.raises(ValueError, match="empty or missing anchor_cases"):
        verify_role_reload(
            _FakeRegistry(),  # type: ignore[arg-type]
            _FakeEngine("core"),  # type: ignore[arg-type]
            "algo_competitive",
            role_cases,
            anchor_role="core",
            anchor_cases=[],
        )

    # Mismatched post-reload anchor identity must fail ok + identity_ok
    bad = verify_role_reload(
        _FakeRegistry(),  # type: ignore[arg-type]
        _FakeEngine("algo_competitive"),  # type: ignore[arg-type]
        "algo_competitive",
        role_cases,
        anchor_role="core",
        anchor_cases=anchor_cases,
    )
    assert bad["ok"] is False
    assert bad["identity_ok"] is False
    assert bad["post_reload_anchor_expert"] == "algo_competitive"
    assert bad["post_reload_anchor_passed"] is False

    # Matching identity passes both identity_ok and functional_ok
    good = verify_role_reload(
        _FakeRegistry(),  # type: ignore[arg-type]
        _FakeEngine("core"),  # type: ignore[arg-type]
        "algo_competitive",
        role_cases,
        anchor_role="core",
        anchor_cases=anchor_cases,
    )
    assert good["ok"] is True
    assert good["identity_ok"] is True
    assert good["functional_ok"] is True
    assert good["post_reload_anchor_expert"] == "core"


def test_generation_telemetry_records_eos_length_cap_and_boundary_stop() -> None:
    class _FakeBatch(dict):
        def to(self, _device: Any) -> "_FakeBatch":
            return self

    class _FakeTok:
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = None

        def convert_tokens_to_ids(self, _tok: str) -> None:
            return None

        def __call__(self, _text: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> _FakeBatch:
            return _FakeBatch({
                "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            })

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return "\n    return 1\n"

    class _FakeHFModel:
        def __init__(self, gen_tokens: List[int]) -> None:
            self.gen_tokens = gen_tokens
            self.last_max_new: int = 0

        def generate(self, **kwargs: Any) -> torch.Tensor:
            self.last_max_new = int(kwargs["max_new_tokens"])
            inp = kwargs["input_ids"]
            tail = torch.tensor([self.gen_tokens], dtype=inp.dtype, device=inp.device)
            return torch.cat([inp, tail], dim=1)

    fake_reg = SimpleNamespace(device="cpu")
    engine = NCMInferenceEngine(fake_reg)  # type: ignore[arg-type]
    cond = HFTextCondition(prompt_text="def f():", prefix_text="def f():", num_candidates=1)

    # Case 1: length_cap hit with explicit max_new_tokens=24
    model_cap = _FakeHFModel([5] * 24)
    pool_cap = SimpleNamespace(hf_model=model_cap, hf_tokenizer=_FakeTok(), lock=threading.RLock())
    exp_cap = ExpertSpec(
        name="algo_competitive",
        pool_id="qual_pool",
        model=None,
        verifier_type="python_ast_exec",
        default_temperature=0.0,
        fallback_expert=None,
        description="",
        max_new_tokens=24,
    )
    engine._generate_hf_lora_candidates(exp_cap, pool_cap, cond, temperature=0.0, num_candidates=1)  # type: ignore[arg-type]
    assert model_cap.last_max_new == 24
    st_cap = engine._last_hf_generation_stats[0]
    assert st_cap["prompt_tokens"] == 4  # BOS + 3 tokens
    assert st_cap["output_tokens"] == 24
    assert st_cap["max_new_tokens"] == 24
    assert st_cap["stop_reason"] == "length_cap"

    # Case 2: EOS hit before max_new_tokens
    model_eos = _FakeHFModel([5, 6, 2, 0, 0])
    pool_eos = SimpleNamespace(hf_model=model_eos, hf_tokenizer=_FakeTok(), lock=threading.RLock())
    engine._generate_hf_lora_candidates(exp_cap, pool_eos, cond, temperature=0.0, num_candidates=1)  # type: ignore[arg-type]
    st_eos = engine._last_hf_generation_stats[0]
    assert st_eos["output_tokens"] == 3
    assert st_eos["stop_reason"] == "eos"

    # Case 3: boundary stop before max_new_tokens and without EOS
    model_bnd = _FakeHFModel([5, 6, 7])
    pool_bnd = SimpleNamespace(hf_model=model_bnd, hf_tokenizer=_FakeTok(), lock=threading.RLock())
    engine._generate_hf_lora_candidates(exp_cap, pool_bnd, cond, temperature=0.0, num_candidates=1)  # type: ignore[arg-type]
    st_bnd = engine._last_hf_generation_stats[0]
    assert st_bnd["output_tokens"] == 3
    assert st_bnd["stop_reason"] == "boundary_stop"


def test_build_role_scratch_registry_includes_max_new_tokens() -> None:
    reg = build_role_scratch_registry(
        role="algo_competitive",
        verifier="python_ast_exec",
        default_temperature=0.35,
        base_model="google/gemma-4-E2B-it",
        revision="rev1",
        quantization="4bit",
        fix_mistral_regex=False,
        adapter_path=None,
        max_new_tokens=256,
    )
    assert reg["experts"]["algo_competitive"]["max_new_tokens"] == 256


def test_evaluate_domain_blind_dispatches_non_python_domain_verifier() -> None:
    from benchmarks.run_backbone_pilot_eval import evaluate_domain_blind

    class _FakeReg:
        def get_expert(self, name: str) -> ExpertSpec:
            return ExpertSpec(
                name=name,
                pool_id="qual_pool",
                model=None,
                verifier_type="logic_qa",
                default_temperature=0.2,
                fallback_expert=None,
                description="",
            )

    class _FakeEngine:
        def __init__(self) -> None:
            self.registry = _FakeReg()

        def pack_header_condition(self, _dom: str, header: str, num_candidates: int = 1) -> HFTextCondition:
            return HFTextCondition(prompt_text=header, prefix_text=header, num_candidates=num_candidates)

        def generate_candidates(self, dom: str, _cond: Any, **_kwargs: Any) -> GenerationResponse:
            return GenerationResponse(
                code="Premise 1: All A are B.\nReasoning: Therefore Yes.\n#### Yes",
                ast_valid=True,
                tests_passed=True,
                error=None,
                entropy_score=0.0,
                branched_to=None,
                latency_ms=1.0,
                candidate_index=0,
                pool_id="qual_pool",
                executed_expert=dom,
            )

    cases = [
        {
            "id": "L-1",
            "domain": "logic_reasoner",
            "header": "Premise 1: All A are B.\nReasoning:",
            "public_unit_tests": [],
            "hidden_unit_tests": ["expected:Yes"],
        },
        {
            "id": "L-2",
            "domain": "logic_reasoner",
            "header": "Premise 1: All A are B.\nReasoning:",
            "public_unit_tests": [],
            "hidden_unit_tests": ["expected:No"],
        },
    ]
    res = evaluate_domain_blind(_FakeEngine(), "logic_reasoner", cases, num_candidates=1, seed=42, blind_post_selection=True)  # type: ignore[arg-type]
    assert res["selected_hidden_pass"] == 1
    assert res["cases"][0]["selected_hidden_pass"] is True
    assert res["cases"][1]["selected_hidden_pass"] is False


def test_godot_headless_opt_in_fails_closed_when_binary_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from runtime.engine.verifiers import run_domain_verifier

    monkeypatch.setenv("NCM_GODOT_HEADLESS", "1")
    monkeypatch.setenv("NCM_GODOT_BIN", r"C:\NonExistent\godot_missing.exe")
    code = "extends Node2D\n\nfunc ok() -> int:\n\treturn 1\n"
    res = run_domain_verifier("gdscript_static_headless", code)
    assert res.ast_valid is False
    assert res.tests_passed is False
    assert "GodotHeadlessUnavailable" in str(res.error)


def test_evaluate_domain_blind_dispatches_web_ui_required_selectors() -> None:
    from benchmarks.run_backbone_pilot_eval import evaluate_domain_blind

    class _FakeReg:
        def get_expert(self, name: str) -> ExpertSpec:
            return ExpertSpec(
                name=name,
                pool_id="qual_pool",
                model=None,
                verifier_type="web_ui",
                default_temperature=0.4,
                fallback_expert=None,
                description="",
            )

    class _FakeEngine:
        def __init__(self) -> None:
            self.registry = _FakeReg()

        def pack_header_condition(self, _dom: str, header: str, num_candidates: int = 1) -> HFTextCondition:
            return HFTextCondition(prompt_text=header, prefix_text=header, num_candidates=num_candidates)

        def generate_candidates(self, dom: str, _cond: Any, **_kwargs: Any) -> GenerationResponse:
            return GenerationResponse(
                code='<div class="card"><h2 class="title">Hi</h2></div>',
                ast_valid=True,
                tests_passed=True,
                error=None,
                entropy_score=0.0,
                branched_to=None,
                latency_ms=1.0,
                candidate_index=0,
                pool_id="qual_pool",
                executed_expert=dom,
            )

    cases = [
        {"id": "W-1", "domain": "web_ui", "header": '<div class="card">', "public_unit_tests": [".card"], "hidden_unit_tests": [".title"]},
        {"id": "W-2", "domain": "web_ui", "header": '<div class="card">', "public_unit_tests": [".card"], "hidden_unit_tests": [".missing-btn"]},
    ]
    res = evaluate_domain_blind(_FakeEngine(), "web_ui", cases, num_candidates=1, seed=42, blind_post_selection=True)  # type: ignore[arg-type]
    assert res["selected_hidden_pass"] == 1
    assert res["cases"][0]["selected_hidden_pass"] is True
    assert res["cases"][1]["selected_hidden_pass"] is False

