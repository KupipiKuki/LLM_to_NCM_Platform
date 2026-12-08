"""Offline unit tests for MixtureOfSpecialistsOrchestrator, /v1/ncm/orchestrate, and _ensure_active_adapter."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.inference import GenerationResponse, HFTextCondition, NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry
from runtime.engine.mixture_orchestrator import MixtureOfSpecialistsOrchestrator
from runtime.server.api_orchestrator_route import create_orchestrator_router
from runtime.telemetry.knowledge_db import NCMKnowledgeDB


class _StubRegistry:
    def __init__(self, experts: set[str]) -> None:
        self.experts = {
            name: SimpleNamespace(name=name, pool_id="pool_b_hf", adapter_name=name)
            for name in experts
        }

    def get_expert(self, name: str) -> Any:
        return self.experts[name]


class _MockMixtureEngine:
    def __init__(self, experts: Optional[set[str]] = None, fail_first_test_step: bool = False) -> None:
        self.registry = _StubRegistry(
            experts
            or {
                "task_planner_router",
                "api_schema_contracts",
                "fastapi_backend",
                "unit_test_synth",
                "code_review_critique",
                "core",
            }
        )
        self.fail_first_test_step = fail_first_test_step
        self.calls: List[tuple[str, str]] = []

    def pack_header_condition(self, expert_name: str, header: str, num_candidates: int = 4) -> HFTextCondition:
        return HFTextCondition(
            prompt_text=header,
            prefix_text=header,
            suffix_text="",
            num_candidates=num_candidates,
            is_infill=False,
        )

    def generate_candidates(
        self,
        expert_name: str,
        cond_tokens: HFTextCondition,
        unit_tests: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        enable_branching: bool = True,
        required_selectors: Optional[List[str]] = None,
    ) -> GenerationResponse:
        prompt = cond_tokens.prompt_text
        self.calls.append((expert_name, prompt))

        if expert_name == "task_planner_router":
            dag = {
                "steps": [
                    {"id": "s1", "expert": "api_schema_contracts", "depends_on": [], "subtask": "Define order model"},
                    {"id": "s2", "expert": "fastapi_backend", "depends_on": ["s1"], "subtask": "Build POST /orders"},
                    {"id": "s3", "expert": "unit_test_synth", "depends_on": ["s2"], "subtask": "Add API pytest suite"},
                    {"id": "s4", "expert": "code_review_critique", "depends_on": ["s2", "s3"], "subtask": "Review generated API"},
                ]
            }
            return GenerationResponse(
                code=f"{prompt}\n{json.dumps(dag)}",
                ast_valid=True,
                tests_passed=True,
                error=None,
                entropy_score=0.05,
                branched_to=None,
                latency_ms=12.0,
                candidate_index=0,
                pool_id="pool_b_hf",
            )

        if expert_name == "api_schema_contracts":
            code = f"{prompt}\n    qty: int = Field(ge=1)"
            return GenerationResponse(code, True, True, None, 0.1, None, 10.0, 0, "pool_b_hf")

        if expert_name == "fastapi_backend":
            code = f"{prompt}\n@app.post('/orders')\ndef create_order(req: DefineOrderModelModel):\n    return {{'ok': req.qty}}"
            return GenerationResponse(code, True, True, None, 0.1, None, 10.0, 0, "pool_b_hf")

        if expert_name == "unit_test_synth":
            if self.fail_first_test_step and "Previous attempt failed with:" not in prompt:
                return GenerationResponse(
                    f"{prompt}\n    assert False",
                    True,
                    False,
                    "AssertionError: bad order status",
                    0.2,
                    None,
                    11.0,
                    0,
                    "pool_b_hf",
                )
            code = f"{prompt}\n    assert 1 + 1 == 2\n    assert len('ok') == 2"
            return GenerationResponse(code, True, True, None, 0.1, None, 11.0, 0, "pool_b_hf")

        if expert_name == "code_review_critique":
            verdict = json.dumps({"verdict": "PASS", "severity": "NONE", "issues": []})
            return GenerationResponse(f"{prompt}\n{verdict}", True, True, None, 0.05, None, 8.0, 0, "pool_b_hf")

        return GenerationResponse(f"{prompt}\n    return 42", True, True, None, 0.1, None, 5.0, 0, "pool_b_hf")


def test_topological_sort_diamond_and_errors() -> None:
    steps = [
        {"id": "s4", "expert": "code_review_critique", "depends_on": ["s2", "s3"], "subtask": "Review"},
        {"id": "s2", "expert": "fastapi_backend", "depends_on": ["s1"], "subtask": "API"},
        {"id": "s3", "expert": "unit_test_synth", "depends_on": ["s1"], "subtask": "Tests"},
        {"id": "s1", "expert": "api_schema_contracts", "depends_on": [], "subtask": "Schema"},
    ]
    ordered = MixtureOfSpecialistsOrchestrator.topological_sort(steps)
    ids = [s["id"] for s in ordered]
    assert ids[0] == "s1"
    assert ids[-1] == "s4"
    assert set(ids[1:3]) == {"s2", "s3"}

    with pytest.raises(ValueError, match="cycle"):
        MixtureOfSpecialistsOrchestrator.topological_sort([
            {"id": "a", "depends_on": ["b"]},
            {"id": "b", "depends_on": ["a"]},
        ])

    with pytest.raises(ValueError, match="unknown"):
        MixtureOfSpecialistsOrchestrator.topological_sort([
            {"id": "a", "depends_on": ["missing"]},
        ])


def test_orchestrator_4step_dag_chaining_and_retry() -> None:
    engine = _MockMixtureEngine(fail_first_test_step=True)
    orch = MixtureOfSpecialistsOrchestrator(engine)
    outcome = orch.execute_goal(
        goal="Build orders API, pytest tests, and review",
        num_candidates=2,
        max_retries_per_step=2,
    )
    assert outcome.plan_valid is True
    assert outcome.success is True
    assert [r.step_id for r in outcome.step_results] == ["s1", "s2", "s3", "s4"]
    assert outcome.final_review == {"verdict": "PASS", "severity": "NONE", "issues": []}

    # s2 must receive s1's Python model in its prompt; s3 must retry after s3 failure feedback
    s2_res, s3_res, s4_res = outcome.step_results[1], outcome.step_results[2], outcome.step_results[3]
    assert "DefineOrderModelModel" in s2_res.prompt
    assert s3_res.attempts == 2
    assert "Previous attempt failed with: AssertionError: bad order status" in s3_res.prompt
    assert "# Code Review:" in s4_res.prompt and "# JSON Verdict:" in s4_res.prompt


def test_orchestrator_cross_language_chaining_strips_nested_upstream_headers() -> None:
    engine = _MockMixtureEngine(experts={"task_planner_router", "regex_parsing", "sql_analytics", "data"})
    orch = MixtureOfSpecialistsOrchestrator(engine)
    out = orch.execute_goal(
        goal="Regex -> SQL -> Data chain",
        override_steps=[
            {"id": "s1", "expert": "regex_parsing", "depends_on": [], "subtask": "Extract tokens"},
            {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Aggregate rows"},
            {"id": "s3", "expert": "data", "depends_on": ["s2"], "subtask": "Compute pandas KPIs"},
        ],
    )
    assert out.success is True
    s3_prompt = out.step_results[2].prompt
    assert "# -- Upstream context:" not in s3_prompt
    assert "# -- SQL:" in s3_prompt


def test_orchestrator_final_review_and_legacy_fallback() -> None:
    # Final review runs when requested and not already the terminal step
    engine = _MockMixtureEngine()
    orch = MixtureOfSpecialistsOrchestrator(engine)
    out_rev = orch.execute_goal(
        goal="Run schema only",
        override_steps=[{"id": "s1", "expert": "api_schema_contracts", "depends_on": [], "subtask": "Define schema"}],
        run_final_review=True,
    )
    assert out_rev.success is True
    assert out_rev.final_review == {"verdict": "PASS", "severity": "NONE", "issues": []}
    assert "code_review_critique" in out_rev.experts_used

    # Legacy registry without task_planner_router falls back cleanly to single routed step
    legacy_engine = _MockMixtureEngine(experts={"core"})
    legacy_orch = MixtureOfSpecialistsOrchestrator(legacy_engine)
    out_leg = legacy_orch.execute_goal(goal="def add(a, b): return a + b")
    assert out_leg.plan_valid is True
    assert out_leg.success is True
    assert len(out_leg.step_results) == 1
    assert out_leg.step_results[0].expert == "core"


def test_orchestrate_fastapi_route_and_zero_pollution(tmp_path: Path) -> None:
    engine = _MockMixtureEngine()
    db = NCMKnowledgeDB(str(tmp_path / "test_kb.db"))
    app = FastAPI()
    app.include_router(
        create_orchestrator_router(
            get_engine=lambda: engine,
            get_db=lambda: db,
            should_log_fn=lambda req, _db: req.headers.get("X-NCM-No-Log", "") != "1",
        )
    )
    client = TestClient(app)

    resp_nolog = client.post(
        "/v1/ncm/orchestrate",
        json={"goal": "Build order API and review", "num_candidates": 2},
        headers={"X-NCM-No-Log": "1"},
    )
    assert resp_nolog.status_code == 200
    body = resp_nolog.json()
    assert body["success"] is True
    assert len(body["step_results"]) == 4
    assert db.get_summary_stats()["invocations"] == 0

    resp_log = client.post(
        "/v1/ncm/orchestrate",
        json={"goal": "Build order API and review", "num_candidates": 2},
    )
    assert resp_log.status_code == 200
    assert db.get_summary_stats()["invocations"] == 4


def test_ensure_active_adapter_skips_redundant_peft_walks() -> None:
    class _FakePeft:
        def __init__(self, active: List[str]) -> None:
            self.active_adapters = active
            self.active_adapter = active[0] if active else None
            self.set_calls: List[str] = []

        def set_adapter(self, name: str) -> None:
            self.set_calls.append(name)
            self.active_adapters = [name]
            self.active_adapter = name

    fake = _FakePeft(["core"])
    assert NCMInferenceEngine._ensure_active_adapter(fake, "core") is False
    assert fake.set_calls == []

    assert NCMInferenceEngine._ensure_active_adapter(fake, "scimath") is True
    assert fake.set_calls == ["scimath"]

    assert NCMInferenceEngine._ensure_active_adapter(fake, "scimath") is False
    assert fake.set_calls == ["scimath"]


def test_ensure_active_adapter_fast_tuner_layer_and_cache_invalidation() -> None:
    from peft.tuners.tuners_utils import BaseTunerLayer

    class _StubTunerLayer(nn.Module, BaseTunerLayer):
        def __init__(self) -> None:
            super().__init__()
            self._active_adapter = ["core"]
            self.merged_adapters: List[str] = []

    class _FastPeftModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tuner = _StubTunerLayer()
            self.base_model = SimpleNamespace(active_adapter="core")
            self.active_adapter = "core"
            self.peft_config = {
                "core": SimpleNamespace(is_prompt_learning=False),
                "scimath": SimpleNamespace(is_prompt_learning=False),
                "sql_analytics": SimpleNamespace(is_prompt_learning=False),
            }
            self.set_calls: List[tuple[str, bool]] = []

        @property
        def active_adapters(self) -> List[str]:
            return [self.active_adapter]

        def set_adapter(self, adapter_name: str, inference_mode: bool = False) -> None:
            self.set_calls.append((adapter_name, inference_mode))
            self.active_adapter = adapter_name
            self.base_model.active_adapter = adapter_name
            self.tuner._active_adapter = [adapter_name]

    model = _FastPeftModel()
    model.eval()

    # Fast path switches active adapters without invoking set_adapter()
    assert NCMInferenceEngine._ensure_active_adapter(model, "scimath") is True
    assert model.set_calls == []
    assert model.active_adapter == "scimath"
    assert model.base_model.active_adapter == "scimath"
    assert model.tuner._active_adapter == ["scimath"]
    assert hasattr(model, "_ncm_fast_tuner_layers")

    # Calling again with same adapter is an instant no-op
    assert NCMInferenceEngine._ensure_active_adapter(model, "scimath") is False
    assert model.set_calls == []

    # Cache invalidation clears cached tuner list and restores eval mode
    NCMModelRegistry._invalidate_fast_adapter_cache(model)
    assert not hasattr(model, "_ncm_fast_tuner_layers")

    # Training mode falls back safely to PEFT set_adapter(..., inference_mode=True)
    model.train()
    assert NCMInferenceEngine._ensure_active_adapter(model, "core") is True
    assert model.set_calls == [("core", True)]

    # Merged adapter also falls back safely to set_adapter(...)
    model.eval()
    model.tuner.merged_adapters = ["core"]
    assert NCMInferenceEngine._ensure_active_adapter(model, "sql_analytics") is True
    assert model.set_calls == [("core", True), ("sql_analytics", True)]


def test_build_step_prompt_preserves_explicit_signatures_and_routes() -> None:
    engine = _MockMixtureEngine()
    orch = MixtureOfSpecialistsOrchestrator(engine)

    # 1. Explicit regex function signature + FastAPI TestClient import + Pydantic model preserved cleanly
    p_rx = orch.build_step_prompt(
        step={"id": "s1", "expert": "regex_parsing", "depends_on": [], "subtask": "Extract integer port numbers"},
        upstream_outputs={},
        upstream_experts={},
        goal="Implement extract_ports(text: str) -> list[int] using regex_parsing to extract port numbers, then write pytest tests.",
    )
    assert "def extract_ports(text: str) -> list[int]:" in p_rx

    p_model = orch.build_step_prompt(
        step={"id": "s1", "expert": "api_schema_contracts", "depends_on": [], "subtask": "Define order item schema"},
        upstream_outputs={},
        upstream_experts={},
        goal="Define Pydantic v2 BaseModel OrderItem(sku: str, qty: int) using api_schema_contracts, then FastAPI POST /order.",
    )
    assert "class OrderItem(BaseModel):" in p_model
    assert "sku: str, qty: int" in p_model

    p_fa = orch.build_step_prompt(
        step={"id": "s2", "expert": "fastapi_backend", "depends_on": ["s1"], "subtask": "Build clamp HTTP endpoint"},
        upstream_outputs={"s1": "def clamp_val(x: int, lo: int, hi: int) -> int:\n    return max(lo, min(hi, x))"},
        upstream_experts={"s1": "core"},
        goal="Implement clamp_val(x: int, lo: int, hi: int) -> int, then build FastAPI GET /clamp accepting x: int returning {'value': clamp_val(x, 0, 10)}.",
    )
    assert "GET /clamp" in p_fa
    assert "def clamp_val" in p_fa

    p_ut = orch.build_step_prompt(
        step={"id": "s3", "expert": "unit_test_synth", "depends_on": ["s2"], "subtask": "Write unit tests"},
        upstream_outputs={"s2": "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/x')\ndef fx(): return {'ok': True}"},
        upstream_experts={"s2": "fastapi_backend"},
        goal="Test FastAPI app",
    )
    assert "from fastapi.testclient import TestClient" in p_ut

    p_sec = orch.build_step_prompt(
        step={"id": "s2", "expert": "security_sast_hardening", "depends_on": ["s1"], "subtask": "Sanitize input alphanumeric"},
        upstream_outputs={"s1": "def safe_parse_csv_rows(raw: str) -> list[dict]:\n    return []"},
        upstream_experts={"s1": "structured_data_extract"},
        goal="Implement safe_parse_csv_rows(raw: str) -> list[dict] in structured_data_extract parsing header CSV rows into dicts, then implement harden_token(value: str) -> str keeping only alphanumeric chars in security_sast_hardening, then synthesize pytest unit tests.",
    )
    assert "def harden_token(value: str) -> str:" in p_sec
    assert "alphanumeric" in p_sec

    # DAG-001..005 terse planner subtask regression cases
    dag1_goal = "Implement clamp_val(x: int, lo: int, hi: int) -> int in core Python returning x clamped between lo and hi, then build FastAPI GET /clamp accepting x: int, lo: int = 0, hi: int = 10 returning {'value': clamp_val(x, lo, hi)}, then synthesize pytest unit tests."
    p_dag1_s1 = orch.build_step_prompt(
        step={"id": "s1", "expert": "core", "depends_on": [], "subtask": "Implement core helper"},
        upstream_outputs={},
        upstream_experts={},
        goal=dag1_goal,
    )
    assert "def clamp_val(x: int, lo: int, hi: int) -> int:" in p_dag1_s1
    assert "between lo and hi" in p_dag1_s1
    p_dag1_s2 = orch.build_step_prompt(
        step={"id": "s2", "expert": "fastapi_backend", "depends_on": ["s1"], "subtask": "Build HTTP endpoint"},
        upstream_outputs={"s1": f"{p_dag1_s1}\n    return max(lo, min(hi, x))"},
        upstream_experts={"s1": "core"},
        goal=dag1_goal,
    )
    assert "GET /clamp" in p_dag1_s2 and "clamp_val(x, lo, hi)" in p_dag1_s2

    p_dag2_s1 = orch.build_step_prompt(
        step={"id": "s1", "expert": "regex_parsing", "depends_on": [], "subtask": "Parse text"},
        upstream_outputs={},
        upstream_experts={},
        goal="Implement extract_ports(text: str) -> list[int] using regex_parsing to extract integer port numbers after 'port=', then write unit_test_synth pytest tests covering extract_ports.",
    )
    assert "def extract_ports(text: str) -> list[int]:" in p_dag2_s1
    assert "after 'port='" in p_dag2_s1

    p_dag5_s1 = orch.build_step_prompt(
        step={"id": "s1", "expert": "core", "depends_on": [], "subtask": "Implement helper"},
        upstream_outputs={},
        upstream_experts={},
        goal="Implement clamp_score(val: float) -> float in core Python clamping val between 0.0 and 100.0, then review the code with code_review_critique.",
    )
    assert "def clamp_score(val: float) -> float:" in p_dag5_s1
    assert "0.0 and 100.0" in p_dag5_s1


def test_build_step_prompt_dedupes_transitive_upstream_python_blocks() -> None:
    engine = _MockMixtureEngine()
    orch = MixtureOfSpecialistsOrchestrator(engine)
    s1_code = (
        "from pydantic import BaseModel, Field\n"
        "# API Schema: Define Pydantic v2 BaseModel OrderItem(sku: str, qty: int)\n"
        "class OrderItem(BaseModel):\n"
        "    sku: str = Field(..., min_length=1)\n"
        "    qty: int = Field(..., ge=0)"
    )
    s2_code = (
        f"{s1_code}\n"
        "from fastapi import FastAPI, HTTPException\n"
        "app = FastAPI()\n"
        "@app.post('/order')\n"
        "def create_order(req: OrderItem):\n"
        "    return {'sku': req.sku, 'qty': req.qty}"
    )

    review_prompt = orch.build_step_prompt(
        step={"id": "s3", "expert": "code_review_critique", "depends_on": ["s1", "s2"], "subtask": "Review API"},
        upstream_outputs={"s1": s1_code, "s2": s2_code},
        upstream_experts={"s1": "api_schema_contracts", "s2": "fastapi_backend"},
        goal="Define OrderItem then FastAPI POST /order then review",
    )
    assert review_prompt.count("class OrderItem(BaseModel):") == 1
    assert "@app.post('/order')" in review_prompt

    ut_prompt = orch.build_step_prompt(
        step={"id": "s3", "expert": "unit_test_synth", "depends_on": ["s1", "s2"], "subtask": "Write unit tests"},
        upstream_outputs={"s1": s1_code, "s2": s2_code},
        upstream_experts={"s1": "api_schema_contracts", "s2": "fastapi_backend"},
        goal="Define OrderItem then FastAPI POST /order then test",
    )
    assert ut_prompt.count("class OrderItem(BaseModel):") == 1
    assert "from fastapi.testclient import TestClient" in ut_prompt

    # 2. Clean line clipping avoids cutting Python code mid-line
    code_lines = "\n".join(f"x_{i} = {i}" for i in range(40))
    from runtime.engine.mixture_orchestrator import _clip
    clipped = _clip(code_lines, 90)
    assert not clipped.endswith("...")
    assert clipped.splitlines()[-1].startswith("x_")


def test_code_review_prompt_strips_scaffolding_and_skips_failure_comment_on_retry() -> None:
    engine = _MockMixtureEngine()
    orch = MixtureOfSpecialistsOrchestrator(engine)
    s1_code = (
        "from pydantic import BaseModel, Field\n"
        "# API Schema: Define Pydantic v2 BaseModel OrderItem(sku: str, qty: int) using api_schema_contracts\n"
        "class OrderItem(BaseModel):\n"
        "    sku: str = Field(..., min_length=1)\n"
        "    qty: int = Field(..., ge=0)"
    )
    s2_code = (
        f"{s1_code}\n"
        "from fastapi import FastAPI, HTTPException\n"
        "app = FastAPI()\n"
        "# FastAPI: implement FastAPI POST /order in fastapi_backend\n"
        "@app.post('/order')\n"
        "def create_order(req: OrderItem):\n"
        "    return {'sku': req.sku, 'qty': req.qty}"
    )

    review_prompt = orch.build_step_prompt(
        step={"id": "s3", "expert": "code_review_critique", "depends_on": ["s1", "s2"], "subtask": "Review API"},
        upstream_outputs={"s1": s1_code, "s2": s2_code},
        upstream_experts={"s1": "api_schema_contracts", "s2": "fastapi_backend"},
        goal="Define OrderItem then FastAPI POST /order then review",
    )
    assert "# API Schema:" not in review_prompt
    assert "# FastAPI:" not in review_prompt
    assert "class OrderItem(BaseModel):" in review_prompt
    assert "@app.post('/order')" in review_prompt
    assert orch._with_retry_feedback(review_prompt, "code_review_critique", "Code review 'issues' must be a list") == review_prompt
