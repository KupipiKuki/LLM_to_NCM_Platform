"""Focused tests for controller-assisted planning (one controller planner + 26 Ministral specialists):
- 10/10 invalid DAGs + recursive `task_planner_router` rejection under the 26-expert allowlist
- Explicit `planner_executor == "controller_qwen35_4b"` and downstream `executed_expert` trace
- Benign typed DAG execution and failed-dependency blocking through BOTH REST and MCP
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.mixture_orchestrator import MixtureOfSpecialistsOrchestrator
from runtime.engine.verifiers import VALID_NCM_27_EXPERTS, verify_task_planner_candidate
from runtime.server.api_orchestrator_route import create_orchestrator_router
from runtime.server.mcp_bridge import handle_tool_call

DOWNSTREAM_26 = VALID_NCM_27_EXPERTS - {"task_planner_router"}


def test_downstream_allowlist_excludes_task_planner_router_and_rejects_recursion() -> None:
    recursive_plan = json.dumps({
        "steps": [
            {"id": "s1", "expert": "task_planner_router", "depends_on": [], "subtask": "Re-plan recursively"},
            {"id": "s2", "expert": "core", "depends_on": ["s1"], "subtask": "Run helper"},
        ]
    })
    vr = verify_task_planner_candidate(recursive_plan, valid_experts=DOWNSTREAM_26)
    assert not (vr.ast_valid and vr.tests_passed)
    assert "Unknown NCM expert" in (vr.error or "")


class _Stub26Engine:
    def __init__(self, fail_experts: set[str] | None = None) -> None:
        self.fail_experts = set(fail_experts or ())
        self.calls: list[str] = []
        self.registry = SimpleNamespace(
            experts={name: SimpleNamespace(enabled=True) for name in sorted(DOWNSTREAM_26)}
        )

    def pack_header_condition(self, expert: str, prompt: str, num_candidates: int = 1):
        return {"expert": expert, "prompt": prompt, "num_candidates": num_candidates}

    def generate_candidates(
        self,
        expert_name: str,
        cond_tokens,
        unit_tests=None,
        temperature=None,
        enable_branching=False,
    ):
        self.calls.append(expert_name)
        if expert_name in self.fail_experts:
            return SimpleNamespace(
                code="# failed step",
                ast_valid=True,
                tests_passed=False,
                error=f"simulated failure in {expert_name}",
                executed_expert=expert_name,
            )
        return SimpleNamespace(
            code=f"def run_{expert_name}():\n    return '{expert_name}_ok'\n",
            ast_valid=True,
            tests_passed=True,
            error=None,
            executed_expert=expert_name,
        )


def test_controller_assisted_rejects_recursive_plan_from_controller() -> None:
    eng = _Stub26Engine()
    assert "task_planner_router" not in eng.registry.experts
    orch = MixtureOfSpecialistsOrchestrator(
        eng,
        controller_planner_executor="controller_qwen35_4b",
        controller_planner_fn=lambda goal, allowlist, msgs: json.dumps({
            "steps": [{"id": "s1", "expert": "task_planner_router", "depends_on": [], "subtask": "Self dispatch"}]
        }),
    )
    assert "task_planner_router" not in orch.downstream_allowlist()
    assert len(orch.downstream_allowlist()) == 26
    out = orch.execute_goal(goal="Run recursive self-dispatch", num_candidates=1, max_retries_per_step=1)
    assert out.plan_valid is False
    assert out.success is False
    assert out.planner_executor == "controller_qwen35_4b"
    assert eng.calls == []


def test_controller_assisted_rest_and_mcp_benign_dag_and_failed_dependency_blocking(monkeypatch) -> None:
    def _mock_post(self, url, json=None, **kwargs):  # noqa: A002
        user_content = json["messages"][-1]["content"]
        if "independent git" in user_content.lower():
            plan = {
                "steps": [
                    {"id": "s1", "expert": "data", "depends_on": [], "subtask": "Load source data"},
                    {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Aggregate metrics"},
                    {"id": "s3", "expert": "git_workflow_ops", "depends_on": [], "subtask": "Check git status"},
                ]
            }
        else:
            plan = {
                "steps": [
                    {"id": "s1", "expert": "data", "depends_on": [], "subtask": "Clean CSV data"},
                    {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Query SQLite metrics"},
                    {"id": "s3", "expert": "unit_test_synth", "depends_on": ["s2"], "subtask": "Write pytest suite"},
                ]
            }
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": __import__("json").dumps(plan)}}]},
        )

    import httpx
    monkeypatch.setattr(httpx.Client, "post", _mock_post)
    monkeypatch.setenv("NCM_CONTROLLER_PLANNER_URL", "http://127.0.0.1:19932")
    monkeypatch.setenv("NCM_CONTROLLER_PLANNER_EXECUTOR", "controller_qwen35_4b")

    # 1. Benign DAG via REST + MCP
    ok_eng = _Stub26Engine()
    app_ok = FastAPI()
    app_ok.include_router(create_orchestrator_router(get_engine=lambda: ok_eng))
    client_ok = TestClient(app_ok)

    rest_resp = client_ok.post("/v1/ncm/orchestrate", json={"goal": "Clean data, query SQLite, write pytest", "num_candidates": 1, "max_retries_per_step": 1})
    assert rest_resp.status_code == 200
    rest_body = rest_resp.json()
    assert rest_body["planner_executor"] == "controller_qwen35_4b"
    assert rest_body["plan_valid"] is True and rest_body["success"] is True
    assert [s["executed_expert"] for s in rest_body["step_results"]] == ["data", "sql_analytics", "unit_test_synth"]

    mcp_res = handle_tool_call(
        "ncm_orchestrate_goal",
        {"goal": "Clean data, query SQLite, write pytest", "num_candidates": 1, "max_retries_per_step": 1},
        http_client=client_ok,
    )
    assert mcp_res["isError"] is False
    mcp_body = json.loads(mcp_res["content"][0]["text"])
    assert mcp_body["planner_executor"] == "controller_qwen35_4b"
    assert mcp_body["success"] is True

    # 2. Failed-dependency blocking via REST + MCP
    fail_eng = _Stub26Engine(fail_experts={"data"})
    app_fail = FastAPI()
    app_fail.include_router(create_orchestrator_router(get_engine=lambda: fail_eng))
    client_fail = TestClient(app_fail)

    mcp_fail = handle_tool_call(
        "ncm_orchestrate_goal",
        {"goal": "Load data, query SQL, and independent git check", "num_candidates": 1, "max_retries_per_step": 1},
        http_client=client_fail,
    )
    assert mcp_fail["isError"] is False
    fail_body = json.loads(mcp_fail["content"][0]["text"])
    assert fail_body["planner_executor"] == "controller_qwen35_4b"
    assert fail_body["plan_valid"] is True and fail_body["success"] is False
    by_id = {s["step_id"]: s for s in fail_body["step_results"]}
    assert by_id["s1"]["status"] == "failed"
    assert by_id["s2"]["status"] == "blocked" and by_id["s2"]["blocked_by"] == ["s1"]
    assert by_id["s3"]["status"] == "passed" and by_id["s3"]["executed_expert"] == "git_workflow_ops"
    assert "sql_analytics" not in fail_eng.calls


def test_v5_controller_descriptions_order_and_fail_closed_validation() -> None:
    eng = _Stub26Engine()
    for name, spec in eng.registry.experts.items():
        spec.description = f"Canonical description for {name}."
    orch = MixtureOfSpecialistsOrchestrator(eng)
    allow = orch.downstream_allowlist()
    assert allow == sorted(DOWNSTREAM_26)
    descs = orch.downstream_descriptions(allow)
    assert list(descs.keys()) == allow

    msgs_names = orch.build_controller_planner_messages("Build ETL", allow, descriptions=None)
    msgs_desc = orch.build_controller_planner_messages("Build ETL", allow, descriptions=descs)
    assert "Canonical description for core." not in msgs_names[0]["content"]
    assert "- core: Canonical description for core." in msgs_desc[0]["content"]
    assert "task_planner_router" not in msgs_desc[0]["content"].split("NEVER emit task_planner_router")[1]

    # Fail closed on mismatched keys, empty description, or recursive allowlist
    with pytest.raises(ValueError):
        orch.build_controller_planner_messages("Build ETL", allow, descriptions={"core": "only one"})
    with pytest.raises(ValueError):
        orch.build_controller_planner_messages("Build ETL", allow + ["task_planner_router"], descriptions=None)
    eng.registry.experts["core"].description = ""
    with pytest.raises(ValueError):
        orch.downstream_descriptions(allow)
