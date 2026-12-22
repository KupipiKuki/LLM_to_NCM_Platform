"""Focused tests for task_planner_router DAG verification, MixtureOrchestrator
routed execution & failed-dependency handling, and Godot 4.7.2 headless runtime separation.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.mixture_orchestrator import MixtureOfSpecialistsOrchestrator
from runtime.engine.verifiers import verify_task_planner_candidate


INVALID_DAGS = [
    ("cycle_2node", '# Plan DAG: cycle\n{"steps":[{"id":"s1","expert":"core","depends_on":["s2"],"subtask":"a"},{"id":"s2","expert":"data","depends_on":["s1"],"subtask":"b"}]}'),
    ("self_dependency", '# Plan DAG: self dep\n{"steps":[{"id":"s1","expert":"core","depends_on":["s1"],"subtask":"a"}]}'),
    ("unknown_expert", '# Plan DAG: bad expert\n{"steps":[{"id":"s1","expert":"api_gateway","depends_on":[],"subtask":"a"}]}'),
    ("undefined_dependency", '# Plan DAG: missing dep\n{"steps":[{"id":"s1","expert":"core","depends_on":["s99"],"subtask":"a"}]}'),
    ("empty_steps", '# Plan DAG: empty\n{"steps":[]}'),
    ("malformed_json", "# Plan DAG: broken\n{'steps': [{'id': 's1'}]}"),
    ("empty_subtask", '# Plan DAG: empty subtask\n{"steps":[{"id":"s1","expert":"core","depends_on":[],"subtask":"   "}]}'),
    ("duplicate_step_id", '# Plan DAG: dup id\n{"steps":[{"id":"s1","expert":"core","depends_on":[],"subtask":"a"},{"id":"s1","expert":"data","depends_on":[],"subtask":"b"}]}'),
    ("cycle_3node", '# Plan DAG: 3-cycle\n{"steps":[{"id":"s1","expert":"core","depends_on":["s3"],"subtask":"a"},{"id":"s2","expert":"data","depends_on":["s1"],"subtask":"b"},{"id":"s3","expert":"web_ui","depends_on":["s2"],"subtask":"c"}]}'),
    ("missing_json_object", "# Plan DAG: prose only\nFirst run core then run data."),
]


@pytest.mark.parametrize("label,payload", INVALID_DAGS)
def test_planner_verifier_rejects_invalid_dags(label: str, payload: str) -> None:
    vr = verify_task_planner_candidate(payload, unit_tests=[])
    assert not (vr.ast_valid and vr.tests_passed), f"Expected rejection for {label}, got {vr}"


class _StubEngine:
    """Isolated scratch engine recording routed expert calls and simulating step failures."""

    def __init__(self, fail_experts: set[str] | None = None) -> None:
        self.fail_experts = set(fail_experts or ())
        self.calls: list[str] = []
        self.registry = SimpleNamespace(
            experts={
                "core": SimpleNamespace(enabled=True),
                "data": SimpleNamespace(enabled=True),
                "sql_analytics": SimpleNamespace(enabled=True),
                "unit_test_synth": SimpleNamespace(enabled=True),
                "task_planner_router": SimpleNamespace(enabled=True),
                "git_workflow_ops": SimpleNamespace(enabled=True),
            }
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
        expert = expert_name
        self.calls.append(expert)
        if expert in self.fail_experts:
            return SimpleNamespace(
                code="# failed step",
                ast_valid=True,
                tests_passed=False,
                error=f"simulated failure in {expert}",
                executed_expert=expert,
            )
        return SimpleNamespace(
            code=f"def run_{expert}():\n    return '{expert}_ok'\n",
            ast_valid=True,
            tests_passed=True,
            error=None,
            executed_expert=expert,
        )


def test_orchestrator_benign_typed_dag_routed_execution() -> None:
    engine = _StubEngine()
    orch = MixtureOfSpecialistsOrchestrator(engine)
    steps = [
        {"id": "s3", "expert": "unit_test_synth", "depends_on": ["s1", "s2"], "subtask": "Write unit tests"},
        {"id": "s1", "expert": "data", "depends_on": [], "subtask": "Clean CSV data"},
        {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Query aggregated table"},
    ]
    outcome = orch.execute_goal(
        goal="Clean data, query metrics, and add unit tests",
        override_steps=steps,
        num_candidates=1,
        max_retries_per_step=1,
    )
    assert outcome.plan_valid is True
    assert outcome.success is True
    assert [r.step_id for r in outcome.step_results] == ["s1", "s2", "s3"]
    assert engine.calls == ["data", "sql_analytics", "unit_test_synth"]
    assert all(r.status == "passed" for r in outcome.step_results)


def test_orchestrator_blocks_downstream_on_failed_dependency_and_runs_independent_branch() -> None:
    engine = _StubEngine(fail_experts={"data"})
    orch = MixtureOfSpecialistsOrchestrator(engine)
    steps = [
        {"id": "s1", "expert": "data", "depends_on": [], "subtask": "Load source data"},
        {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Aggregate metrics"},
        {"id": "s3", "expert": "unit_test_synth", "depends_on": ["s2"], "subtask": "Test SQL metrics"},
        {"id": "s4", "expert": "git_workflow_ops", "depends_on": [], "subtask": "Check git status"},
    ]
    outcome = orch.execute_goal(
        goal="Run ETL and independent git check",
        override_steps=steps,
        num_candidates=1,
        max_retries_per_step=1,
    )
    assert outcome.plan_valid is True
    assert outcome.success is False
    by_id = {r.step_id: r for r in outcome.step_results}
    assert by_id["s1"].status == "failed"
    assert by_id["s2"].status == "blocked"
    assert by_id["s2"].blocked_by == ["s1"]
    assert by_id["s3"].status == "blocked"
    assert by_id["s3"].blocked_by == ["s2"]
    assert by_id["s4"].status == "passed"
    # Blocked downstream steps must not be dispatched to the specialist engine
    assert "sql_analytics" not in engine.calls
    assert "unit_test_synth" not in engine.calls
    assert "git_workflow_ops" in engine.calls


def test_godot_4_7_headless_runtime_behavior_separate_from_check_only() -> None:
    godot_bin = Path(os.environ.get("NCM_GODOT_BIN", r"C:\Git\Godot_Engine\Godot_v4.7.2-stable_win64_console.exe"))
    if not godot_bin.exists():
        pytest.skip("Godot 4.7.2 binary not installed on host")
    script = (
        "extends SceneTree\n"
        "func _init() -> void:\n"
        "\tvar d: Dictionary = {'hp': 10}\n"
        "\tvar v: Vector2 = Vector2(3.0, 4.0)\n"
        "\tassert(d.has('hp') and is_equal_approx(v.length(), 5.0))\n"
        "\tprint('GODOT_RUNTIME_OK')\n"
        "\tquit(0)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "rt_check.gd"
        sp.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [str(godot_bin), "--headless", "--script", str(sp)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"Godot runtime failed: {proc.stderr}"
        assert "GODOT_RUNTIME_OK" in proc.stdout


def test_rest_orchestrate_endpoint_benign_dag_and_failed_dependency_blocking() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from runtime.server.api_orchestrator_route import create_orchestrator_router

    # 1. Benign typed DAG through POST /v1/ncm/orchestrate
    ok_engine = _StubEngine()
    app_ok = FastAPI()
    app_ok.include_router(create_orchestrator_router(get_engine=lambda: ok_engine))
    client_ok = TestClient(app_ok)
    resp_ok = client_ok.post(
        "/v1/ncm/orchestrate",
        json={
            "goal": "Clean CSV data, query SQLite metrics, and write unit tests",
            "override_steps": [
                {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Query SQLite metrics"},
                {"id": "s1", "expert": "data", "depends_on": [], "subtask": "Clean CSV data"},
                {"id": "s3", "expert": "unit_test_synth", "depends_on": ["s2"], "subtask": "Write pytest checks"},
            ],
            "num_candidates": 1,
            "max_retries_per_step": 1,
        },
    )
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["plan_valid"] is True
    assert body_ok["success"] is True
    assert [s["step_id"] for s in body_ok["step_results"]] == ["s1", "s2", "s3"]
    assert ok_engine.calls == ["data", "sql_analytics", "unit_test_synth"]

    # 2. Failed-dependency blocking through POST /v1/ncm/orchestrate
    fail_engine = _StubEngine(fail_experts={"data"})
    app_fail = FastAPI()
    app_fail.include_router(create_orchestrator_router(get_engine=lambda: fail_engine))
    client_fail = TestClient(app_fail)
    resp_fail = client_fail.post(
        "/v1/ncm/orchestrate",
        json={
            "goal": "Run ETL pipeline and independent git check",
            "override_steps": [
                {"id": "s1", "expert": "data", "depends_on": [], "subtask": "Load source data"},
                {"id": "s2", "expert": "sql_analytics", "depends_on": ["s1"], "subtask": "Aggregate metrics"},
                {"id": "s3", "expert": "git_workflow_ops", "depends_on": [], "subtask": "Verify git status"},
            ],
            "num_candidates": 1,
            "max_retries_per_step": 1,
        },
    )
    assert resp_fail.status_code == 200
    body_fail = resp_fail.json()
    assert body_fail["plan_valid"] is True
    assert body_fail["success"] is False
    by_id = {s["step_id"]: s for s in body_fail["step_results"]}
    assert by_id["s1"]["status"] == "failed"
    assert by_id["s2"]["status"] == "blocked"
    assert by_id["s2"]["blocked_by"] == ["s1"]
    assert by_id["s3"]["status"] == "passed"
    assert "sql_analytics" not in fail_engine.calls


def test_pack_header_condition_adds_canonical_roster_for_planner_without_altering_prefix() -> None:
    from runtime.engine.inference import NCMInferenceEngine

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return text.split()

    fake_pool = SimpleNamespace(
        backend="hf_lora",
        vq_config=SimpleNamespace(seq_len=512),
        hf_tokenizer=_FakeTok(),
    )
    fake_expert = SimpleNamespace(verifier_type="task_planner_router")
    fake_reg = SimpleNamespace(
        experts={"task_planner_router": fake_expert},
        get_expert=lambda name: fake_expert,
        get_pool_for_expert=lambda name: fake_pool,
    )
    eng = NCMInferenceEngine(fake_reg)
    hdr = "# Plan DAG: Parse logs, query SQLite, and write pytest tests."
    cond = eng.pack_header_condition("task_planner_router", hdr, num_candidates=4)
    assert cond.prefix_text == hdr + "\n"
    assert "# Allowed NCM experts" in cond.prompt_text
    assert "sql_analytics" in cond.prompt_text
    assert "unit_test_synth" in cond.prompt_text
    assert cond.prompt_text.endswith(hdr + "\n")
