"""Tests for NCM v3.2.0 Wave-2 27-expert expansion (verifiers, routing, registry, and comparison wiring)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import benchmarks.compare_models_pareto as pareto_mod
from benchmarks.compare_models_pareto import build_pareto_report
from benchmarks.run_local_validation import build_arg_parser, profile_stage_plan
from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import (
    VALID_NCM_27_EXPERTS,
    run_domain_verifier,
    verify_code_review_candidate,
    verify_fastapi_backend_candidate,
    verify_git_workflow_candidate,
    verify_regex_parsing_candidate,
    verify_task_planner_candidate,
    verify_typescript_candidate,
    verify_unit_test_synth_candidate,
)
from training.train_v32_wave2_15b import build_arg_parser as build_train_arg_parser, build_v32_wave2_specs


WAVE2_EXPERTS = {
    "typescript_strict",
    "unit_test_synth",
    "fastapi_backend",
    "regex_parsing",
    "git_workflow_ops",
    "task_planner_router",
    "code_review_critique",
}


def test_typescript_strict_verifier_pass_and_fail() -> None:
    good = (
        "// TypeScript: sum typed numbers\n"
        "function addTyped(a: number, b: number): number {\n"
        "    return a + b;\n"
        "}\n"
    )
    res_ok = verify_typescript_candidate(good, unit_tests=["assert.equal(addTyped(2, 3), 5);"])
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    no_types = "function addUntyped(a, b) { return a + b; }\n"
    res_missing_types = verify_typescript_candidate(no_types, unit_tests=["assert.equal(addUntyped(1, 2), 3);"])
    assert not res_missing_types.tests_passed

    bad_assert = verify_typescript_candidate(good, unit_tests=["assert.equal(addTyped(2, 3), 99);"])
    assert not bad_assert.tests_passed


def test_unit_test_synth_verifier_pass_and_fail() -> None:
    good = (
        "def clamp(x, lo, hi):\n"
        "    return max(lo, min(hi, x))\n\n"
        "def test_clamp():\n"
        "    assert clamp(5, 0, 10) == 5\n"
        "    assert clamp(-2, 0, 10) == 0\n"
    )
    res_ok = verify_unit_test_synth_candidate(good)
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    too_few_asserts = "def test_one():\n    assert 1 + 1 == 2\n"
    res_few = verify_unit_test_synth_candidate(too_few_asserts)
    assert not res_few.tests_passed

    const_only = "def test_const():\n    assert 1 == 1\n    assert 2 == 2\n"
    res_const = verify_unit_test_synth_candidate(const_only)
    assert not res_const.tests_passed


def test_fastapi_backend_verifier_pass_and_fail() -> None:
    good = (
        "from fastapi import FastAPI\n"
        "from fastapi.testclient import TestClient\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/health')\n"
        "def health():\n"
        "    return {'status': 'ok'}\n"
    )
    res_ok = verify_fastapi_backend_candidate(
        good,
        unit_tests=["client = TestClient(app); assert client.get('/health').json()['status'] == 'ok'"],
    )
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    plain_py = "def health():\n    return {'status': 'ok'}\n"
    res_bad = verify_fastapi_backend_candidate(plain_py)
    assert not res_bad.tests_passed


def test_regex_parsing_verifier_pass_and_fail() -> None:
    good = (
        "import re\n\n"
        "def extract_nums(text: str):\n"
        "    return re.findall(r'\\d+', text)\n"
    )
    res_ok = verify_regex_parsing_candidate(good, unit_tests=["assert extract_nums('a1b22') == ['1', '22']"])
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    no_re = "def extract_nums(text: str):\n    return [c for c in text if c.isdigit()]\n"
    res_bad = verify_regex_parsing_candidate(no_re)
    assert not res_bad.tests_passed


def test_git_workflow_verifier_safety_and_checks() -> None:
    safe_cmds = (
        "# Git: safely push rebased feature branch\n"
        "git fetch origin\n"
        "git push --force-with-lease origin feature/wave2\n"
    )
    res_ok = verify_git_workflow_candidate(
        safe_cmds,
        unit_tests=[json.dumps({"must_contain": ["fetch", "--force-with-lease"]})],
    )
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    for dangerous in (
        "git push --force origin main\n",
        "git reset --hard HEAD~1\n",
        "git clean -fd\n",
        "rm -rf .git\n",
    ):
        res_bad = verify_git_workflow_candidate(dangerous)
        assert not res_bad.tests_passed, f"Dangerous git command should fail: {dangerous}"


def test_task_planner_verifier_dag_and_cycle_detection() -> None:
    good_plan = (
        "# Plan DAG:\n"
        + json.dumps(
            {
                "steps": [
                    {"id": "s1", "expert": "fastapi_backend", "depends_on": [], "subtask": "Build FastAPI endpoint"},
                    {"id": "s2", "expert": "unit_test_synth", "depends_on": ["s1"], "subtask": "Write unit tests"},
                ]
            }
        )
    )
    spec = json.dumps(
        {
            "min_steps": 2,
            "required_experts": ["fastapi_backend", "unit_test_synth"],
            "ordered_pairs": [["fastapi_backend", "unit_test_synth"]],
        }
    )
    res_ok = verify_task_planner_candidate(good_plan, unit_tests=[spec])
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    cyclic_plan = json.dumps(
        {
            "steps": [
                {"id": "s1", "expert": "core", "depends_on": ["s2"], "subtask": "Step 1"},
                {"id": "s2", "expert": "unit_test_synth", "depends_on": ["s1"], "subtask": "Step 2"},
            ]
        }
    )
    res_cycle = verify_task_planner_candidate(cyclic_plan)
    assert not res_cycle.tests_passed
    assert "cycle" in (res_cycle.error or "").lower()

    unknown_expert = json.dumps(
        {"steps": [{"id": "s1", "expert": "made_up_expert", "depends_on": [], "subtask": "Do work"}]}
    )
    res_unknown = verify_task_planner_candidate(unknown_expert)
    assert not res_unknown.tests_passed


def test_code_review_verifier_handles_fstring_braces_and_consistency() -> None:
    # Regression test: code snippet before `# JSON Verdict:` contains `{email}` f-string braces
    sqli_review = (
        "# Code Review:\n"
        "def q(cur, email):\n"
        "    return cur.execute(f'SELECT * FROM accounts WHERE email={email}').fetchall()\n"
        "# JSON Verdict:\n"
        + json.dumps(
            {
                "verdict": "FAIL",
                "severity": "HIGH",
                "issues": [
                    {
                        "category": "security_sqli",
                        "detail": "f-string SQL query in execute",
                        "fix": "Use parameterized query placeholders",
                    }
                ],
            }
        )
    )
    spec = json.dumps({"expected_verdict": "FAIL", "expected_category": "security_sqli"})
    res_ok = verify_code_review_candidate(sqli_review, unit_tests=[spec])
    assert res_ok.ast_valid and res_ok.tests_passed, res_ok.error

    inconsistent = json.dumps(
        {
            "verdict": "PASS",
            "severity": "HIGH",
            "issues": [{"category": "bug", "detail": "broken", "fix": "fix"}],
        }
    )
    res_bad = verify_code_review_candidate(inconsistent)
    assert not res_bad.tests_passed


def test_run_domain_verifier_dispatches_all_wave2_domains() -> None:
    cases = [
        ("typescript_strict", "function sq(n: number): number { return n * n; }\n", ["assert.equal(sq(4), 16);"]),
        ("unit_test_synth", "def test_id():\n    xs = [1, 2]\n    assert len(xs) == 2\n    assert sum(xs) == 3\n", None),
        ("regex_parsing", "import re\ndef has_num(s): return bool(re.search(r'\\d+', s))\n", ["assert has_num('x9')"]),
        ("git_workflow_ops", "git status\n", ["status"]),
    ]
    for domain, code, ut in cases:
        res = run_domain_verifier(domain, code, unit_tests=ut)
        assert res.ast_valid and res.tests_passed, f"{domain} failed: {res.error}"


def test_router_dispatch_and_legacy_isolation() -> None:
    # TypeScript comment containing `[start, end]` must NOT falsely trigger matlab_sim
    ts_prompt = "// TypeScript: Return integer range [start, end]\nfunction intRange(start: number, end: number): number[] {\n"
    assert NCMInferenceEngine.route_expert(ts_prompt, available_experts=VALID_NCM_27_EXPERTS) == "typescript_strict"

    prompts = {
        "typescript_strict": "// TypeScript strict interface User { id: number; name: string; }\n",
        "unit_test_synth": "# Pytest: Write unit tests for clamp():\ndef test_clamp():\n",
        "fastapi_backend": "# FastAPI: Implement APIRouter @app.post endpoint with Pydantic BaseModel:\n",
        "regex_parsing": "# Regex: Parse dates from log lines using re.compile:\n",
        "git_workflow_ops": "# Git: Rebase feature branch onto main and force push safely:\n",
        "task_planner_router": "# Plan DAG: Route subtasks across depends_on NCM experts:\n",
        "code_review_critique": "# Code Review: Audit snippet for SQLi bugs and emit JSON Verdict:\n",
    }
    for expected_expert, prompt in prompts.items():
        routed = NCMInferenceEngine.route_expert(prompt, available_experts=VALID_NCM_27_EXPERTS)
        assert routed == expected_expert, f"Expected {expected_expert}, got {routed} for prompt: {prompt!r}"

    # Isolation when restricted to legacy 20-expert roster (no Wave-2 experts loaded)
    legacy_20 = VALID_NCM_27_EXPERTS - WAVE2_EXPERTS
    for prompt in prompts.values():
        routed_legacy = NCMInferenceEngine.route_expert(prompt, available_experts=legacy_20)
        assert routed_legacy in legacy_20

    matlab_prompt = "% MATLAB script: compute x = linspace(0, 1, 10);\nfunction y = f(x)\ny = x.^2;\nend\n"
    assert NCMInferenceEngine.route_expert(matlab_prompt, available_experts=VALID_NCM_27_EXPERTS) == "matlab_sim"


def test_scan_code_boundary_wave2_domains() -> None:
    for vtype, prefix, comp in [
        ("typescript_strict", "// TS\nfunction f(x: number): number {\n", "  return x + 1;\n}\nEXTRA"),
        ("unit_test_synth", "def test_a():\n", "    assert 1 == 1\n"),
        ("fastapi_backend", "from fastapi import FastAPI\n", "app = FastAPI()\n"),
        ("regex_parsing", "import re\n", "pat = re.compile(r'\\d+')\n"),
        ("git_workflow_ops", "# Git: status\n", "git status\n# done\n"),
        ("task_planner_router", "# Plan DAG:\n", '{"steps": [{"id": "s1", "expert": "core", "depends_on": [], "subtask": "x"}]}\n# end'),
        ("code_review_critique", "# JSON Verdict:\n", '{"verdict": "PASS", "severity": "NONE", "issues": []}\n# end'),
    ]:
        cleaned, stopped = NCMInferenceEngine._scan_code_boundary(vtype, prefix, comp)
        assert isinstance(cleaned, str) and cleaned.strip(), f"Empty scan result for {vtype}"
        assert isinstance(stopped, bool)


def test_v32_registry_training_specs_holdout_and_pareto_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg_path = ROOT_DIR / "config" / "registry_v32_15b_27experts.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["runtime_version"] == "3.2.0"
    assert float(reg["max_vram_gb"]) <= 2.5
    experts = reg["experts"]
    assert len(experts) == 27
    assert set(experts.keys()) == VALID_NCM_27_EXPERTS

    specs = build_v32_wave2_specs(ROOT_DIR)
    assert len(specs) == 7
    assert {s["expert"] for s in specs} == WAVE2_EXPERTS
    for s in specs:
        inp_list = s["inputs"] if isinstance(s["inputs"], list) else [s["inputs"]]
        assert len(inp_list) >= 1
        if (ROOT_DIR / "data" / "train_v7").exists():
            for raw_p in inp_list:
                inp = Path(raw_p)
                assert inp.exists() and inp.stat().st_size > 0, f"Missing/empty corpus for {s['expert']}: {inp}"

    holdout_path = ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl"
    assert holdout_path.exists()
    rows = [json.loads(line) for line in holdout_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 70
    per_domain: dict[str, int] = {}
    for row in rows:
        dom = row["domain"]
        per_domain[dom] = per_domain.get(dom, 0) + 1
    assert set(per_domain.keys()) == WAVE2_EXPERTS
    assert all(count == 10 for count in per_domain.values()), per_domain

    plan = profile_stage_plan("compare_v32")
    assert plan == ["pytest", "eval_v310_20_experts", "eval_v320_27_experts", "zero_pollution"]
    parsed = build_arg_parser().parse_args(["--profile", "compare_v32"])
    assert parsed.profile == "compare_v32"

    assert profile_stage_plan("wave2_fast") == ["pytest", "eval_v320_wave2_70", "zero_pollution"]
    parsed_fast = build_arg_parser().parse_args(["--profile", "wave2_fast"])
    assert parsed_fast.profile == "wave2_fast"

    train_args = build_train_arg_parser().parse_args(["--run-wave2-fast"])
    assert train_args.run_wave2_fast is True

    planner_path = ROOT_DIR / "data" / "train_v7" / "v32_task_planner_router.jsonl"
    if planner_path.exists():
        planner_rows = [json.loads(line) for line in planner_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        seen_planner_experts = {
            step["expert"]
            for row in planner_rows
            for step in json.loads(row["full_code"].split("\n", 1)[1])["steps"]
        }
    else:
        from data_pipeline.build_v32_wave2_corpora import _gen_task_planner_pool

        seen_planner_experts = {
            step["expert"]
            for row in _gen_task_planner_pool()
            for step in json.loads(row["body"])["steps"]
        }
    assert seen_planner_experts == VALID_NCM_27_EXPERTS, (
        f"Missing experts in planner corpus: {sorted(VALID_NCM_27_EXPERTS - seen_planner_experts)}"
    )

    monkeypatch.setattr(pareto_mod, "RESULTS_DIR", tmp_path)
    pareto = build_pareto_report(registry_path=reg_path)
    models = pareto.get("comparison_matrix") or []
    names = [m.get("model_id", "") for m in models if isinstance(m, dict)]
    assert any("NCM v3.1.0 (1.5B 20-Exp Ensemble)" in n for n in names), f"Expected v3.1.0 Pareto anchor row in {names}"
