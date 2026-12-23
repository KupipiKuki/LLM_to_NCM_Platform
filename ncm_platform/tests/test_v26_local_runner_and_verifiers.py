from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from benchmarks.run_local_validation import (
    _clean_env,
    _registry_max_vram_gb,
    build_arg_parser,
    profile_stage_plan,
    snapshot_db_invocations,
    verify_zero_pollution,
)
from runtime.engine.ensemble_judge import MultiExpertPythonEnsemble
from runtime.engine.inference import NCMInferenceEngine
from runtime.engine import verifiers
from runtime.engine.verifiers import (
    run_domain_verifier,
    verify_api_schema_candidate,
    verify_bugfix_patch_candidate,
    verify_devops_config_candidate,
    verify_security_sast_candidate,
    verify_shell_cli_candidate,
    verify_structured_extract_candidate,
)


def test_octave_preserves_assertion_diagnostic_before_shutdown_message(monkeypatch):
    monkeypatch.setattr(verifiers.shutil, "which", lambda _: "octave-cli")
    monkeypatch.setattr(
        verifiers.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stderr="assert (square_scalar (3) == 9) failed\n"
                   "error: ignoring const execution_exception& while preparing to exit\n",
        ),
    )
    result = verifiers.verify_matlab_candidate(
        "function y = square_scalar(x)\n  y = x;\nend", ["assert(square_scalar(3) == 9)"],
    )
    assert result.ast_valid and not result.tests_passed
    assert result.error == "assert (square_scalar (3) == 9) failed"


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_six_new_domain_verifiers_positive_and_negative() -> None:
    # 1. bugfix_diff_patch
    bf_ok = verify_bugfix_patch_candidate(
        "# Bugfix: guard division\ndef safe_div(a: float, b: float) -> float:\n    return 0.0 if b == 0 else a / b",
        unit_tests=["assert safe_div(6.0, 2.0) == 3.0 and safe_div(1.0, 0.0) == 0.0"],
    )
    assert bf_ok.ast_valid and bf_ok.tests_passed

    # 2. shell_cli_ops (positive PowerShell & Bash + destructive rejection)
    ps_ok = verify_shell_cli_candidate(
        "# PowerShell: list logs\n# PowerShell:\nGet-ChildItem -Path logs -Filter *.log -Recurse | Sort-Object LastWriteTime",
        unit_tests=[json.dumps({"must_contain": ["Get-ChildItem", "*.log"]})],
    )
    assert ps_ok.ast_valid and ps_ok.tests_passed

    ps_bad = verify_shell_cli_candidate(
        "# PowerShell: dangerous delete\n# PowerShell:\nRemove-Item -Path C:\\logs -Recurse -Force"
    )
    assert not ps_bad.tests_passed
    assert "Destructive" in (ps_bad.error or "")

    bash_ok = verify_shell_cli_candidate(
        "# Bash: count lines\n# Bash:\nfind src -type f -name '*.py' | sort",
        unit_tests=[json.dumps({"must_contain": ["find", "*.py", "sort"]})],
    )
    assert bash_ok.ast_valid and bash_ok.tests_passed

    bash_bad = verify_shell_cli_candidate("# Bash: destructive\n# Bash:\nrm -rf /tmp/prod_data")
    assert not bash_bad.tests_passed

    # 3. devops_config_yaml (YAML + Dockerfile + negative)
    yaml_ok = verify_devops_config_candidate(
        "# YAML: compose\n# YAML:\nservices:\n  api:\n    image: nginx:1.27-alpine\n    ports:\n      - \"8080:8080\"",
        unit_tests=[json.dumps({"required_keys": ["services.api.image"], "must_contain": ["nginx:1.27-alpine"]})],
    )
    assert yaml_ok.ast_valid and yaml_ok.tests_passed

    yaml_bad = verify_devops_config_candidate("# YAML: broken\n# YAML:\nservices:\n  api: [unclosed")
    assert not yaml_bad.ast_valid

    dock_ok = verify_devops_config_candidate(
        "# Dockerfile: py\n# Dockerfile:\nFROM python:3.12-slim\nWORKDIR /app\nEXPOSE 8000\nCMD [\"python\", \"app.py\"]",
        unit_tests=[json.dumps({"must_contain": ["FROM python:3.12-slim", "EXPOSE 8000"]})],
    )
    assert dock_ok.ast_valid and dock_ok.tests_passed

    dock_bad = verify_devops_config_candidate("# Dockerfile: missing from\n# Dockerfile:\nRUN pip install fastapi")
    assert not dock_bad.ast_valid

    # 4. api_schema_contracts
    api_ok = verify_api_schema_candidate(
        "from pydantic import BaseModel, Field\nclass PingReq(BaseModel):\n    retries: int = Field(default=3, ge=1)",
        unit_tests=["r = PingReq(); assert r.retries == 3"],
    )
    assert api_ok.ast_valid and api_ok.tests_passed

    # 5. security_sast_hardening (blocks eval, shell=True, f-string SQL)
    sec_ok = verify_security_sast_candidate(
        "def safe_eq(a: str, b: str) -> bool:\n    import hmac\n    return hmac.compare_digest(a.encode(), b.encode())",
        unit_tests=["assert safe_eq('x', 'x') is True and safe_eq('x', 'y') is False"],
    )
    assert sec_ok.ast_valid and sec_ok.tests_passed

    sec_sqli = verify_security_sast_candidate(
        "def bad_query(cur, name: str):\n    cur.execute(f'SELECT * FROM users WHERE name={name}')"
    )
    assert sec_sqli.ast_valid and not sec_sqli.tests_passed
    assert "SAST violation" in (sec_sqli.error or "")

    sec_shell = verify_security_sast_candidate(
        "def bad_proc(cmd: str):\n    import subprocess\n    return subprocess.run(cmd, shell=True)"
    )
    assert sec_shell.ast_valid and not sec_shell.tests_passed

    # 6. structured_data_extract + run_domain_verifier dispatch
    ext_ok = run_domain_verifier(
        "structured_data_extract",
        "def parse_pairs(s: str) -> dict:\n    return dict(item.split('=') for item in s.split())",
        unit_tests=["assert parse_pairs('a=1 b=2') == {'a': '1', 'b': '2'}"],
    )
    assert ext_ok.ast_valid and ext_ok.tests_passed


def test_v26_router_dispatch_and_v25_isolation() -> None:
    experts_20 = {
        "core", "algo_competitive", "data", "scimath", "grid", "godot_4_7",
        "web_ui", "web_js", "java_core", "matlab_sim", "logic_reasoner",
        "math_pot", "stem_mcq_cot", "sql_analytics",
        "bugfix_diff_patch", "shell_cli_ops", "devops_config_yaml",
        "api_schema_contracts", "security_sast_hardening", "structured_data_extract",
    }
    experts_14 = {
        "core", "algo_competitive", "data", "scimath", "grid", "godot_4_7",
        "web_ui", "web_js", "java_core", "matlab_sim", "logic_reasoner",
        "math_pot", "stem_mcq_cot", "sql_analytics",
    }

    assert NCMInferenceEngine.route_expert("# PowerShell: Get-ChildItem", experts_20) == "shell_cli_ops"
    assert NCMInferenceEngine.route_expert("# YAML:\nservices:\n  app:", experts_20) == "devops_config_yaml"
    assert NCMInferenceEngine.route_expert("# Bugfix: fix off-by-one\ndef f(x):", experts_20) == "bugfix_diff_patch"
    assert NCMInferenceEngine.route_expert("from pydantic import BaseModel\nclass A(BaseModel):", experts_20) == "api_schema_contracts"
    assert NCMInferenceEngine.route_expert("# Security: SQL injection\ndef f(c, x):", experts_20) == "security_sast_hardening"
    assert NCMInferenceEngine.route_expert("# Extract: xml.etree\ndef f(x):", experts_20) == "structured_data_extract"

    # Existing v2.5.0 tasks stay identically routed even with all 20 experts active
    assert NCMInferenceEngine.route_expert("def agg(records: list[dict]):\n    \"\"\"Use pandas groupby.\"\"\"", experts_20) == "data"
    assert NCMInferenceEngine.route_expert("function y = rk4_step(x)\n% MATLAB\nend", experts_20) == "matlab_sim"
    assert NCMInferenceEngine.route_expert("-- SQLite Schema:\n-- CREATE TABLE t(a INT);\n-- SQLite Query:", experts_20) == "sql_analytics"
    assert NCMInferenceEngine.route_expert("def solve():\n    \"\"\"Math PoT.\"\"\"", experts_20) == "math_pot"
    assert NCMInferenceEngine.route_expert("def add_one(x: int) -> int:\n    \"\"\"Plain Python.\"\"\"", experts_14) == "core"


def test_grid_packages_take_precedence_over_generic_python_libraries() -> None:
    experts = {"core", "data", "scimath", "grid", "matlab_sim", "fastapi_backend"}
    prompts = (
        ("Run a pandapower feeder power flow and return a pandas DataFrame.", "grid"),
        ("Use PyPSA and NumPy to analyze a power network.", "grid"),
        ("Use NumPy to implement a per-unit Y-bus calculation.", "grid"),
        ("Use AltDSS to solve the feeder and put the results in pandas.", "grid"),
        ("Solve lossless DC power flow using NumPy linear algebra.", "grid"),
        ("Group a pandas DataFrame by category.", "data"),
        ("Interpolate a vector with NumPy.", "scimath"),
        ("Use NumPy to calculate the per-unit cost of each product.", "scimath"),
        ("# FastAPI: add a pandapower feeder endpoint", "fastapi_backend"),
        ("function y = solve_grid(x)\n% Use MATLAB for a Y-bus calculation\nend", "matlab_sim"),
    )
    for prompt, expected in prompts:
        assert NCMInferenceEngine.route_expert(prompt, experts) == expected

    assert NCMInferenceEngine.route_expert(
        prompts[0][0], experts - {"grid"}
    ) == "data"


def test_ensemble_primary_unanimous_consensus_early_exit() -> None:
    calls = []

    class _MockUnanimousEngine:
        registry = type("R", (), {"experts": {"core": None, "algo_competitive": None}})()

        def pack_header_condition(self, expert_name: str, header: str, num_candidates: int = 4):
            return {"expert": expert_name, "header": header, "num_candidates": num_candidates}

        def generate_candidate_pool(self, expert_name: str, cond_tokens, unit_tests=None, temperature=0.45):
            calls.append(expert_name)
            c1 = "def add_two(x: int) -> int:\n    \"\"\"Add 2.\"\"\"\n    return x + 2"
            c2 = "def add_two(x: int) -> int:\n    \"\"\"Add 2.\"\"\"\n    return 2 + x"
            return [
                {"expert": expert_name, "code": c1, "ast_valid": True, "tests_passed": True, "error": None, "latency_ms": 10.0},
                {"expert": expert_name, "code": c2, "ast_valid": True, "tests_passed": True, "error": None, "latency_ms": 10.0},
            ]

    judge = MultiExpertPythonEnsemble(engine=_MockUnanimousEngine())
    out = judge.solve_with_refactor_loop(
        header="def add_two(x: int) -> int:\n    \"\"\"Add 2. >>> add_two(1) \\n 3\"\"\"",
        unit_tests=[],
        experts=["core", "algo_competitive"],
        candidates_per_expert=2,
        max_iterations=2,
        target_score=70.0,
        fast_path_primary=True,
    )
    assert out.success is True
    assert calls == ["core"]
    assert out.history[0]["action"] == "accepted_primary_consensus"


def test_local_validation_runner_and_ab_registries(tmp_path: Path) -> None:
    assert "gate1" in profile_stage_plan("fast")
    assert "tier2b_mbpp150" in profile_stage_plan("full")
    assert profile_stage_plan("compare_ab") == [
        "pytest",
        "eval_v250_baseline",
        "eval_option_a_r16",
        "eval_option_b_r8",
        "zero_pollution",
    ]
    args = build_arg_parser().parse_args(["--profile", "compare_ab", "--skip-pytest"])
    assert args.profile == "compare_ab" and args.skip_pytest is True

    db = tmp_path / "ncm_knowledge.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE invocations (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    assert verify_zero_pollution({}, tmp_path)["zero_pollution"] is True

    conn = sqlite3.connect(str(db))
    conn.execute("INSERT INTO invocations VALUES (1)")
    conn.commit()
    conn.close()

    pre = snapshot_db_invocations(tmp_path)
    assert pre == {"ncm_knowledge.db": 1}
    assert verify_zero_pollution(pre, tmp_path)["zero_pollution"] is True

    conn = sqlite3.connect(str(db))
    conn.execute("INSERT INTO invocations VALUES (2)")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="Telemetry DB pollution"):
        verify_zero_pollution(pre, tmp_path)

    reg_a = json.loads((ROOT_DIR / "config" / "registry_v26_option_a_r16.json").read_text(encoding="utf-8"))
    reg_b = json.loads((ROOT_DIR / "config" / "registry_v26_option_b_r8.json").read_text(encoding="utf-8"))
    assert reg_a["max_vram_gb"] == 1.5 and len(reg_a["experts"]) == 17
    assert reg_b["max_vram_gb"] == 1.5 and len(reg_b["experts"]) == 20
    assert set(reg_a["experts"].keys()).issubset(set(reg_b["experts"].keys()))
    clean_env = _clean_env(ROOT_DIR / "config" / "registry.json", 8765)
    assert clean_env["NCM_BENCHMARK_MODE"] == "1"
    reg_25 = tmp_path / "registry_25gb.json"
    reg_25.write_text(json.dumps({"max_vram_gb": 2.5}), encoding="utf-8")
    assert _registry_max_vram_gb(reg_25) == 2.5
