"""Focused Unit & FastAPI Route Tests for Milestone-1 Serving Promotion Package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.recovery_policy import (  # noqa: E402
    assemble_authoritative_header,
    extract_safe_regression_tests,
    extract_source_contract,
    load_serving_profile,
    select_ranked_recovery_candidate,
)


def test_promoted_serving_profile_schema_and_pins() -> None:
    prof = load_serving_profile()
    assert prof["profile_id"] == "m1-qwen35-4b-ncm-27experts-v1"
    assert prof["qualification_baseline"]["git_tag"] == "v1.0-milestone1-qualified"
    assert prof["qualification_baseline"]["git_commit"] == "3243611061bad7f77ac76185c7218876b3ddb921"
    assert prof["controller"]["model_gguf"] == "Qwen3.5-4B-Q4_K_M.gguf"
    assert prof["controller"]["reasoning_budget"] == 1024
    assert prof["controller"]["max_tokens"] == 1536
    assert prof["controller"]["response_format"] == {"type": "json_object"}
    assert prof["ncm_runtime"]["num_candidates"] == 4
    assert prof["recovery_policy"]["preserve_source_contract"] is True
    assert prof["recovery_policy"]["retain_incumbent_candidate"] is True
    assert prof["recovery_policy"]["deterministic_regex_import"] is True
    assert len(prof["profile_sha256"]) == 64


def test_authoritative_header_and_deterministic_regex_import() -> None:
    contract = extract_source_contract(
        "Route to `regex_parsing` to implement `def parse_tag(s: str) -> str:` — Extract tag matching [a-z]+."
    )
    assert contract == "Extract tag matching [a-z]+."

    hdr_re = assemble_authoritative_header(
        "parse_tag(s: str) -> str",
        guidance="Use re.fullmatch cleanly.",
        source_contract=contract,
        specialist="regex_parsing",
        deterministic_regex_import=True,
    )
    assert hdr_re.startswith("import re\n\ndef parse_tag(s: str) -> str:")
    assert "Extract tag matching [a-z]+." in hdr_re
    assert "Guidance: Use re.fullmatch cleanly." in hdr_re

    hdr_core = assemble_authoritative_header(
        "add(a: int, b: int) -> int",
        guidance="Return sum.",
        source_contract="Return a + b.",
        specialist="core",
        deterministic_regex_import=True,
    )
    assert not hdr_core.startswith("import re")
    assert hdr_core.startswith("def add(a: int, b: int) -> int:")


def test_safe_regression_test_filter_and_ranked_fallback() -> None:
    accepted, proposed = extract_safe_regression_tests(
        {
            "arguments": {
                "regression_tests": [
                    "assert fn([1, 2]) == 3",
                    "assert fn([1]) == 1, 'no msg allowed'",
                    "assert __import__('os').system('echo x') == 0",
                    "assert other_fn(1) == 1",
                ]
            }
        },
        target_fn_name="fn",
        max_tests=2,
    )
    assert proposed == 4
    assert accepted == ["assert fn([1, 2]) == 3"]

    def fake_verify(code: str, checks: List[str]) -> tuple[bool, Optional[str]]:
        if "REC" in checks:
            return ("ALL" in code, None if "ALL" in code else "AssertionError")
        return ("PUB" in code or "ALL" in code, None)

    # SyntaxError new candidate never displaces an AST-valid public-passing incumbent
    r_save = select_ranked_recovery_candidate(
        incumbent_code="def fn(): return 'PUB'",
        incumbent_route_ok=True,
        new_code="def fn(): return [1, 2",
        public_tests=["PUB"],
        available_checks=["PUB", "REC"],
        verifier_fn=fake_verify,
    )
    assert r_save["selected_candidate"] == "incumbent"
    assert r_save["incumbent_rank"] == [1, 1, 0]
    assert r_save["new_candidate_rank"] == [0, 0, 0]
    assert r_save["selected_passed_recovery_assertions"] is False

    # Strictly better new candidate wins
    r_win = select_ranked_recovery_candidate(
        incumbent_code="def fn(): return 'PUB'",
        incumbent_route_ok=True,
        new_code="def fn(): return 'ALL'",
        public_tests=["PUB"],
        available_checks=["PUB", "REC"],
        verifier_fn=fake_verify,
    )
    assert r_win["selected_candidate"] == "new_recovery_candidate"
    assert r_win["new_candidate_rank"] == [1, 1, 1]
    assert r_win["selected_passed_recovery_assertions"] is True


def test_fastapi_serving_profile_and_generate_promotion_routes(monkeypatch) -> None:
    import pytest
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import runtime.server.api as api_mod

    @dataclass
    class _FakeResult:
        code: str
        ast_valid: bool
        tests_passed: bool
        error: Optional[str] = None
        entropy_score: float = 0.1
        branched_to: Optional[str] = None
        latency_ms: float = 12.5
        candidate_index: int = 0
        pool_id: str = "pool_a"
        executed_expert: Optional[str] = None

    captured_headers: List[str] = []
    captured_unit_tests: List[List[str]] = []

    class _FakeRegistry:
        registry_path = Path("config/registry_v32_15b_27experts.json")
        device = "cpu"
        pools: Dict[str, Any] = {}
        experts: Dict[str, Any] = {"core": object(), "regex_parsing": object()}
        raw_registry: Dict[str, Any] = {"runtime_version": "3.2.0"}
        missing_experts: Dict[str, Any] = {}

        def canonical_registry_sha256(self) -> str:
            return "c5c1ab8c06465608f6614145e7a5b12dab0e12fc8f21dfec13fd414b21c72a79"

        def get_memory_footprint_gb(self) -> float:
            return 2.4

    class _FakeEngine:
        def __init__(self, next_code: str = "def inc(x: int) -> int:\n    return x + 1\n"):
            self.registry = _FakeRegistry()
            self.next_code = next_code

        def resolve_expert_name(self, expert: str, _hdr: str) -> str:
            return expert

        def pack_header_condition(self, _expert: str, header: str, num_candidates: int = 4):
            captured_headers.append(header)
            return {"header": header, "n": num_candidates}

        def generate_candidates(self, expert_name: str, **kwargs):
            captured_unit_tests.append(list(kwargs.get("unit_tests") or []))
            return _FakeResult(
                code=self.next_code,
                ast_valid=True,
                tests_passed=False,
                error="simulated_error",
                executed_expert=expert_name,
            )

    app = api_mod.create_app()
    fake_engine = _FakeEngine()
    app.state.registry = fake_engine.registry
    app.state.engine = fake_engine
    app.state.knowledge_db = None

    monkeypatch.setenv("NCM_BWRAP_VERIFY", "1")
    client = TestClient(app)

    # 1. GET /v1/ncm/serving-profile
    r_prof = client.get("/v1/ncm/serving-profile")
    assert r_prof.status_code == 200
    body = r_prof.json()
    assert body["profile"]["profile_id"] == "m1-qwen35-4b-ncm-27experts-v1"
    assert body["runtime_posture"]["bwrap_verify_enabled"] is True
    assert body["runtime_posture"]["loaded_experts_count"] == 2
    assert "registry_file_sha256" in body["runtime_posture"]
    assert body["runtime_posture"]["registry_canonical_sha256"] == body["runtime_posture"]["registry_sha256"]

    # 2. POST /v1/ncm/generate with authoritative header + deterministic_regex_import
    r_re = client.post(
        "/v1/ncm/generate",
        json={
            "expert": "regex_parsing",
            "header": "Use fullmatch.",
            "source_signature": "is_code(s: str) -> bool",
            "source_contract": "Match 3 digits.",
            "deterministic_regex_import": True,
            "unit_tests": [],
        },
    )
    assert r_re.status_code == 200
    assert captured_headers[-1].startswith("import re\n\ndef is_code(s: str) -> bool:")
    assert "Match 3 digits." in captured_headers[-1]

    # 3. POST /v1/ncm/generate with incumbent retention protecting against SyntaxError new candidate
    monkeypatch.setenv("NCM_BWRAP_VERIFY", "0")
    fake_engine.next_code = "def inc(x: int) -> int:\n    return [x + 1"  # SyntaxError!
    r_ret = client.post(
        "/v1/ncm/generate",
        json={
            "expert": "core",
            "header": "def inc(x: int) -> int:\n    \"\"\"Increment x.\"\"\"",
            "public_tests": ["assert inc(1) == 2"],
            "unit_tests": ["assert inc(1) == 2", "assert inc(0) == 999"],
            "incumbent_code": "def inc(x: int) -> int:\n    return x + 1\n",
            "incumbent_route_ok": True,
        },
    )
    assert r_ret.status_code == 200
    d_ret = r_ret.json()
    assert d_ret["selected_candidate"] == "incumbent"
    assert d_ret["incumbent_rank"] == [1, 1, 0]
    assert d_ret["new_candidate_rank"] == [0, 0, 0]
    assert d_ret["code"] == "def inc(x: int) -> int:\n    return x + 1\n"
    assert d_ret["ast_valid"] is True

    # 4. POST /v1/ncm/generate with separate public_tests & unit_tests: winning new candidate displaces failing incumbent
    fake_engine.next_code = "def inc(x: int) -> int:\n    return x + 1 if x >= 0 else 0\n"
    r_win = client.post(
        "/v1/ncm/generate",
        json={
            "expert": "core",
            "header": "def inc(x: int) -> int:\n    \"\"\"Increment non-negative x else 0.\"\"\"",
            "public_tests": ["assert inc(1) == 2"],
            "unit_tests": ["assert inc(-5) == 0"],
            "incumbent_code": "def inc(x: int) -> int:\n    return x + 1\n",
            "incumbent_route_ok": True,
        },
    )
    assert r_win.status_code == 200
    # Combined checks passed to engine.generate_candidates must include both public_tests and unit_tests
    assert captured_unit_tests[-1] == ["assert inc(1) == 2", "assert inc(-5) == 0"]
    d_win = r_win.json()
    assert d_win["selected_candidate"] == "new_recovery_candidate"
    assert d_win["incumbent_rank"] == [1, 1, 0]
    assert d_win["new_candidate_rank"] == [1, 1, 1]
    assert d_win["selected_passed_recovery_assertions"] is True
    assert d_win["tests_passed"] is True
    assert d_win["error"] is None
    assert "else 0" in d_win["code"]


def test_mcp_bridge_promoted_profile_and_schema_parity() -> None:
    import json
    from runtime.server.mcp_bridge import ALL_27_EXPERTS_ENUM, MCP_TOOLS, handle_tool_call

    # 1. Exact parity between MCP_TOOLS and skills/ncm_orchestrator_skill/schemas/ncm_tools.json
    schema_path = ROOT_DIR / "skills" / "ncm_orchestrator_skill" / "schemas" / "ncm_tools.json"
    schema_tools = {t["name"]: t for t in json.loads(schema_path.read_text(encoding="utf-8"))}
    bridge_tools = {t["name"]: t for t in MCP_TOOLS}
    assert set(schema_tools.keys()) == set(bridge_tools.keys())
    assert "ncm_serving_profile" in bridge_tools
    assert len(ALL_27_EXPERTS_ENUM) == 28  # 'auto' + 27 experts
    for name, btool in bridge_tools.items():
        assert set(btool["inputSchema"]["properties"].keys()) == set(schema_tools[name]["parameters"]["properties"].keys())

    # 2. Fake HTTP client verifying ncm_serving_profile & promoted ncm_generate_function forwarding
    calls: List[tuple[str, str, Any]] = []

    class _FakeResp:
        status_code = 200
        text = "{}"

        def __init__(self, payload: Dict[str, Any]):
            self._payload = payload

        def json(self) -> Dict[str, Any]:
            return self._payload

    class _FakeClient:
        def get(self, path: str):
            calls.append(("GET", path, None))
            return _FakeResp({"profile": {"profile_id": "m1-qwen35-4b-ncm-27experts-v1"}})

        def post(self, path: str, json: Any = None, timeout: float = 30.0):
            calls.append(("POST", path, {"json": json, "timeout": timeout}))
            return _FakeResp({"code": "import re\ndef f(): pass", "tests_passed": True})

    r_prof = handle_tool_call("ncm_serving_profile", {}, http_client=_FakeClient())
    assert r_prof["isError"] is False
    assert "m1-qwen35-4b-ncm-27experts-v1" in r_prof["content"][0]["text"]
    assert calls[-1] == ("GET", "/v1/ncm/serving-profile", None)

    gen_args = {
        "expert": "regex_parsing",
        "header": "Match 4 digits.",
        "source_signature": "f(s: str) -> bool",
        "source_contract": "Match exactly 4 ASCII digits.",
        "deterministic_regex_import": True,
        "public_tests": ["assert f('1234') is True"],
        "unit_tests": ["assert f('1234\\n') is False"],
        "incumbent_code": "def f(s): return True",
        "incumbent_route_ok": True,
    }
    r_gen = handle_tool_call("ncm_generate_function", gen_args, http_client=_FakeClient())
    assert r_gen["isError"] is False
    assert calls[-1][0] == "POST"
    assert calls[-1][1] == "/v1/ncm/generate"
    assert calls[-1][2]["timeout"] == 90.0
    assert calls[-1][2]["json"]["deterministic_regex_import"] is True
    assert calls[-1][2]["json"]["incumbent_code"] == "def f(s): return True"
