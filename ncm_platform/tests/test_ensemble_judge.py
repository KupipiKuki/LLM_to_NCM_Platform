"""
Verification Suite for NCM MultiExpertPythonEnsemble, Expanded Docstring Assert Extraction (F12-04),
and FastAPI `POST /v1/ncm/ensemble` Telemetry/Routing Parity (`v2.3.0`).
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.ensemble_judge import MultiExpertPythonEnsemble, score_python_static_quality
from runtime.engine.inference import NCMInferenceEngine
from tests._test_helpers import load_or_build_test_tokenizer


@dataclass
class MockRoster:
    experts: Dict[str, Any]


class MockNCMEngine:
    """Simulates NCMInferenceEngine `.registry` (`.roster`), `pack_*`, and `generate_candidates`."""

    def __init__(self, experts: List[str], synth_fn: Callable):
        self.registry = MockRoster(experts={e: object() for e in experts})
        self.synth_fn = synth_fn
        self.calls: List[Dict[str, Any]] = []

    def pack_header_condition(self, expert: str, header: str, num_candidates: int = 1):
        return {"mode": "header", "expert": expert, "header": header, "num_candidates": num_candidates}

    def pack_infill_condition(self, expert_name: str, prefix_code: str, suffix_code: str, num_candidates: int = 1):
        return {
            "mode": "infill",
            "expert": expert_name,
            "prefix": prefix_code,
            "suffix": suffix_code,
            "num_candidates": num_candidates,
        }

    def generate_candidates(self, expert_name: str, cond_tokens: Dict[str, Any], unit_tests=None, temperature: float = 0.6):
        self.calls.append({"expert": expert_name, "cond": cond_tokens, "temperature": temperature})
        return self.synth_fn(expert_name, cond_tokens, unit_tests, temperature)


class MockGemmaJudgeHandler(BaseHTTPRequestHandler):
    """Mocks an OpenAI-compatible local Gemma Judge requesting a targeted span infill."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        _ = json.loads(self.rfile.read(length).decode("utf-8"))
        reply = {
            "winner_idx": 0,
            "score": 68.0,
            "rationale": "Works but uses nested loops; refactor inner block into generator expression.",
            "needs_refactor": True,
            "prefix_code": "def sum_squares(nums: list) -> int:\n",
            "suffix_code": "\n    return total",
            "refactor_hint": "Replace nested loop with sum(x * x for x in nums)",
        }
        resp = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, format, *args):
        pass


def test_static_quality_rubric():
    clean_typed = (
        "def norm_sq(vals: list) -> float:\n"
        "    return sum(x * x for x in vals)\n"
    )
    deep_nested = (
        "def norm_sq(vals):\n"
        "    total = 0\n"
        "    for x in vals:\n"
        "        if x != 0:\n"
        "            for _ in range(1):\n"
        "                if x > -1e9:\n"
        "                    total += x * x\n"
        "    return total\n"
    )
    s_clean = score_python_static_quality(clean_typed)
    s_nested = score_python_static_quality(deep_nested)
    assert s_clean > s_nested
    assert s_clean == 90.0
    assert score_python_static_quality("def broken(:\n pass") == 0.0


def test_fan_out_selects_best_passing_expert():
    def synth(expert, cond, unit_tests, temperature):
        if expert == "core":
            return {
                "code": "def scale(x: list) -> list:\n    return [v * 3 for v in x]",
                "ast_valid": True,
                "tests_passed": False,
                "error": "AssertionError",
                "latency_ms": 8.0,
            }
        return {
            "code": "def scale(x: list) -> list:\n    return [v * 2 for v in x]",
            "ast_valid": True,
            "tests_passed": True,
            "error": None,
            "latency_ms": 9.0,
        }

    engine = MockNCMEngine(["core", "scimath"], synth)
    ens = MultiExpertPythonEnsemble(engine, default_experts=["core", "scimath"])
    out = ens.solve_with_refactor_loop(
        header="def scale(x: list) -> list:",
        unit_tests=["assert scale([1, 2]) == [2, 4]"],
        max_iterations=3,
    )
    assert out.success is True
    assert out.winning_expert == "scimath"
    assert out.iterations_used == 1
    assert out.fallback_to_orchestrator is False


def test_fast_path_primary_avoids_secondary_calls():
    def synth(expert, cond, unit_tests, temperature):
        return {
            "code": "def scale(x: list) -> list:\n    return [v * 2 for v in x]",
            "ast_valid": True,
            "tests_passed": True,
            "error": None,
            "latency_ms": 6.0,
        }

    engine = MockNCMEngine(["core", "scimath", "data"], synth)
    ens = MultiExpertPythonEnsemble(engine, default_experts=["core", "scimath", "data"])
    out = ens.solve_with_refactor_loop(
        header="def scale(x: list) -> list:",
        unit_tests=["assert scale([1, 2]) == [2, 4]"],
        max_iterations=3,
        fast_path_primary=True,
    )
    assert out.success is True and out.winning_expert == "core"
    assert len(engine.calls) == 1
    assert out.history[0]["action"] == "accepted_fast_path"


def test_retry_with_error_constraint_succeeds_on_iter_2():
    def synth(expert, cond, unit_tests, temperature):
        if "ZeroDivisionError" in cond["header"]:
            return {
                "code": "def safe_div(a: float, b: float) -> float:\n    return 0.0 if b == 0 else a / b",
                "ast_valid": True,
                "tests_passed": True,
                "error": None,
                "latency_ms": 7.5,
            }
        return {
            "code": "def safe_div(a: float, b: float) -> float:\n    return a / b",
            "ast_valid": True,
            "tests_passed": False,
            "error": "ZeroDivisionError('division by zero')",
            "latency_ms": 7.0,
        }

    engine = MockNCMEngine(["core"], synth)
    ens = MultiExpertPythonEnsemble(engine, default_experts=["core"])
    out = ens.solve_with_refactor_loop(
        header="def safe_div(a: float, b: float) -> float:",
        unit_tests=["assert safe_div(4, 0) == 0.0"],
        max_iterations=3,
    )
    assert out.success is True
    assert out.iterations_used == 2
    assert "retry_with_constraint" in out.history[0]["action"]
    assert out.history[1]["action"] == "accepted_optimal"


def test_llm_judge_triggers_infill_refactor_and_accepts_improvement():
    server = HTTPServer(("127.0.0.1", 0), MockGemmaJudgeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        def synth(expert, cond, unit_tests, temperature):
            if cond["mode"] == "infill":
                return {
                    "code": "def sum_squares(nums: list) -> int:\n    total = sum(x * x for x in nums)\n    return total",
                    "ast_valid": True,
                    "tests_passed": True,
                    "error": None,
                    "latency_ms": 6.0,
                }
            return {
                "code": (
                    "def sum_squares(nums: list) -> int:\n"
                    "    total = 0\n"
                    "    for x in nums:\n"
                    "        if x != 0:\n"
                    "            for _ in range(1):\n"
                    "                total += x * x\n"
                    "    return total"
                ),
                "ast_valid": True,
                "tests_passed": True,
                "error": None,
                "latency_ms": 8.0,
            }

        engine = MockNCMEngine(["core", "scimath"], synth)
        ens = MultiExpertPythonEnsemble(
            engine,
            default_experts=["core", "scimath"],
            judge_llm_cfg={"model": "gemma3:4b", "base_url": f"http://127.0.0.1:{port}/v1"},
        )
        out = ens.solve_with_refactor_loop(
            header="def sum_squares(nums: list) -> int:",
            unit_tests=["assert sum_squares([2, 3]) == 13"],
            max_iterations=3,
            target_score=85.0,
        )
        assert out.success is True
        assert out.judge_score == 90.0
        assert "sum(x * x for x in nums)" in out.best_code
        assert out.history[0]["action"] == "infill_refactor_accepted"
    finally:
        server.shutdown()


def test_failed_infill_refactor_keeps_original_passing_solution():
    server = HTTPServer(("127.0.0.1", 0), MockGemmaJudgeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        original_code = "def sum_squares(nums: list) -> int:\n    t = 0\n    for x in nums:\n        t += x * x\n    return t"

        def synth(expert, cond, unit_tests, temperature):
            if cond["mode"] == "infill":
                return {
                    "code": "def sum_squares(nums: list) -> int:\n    return -1",
                    "ast_valid": True,
                    "tests_passed": False,
                    "error": "AssertionError",
                    "latency_ms": 5.0,
                }
            return {
                "code": original_code,
                "ast_valid": True,
                "tests_passed": True,
                "error": None,
                "latency_ms": 8.0,
            }

        engine = MockNCMEngine(["core"], synth)
        ens = MultiExpertPythonEnsemble(
            engine,
            default_experts=["core"],
            judge_llm_cfg={"model": "gemma3:4b", "base_url": f"http://127.0.0.1:{port}/v1"},
        )
        out = ens.solve_with_refactor_loop(
            header="def sum_squares(nums: list) -> int:",
            unit_tests=["assert sum_squares([2, 3]) == 13"],
            max_iterations=2,
            target_score=85.0,
        )
        assert out.success is True
        assert out.best_code == original_code
        assert "infill_refactor_failed_tests" in out.history[0]["action"]
    finally:
        server.shutdown()


def test_hard_stop_triggers_orchestrator_fallback():
    def synth(expert, cond, unit_tests, temperature):
        return {
            "code": "def solve(x): return None",
            "ast_valid": True,
            "tests_passed": False,
            "error": "AssertionError: expected 42",
            "latency_ms": 5.0,
        }

    engine = MockNCMEngine(["core", "data"], synth)
    ens = MultiExpertPythonEnsemble(engine, default_experts=["core", "data"])
    out = ens.solve_with_refactor_loop(
        header="def solve(x):",
        unit_tests=["assert solve(1) == 42"],
        max_iterations=2,
    )
    assert out.success is False
    assert out.fallback_to_orchestrator is True
    assert out.iterations_used == 2
    assert out.winning_expert is None


def test_expanded_docstring_asserts_and_fastapi_ensemble_route():
    from fastapi.testclient import TestClient
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from runtime.server.api import create_app
    from runtime.telemetry import NCMKnowledgeDB

    he_arrow = (
        "def separate_paren_groups(paren_string: str) -> list:\n"
        '    """ Separate groups of nested parentheses.\n'
        "    separate_paren_groups('( ) (( )) (( )( ))') == ['()', '(())', '(()())']\n"
        '    """\n'
    )
    asserts_eq = NCMInferenceEngine._extract_doctest_asserts(he_arrow)
    assert asserts_eq == ["assert (separate_paren_groups('( ) (( )) (( )( ))')) == (['()', '(())', '(()())'])"]

    he_ret = (
        "def rolling_max(numbers: list) -> list:\n"
        '    """ Rolling max example:\n'
        "    rolling_max([1, 2, 3, 2]) -> [1, 2, 3, 3]\n"
        "    Prose line should not parse -> unclosed [bracket\n"
        '    """\n'
    )
    asserts_ret = NCMInferenceEngine._extract_doctest_asserts(he_ret)
    assert asserts_ret == ["assert (rolling_max([1, 2, 3, 2])) == ([1, 2, 3, 3])"]

    # Offline tiny TestClient check for POST /v1/ncm/ensemble + X-NCM-No-Log
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        base_dir = ws / "base"
        ad_dir = ws / "adapter_core"
        base_dir.mkdir()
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
        m = Qwen2ForCausalLM(cfg)
        m.save_pretrained(str(base_dir))
        pm = get_peft_model(m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        pm.save_pretrained(str(ad_dir))

        reg_path = ws / "registry.json"
        reg_path.write_text(
            json.dumps({
                "runtime_version": "2.3.0",
                "max_vram_gb": 1.5,
                "knowledge_db_path": str(ws / "k.db"),
                "pools": {"p": {"enabled": True, "backend": "hf_lora", "base_model": str(base_dir), "seq_len": 128}},
                "experts": {
                    "core": {"enabled": True, "pool": "p", "adapter_path": str(ad_dir), "verifier": "python_ast_exec", "default_temperature": 0.2},
                },
            }),
            encoding="utf-8",
        )
        app = create_app(registry_path=str(reg_path), knowledge_db_path=str(ws / "k.db"))
        with TestClient(app) as client:
            resp = client.post(
                "/v1/ncm/ensemble",
                headers={"X-NCM-No-Log": "1"},
                json={"header": "def add(a: int, b: int) -> int:", "unit_tests": [], "max_iterations": 1},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "iterations_used" in data and "history" in data
            assert NCMKnowledgeDB(ws / "k.db").get_summary_stats()["invocations"] == 0


def test_extract_mbpp_plus_docstring_asserts_and_fim_overlap_trim():
    # F13-01: EvalPlus MBPP+ writes assertions before/inside docstring
    mbpp_prompt = (
        '"""\n'
        "Write a function to check if a number is even.\n"
        "assert is_even(4) == True\n"
        "assert is_even(3) == False\n"
        "assert os.system('echo no') == 0\n"
        '"""\n'
        "def is_even(n):\n"
    )
    extracted = NCMInferenceEngine._extract_doctest_asserts(mbpp_prompt)
    assert extracted == ["assert is_even(4) == True", "assert is_even(3) == False"]

    # F13-04: FIM trailing suffix-line duplicate trimmed cleanly
    trimmed = NCMInferenceEngine._trim_infill_suffix_overlap("    volts = kv * 1000.0\n    return volts\n", "\n    return volts")
    assert trimmed.strip() == "volts = kv * 1000.0"


def test_edge_test_synthesizer_consensus_tie_breaking():
    def synth(expert, cond, unit_tests, temperature):
        if expert == "edge_test_synthesizer":
            return {
                "code": (
                    f"{cond['header']}\n"
                    "    assert first_pos([]) is None\n"
                    "    assert first_pos([-2, 3]) == 3\n"
                ),
                "ast_valid": True,
                "tests_passed": True,
                "error": None,
                "latency_ms": 5.0,
            }
        if expert == "core":
            # Buggy on empty list []
            return {
                "code": "def first_pos(xs: list):\n    return [x for x in xs if x > 0][0]",
                "ast_valid": True,
                "tests_passed": True,
                "error": None,
                "latency_ms": 6.0,
            }
        # Robust on empty list []
        return {
            "code": "def first_pos(xs: list):\n    for x in xs:\n        if x > 0:\n            return x\n    return None",
            "ast_valid": True,
            "tests_passed": True,
            "error": None,
            "latency_ms": 7.0,
        }

    engine = MockNCMEngine(["core", "algo_competitive", "edge_test_synthesizer"], synth)
    ens = MultiExpertPythonEnsemble(engine, default_experts=["core", "algo_competitive"])
    out = ens.solve_with_refactor_loop(
        header='def first_pos(xs: list):\n    """first_pos([1, 2]) == 1"""',
        unit_tests=[],
        max_iterations=1,
        fast_path_primary=False,
    )
    assert out.success is True
    assert out.winning_expert == "algo_competitive"
    assert "return None" in out.best_code


def test_behavioral_boundary_consensus_prefers_crash_free_consensus_without_tests():
    class PoolMockEngine(MockNCMEngine):
        def generate_candidate_pool(self, expert_name: str, cond_tokens, unit_tests=None, temperature: float = 0.6):
            return self.synth_fn(expert_name, cond_tokens, unit_tests, temperature)

    def synth_pool(expert, cond, unit_tests, temperature):
        if expert == "core":
            return [
                # Brittle: IndexError on empty list []
                {"expert": "core", "code": "def first_pos(xs: list):\n    return [x for x in xs if x > 0][0]", "ast_valid": True, "tests_passed": True, "error": None, "latency_ms": 4.0},
                # Robust A
                {"expert": "core", "code": "def first_pos(xs: list):\n    for x in xs:\n        if x > 0:\n            return x\n    return None", "ast_valid": True, "tests_passed": True, "error": None, "latency_ms": 0.0},
            ]
        # algo_competitive agrees with Robust A on all boundary probes
        return [
            {"expert": "algo_competitive", "code": "def first_pos(xs: list):\n    vals = [v for v in xs if v > 0]\n    return vals[0] if vals else None", "ast_valid": True, "tests_passed": True, "error": None, "latency_ms": 5.0},
        ]

    engine = PoolMockEngine(["core", "algo_competitive"], synth_pool)
    ens = MultiExpertPythonEnsemble(engine, default_experts=["core", "algo_competitive"])
    out = ens.solve_with_refactor_loop(
        header='def first_pos(xs: list):\n    """Return first positive integer or None.\n    >>> first_pos([-1, 2])\n    2\n    """',
        unit_tests=[],
        candidates_per_expert=2,
        max_iterations=1,
        target_score=70.0,
    )
    assert out.success is True
    assert "[0]" not in out.best_code or "if vals else None" in out.best_code
    assert "None" in out.best_code


