"""
Model Context Protocol (MCP) Stdio JSON-RPC Bridge for NCM Multi-Pool Runtime.
Forwards `ncm_generate_function`, `ncm_infill_block`, and `ncm_list_experts`
to the local FastAPI NCM Inference Daemon (`http://127.0.0.1:8765`).
"""
import json
import os
import sys
from typing import Any, Dict

import httpx

DAEMON_URL = os.environ.get("NCM_DAEMON_URL", "http://127.0.0.1:8765")

MCP_TOOLS = [
    {
        "name": "ncm_generate_function",
        "description": (
            "Generates a standalone function or UI component using a fast parallel "
            "Next-Concept Modeling (NCM) specialist and verifies it via static & sandbox tests."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "expert": {
                    "type": "string",
                    "description": "Specialist name from NCM roster (auto, core, algo_competitive, data, scimath, grid, godot_4_7, web_ui, web_js, java_core, matlab_sim, logic_reasoner, math_pot, stem_mcq_cot, sql_analytics).",
                },
                "header": {
                    "type": "string",
                    "description": "Function signature with type hints and concise docstring / doc-comment.",
                },
                "unit_tests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Self-contained assert statements using inline mock inputs.",
                },
                "required_selectors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional CSS selectors required in generated web_ui HTML/CSS.",
                },
                "num_candidates": {"type": "integer", "default": 4, "minimum": 1, "maximum": 8},
                "temperature": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.5,
                    "description": "Sampling temperature (omit to use the expert's registry.json default).",
                },
            },
            "required": ["expert", "header"],
        },
    },
    {
        "name": "ncm_infill_block",
        "description": "Infills a masked middle block between fixed prefix_code and suffix_code using parallel or FIM NCM conditioning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expert": {"type": "string"},
                "prefix_code": {"type": "string"},
                "suffix_code": {"type": "string"},
                "unit_tests": {"type": "array", "items": {"type": "string"}},
                "num_candidates": {"type": "integer", "default": 4, "minimum": 1, "maximum": 8},
                "temperature": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.5,
                    "description": "Sampling temperature (omit to use the expert's registry.json default).",
                },
            },
            "required": ["expert", "prefix_code", "suffix_code"],
        },
    },
    {
        "name": "ncm_ensemble_generate",
        "description": (
            "Fans a Python specification across multiple NCM specialists with deterministic sandbox filtering, "
            "static AST/LLM judging, constraint-guided retry, and bounded FIM refactoring."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "header": {"type": "string", "description": "Function signature with type hints and concise docstring."},
                "unit_tests": {"type": "array", "items": {"type": "string"}, "default": []},
                "experts": {"type": "array", "items": {"type": "string"}},
                "candidates_per_expert": {"type": "integer", "default": 2, "minimum": 1, "maximum": 4},
                "max_iterations": {"type": "integer", "default": 3, "minimum": 1, "maximum": 5},
                "use_llm_judge": {"type": "boolean", "default": False},
                "fast_path_primary": {"type": "boolean", "default": True},
            },
            "required": ["header"],
        },
    },
    {
        "name": "ncm_list_experts",
        "description": "Lists currently loaded NCM latent pools, specialist models, sequence window sizes, and VRAM usage.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    is_local = any(h in DAEMON_URL for h in ("127.0.0.1", "localhost", "::1"))
    with httpx.Client(base_url=DAEMON_URL, timeout=30.0, trust_env=not is_local) as client:
        if name == "ncm_list_experts":
            resp = client.get("/v1/ncm/roster")
        elif name == "ncm_generate_function":
            resp = client.post("/v1/ncm/generate", json=args)
        elif name == "ncm_infill_block":
            resp = client.post("/v1/ncm/infill", json=args)
        elif name == "ncm_ensemble_generate":
            resp = client.post("/v1/ncm/ensemble", json=args, timeout=90.0)
        else:
            return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}

        if resp.status_code >= 400:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"NCM Runtime HTTP {resp.status_code}: {resp.text}"}],
            }

        data = resp.json()
        return {
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
        }


def serve_stdio() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params", {})

        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ncm-platform-mcp", "version": "2.5.0"},
            }
        elif method == "tools/list":
            result = {"tools": MCP_TOOLS}
        elif method == "tools/call":
            result = handle_tool_call(params.get("name", ""), params.get("arguments", {}))
        elif msg_id is None:
            continue
        else:
            response = {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
            continue

        if msg_id is not None:
            response = {"jsonrpc": "2.0", "id": msg_id, "result": result}
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
