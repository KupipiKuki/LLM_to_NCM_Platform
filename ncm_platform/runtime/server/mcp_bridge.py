"""
Model Context Protocol (MCP) Stdio JSON-RPC Bridge for NCM Multi-Pool Runtime.
Forwards `ncm_generate_function`, `ncm_infill_block`, `ncm_ensemble_generate`,
`ncm_list_experts`, and `ncm_serving_profile` to the local FastAPI NCM Inference
Daemon (`http://127.0.0.1:8765`, promoted profile `m1-qwen35-4b-ncm-27experts-v1`).
"""
import json
import os
import sys
from typing import Any, Dict, List, Optional

from runtime.visual.contracts import is_visual_profile_enabled

DAEMON_URL = os.environ.get("NCM_DAEMON_URL", "http://127.0.0.1:8765")
CONTROLLER_URL = os.environ.get("NCM_CONTROLLER_URL", "http://127.0.0.1:19932")

ALL_27_EXPERTS_ENUM = [
    "auto",
    "core",
    "algo_competitive",
    "data",
    "scimath",
    "grid",
    "godot_4_7",
    "web_ui",
    "web_js",
    "java_core",
    "matlab_sim",
    "logic_reasoner",
    "math_pot",
    "stem_mcq_cot",
    "sql_analytics",
    "shell_cli_ops",
    "devops_config_yaml",
    "security_sast_hardening",
    "structured_data_extract",
    "bugfix_diff_patch",
    "api_schema_contracts",
    "typescript_strict",
    "unit_test_synth",
    "fastapi_backend",
    "regex_parsing",
    "git_workflow_ops",
    "task_planner_router",
    "code_review_critique",
]

MCP_TOOLS = [
    {
        "name": "ncm_generate_function",
        "description": (
            "Generates a standalone function or UI component using a fast parallel "
            "Next-Concept Modeling (NCM) specialist and verifies it via static & sandbox tests "
            "(supports Milestone-1 authoritative header assembly, deterministic regex import, "
            "and ranked incumbent recovery retention)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "expert": {
                    "type": "string",
                    "enum": ALL_27_EXPERTS_ENUM,
                    "description": "Specialist name from the 27-expert NCM roster (or 'auto' for automatic routing).",
                },
                "header": {
                    "type": "string",
                    "description": "Function signature with type hints and concise docstring / doc-comment (or guidance when source_signature is set).",
                },
                "unit_tests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Self-contained assert statements (or recovery regression assertions when public_tests is also supplied).",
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
                "source_signature": {
                    "type": "string",
                    "description": "Optional immutable source signature for authoritative header assembly.",
                },
                "source_contract": {
                    "type": "string",
                    "description": "Optional verbatim source contract preserved in the docstring.",
                },
                "deterministic_regex_import": {
                    "type": "boolean",
                    "default": False,
                    "description": "Deterministically prepend `import re` for `regex_parsing` under clean Bubblewrap namespace.",
                },
                "incumbent_code": {
                    "type": "string",
                    "description": "Optional route-qualified Turn-1 incumbent candidate for lexicographic ranked recovery retention.",
                },
                "incumbent_route_ok": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether incumbent_code was route-qualified.",
                },
                "public_tests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional original public smoke tests separated from recovery regression assertions.",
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
                "expert": {"type": "string", "enum": ALL_27_EXPERTS_ENUM},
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
    {
        "name": "ncm_serving_profile",
        "description": "Returns the pinned promoted serving profile (m1-qwen35-4b-ncm-27experts-v1), Bubblewrap containment posture, and live registry SHA-256 digests.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "ncm_orchestrate_goal",
        "description": "Plans and executes a multi-specialist acyclic DAG via POST /v1/ncm/orchestrate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "High-level software/scientific objective."},
                "override_steps": {"type": "array", "items": {"type": "object"}},
                "num_candidates": {"type": "integer", "default": 4},
                "max_retries_per_step": {"type": "integer", "default": 2},
                "temperature": {"type": "number"},
            },
            "required": ["goal"],
        },
    },
]

VISUAL_MCP_TOOLS = [
    {
        "name": "ncm_visual_discover",
        "description": "Lists opt-in visual backend capabilities, capacity budgets, and portfolio candidates.",
        "inputSchema": {
            "type": "object",
            "properties": {"include_portfolio": {"type": "boolean", "default": True}},
        },
    },
    {
        "name": "ncm_visual_submit_job",
        "description": "Submits a typed visual job (e.g., TEX-01-procedural-pbr or GEO-01-pbr-glb-bind) with optional DAG dependencies and idempotency key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "capability_id": {"type": "string"},
                "inputs": {"type": "object", "default": {}},
                "depends_on": {"type": "array", "items": {"type": "string"}, "default": []},
                "expected_outputs": {"type": "array", "items": {"type": "string"}, "default": []},
                "constraints": {"type": "object", "default": {}},
                "deadline_s": {"type": "number", "default": 30.0},
                "idempotency_key": {"type": "string"},
                "seed": {"type": "integer", "default": 42},
                "run_async": {"type": "boolean", "default": False},
            },
            "required": ["capability_id"],
        },
    },
    {
        "name": "ncm_visual_job_status",
        "description": "Retrieves status, identities, outcome code, and terminal artifact_id for a visual job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "ncm_visual_cancel_job",
        "description": "Requests cancellation of an in-flight visual job while retaining reservation until worker exit.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "ncm_visual_get_artifact",
        "description": "Retrieves an immutable verified visual artifact manifest by artifact_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}},
            "required": ["artifact_id"],
        },
    },
]

_VISUAL_TOOL_NAMES = frozenset(t["name"] for t in VISUAL_MCP_TOOLS)


def get_mcp_tools(visual_profile_enabled: Optional[bool] = None) -> List[Dict[str, Any]]:
    """Return incumbent MCP tools; append visual tools only when the opt-in visual profile is active."""
    if is_visual_profile_enabled(visual_profile_enabled):
        return list(MCP_TOOLS) + list(VISUAL_MCP_TOOLS)
    return list(MCP_TOOLS)


def handle_tool_call(
    name: str,
    args: Dict[str, Any],
    *,
    visual_profile_enabled: Optional[bool] = None,
    http_client: Optional[Any] = None,
) -> Dict[str, Any]:
    if name in _VISUAL_TOOL_NAMES and not is_visual_profile_enabled(visual_profile_enabled):
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"Visual profile is disabled; tool {name!r} unavailable"}],
        }

    is_local = any(h in DAEMON_URL for h in ("127.0.0.1", "localhost", "::1"))
    owns_client = http_client is None
    if http_client is None:
        import httpx

        client = httpx.Client(base_url=DAEMON_URL, timeout=30.0, trust_env=not is_local)
    else:
        client = http_client
    try:
        if name == "ncm_list_experts":
            resp = client.get("/v1/ncm/roster")
        elif name == "ncm_serving_profile":
            resp = client.get("/v1/ncm/serving-profile")
        elif name == "ncm_generate_function":
            resp = client.post("/v1/ncm/generate", json=args, timeout=90.0)
        elif name == "ncm_infill_block":
            resp = client.post("/v1/ncm/infill", json=args, timeout=90.0)
        elif name == "ncm_ensemble_generate":
            resp = client.post("/v1/ncm/ensemble", json=args, timeout=90.0)
        elif name == "ncm_orchestrate_goal":
            resp = client.post("/v1/ncm/orchestrate", json=args, timeout=180.0)
        elif name == "ncm_visual_discover":
            inc = bool(args.get("include_portfolio", True))
            resp = client.get(f"/v1/ncm/visual/capabilities?include_portfolio={'true' if inc else 'false'}")
        elif name == "ncm_visual_submit_job":
            resp = client.post("/v1/ncm/visual/jobs", json=args)
        elif name == "ncm_visual_job_status":
            resp = client.get(f"/v1/ncm/visual/jobs/{args['job_id']}")
        elif name == "ncm_visual_cancel_job":
            resp = client.post(f"/v1/ncm/visual/jobs/{args['job_id']}/cancel")
        elif name == "ncm_visual_get_artifact":
            resp = client.get(f"/v1/ncm/visual/artifacts/{args['artifact_id']}")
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
    finally:
        if owns_client:
            client.close()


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
                "serverInfo": {"name": "ncm-platform-mcp", "version": "3.2.0"},
            }
        elif method == "tools/list":
            result = {"tools": get_mcp_tools()}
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
