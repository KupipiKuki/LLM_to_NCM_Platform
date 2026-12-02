"""
Lightweight MCP (Model Context Protocol) Stdio Bridge for NCM Runtime.
Forwards MCP tool calls (`ncm_generate_function`, `ncm_infill_block`, `ncm_list_experts`)
to the persistent FastAPI NCM Inference Runtime.
"""
import json
import os
import sys
import urllib.request
import urllib.error

API_BASE = os.environ.get("NCM_API_URL", "http://127.0.0.1:8088")


def _http_json(path: str, payload: dict = None) -> dict:
    url = f"{API_BASE}{path}"
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}"}
    except Exception as e:
        return {"error": repr(e)}


def dispatch_tool(name: str, args: dict) -> dict:
    if name == "ncm_list_experts":
        return _http_json("/v1/ncm/roster")
    elif name == "ncm_generate_function":
        return _http_json("/v1/ncm/generate", args)
    elif name == "ncm_infill_block":
        return _http_json("/v1/ncm/infill", args)
    return {"error": f"Unknown tool: {name}"}


def main():
    schema_path = os.path.join(os.path.dirname(__file__), "..", "..", "ncm_orchestrator_skill", "schemas", "ncm_tools.json")
    with open(schema_path, "r", encoding="utf-8") as f:
        tools_spec = json.load(f)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        req_id = msg.get("id")
        method = msg.get("method")

        if method == "initialize":
            res = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "ncm-mcp-bridge", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            }
        elif method == "tools/list":
            res = {"tools": [{"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]} for t in tools_spec]}
        elif method == "tools/call":
            params = msg.get("params", {})
            tool_out = dispatch_tool(params.get("name", ""), params.get("arguments", {}))
            res = {"content": [{"type": "text", "text": json.dumps(tool_out, indent=2)}]}
        else:
            continue

        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
