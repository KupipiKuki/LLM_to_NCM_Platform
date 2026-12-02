"""
Live MCP Stdio Polyglot Demonstration (Phase 2 / R11-04):
Exercises the remaining compiled/engine specialists (`java_core`, `matlab_sim`, `godot_4_7`)
plus `expert="auto"` over the real `runtime.server.mcp_bridge` JSON-RPC stdio subprocess,
completing 10/10 end-to-end specialist coverage alongside `run_microgrid_work_demo.py`.
Usage:
    python demos/run_mcp_polyglot_demo.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "demos" / "output"


def run_mcp_polyglot_showcase() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["NCM_DAEMON_URL"] = env.get("NCM_DAEMON_URL", "http://127.0.0.1:8765")
    env["NO_PROXY"] = "127.0.0.1,localhost"
    has_jdk = bool(shutil.which("javac") and shutil.which("java"))

    java_args = {
        "expert": "java_core",
        "header": "/** Computes clamped duty cycle percent between 0 and 100. */\npublic static int clampPercent(int val) {",
        "num_candidates": 4,
    }
    if has_jdk:
        java_args["unit_tests"] = [
            "assert clampPercent(120) == 100;",
            "assert clampPercent(-5) == 0;",
            "assert clampPercent(45) == 45;",
        ]

    calls = [
        {
            "id": 3,
            "name": "ncm_generate_function",
            "arguments": java_args,
        },
        {
            "id": 4,
            "name": "ncm_generate_function",
            "arguments": {
                "expert": "matlab_sim",
                "header": "function y = clamp_signal(u, limit)\n% Symmetrical saturation clamp in [-limit, limit].",
                "num_candidates": 4,
            },
        },
        {
            "id": 5,
            "name": "ncm_generate_function",
            "arguments": {
                "expert": "godot_4_7",
                "header": "# Moves a CharacterBody2D velocity smoothly toward target speed.\nfunc approach_speed(vel: Vector2, target_x: float, accel: float, delta: float) -> Vector2:",
                "num_candidates": 4,
            },
        },
        {
            "id": 6,
            "name": "ncm_generate_function",
            "arguments": {
                "expert": "auto",
                "header": (
                    "def rolling_peak_kw(values: list[float], window: int = 3) -> list[float]:\n"
                    '    """Return rolling maximum over window size using pandas Series.rolling."""'
                ),
                "unit_tests": [
                    "import pandas as pd; res = rolling_peak_kw([1.0, 4.0, 2.0, 5.0], 2); assert abs(res[1] - 4.0) < 1e-6 and abs(res[3] - 5.0) < 1e-6"
                ],
                "num_candidates": 4,
            },
        },
        {
            "id": 7,
            "name": "ncm_generate_function",
            "arguments": {
                "expert": "sql_analytics",
                "header": (
                    "-- SQLite Schema:\n"
                    "-- CREATE TABLE substations(id INT, zone TEXT);\n"
                    "-- CREATE TABLE feeder_loads(sub_id INT, mw REAL);\n"
                    "-- Task: Return zone and SUM(feeder_loads.mw) AS total_mw via JOIN grouped by zone ordered by zone ASC.\n"
                    "-- SQLite Query:"
                ),
                "unit_tests": [
                    json.dumps(
                        {
                            "setup_sql": [
                                "CREATE TABLE substations(id INT, zone TEXT);",
                                "CREATE TABLE feeder_loads(sub_id INT, mw REAL);",
                                "INSERT INTO substations VALUES (1, 'East'), (2, 'West');",
                                "INSERT INTO feeder_loads VALUES (1, 14.5), (1, 5.5), (2, 12.0);",
                            ],
                            "expected_rows": [["East", 20.0], ["West", 12.0]],
                            "order_sensitive": True,
                        }
                    )
                ],
                "num_candidates": 4,
            },
        },
    ]

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ] + [
        {"jsonrpc": "2.0", "id": c["id"], "method": "tools/call", "params": {"name": c["name"], "arguments": c["arguments"]}}
        for c in calls
    ]

    proc = subprocess.run(
        [sys.executable, "-m", "runtime.server.mcp_bridge"],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        capture_output=True,
        text=True,
        cwd=str(ROOT_DIR),
        env=env,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MCP subprocess failed ({proc.returncode}): {proc.stderr}")

    responses = {}
    for line in proc.stdout.splitlines():
        if line.strip():
            obj = json.loads(line)
            responses[obj["id"]] = obj

    server_info = responses[1]["result"]["serverInfo"]
    tools = [t["name"] for t in responses[2]["result"]["tools"]]

    call_summaries = []
    for c in calls:
        res_block = responses[c["id"]]["result"]
        if res_block.get("isError"):
            raise RuntimeError(f"MCP call {c['id']} failed: {res_block}")
        payload = json.loads(res_block["content"][0]["text"])
        if not (payload["ast_valid"] and payload["tests_passed"]):
            raise RuntimeError(f"MCP verification failed for call {c['id']}: {payload}")
        call_summaries.append(
            {
                "requested_expert": c["arguments"]["expert"],
                "ast_valid": payload["ast_valid"],
                "tests_passed": payload["tests_passed"],
                "latency_ms": payload["latency_ms"],
                "candidate_index": payload["candidate_index"],
                "code": payload["code"],
            }
        )

    out = {
        "demo": "mcp_polyglot_showcase_v221",
        "server_info": server_info,
        "tools": tools,
        "calls_verified": len(call_summaries),
        "calls_total": len(calls),
        "results": call_summaries,
    }
    out_path = OUTPUT_DIR / "mcp_polyglot_demo_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    summary = run_mcp_polyglot_showcase()
    print(
        json.dumps(
            {
                "server_info": summary["server_info"],
                "tools": summary["tools"],
                "calls_verified": f"{summary['calls_verified']}/{summary['calls_total']}",
            },
            indent=2,
        )
    )
