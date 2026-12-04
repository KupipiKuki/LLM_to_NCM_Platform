"""
Autonomous Mixture-of-Specialists Showcase (`v3.2.1`):
Calls `POST /v1/ncm/orchestrate` on a running or self-hosted `ncm-serve` daemon
(e.g. `registry_v32_15b_27experts.json`) to plan and execute multi-specialist DAGs end-to-end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def run_showcase(daemon_url: str, no_log: bool = True) -> List[Dict[str, Any]]:
    base = daemon_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if no_log:
        headers["X-NCM-No-Log"] = "1"

    workflows = [
        {
            "name": "API Schema -> FastAPI -> Pytest -> Code Review",
            "payload": {
                "goal": (
                    "Define a Pydantic API schema for orders, then implement the FastAPI POST /orders endpoint, "
                    "then write pytest unit tests, then run a code review audit"
                ),
                "num_candidates": 2,
                "max_retries_per_step": 2,
                "run_final_review": True,
            },
        },
        {
            "name": "Regex Extraction -> SQL Aggregation -> Pandas Rollup",
            "payload": {
                "goal": (
                    "Parse metric tokens with Python regex, then aggregate rows in SQLite SQL, "
                    "then compute pandas DataFrame KPIs"
                ),
                "num_candidates": 2,
                "max_retries_per_step": 2,
                "run_final_review": False,
            },
        },
    ]

    outcomes: List[Dict[str, Any]] = []
    for wf in workflows:
        req = urllib.request.Request(
            f"{base}/v1/ncm/orchestrate",
            data=json.dumps(wf["payload"]).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        outcomes.append({"workflow": wf["name"], **body})
        print(f"\n=== {wf['name']} ===", flush=True)
        print(
            f"Plan valid: {body['plan_valid']} | Overall success: {body['success']} | Total ms: {body['total_latency_ms']}",
            flush=True,
        )
        for st in body.get("step_results", []):
            print(
                f"  [{st['step_id']}] expert={st['expert']} deps={st['depends_on']} "
                f"ast={st['ast_valid']} tests={st['tests_passed']} attempts={st['attempts']} ({st['latency_ms']} ms)",
                flush=True,
            )
        if body.get("final_review"):
            print(f"  [final_review] {body['final_review']}", flush=True)
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo for POST /v1/ncm/orchestrate multi-specialist DAG execution.")
    parser.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--registry",
        default=None,
        help="Optional registry JSON path to launch a temporary ManagedNCMDaemon automatically.",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out", default=None, help="Optional JSON output path for showcase results.")
    parser.add_argument("--log-telemetry", action="store_true", help="Allow telemetry DB writes (disabled by default).")
    args = parser.parse_args()

    health_info: Optional[Dict[str, Any]] = None
    if args.registry:
        from benchmarks.run_local_validation import ManagedNCMDaemon

        reg_path = Path(args.registry)
        if not reg_path.is_absolute():
            reg_path = ROOT_DIR / reg_path
        daemon = ManagedNCMDaemon(registry_path=reg_path, port=args.port, log_tag="autonomous_demo")
        try:
            health_info = daemon.start()
            outcomes = run_showcase(daemon_url=daemon.url, no_log=not args.log_telemetry)
        finally:
            daemon.stop()
    else:
        outcomes = run_showcase(daemon_url=args.daemon_url, no_log=not args.log_telemetry)

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT_DIR / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"health": health_info, "outcomes": outcomes} if health_info is not None else {"outcomes": outcomes}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved autonomous demo report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
