"""Stdlib argparse CLI for Pilot Increment 2 (P4B) Telemetry & Release-Gate Service.

Usage:
    python -m pilot.cli [--repo-root <path>] <subcommand> ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

from pilot.pipeline import (
    build_evidence_bundle,
    ingest_telemetry_jsonl,
    verify_closeout_readiness,
)
from pilot.service import (
    handle_evaluate_gate,
    handle_health,
    handle_trace,
    handle_verify_artifacts,
)


def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pilot.cli",
        description="NCM Pilot Increment 2 Telemetry & Release-Gate CLI",
    )
    parser.add_argument("--repo-root", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check Pilot service health")

    p_gate = sub.add_parser("evaluate-gate", help="Validate handoff event JSON")
    p_gate.add_argument("--event-path", required=True)
    p_gate.add_argument("--phase-id", default=None)

    p_art = sub.add_parser("verify-artifacts", help="Verify artifact SHA-256 digests")
    p_art.add_argument("--spec-json", required=True)

    p_trace = sub.add_parser("trace", help="Run SysML EC/VC trace coverage check")
    p_trace.add_argument("--phase-id", default=None)
    p_trace.add_argument("--probe-external-tool", action="store_true")

    p_ing = sub.add_parser("ingest-telemetry", help="Ingest and validate replay telemetry JSONL")
    p_ing.add_argument("--jsonl-path", required=True)
    p_ing.add_argument("--allow-non-staged", action="store_true")

    p_bun = sub.add_parser("bundle-manifest", help="Build LF hash manifest bundle")
    p_bun.add_argument("--phase-id", default="P4B")
    p_bun.add_argument("files", nargs="+")

    sub.add_parser("closeout-check", help="Check P0..P4A acceptance & P4B closeout readiness")

    args = parser.parse_args(list(argv) if argv is not None else None)
    root = args.repo_root

    try:
        if args.command == "health":
            res = handle_health(repo_root=root)
            _emit(res)
            return 0 if res.get("status") == "ok" else 2

        if args.command == "evaluate-gate":
            res = handle_evaluate_gate(
                {"event_path": args.event_path, "phase_id": args.phase_id},
                repo_root=root,
            )
            _emit(res)
            return 0 if res.get("valid") else 2

        if args.command == "verify-artifacts":
            spec_obj = json.loads(Path(args.spec_json).read_text(encoding="utf-8-sig"))
            res = handle_verify_artifacts(spec_obj, repo_root=root)
            _emit(res)
            return 0 if res.get("all_ok") else 2

        if args.command == "trace":
            res = handle_trace(
                {
                    "phase_id": args.phase_id,
                    "probe_external_tool": bool(args.probe_external_tool),
                },
                repo_root=root,
            )
            _emit(res)
            return 0 if res.get("ok") else 2

        if args.command == "ingest-telemetry":
            res = ingest_telemetry_jsonl(
                args.jsonl_path,
                require_staged_only=not bool(args.allow_non_staged),
                repo_root=root,
            )
            _emit(res)
            return 0 if res.get("ok") else 2

        if args.command == "bundle-manifest":
            res = build_evidence_bundle(root, args.files, phase_id=args.phase_id)
            _emit(res)
            return 0

        if args.command == "closeout-check":
            res = verify_closeout_readiness(repo_root=root)
            _emit(res)
            return 0 if res.get("ready_for_final_acceptance") else 2
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        _emit({"error": str(exc)})
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
