"""Offline unit tests for workflow.opencode_bridge (CLI discovery, NDJSON parsing, and Git write-scope guard)."""
from __future__ import annotations

import json
from pathlib import Path

from workflow.opencode_bridge import (
    check_write_scope,
    find_opencode_cli,
    parse_opencode_json_stream,
    parse_session_export,
)


def test_find_opencode_cli_prefers_highest_desktop_semver(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENCODE_CLI_PATH", raising=False)
    cli_root = tmp_path / "ai.opencode.desktop" / "cli"
    for ver in ("1.19.0-x64", "2.1.0-x64", "2.4.5-x64"):
        d = cli_root / ver
        d.mkdir(parents=True)
        (d / "opencode-cli.exe").write_text("stub", encoding="utf-8")

    chosen = find_opencode_cli(appdata_dir=tmp_path, which_fn=lambda _: "C:/stale/opencode.ps1")
    assert chosen == cli_root / "2.4.5-x64" / "opencode-cli.exe"


def test_parse_opencode_json_stream_extracts_metadata_and_handles_malformed() -> None:
    ndjson = "\n".join([
        "not-json-noise",
        json.dumps({"type": "step_start", "sessionID": "ses_abc123", "agent": "ncm-qaqc"}),
        json.dumps({"type": "tool_use", "sessionID": "ses_abc123", "part": {"type": "tool", "tool": "read"}}),
        json.dumps({
            "type": "text",
            "sessionID": "ses_abc123",
            "part": {"type": "text", "text": '{"role": "qaqc", "verdict": "PASS"}'},
        }),
        json.dumps({
            "type": "step_finish",
            "sessionID": "ses_abc123",
            "info": {"providerID": "mistral", "modelID": "mistral-small-latest", "agent": "ncm-qaqc"},
        }),
    ])
    parsed = parse_opencode_json_stream(ndjson)
    assert parsed["session_id"] == "ses_abc123"
    assert parsed["provider_id"] == "mistral"
    assert parsed["model_id"] == "mistral-small-latest"
    assert parsed["full_model"] == "mistral/mistral-small-latest"
    assert parsed["agent"] == "ncm-qaqc"
    assert parsed["tool_calls"] == ["read"]
    assert parsed["parsed_json"] == {"role": "qaqc", "verdict": "PASS"}
    assert parsed["event_count"] == 4
    assert parsed["malformed_lines"] == 1


def test_check_write_scope_enforces_allowed_globs(tmp_path: Path) -> None:
    pre = {" M existing.py"}
    ok_res = check_write_scope(
        tmp_path,
        pre_status=pre,
        allowed_globs=["ncm_platform/workflow/evidence/P0/**"],
        post_status={" M existing.py", "?? ncm_platform/workflow/evidence/P0/qa_report.json"},
    )
    assert ok_res["ok"] is True
    assert ok_res["violations"] == []

    bad_res = check_write_scope(
        tmp_path,
        pre_status=pre,
        allowed_globs=["ncm_platform/workflow/evidence/P0/**"],
        post_status={" M existing.py", " M ncm_platform/runtime/server/api.py"},
    )
    assert bad_res["ok"] is False
    assert bad_res["violations"] == ["ncm_platform/runtime/server/api.py"]


def test_parse_session_export_extracts_model_and_agent() -> None:
    exported = json.dumps({
        "info": {
            "id": "ses_xyz",
            "agent": "ncm-auditor",
            "model": {"id": "qwen3.8-flash", "providerID": "alibaba-token-plan", "variant": "default"},
            "cost": 0.001,
            "tokens": {"input": 100, "output": 20},
            "outcome": "succeeded",
        },
        "messages": [],
    })
    meta = parse_session_export(exported)
    assert meta["agent"] == "ncm-auditor"
    assert meta["provider_id"] == "alibaba-token-plan"
    assert meta["model_id"] == "qwen3.8-flash"
    assert meta["full_model"] == "alibaba-token-plan/qwen3.8-flash"
    assert meta["outcome"] == "succeeded"
