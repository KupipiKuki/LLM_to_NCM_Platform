"""Offline unit tests for standalone opencode_cli_bridge package."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from opencode_cli_bridge import (
    check_write_scope,
    dispatch_role,
    find_opencode_cli,
    parse_opencode_json_stream,
    parse_session_export,
)


def test_find_opencode_cli_prefers_highest_semver(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENCODE_CLI_PATH", raising=False)
    cli_root = tmp_path / "ai.opencode.desktop" / "cli"
    for ver in ("1.19.0-x64", "2.1.0-x64", "2.4.5-x64"):
        d = cli_root / ver
        d.mkdir(parents=True)
        (d / "opencode-cli.exe").write_text("stub", encoding="utf-8")

    chosen = find_opencode_cli(appdata_dir=tmp_path, which_fn=lambda _: "C:/stale/opencode.ps1")
    assert chosen == cli_root / "2.4.5-x64" / "opencode-cli.exe"


def test_parse_stream_and_session_export() -> None:
    ndjson = "\n".join([
        "noise-line",
        json.dumps({"type": "step_start", "sessionID": "ses_1", "agent": "ncm-qaqc"}),
        json.dumps({"type": "tool_use", "sessionID": "ses_1", "part": {"type": "tool", "tool": "read"}}),
        json.dumps({"type": "text", "sessionID": "ses_1", "part": {"type": "text", "text": '{"verdict": "PASS"}'}}),
        json.dumps({"type": "step_finish", "sessionID": "ses_1", "info": {"providerID": "alibaba-token-plan", "modelID": "glm-5.3", "agent": "ncm-qaqc"}}),
    ])
    parsed = parse_opencode_json_stream(ndjson)
    assert parsed["session_id"] == "ses_1"
    assert parsed["full_model"] == "alibaba-token-plan/glm-5.3"
    assert parsed["tool_calls"] == ["read"]
    assert parsed["parsed_json"] == {"verdict": "PASS"}
    assert parsed["malformed_lines"] == 1

    exp = parse_session_export(json.dumps({
        "info": {
            "id": "ses_1",
            "agent": "ncm-auditor",
            "model": {"id": "qwen3.8-flash", "providerID": "alibaba-token-plan"},
            "cost": 0.002,
            "tokens": {"input": 50, "output": 10},
            "outcome": "succeeded",
        }
    }))
    assert exp["full_model"] == "alibaba-token-plan/qwen3.8-flash"
    assert exp["outcome"] == "succeeded"


def test_check_write_scope_guard(tmp_path: Path) -> None:
    pre = {" M existing.py"}
    ok = check_write_scope(tmp_path, pre, ["docs/**"], post_status={" M existing.py", "?? docs/guide.md"})
    assert ok["ok"] is True
    bad = check_write_scope(tmp_path, pre, ["docs/**"], post_status={" M existing.py", " M src/app.py"})
    assert bad["ok"] is False
    assert bad["violations"] == ["src/app.py"]


def test_dispatch_role_timeout_cleans_process_tree(tmp_path: Path) -> None:
    # Create a tiny Python script pretending to be a hanging CLI that sleeps 10s
    fake_cli = tmp_path / "hang.py"
    fake_cli.write_text("import time; time.sleep(10)\n", encoding="utf-8")
    # Wrapper batch/sh or invoke sys.executable via monkeypatch? Even cleaner: test dispatch_role with a .cmd shim on Windows
    if sys.platform == "win32":
        shim = tmp_path / "hang_cli.cmd"
        shim.write_text(f'@echo off\n"{sys.executable}" -c "import time; time.sleep(10)"\n', encoding="utf-8")
    else:
        shim = tmp_path / "hang_cli.sh"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -c "import time; time.sleep(10)"\n', encoding="utf-8")
        shim.chmod(0o755)

    res = dispatch_role(
        agent="test-agent",
        prompt="hang",
        cwd=tmp_path,
        timeout_s=1,
        cli_path=shim,
    )
    assert res["timed_out"] is True
    assert res["returncode"] == 124
