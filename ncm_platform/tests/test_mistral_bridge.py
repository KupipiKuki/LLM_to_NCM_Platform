"""Offline checks for Vibe dispatch and the read-only role contract."""

import json
from pathlib import Path
import subprocess

from workflow import mistral_bridge


def test_dispatch_normalizes_vibe_receipt_and_detects_changes(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run([
        "git", "-C", str(tmp_path), "-c", "user.name=Test", "-c", "user.email=test@example.org",
        "commit", "--allow-empty", "-qm", "fixture",
    ], check=True)
    real_run = subprocess.run
    mutate = False

    def run(command, **kwargs):
        if command[0] == "git":
            return real_run(command, **kwargs)
        assert command[command.index("--enabled-tools") + 1] == "read_file"
        assert command[command.index("--approval-policy") + 1] == "ask"
        assert command[command.index("--model") + 1] == "mistral-fixture"
        assert "ncm-auditor" in kwargs["input"]
        output = Path(command[command.index("--output-dir") + 1])
        (output / "export.json").write_text(json.dumps({
            "session_id": "fixture", "outcome": "finished", "config": {
                "active_model": "mistral-fixture", "models": [
                    {"alias": "mistral-fixture", "name": "test-model", "provider": "mistral"},
                ],
            },
        }), encoding="utf-8")
        if mutate:
            (tmp_path / "unexpected.txt").write_text("changed", encoding="utf-8")
        stdout = json.dumps([
            {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}]},
            {"type": "effect", "toolCallId": "read-1", "title": "Read marker.txt", "state": "completed"},
            {"type": "message", "role": "assistant", "content": [
                {"type": "text", "text": '```json\n{"verdict":"PASS"}\n```'},
            ]},
        ])
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(mistral_bridge.subprocess, "run", run)
    options = {"model": "mistral-fixture", "cli_path": tmp_path / "vibe"}
    result = mistral_bridge.dispatch_role("ncm-auditor", "Review the fixture", tmp_path, **options)
    assert result["ok"]
    assert result["parsed"]["parsed_json"] == {"verdict": "PASS"}
    assert result["parsed"]["tool_calls"] == ["read_file"]
    assert result["parsed"]["tool_effects"] == [
        {"id": "read-1", "title": "Read marker.txt", "state": "completed"},
    ]
    assert result["parsed"]["full_model"] == "mistral/test-model"

    mutate = True
    result = mistral_bridge.dispatch_role("ncm-auditor", "Review the fixture", tmp_path, **options)
    assert not result["ok"]
    assert result["scope_check"]["violations"] == ["unexpected.txt"]


def test_unfinished_or_malformed_vibe_output_cannot_be_accepted():
    failed = mistral_bridge._parse_output('[{"role":"assistant","content":"draft"}]', {"outcome": "deadline"})
    assert failed["errors"] == ["Vibe outcome: deadline"]
    malformed = mistral_bridge._parse_output('{"content":"draft"}', {"outcome": "finished"})
    assert malformed["errors"]
    assert malformed["parsed_json"] is None
