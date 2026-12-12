"""Run a read-only NCM role through the Mistral Vibe CLI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from .opencode_bridge import DEFAULT_REPO_DIR, _extract_json_payload, _git_porcelain_lines, check_write_scope


ROLES = ("ncm-qaqc", "ncm-auditor", "ncm-delivery")


def find_vibe_cli() -> Path:
    override = os.getenv("MISTRAL_VIBE_CLI_PATH", "").strip()
    if override:
        path = Path(override).resolve(strict=True)
        if not path.is_file():
            raise FileNotFoundError(f"MISTRAL_VIBE_CLI_PATH is not a file: {path}")
        return path
    if executable := shutil.which("vibe"):
        return Path(executable).resolve()
    raise FileNotFoundError("Mistral Vibe CLI was not found on PATH")


def _parse_output(stdout: str, export: dict[str, Any]) -> dict[str, Any]:
    messages = []
    errors = []
    if export.get("outcome") != "finished":
        errors.append(f"Vibe outcome: {export.get('outcome') or 'missing export'}")
    if stdout.strip():
        try:
            messages = json.loads(stdout)
            if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
                raise ValueError("expected a JSON message array")
        except ValueError as exc:
            errors.append(f"Invalid Vibe output: {exc}")
            messages = []

    text = ""
    tools: dict[str, None] = {}
    tool_effects = []
    for message in messages:
        if message.get("type") == "effect" and message.get("toolCallId"):
            tool_effects.append({
                "id": message["toolCallId"], "title": message.get("title"), "state": message.get("state"),
            })
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        for call in tool_calls if isinstance(tool_calls, list) else []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                tools[function["name"]] = None
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                part["text"] for part in content if isinstance(part, dict)
                and part.get("type") == "text" and isinstance(part.get("text"), str)
            )
        if isinstance(content, str) and content.strip() and not tool_calls:
            text = content.strip()
    if not text:
        errors.append("Vibe returned no final assistant text")

    config = export.get("config")
    config = config if isinstance(config, dict) else {}
    alias = config.get("active_model")
    models = config.get("models") or []
    effective = next(
        (model for model in models if isinstance(model, dict) and model.get("alias") == alias), {}
    ) if alias and isinstance(models, list) else {}
    provider = effective.get("provider")
    model_id = effective.get("name")
    return {
        "session_id": export.get("session_id"),
        "agent": config.get("active_agent"),
        "provider_id": provider,
        "model_id": model_id,
        "model_alias": alias,
        "full_model": f"{provider}/{model_id}" if provider and model_id else model_id,
        "outcome": export.get("outcome"),
        "cost": export.get("cost_usd"),
        "tokens": export.get("usage"),
        "text": text,
        "parsed_json": _extract_json_payload(text),
        "tool_calls": list(tools),
        "tool_effects": tool_effects,
        "errors": errors,
    }


def _git_snapshot(cwd: Path) -> tuple[set[str], bytes]:
    status = _git_porcelain_lines(cwd)
    diff = subprocess.check_output(["git", "-C", str(cwd), "diff", "--binary", "HEAD", "--"])
    head = subprocess.check_output(["git", "-C", str(cwd), "rev-parse", "HEAD"])
    return status, head + diff


def dispatch_role(
    agent: str,
    prompt: str,
    cwd: Path,
    *,
    model: str,
    vibe_agent: str = "default",
    timeout_s: int = 180,
    max_turns: int = 8,
    cli_path: Path | None = None,
) -> dict[str, Any]:
    """Dispatch an advisory role and return OpenCode-compatible receipt fields."""
    if agent not in ROLES:
        raise ValueError(f"Unsupported NCM role: {agent}")
    if not prompt.strip() or not model.strip() or timeout_s < 1 or max_turns < 1:
        raise ValueError("A prompt, model alias, and positive run limits are required")
    cli = cli_path or find_vibe_cli()
    cwd = cwd.resolve(strict=True)
    pre_status, pre_diff = _git_snapshot(cwd)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ncm-vibe-") as output_dir:
        command = [
            str(cli), "--workdir", str(cwd), "--agent", vibe_agent, "--approval-policy", "ask",
            "--enabled-tools", "read_file", "--output", "json", "--output-dir", output_dir,
            "--max-turns", str(max_turns), "--time-limit", str(timeout_s), "--model", model, "--prompt",
        ]
        task = f"NCM workflow role: {agent}. Work read-only and return the result in your final reply.\n\n{prompt}"
        try:
            proc = subprocess.run(
                command, input=task, cwd=cwd, capture_output=True,
                encoding="utf-8", errors="replace", timeout=timeout_s + 10, check=False,
            )
            code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            code, stdout, stderr = 124, "", "Mistral Vibe subprocess timed out"

        try:
            export = json.loads((Path(output_dir) / "export.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            export = {}
        parsed = _parse_output(stdout, export if isinstance(export, dict) else {})
        if code == 0 and parsed["model_alias"] != model:
            parsed["errors"].append("Vibe did not report the requested model alias")

    post_status, post_diff = _git_snapshot(cwd)
    scope = check_write_scope(cwd, pre_status, [], post_status=post_status)
    if pre_diff != post_diff or pre_status != post_status:
        scope["ok"] = False
    return {
        "cli": str(cli),
        "returncode": code,
        "ok": code == 0 and scope["ok"] and not parsed["errors"],
        "elapsed_s": round(time.perf_counter() - start, 2),
        "requested_agent": agent,
        "requested_model": model,
        "requested_vibe_agent": vibe_agent,
        "parsed": parsed,
        "scope_check": scope,
        "stderr_tail": stderr[-600:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a read-only NCM workflow role with Mistral Vibe.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("health", help="Print local Vibe path and version")
    dispatch = subcommands.add_parser("dispatch")
    dispatch.add_argument("--agent", choices=ROLES, required=True)
    dispatch.add_argument("--vibe-agent", default="default")
    dispatch.add_argument("--model", required=True, help="Model alias from Vibe configuration")
    dispatch.add_argument("--cwd", type=Path, default=DEFAULT_REPO_DIR)
    dispatch.add_argument("--timeout", type=int, default=180)
    dispatch.add_argument("--max-turns", type=int, default=8)
    prompt = dispatch.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path)

    args = parser.parse_args()
    try:
        if args.command == "health":
            cli = find_vibe_cli()
            version = subprocess.check_output([str(cli), "--version"], encoding="utf-8", timeout=10)
            print(json.dumps({"cli": str(cli), "version": version.strip()}, indent=2))
            return 0
        task = args.prompt if args.prompt_file is None else args.prompt_file.read_text(encoding="utf-8")
        result = dispatch_role(
            args.agent, task, args.cwd, model=args.model, vibe_agent=args.vibe_agent,
            timeout_s=args.timeout, max_turns=args.max_turns,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"ncm-mistral: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
