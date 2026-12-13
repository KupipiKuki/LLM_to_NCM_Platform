"""
Standalone Headless OpenCode CLI Bridge (`opencode-cli-bridge`):
- Resolves the OpenCode Desktop `opencode-cli.exe` binary by highest semver (avoiding stale npm shims).
- Dispatches isolated role invocations with `--format json` and process-tree timeout cleanup.
- Parses NDJSON streams + `session export` metadata and enforces Git `write_paths` scope.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple


_SEMVER_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def _semver_key(name: str) -> Tuple[int, int, int]:
    m = _SEMVER_RE.search(name or "")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def find_opencode_cli(
    appdata_dir: Optional[Path] = None,
    which_fn: Any = shutil.which,
) -> Path:
    """Locate the newest OpenCode Desktop CLI binary, falling back to PATH only if absent."""
    env_cli = os.environ.get("OPENCODE_CLI_PATH", "").strip()
    if env_cli:
        p = Path(env_cli)
        if p.is_file():
            return p

    base_appdata = appdata_dir
    if base_appdata is None:
        raw_appdata = os.environ.get("APPDATA", "").strip()
        base_appdata = Path(raw_appdata) if raw_appdata else (Path.home() / "AppData" / "Roaming")

    cli_root = base_appdata / "ai.opencode.desktop" / "cli"
    candidates: List[Tuple[Tuple[int, int, int], Path]] = []
    if cli_root.is_dir():
        for sub in cli_root.iterdir():
            if not sub.is_dir():
                continue
            for exe_name in ("opencode-cli.exe", "opencode-cli"):
                cand = sub / exe_name
                if cand.is_file():
                    candidates.append((_semver_key(sub.name), cand))
    if candidates:
        candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
        return candidates[0][1]

    for cmd_name in ("opencode-cli", "opencode"):
        found = which_fn(cmd_name)
        if found:
            return Path(found)

    raise FileNotFoundError("Could not locate OpenCode CLI binary (Desktop CLI or PATH).")


def _extract_json_payload(text: str) -> Optional[Any]:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def parse_opencode_json_stream(stdout: str) -> Dict[str, Any]:
    """Parse OpenCode `--format json` NDJSON output into structured execution metadata."""
    session_id: Optional[str] = None
    provider_id: Optional[str] = None
    model_id: Optional[str] = None
    agent: Optional[str] = None
    text_chunks: List[str] = []
    tool_calls: List[str] = []
    errors: List[str] = []
    event_count = 0
    malformed_lines = 0

    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if not isinstance(ev, dict):
            malformed_lines += 1
            continue

        event_count += 1
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        info = ev.get("info") if isinstance(ev.get("info"), dict) else {}

        for src in (ev, part, info):
            sid = src.get("sessionID") or src.get("session_id")
            if isinstance(sid, str) and sid:
                session_id = sid
            pid = src.get("providerID") or src.get("provider_id")
            if isinstance(pid, str) and pid:
                provider_id = pid
            mid = src.get("modelID") or src.get("model_id")
            if isinstance(mid, str) and mid:
                model_id = mid
            ag = src.get("agent")
            if isinstance(ag, str) and ag:
                agent = ag
            model_val = src.get("model")
            if isinstance(model_val, dict):
                if isinstance(model_val.get("providerID"), str) and model_val["providerID"]:
                    provider_id = model_val["providerID"]
                if isinstance(model_val.get("modelID") or model_val.get("id"), str):
                    model_id = model_val.get("modelID") or model_val.get("id")
            elif isinstance(model_val, str) and "/" in model_val:
                p_part, m_part = model_val.split("/", 1)
                provider_id = provider_id or p_part
                model_id = model_id or m_part

        ev_type = str(ev.get("type", "")).lower()
        part_type = str(part.get("type", "")).lower()

        if part_type == "text" and isinstance(part.get("text"), str):
            text_chunks.append(part["text"])
        elif ev_type == "text" and isinstance(ev.get("text"), str):
            text_chunks.append(ev["text"])
        elif ev_type in ("message.part.delta", "delta") and isinstance(ev.get("delta"), str):
            text_chunks.append(ev["delta"])

        if part_type in ("tool", "tool-invocation", "tool_call") or ev_type in ("tool_use", "tool_call"):
            tname = part.get("tool") or part.get("name") or ev.get("tool") or ev.get("name")
            if isinstance(tname, str) and tname and tname not in tool_calls:
                tool_calls.append(tname)

        if ev_type == "error" or ev.get("error"):
            err_val = ev.get("error") or ev.get("message") or ev
            errors.append(err_val if isinstance(err_val, str) else json.dumps(err_val))

    full_text = "".join(text_chunks).strip()
    return {
        "session_id": session_id,
        "provider_id": provider_id,
        "model_id": model_id,
        "full_model": f"{provider_id}/{model_id}" if (provider_id and model_id) else model_id,
        "agent": agent,
        "text": full_text,
        "parsed_json": _extract_json_payload(full_text),
        "tool_calls": tool_calls,
        "errors": errors,
        "event_count": event_count,
        "malformed_lines": malformed_lines,
    }


def _git_porcelain_lines(repo_dir: Path) -> Set[str]:
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    return {ln.rstrip("\r\n") for ln in res.stdout.splitlines() if ln.strip()}


def _porcelain_path(line: str) -> str:
    raw = line[3:].strip() if len(line) > 3 else line.strip()
    if " -> " in raw:
        raw = raw.split(" -> ", 1)[1].strip()
    return raw.strip('"').replace("\\", "/")


def _matches_any_glob(path_str: str, globs: List[str]) -> bool:
    norm = path_str.replace("\\", "/").lstrip("./")
    for pat in globs:
        p = pat.replace("\\", "/").lstrip("./")
        if not p:
            continue
        if fnmatch(norm, p):
            return True
        if p.endswith("/**") and (norm == p[:-3] or norm.startswith(p[:-2])):
            return True
    return False


def check_write_scope(
    repo_dir: Path,
    pre_status: Set[str],
    allowed_globs: List[str],
    post_status: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Verify any newly modified/untracked files stay strictly within `allowed_globs`."""
    post = post_status if post_status is not None else _git_porcelain_lines(repo_dir)
    delta_lines = sorted(post - pre_status)
    changed_paths = sorted({_porcelain_path(ln) for ln in delta_lines})
    violations = [p for p in changed_paths if not _matches_any_glob(p, allowed_globs)]
    return {
        "ok": len(violations) == 0,
        "changed_paths": changed_paths,
        "violations": violations,
    }


def parse_session_export(raw_json: str) -> Dict[str, Any]:
    """Extract authoritative agent, provider, model, outcome, and cost from `session export` JSON."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    info = data.get("info") if isinstance(data.get("info"), dict) else {}
    model_obj = info.get("model") if isinstance(info.get("model"), dict) else {}
    provider_id = model_obj.get("providerID") if isinstance(model_obj.get("providerID"), str) else None
    model_id = model_obj.get("id") if isinstance(model_obj.get("id"), str) else None
    agent = info.get("agent") if isinstance(info.get("agent"), str) else None
    if not (provider_id and model_id):
        for msg in data.get("messages") or []:
            if isinstance(msg, dict) and msg.get("type") == "assistant":
                m_obj = msg.get("model") if isinstance(msg.get("model"), dict) else {}
                provider_id = provider_id or m_obj.get("providerID")
                model_id = model_id or m_obj.get("id")
                agent = agent or msg.get("agent")
    return {
        "provider_id": provider_id,
        "model_id": model_id,
        "full_model": f"{provider_id}/{model_id}" if (provider_id and model_id) else model_id,
        "agent": agent,
        "outcome": info.get("outcome"),
        "cost": info.get("cost"),
        "tokens": info.get("tokens"),
    }


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Force-terminate *proc* and any spawned child shells (Windows taskkill /F /T /PID)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def dispatch_role(
    agent: str,
    prompt: str,
    cwd: Path,
    model: Optional[str] = None,
    files: Optional[List[Path]] = None,
    archived: bool = True,
    auto_approve: bool = True,
    timeout_s: int = 180,
    allowed_write_globs: Optional[List[str]] = None,
    cli_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one headless OpenCode role invocation with timeout tree cleanup and optional Git write scope check."""
    cli = cli_path or find_opencode_cli()
    pre_status: Optional[Set[str]] = None
    if allowed_write_globs is not None:
        pre_status = _git_porcelain_lines(cwd)

    cmd: List[str] = [str(cli), "run", "--agent", agent, "--format", "json"]
    if auto_approve:
        cmd.append("--auto")
    if model:
        cmd.extend(["--model", model])
    if archived:
        cmd.append("--archived")
    for fp in files or []:
        cmd.extend(["-f", str(fp)])
    cmd.append(prompt)

    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=timeout_s)
        returncode = int(proc.returncode or 0)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(proc)
        stdout_text, stderr_text = proc.communicate()
        returncode = 124
    elapsed_s = round(time.perf_counter() - t0, 2)

    parsed = parse_opencode_json_stream(stdout_text or "")
    sid = parsed.get("session_id")
    if sid and not timed_out:
        exp_proc = subprocess.run(
            [str(cli), "session", "export", sid],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if exp_proc.returncode == 0 and exp_proc.stdout.strip():
            exp_meta = parse_session_export(exp_proc.stdout)
            for k in ("provider_id", "model_id", "full_model", "agent", "outcome", "cost", "tokens"):
                if exp_meta.get(k) is not None:
                    parsed[k] = exp_meta[k]

    scope_res = (
        check_write_scope(cwd, pre_status, allowed_write_globs)
        if (allowed_write_globs is not None and pre_status is not None)
        else None
    )

    return {
        "cli": str(cli),
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "requested_agent": agent,
        "requested_model": model,
        "parsed": parsed,
        "scope_check": scope_res,
        "stderr_tail": (stderr_text or "")[-600:],
    }


def check_health(cli_path: Optional[Path] = None, agent_prefix: str = "") -> Dict[str, Any]:
    """Query OpenCode Desktop CLI version, server status, models, and registered agents."""
    cli = cli_path or find_opencode_cli()
    ver = subprocess.check_output([str(cli), "--version"], text=True, stderr=subprocess.STDOUT).strip()
    svc = subprocess.check_output([str(cli), "service", "status"], text=True, stderr=subprocess.STDOUT).strip()
    models_raw = subprocess.check_output([str(cli), "models"], text=True, stderr=subprocess.STDOUT)
    models = [ln.strip() for ln in models_raw.splitlines() if "/" in ln]
    provider_counts = dict(Counter(m.split("/", 1)[0] for m in models))
    agents_raw = subprocess.check_output([str(cli), "debug", "agents"], text=True, stderr=subprocess.STDOUT)
    agents_list = json.loads(agents_raw)
    matched_agents = [
        {"id": a.get("id"), "mode": a.get("mode"), "model": a.get("model")}
        for a in agents_list
        if not agent_prefix or str(a.get("id", "")).startswith(agent_prefix)
    ]
    return {
        "cli": str(cli),
        "version": ver,
        "service_url": svc,
        "total_models": len(models),
        "provider_counts": provider_counts,
        "agents": matched_agents,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless OpenCode Desktop CLI bridge.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_health = sub.add_parser("health", help="Check OpenCode Desktop CLI health, models, and agents.")
    p_health.add_argument("--agent-prefix", default="", help="Optional prefix filter for listed agents.")

    p_disp = sub.add_parser("dispatch", help="Dispatch one OpenCode role invocation.")
    p_disp.add_argument("--agent", required=True)
    p_disp.add_argument("--prompt", required=True)
    p_disp.add_argument("--cwd", default=str(Path.cwd()))
    p_disp.add_argument("--model", default=None)
    p_disp.add_argument("--file", action="append", default=[])
    p_disp.add_argument("--timeout", type=int, default=180)
    p_disp.add_argument("--no-archive", action="store_true")
    p_disp.add_argument("--no-auto", action="store_true")
    p_disp.add_argument("--allow-write", action="append", default=None)

    args = parser.parse_args()
    if args.cmd == "health":
        print(json.dumps(check_health(agent_prefix=args.agent_prefix), indent=2))
    elif args.cmd == "dispatch":
        res = dispatch_role(
            agent=args.agent,
            prompt=args.prompt,
            cwd=Path(args.cwd),
            model=args.model,
            files=[Path(f) for f in args.file],
            archived=not args.no_archive,
            auto_approve=not args.no_auto,
            timeout_s=args.timeout,
            allowed_write_globs=args.allow_write,
        )
        print(json.dumps(res, indent=2))
        if res["returncode"] != 0 or (res["scope_check"] and not res["scope_check"]["ok"]):
            sys.exit(1)


if __name__ == "__main__":
    main()
