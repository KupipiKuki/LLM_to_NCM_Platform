# `opencode-cli-bridge`

A zero-dependency, pure-Python headless bridge for the **OpenCode Desktop CLI** (`opencode-cli.exe` / `opencode-cli`).

## Features
- **Semver Binary Discovery (`find_opencode_cli`):** Prefers `OPENCODE_CLI_PATH`, then the highest-semver OpenCode Desktop CLI under `%APPDATA%\ai.opencode.desktop\cli\`, falling back to `PATH` only if absent.
- **Headless Role Dispatch (`dispatch_role`):** Invokes `opencode-cli run --agent <role> --format json --auto`, parses NDJSON events (`parse_opencode_json_stream`), and enriches output via `session export` (`parse_session_export`).
- **Windows Process-Tree Timeout Cleanup (`_terminate_process_tree`):** Uses `taskkill /F /T /PID` on Windows (and `proc.kill()` on POSIX) when a dispatch times out so orphaned child shells cannot continue mutating files.
- **Git Write-Scope Guard (`check_write_scope`):** Compares pre/post `git status --porcelain` snapshots and flags any file modified outside `allowed_write_globs`.
- **Health Inspection (`check_health`):** Reports CLI version, local service status, provider/model counts, and registered agents.

## Installation

```powershell
# Editable install from source directory
pip install -e .

# Or standard install
pip install .
```

## CLI Usage

```powershell
# 1. Inspect OpenCode Desktop CLI health, providers, and agents
opencode-bridge health

# 2. Dispatch a role with Git write-scope enforcement
opencode-bridge dispatch `
  --agent ncm-qaqc `
  --model alibaba-token-plan/glm-5.3 `
  --cwd C:\path\to\repo `
  --timeout 300 `
  --allow-write "docs/**" `
  --prompt "Inspect the repository and write a verification report."

# 3. Run without installing via Python module
python -B -m opencode_cli_bridge.cli health
```

### Dispatch CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--agent` | *(required)* | OpenCode agent/role ID. |
| `--prompt` | *(required)* | Prompt string sent to the agent. |
| `--cwd` | Current directory | Working directory (and Git repo root for `--allow-write`). |
| `--model` | `None` | Optional `provider/model` override. |
| `--file` | `[]` | Repeatable `-f <path>` attachment. |
| `--timeout` | `180` | Timeout in seconds (kills full process tree on expiration). |
| `--no-archive` | `False` | Omit `--archived` flag. |
| `--no-auto` | `False` | Omit `--auto` approval flag. |
| `--allow-write` | `None` | Repeatable glob pattern for Git write-scope verification. |

## Python API

```python
from pathlib import Path
from opencode_cli_bridge import check_health, dispatch_role

print(check_health())

result = dispatch_role(
    agent="ncm-auditor",
    model="alibaba-token-plan/qwen3.8-flash",
    prompt="Inspect README.md without modifying any files and return JSON.",
    cwd=Path("."),
    allowed_write_globs=[],  # strict read-only guard
    timeout_s=180,
)
assert result["returncode"] == 0
assert result["scope_check"]["ok"] is True
print(result["parsed"]["parsed_json"])
```

## Running Tests

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -m pytest -p no:cacheprovider tests
```
