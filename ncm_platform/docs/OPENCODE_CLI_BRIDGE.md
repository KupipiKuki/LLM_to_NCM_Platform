# OpenCode Headless CLI Bridge (`workflow.opencode_bridge` / `opencode-cli-bridge`)

For direct, read-only dispatch with a Vibe-configured Mistral model, see the [Mistral Vibe CLI bridge](MISTRAL_CLI_BRIDGE.md).

## Overview

The OpenCode CLI Bridge automates headless Architect-to-worker orchestration over the OpenCode Desktop CLI (`opencode-cli.exe` / `opencode-cli`) using pure Python standard library modules (zero third-party runtime dependencies).

It provides:
- **Deterministic binary discovery** preferring the highest-semver OpenCode Desktop CLI installation over stale `PATH` / npm shims.
- **Headless role dispatch** (`opencode-cli run --agent <role> --format json --auto`) with structured NDJSON stream parsing.
- **Authoritative session telemetry enrichment** via `opencode-cli session export <session_id>` (provider, model, agent, outcome, token counts, and cost).
- **Git `write_paths` scope enforcement** comparing pre- and post-run `git status --porcelain` snapshots against allowed glob patterns.
- **Health inspection and read-only multi-provider smoke testing**.

---

## Binary Discovery Order

`find_opencode_cli(appdata_dir=None, which_fn=shutil.which)` resolves the CLI executable in this order:

1. **`OPENCODE_CLI_PATH`** environment variable (if set and points to an existing file).
2. **Highest semver Desktop CLI** under `%APPDATA%\ai.opencode.desktop\cli\<semver>\opencode-cli.exe` (or `opencode-cli` on POSIX). Versions are sorted numerically by `(major, minor, patch)`.
3. **`PATH` fallback** via `shutil.which("opencode-cli")` then `shutil.which("opencode")`.

If none are found, `FileNotFoundError` is raised.

---

## CLI Reference

Run via module (`python -B -m workflow.opencode_bridge`), installed NCM script (`ncm-opencode`), or the standalone package script (`opencode-bridge`).

### 1. `health`
Checks CLI path, version, local service status, total available models, per-provider model counts, and registered `ncm-*` agents.

```powershell
python -B -m workflow.opencode_bridge health
# or via installed console script:
ncm-opencode health
```

### 2. `dispatch`
Executes one headless OpenCode role invocation and prints a structured JSON summary.

| Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--agent` | Yes | — | OpenCode agent/role ID (e.g., `ncm-delivery`, `ncm-qaqc`, `ncm-auditor`). |
| `--prompt` | Yes | — | Task prompt delivered to the agent. |
| `--cwd` | No | Repo root | Working directory (and Git repo root for `--allow-write` checks). |
| `--model` | No | Agent default | Explicit `provider/model` override (e.g., `alibaba-token-plan/glm-5.3`). |
| `--file` | No | `[]` | Repeatable file path attached via `-f <path>`. |
| `--timeout` | No | `180` | Subprocess timeout in seconds. |
| `--no-archive` | No | `False` | Omit `--archived` flag when invoking `opencode-cli run`. |
| `--allow-write` | No | `None` | Repeatable glob pattern restricting Git modifications. Omit to skip scope check; pass `--allow-write ""` or `allowed_write_globs=[]` in Python for strict read-only enforcement. |

**Exit Codes:**
- `0`: Agent exited `0` and (when `--allow-write` is enabled) `scope_check.ok` is `true`.
- `1`: Non-zero agent exit code or a Git write-scope violation.

**Example (Windows PowerShell 5.1):**

```powershell
python -B -m workflow.opencode_bridge dispatch `
  --agent ncm-qaqc `
  --model alibaba-token-plan/glm-5.3 `
  --cwd C:\Git\LLM_to_NCM_Platform `
  --timeout 300 `
  --allow-write "ncm_platform/workflow/evidence/P4B/**" `
  --prompt "Verify P4B deliverables and write qa_report.json."
```

### 3. `smoke-test`
Runs a 2-role, 2-provider read-only verification (`ncm-qaqc` + `ncm-auditor` with `allowed_write_globs=[]`) against committed `P0` evidence files.

```powershell
python -B -m workflow.opencode_bridge smoke-test --cwd C:\Git\LLM_to_NCM_Platform
```

---

## Python API Reference

```python
from pathlib import Path
from workflow.opencode_bridge import (
    find_opencode_cli,
    check_health,
    dispatch_role,
    parse_opencode_json_stream,
    parse_session_export,
    check_write_scope,
    run_smoke_test,
)
```

| Function | Signature | Purpose |
| --- | --- | --- |
| `find_opencode_cli` | `(appdata_dir: Optional[Path] = None, which_fn = shutil.which) -> Path` | Locate newest Desktop `opencode-cli` binary. |
| `check_health` | `(cli_path: Optional[Path] = None) -> Dict[str, Any]` | Query `--version`, `service status`, `models`, and `debug agents`. |
| `dispatch_role` | `(agent, prompt, cwd, model=None, files=None, archived=True, auto_approve=True, timeout_s=180, allowed_write_globs=None, cli_path=None) -> Dict[str, Any]` | Run headless role, enrich via `session export`, and verify Git write scope. |
| `parse_opencode_json_stream` | `(stdout: str) -> Dict[str, Any]` | Parse `--format json` NDJSON into `session_id`, `provider_id`, `model_id`, `full_model`, `agent`, `text`, `parsed_json`, `tool_calls`, `errors`, `event_count`, `malformed_lines`. |
| `parse_session_export` | `(raw_json: str) -> Dict[str, Any]` | Parse `session export <id>` JSON into authoritative model/agent/outcome/cost/tokens metadata. |
| `check_write_scope` | `(repo_dir: Path, pre_status: Set[str], allowed_globs: List[str], post_status: Optional[Set[str]] = None) -> Dict[str, Any]` | Compare Git porcelain snapshots and report `{"ok", "changed_paths", "violations"}`. |
| `run_smoke_test` | `(repo_dir: Path = DEFAULT_REPO_DIR) -> Dict[str, Any]` | Execute the read-only 2-role, 2-provider verification test. |

### Dispatch Output Schema

```json
{
  "cli": "C:\\Users\\...\\opencode-cli.exe",
  "returncode": 0,
  "elapsed_s": 14.23,
  "requested_agent": "ncm-qaqc",
  "requested_model": "alibaba-token-plan/glm-5.3",
  "parsed": {
    "session_id": "ses_...",
    "provider_id": "alibaba-token-plan",
    "model_id": "glm-5.3",
    "full_model": "alibaba-token-plan/glm-5.3",
    "agent": "ncm-qaqc",
    "text": "{...}",
    "parsed_json": {"verdict": "PASS"},
    "tool_calls": ["read"],
    "errors": [],
    "event_count": 12,
    "malformed_lines": 0,
    "outcome": "succeeded",
    "cost": 0.001,
    "tokens": {"input": 1200, "output": 240}
  },
  "scope_check": {
    "ok": true,
    "changed_paths": [],
    "violations": []
  },
  "stderr_tail": ""
}
```

---

## Operational Notes & Hardening

1. **4-Family Role Isolation (`ncm-engineering-cycle`):** Keep Architect, Delivery, QA/QC, and Auditor on distinct model families (e.g., Gemini Architect, `deepseek-v4.1-flash` Delivery, `glm-5.3` QA/QC, `qwen3.8-flash` Auditor).
2. **Cache-Free Verification:** Instruct workers to invoke `python -B -m pytest -p no:cacheprovider` so `__pycache__` and `.pytest_cache` never trigger spurious Git write-scope violations.
3. **Timeout Process-Tree Cleanup (Windows):** In the standalone `opencode_cli_bridge` package, timed-out invocations terminate the entire process tree (`taskkill /F /T /PID <pid>` on Windows) to prevent orphaned child shells from writing files after timeout.
4. **Standalone Package:** A zero-dependency, pip-installable distribution is maintained at `packages/opencode_cli_bridge/` (`pip install ./packages/opencode_cli_bridge`), exposing the `opencode-bridge` CLI and `opencode_cli_bridge` Python package.
