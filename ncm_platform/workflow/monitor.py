"""Git inbox reconciliation engine for NCM engineering-cycle handoffs.

The monitor scans commits on a target branch that touch
``ncm_platform/workflow/handoffs/inbox/**`` since the ledger's durable cursor,
resolves the committed event bytes with ``git cat-file blob``, validates the
schema / phase inventory / canonical model digest, then hands the event to the
durable :class:`workflow.ledger.WorkflowLedger` transition guards.

It is intentionally a *reconciliation* engine: a Git push is only a wake-up
signal and a missed webhook or a restart is recovered by replaying from the
cursor.  Multi-commit pushes are handled in topological chronological order.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from . import WORKFLOW_VERSION
from . import ledger as ledger_module
from . import schema_validator
from . import sysml_trace

DEFAULT_BRANCH = "codex/ncm-engineering-cycle"
INBOX_PREFIX = "ncm_platform/workflow/handoffs/inbox/"
MODEL_PATH = "ncm_platform/docs/engineering_cycle/EngineeringCycle.sysml"


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str, text: bool = True) -> Any:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=text,
        check=True,
    )
    return completed.stdout if text else completed.stdout


def _git_text(repo: Path, *args: str) -> str:
    return _git(repo, *args, text=True).strip()


def _git_bytes(repo: Path, *args: str) -> bytes:
    return _git(repo, *args, text=False)


def resolve_branch_head(repo: "str | Path", branch: str) -> str:
    repo_path = Path(repo)
    return _git_text(
        repo_path, "rev-parse", "--verify", f"refs/heads/{branch}^{{commit}}"
    )


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    return ledger_module.git_is_ancestor(repo, ancestor, descendant)


def _event_paths_for_commit(repo: Path, commit: str) -> list[str]:
    output = _git_text(
        repo,
        "diff-tree",
        "--no-commit-id",
        "--name-only",
        "-r",
        "--root",
        commit,
    )
    paths = [line.strip().replace("\\", "/") for line in output.splitlines() if line.strip()]
    return sorted(
        path
        for path in paths
        if path.startswith(INBOX_PREFIX) and path.endswith(".json")
    )


# ---------------------------------------------------------------------------
# Context loading
# ---------------------------------------------------------------------------


def _load_schema(repo: Path, schema: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    if schema is not None:
        return schema
    path = schema_validator.default_schema_path(repo)
    return schema_validator.load_json(path) if path is not None else None


def _load_inventory(
    repo: Path, inventory: Optional[Mapping[str, Any]]
) -> Optional[Mapping[str, Any]]:
    if inventory is not None:
        return inventory
    path = schema_validator.default_inventory_path(repo)
    return schema_validator.load_json(path) if path is not None else None


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def reconcile_branch(
    repo: "str | Path",
    branch: str = DEFAULT_BRANCH,
    ledger: Optional[ledger_module.WorkflowLedger] = None,
    *,
    state_dir: Optional["str | Path"] = None,
    schema: Optional[Mapping[str, Any]] = None,
    inventory: Optional[Mapping[str, Any]] = None,
    allowed_write_paths: Optional[Iterable[str]] = None,
    identities: Optional[Mapping[str, str]] = None,
    reports: Optional[Mapping[str, Any]] = None,
    worker: Optional[Callable[[dict, Mapping[str, Any]], Any]] = None,
    read_only: bool = False,
    since: Optional[str] = None,
    max_commits: Optional[int] = None,
) -> dict[str, Any]:
    """Reconcile all inbox events after the durable cursor.

    Returns a summary dictionary with the cursor transition and every receipt.
    ``read_only=True`` suppresses worker dispatch; the caller-provided ledger
    (in a temporary directory for dry runs) still advances its own cursor.
    """

    repo_path = Path(repo).resolve()
    if ledger is None:
        if state_dir is None:
            raise ValueError("either ledger or state_dir must be provided")
        ledger = ledger_module.WorkflowLedger(state_dir)
    schema_obj = _load_schema(repo_path, schema)
    inventory_obj = _load_inventory(repo_path, inventory)
    effective_worker = None if read_only else worker
    tool_probe = sysml_trace.run_optional_sysmlv2tool()

    summary: dict[str, Any] = {
        "branch": branch,
        "repo": str(repo_path),
        "workflow_version": WORKFLOW_VERSION,
        "cursor_before": None,
        "cursor_after": None,
        "head": None,
        "commits": [],
        "receipts": [],
        "processed": 0,
        "blocked": 0,
        "incidents": 0,
        "read_only": read_only,
        "sysmlv2tool_available": bool(tool_probe.get("sysmlv2tool_available")),
        "jsonschema_available": schema_validator.JSONSCHEMA_AVAILABLE,
    }

    try:
        head = resolve_branch_head(repo_path, branch)
    except subprocess.CalledProcessError as exc:
        summary["error"] = f"unable to resolve branch {branch}: {exc}"
        return summary
    summary["head"] = head

    with ledger:
        cursor_before = ledger.cursor(branch) or since
        summary["cursor_before"] = cursor_before

        # History rewrite / stale head detection before scanning.
        if cursor_before:
            if not _is_ancestor(repo_path, cursor_before, head):
                if _is_ancestor(repo_path, head, cursor_before):
                    reason = "stale_head"
                    detail = {"cursor": cursor_before, "head": head, "branch": branch}
                else:
                    reason = "history_rewrite"
                    detail = {"cursor": cursor_before, "head": head, "branch": branch}
                incident_id = ledger.add_incident(
                    None, reason, detail
                )
                summary.update(
                    blocked=1,
                    incidents=1,
                    cursor_after=cursor_before,
                    error=reason,
                    incident_id=incident_id,
                )
                return summary

        revspec = f"{cursor_before}..{branch}" if cursor_before else branch
        try:
            commits = _git_text(
                repo_path,
                "rev-list",
                "--reverse",
                "--topo-order",
                revspec,
                "--",
                INBOX_PREFIX,
            )
        except subprocess.CalledProcessError as exc:
            summary["error"] = f"unable to list commits: {exc}"
            return summary
        commit_list = [line.strip() for line in commits.splitlines() if line.strip()]
        if max_commits is not None:
            commit_list = commit_list[: int(max_commits)]
        summary["commits"] = commit_list

        for commit in commit_list:
            paths = _event_paths_for_commit(repo_path, commit)
            for path in paths:
                raw = _git_bytes(repo_path, "cat-file", "blob", f"{commit}:{path}")
                content_sha = ledger_module.sha256_bytes(raw)
                try:
                    event = json.loads(raw.decode("utf-8-sig"))
                except (ValueError, UnicodeDecodeError) as exc:
                    receipt = ledger.record_unparseable(
                        branch=branch,
                        event_commit_sha=commit,
                        path=path,
                        content_sha256=content_sha,
                        error=str(exc),
                    )
                    summary["receipts"].append(receipt)
                    summary["blocked"] += 1
                    continue

                errors: list[str] = []
                if not isinstance(event, dict):
                    errors.append("event JSON must be an object")
                    event = {"event_id": f"invalid-{content_sha[:12]}"}
                else:
                    try:
                        errors.extend(
                            schema_validator.collect_validation_errors(event, schema_obj)
                        )
                    except Exception as exc:  # pragma: no cover - defensive
                        errors.append(f"schema validator failure: {exc}")
                    if inventory_obj is not None:
                        try:
                            errors.extend(
                                schema_validator.validate_event_inventory_alignment(
                                    event, inventory_obj
                                )
                            )
                        except Exception as exc:  # pragma: no cover - defensive
                            errors.append(f"inventory validator failure: {exc}")

                model_verified: Optional[bool] = None
                baseline = event.get("baseline_git_sha")
                expected_digest = event.get("model_sha256")
                if baseline and expected_digest:
                    try:
                        model_result = schema_validator.verify_model_sha256(
                            repo_path, baseline, expected_digest, model_path=MODEL_PATH
                        )
                        model_verified = bool(model_result["matches"])
                        if not model_verified:
                            errors.append(
                                "model_sha256 mismatch: expected "
                                f"{expected_digest}, got {model_result['actual_sha256']}"
                                + (f" ({model_result['error']})" if model_result.get("error") else "")
                            )
                    except Exception as exc:  # pragma: no cover - defensive
                        model_verified = False
                        errors.append(f"model digest verification failure: {exc}")

                receipt = ledger.process_event(
                    event,
                    branch=branch,
                    event_commit_sha=commit,
                    event_blob_sha256=content_sha,
                    repo=repo_path,
                    inventory=inventory_obj,
                    allowed_write_paths=allowed_write_paths,
                    identities=identities,
                    reports=reports,
                    model_sha256_verified=model_verified,
                    validation_errors=errors,
                    worker=effective_worker,
                )
                summary["receipts"].append(receipt)
                if receipt.get("status") == "blocked":
                    summary["blocked"] += 1
                else:
                    summary["processed"] += 1

            # Advance the durable cursor once per inbox commit, including
            # commits whose event was rejected, so a poison event cannot wedge
            # the monitor in a replay loop.  The incident remains durable.
            ledger.set_cursor(branch, commit)

        summary["cursor_after"] = ledger.cursor(branch)
        summary["incidents"] = len(ledger.list_incidents())
    return summary


# ---------------------------------------------------------------------------
# Polling listener / CLI
# ---------------------------------------------------------------------------


def run_listener(
    repo: "str | Path",
    branch: str = DEFAULT_BRANCH,
    ledger_path: "str | Path" = "ncm_platform/workflow/state",
    *,
    poll_seconds: float = 10.0,
    once: bool = False,
    as_json: bool = False,
    max_iterations: Optional[int] = None,
    **kwargs: Any,
) -> int:
    state_dir = Path(ledger_path)
    state_dir.mkdir(parents=True, exist_ok=True)
    ledger = ledger_module.WorkflowLedger(state_dir)
    iterations = 0
    exit_code = 0
    while True:
        summary = reconcile_branch(repo, branch, ledger, **kwargs)
        iterations += 1
        if summary.get("error") in {"history_rewrite", "stale_head"}:
            exit_code = 2
        if as_json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            print(
                f"[{summary.get('workflow_version')}] branch={branch} "
                f"cursor={summary.get('cursor_before')} -> {summary.get('cursor_after')} "
                f"processed={summary.get('processed')} blocked={summary.get('blocked')} "
                f"incidents={summary.get('incidents')}"
            )
            for receipt in summary.get("receipts", []):
                print(
                    f"  {receipt.get('event_id')} {receipt.get('kind')} "
                    f"{receipt.get('phase_id')}: {receipt.get('status')}"
                    + (
                        f" ({receipt.get('reason')})"
                        if receipt.get("reason")
                        else ""
                    )
                )
        if once:
            break
        if max_iterations is not None and iterations >= int(max_iterations):
            break
        time.sleep(float(poll_seconds))
    return exit_code


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile NCM engineering-cycle handoff events from Git."
    )
    parser.add_argument("--repo", default=".", help="Path to the Git repository")
    parser.add_argument("--branch", default=DEFAULT_BRANCH, help="Target branch")
    parser.add_argument(
        "--ledger",
        default="ncm_platform/workflow/state",
        help="Durable ledger state directory (must be outside the repo for dry runs)",
    )
    parser.add_argument(
        "--once", action="store_true", help="Reconcile once and exit (default if no poll)"
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=None,
        help="Poll interval; omit for a one-shot reconciliation",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summaries")
    parser.add_argument(
        "--identity",
        action="append",
        default=[],
        metavar="ROLE=NAME",
        help="Optional role identity override, e.g. qa=qaqc-bot",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    identities: dict[str, str] = {}
    for item in args.identity:
        if "=" not in item:
            parser.error(f"--identity expects ROLE=NAME, got {item!r}")
        role, name = item.split("=", 1)
        identities[role.strip()] = name.strip()
    once = args.once or args.poll_seconds is None
    return run_listener(
        args.repo,
        args.branch,
        args.ledger,
        poll_seconds=args.poll_seconds or 0,
        once=once,
        as_json=args.json,
        identities=identities or None,
    )


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())


__all__ = [
    "DEFAULT_BRANCH",
    "INBOX_PREFIX",
    "MODEL_PATH",
    "resolve_branch_head",
    "reconcile_branch",
    "run_listener",
    "build_arg_parser",
    "main",
]