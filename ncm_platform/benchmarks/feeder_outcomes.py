"""Import and query local feeder evaluation outcomes, without loading NCM."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.telemetry.outcome_store import OutcomeStore, digest_json


_GENERATION_FIELDS = (
    "ast_valid", "completion_cap", "new_tokens", "reached_cap", "end", "http_status",
    "latency_ms", "total_generation_latency_ms", "assembly_verification_ms", "failure", "expected_expert",
)
_ERROR_CLASS = re.compile(r"^(?:[A-Za-z_][A-Za-z_0-9]*\.)*([A-Za-z_][A-Za-z_0-9]*):?")


def read_json(path):
    return json.loads(path.read_bytes())


def pinned_identity(baseline_path, ncm_root):
    baseline = read_json(baseline_path)
    pkg = ncm_root / "ncm_platform"
    verified = {}
    for key in ("registry", "artifact_manifest"):
        raw = (pkg / baseline[key]).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != baseline[key + "_sha256"]:
            raise ValueError(f"Frozen {key} digest mismatch")
        verified[key] = json.loads(raw)
    return baseline, verified["registry"], verified["artifact_manifest"]["artifacts"]


def classify_report(report):
    if report.get("report_kind") == "historical_baseline_summary":
        if "results" in report or not report.get("mode_summary"):
            raise ValueError("Historical baseline must contain aggregate counts only")
        return "historical_baseline_summary"
    rows = report["results"]
    if not rows:
        raise ValueError("Feeder report has no results")
    if "cap_per_call" in report:
        return "decomposition"
    if all("completion_cap" in row for row in rows):
        return "completion_cap"
    if report.get("staged_adapter"):
        return "staged_adapter"
    if all("runtime_ast_valid" in row for row in rows):
        return "failure_diagnosis"
    return "feeder_evaluation"


def event_details(row, *, case_id, family, mode, step, requested, executed, adapter, base, cap):
    evidence = {key: row[key] for key in _GENERATION_FIELDS if key in row}
    evidence["verifier"] = "python_ast_exec"
    evidence["base_model_sha256"] = base
    if cap is not None:
        evidence.setdefault("completion_cap", cap)
    error = row.get("verifier_error") or row.get("error")
    if isinstance(error, str):
        match = _ERROR_CLASS.match(error)
        if match and match[1].endswith(("Error", "Exception")):
            evidence["error_class"] = match[1]
    if "retrieved_records" in row:
        evidence["retrieved_record_ids"] = row["retrieved_records"]
    verdict = "pass" if row.get("passed") is True else "fail" if row.get("passed") is False else "unknown"
    return {
        "case_id": case_id, "family": family, "mode": mode, "step": step,
        "requested_expert": requested, "executed_expert": executed, "verdict": verdict,
        "adapter_sha256": adapter, "evidence": evidence,
    }


def report_events(report, kind, registry, artifacts):
    def artifact_sha(key):
        return artifacts.get(key, {}).get("sha256")

    def convert(row, case, family, mode, step, requested, executed, cap=None):
        pool = registry["experts"].get(executed, {}).get("pool")
        staged = report.get("staged_adapter") or {}
        adapter = artifact_sha(f"expert:{executed}:adapter_model.safetensors")
        if staged and executed == staged["expert"]:
            if adapter != staged["frozen_adapter_sha256"]:
                raise ValueError(f"Frozen parent digest mismatch for {executed}")
            adapter = staged["adapter_sha256"]
        return event_details(
            row, case_id=case, family=family, mode=mode, step=step, requested=requested,
            executed=executed, adapter=adapter, base=artifact_sha(f"pool:{pool}:model.safetensors"), cap=cap,
        )

    if kind == "historical_baseline_summary":
        return []
    events = []
    for item in report["results"]:
        case = item["case"]
        if kind == "decomposition":
            cap = report["cap_per_call"]
            events.append(convert(item["baseline"], case, "solver", "direct", "end_to_end", "grid", "grid", cap))
            split = item["decomposed"]
            for row in split["steps"]:
                events.append(convert(row, case, "solver", "decomposed", row["name"], "grid", "grid", cap))
            final = {**split["end_to_end"], "total_generation_latency_ms": split["total_generation_latency_ms"],
                     "assembly_verification_ms": split["assembly_verification_ms"]}
            events.append(convert(final, case, "solver", "decomposed", "end_to_end", "grid", "grid"))
        else:
            mode = item["mode"]
            requested = "auto" if mode == "automatic" else item["expected_expert"]
            events.append(convert(
                item, case, item.get("family"), mode, "end_to_end", requested, item.get("executed_expert"),
                cap=160 if kind == "failure_diagnosis" else None,
            ))
    return events


def run_summary(report, kind, events):
    summary = {"mode_summary": report.get("mode_summary", {}), "event_count": len(events)}
    if kind == "historical_baseline_summary":
        summary["source_report"] = report["source_report"]
        summary["family_summary"] = report["family_summary"]
    if kind in {"completion_cap", "decomposition"}:
        by_mode = {}
        for mode in sorted({row["mode"] for row in events}):
            attempts = [row for row in events if row["mode"] == mode]
            final = [row for row in attempts if row["step"] == "end_to_end"]
            by_mode[mode] = {
                "end_to_end": dict(Counter(row["verdict"] for row in final)),
                "steps": dict(Counter(row["verdict"] for row in attempts if row["step"] != "end_to_end")),
                "cap_hits": sum(row["evidence"].get("reached_cap", False) for row in attempts),
                "generation_latency_ms": round(sum(
                    row["evidence"].get("latency_ms", 0) or 0 for row in attempts
                ), 2),
            }
        summary["comparison"] = by_mode
    return summary


def import_report(store, report, baseline, registry, artifacts):
    kind = classify_report(report)
    if report["runtime_commit"] != baseline["runtime_commit"]:
        raise ValueError("Report runtime commit differs from the frozen baseline")
    if report.get("verified_artifacts") != baseline["artifact_count"]:
        raise ValueError("Report does not confirm the frozen artifact count")
    staged = report.get("staged_adapter") or {}
    provenance = {
        "artifact_reference": baseline["artifact_reference"], "runtime_commit": report["runtime_commit"],
        "frozen_registry_sha256": baseline["registry_sha256"],
        "artifact_manifest_sha256": baseline["artifact_manifest_sha256"],
        "evaluation_registry_sha256": staged.get("evaluation_registry_sha256") or baseline["registry_sha256"],
        "suite_sha256": report.get("suite_sha256"), "candidate_policy_sha256": report.get("candidate_policy_sha256"),
        "skill_revision": report.get("skill_revision"), "runner_sha256": report.get("runner_sha256"),
        "observed_at": report.get("observed_at"),
        "verifier": "python_ast_exec", "verifier_runtime_commit": report["runtime_commit"],
        "scope": "sealed_evaluation", "eligible_for_reuse": False,
    }
    events = report_events(report, kind, registry, artifacts)
    return store.record_run(
        source_sha256=digest_json(report), kind=kind, provenance=provenance,
        summary=run_summary(report, kind, events), events=events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="Explicit local evidence database")
    commands = parser.add_subparsers(dest="action", required=True)
    read = commands.add_parser("import", help="Record finalized feeder reports")
    read.add_argument("--baseline", type=Path, required=True, help="Evaluation baseline JSON")
    read.add_argument("--ncm-root", type=Path, required=True, help="Frozen NCM worktree")
    read.add_argument("reports", type=Path, nargs="+")
    commands.add_parser("runs", help="List stored reports and comparisons").add_argument("--limit", type=int, default=25)
    lookup = commands.add_parser("lookup", help="Look up measured outcomes")
    lookup.add_argument("--run-id")
    lookup.add_argument("--case", dest="case_id")
    lookup.add_argument("--expert")
    lookup.add_argument("--adapter-sha256")
    lookup.add_argument("--verdict", choices=("pass", "fail", "unknown"))
    lookup.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    store = OutcomeStore(args.db)
    if getattr(args, "limit", 1) < 1:
        parser.error("--limit must be positive")
    try:
        if args.action == "import":
            config = pinned_identity(args.baseline, args.ncm_root)
            output = [import_report(store, read_json(report), *config) for report in args.reports]
        elif args.action == "runs":
            output = store.list_runs(limit=args.limit)
        else:
            output = store.lookup(
                run_id=args.run_id, case_id=args.case_id, expert=args.expert, adapter_sha256=args.adapter_sha256,
                verdict=args.verdict, limit=args.limit,
            )
    except (KeyError, ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"outcome recorder: {exc}\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
