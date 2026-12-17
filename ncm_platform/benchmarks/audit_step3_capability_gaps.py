"""Roadmap Step 3: Quantitative Routing-vs-Capability Gap Audit & Specialist Expansion Planner.

Analyzes archived live `Qwen3.5-4B` + 27-expert NCM runs (`QA11`, `QA12`, `QA13` serving replay)
to cleanly separate:
  1. Controller routing errors (`routing_ok == False`)
  2. True specialist capability gaps (`routing_ok == True` AND `hidden_tests_passed == False`)
  3. Dominant failure error categories per specialist (`NameError`, `AssertionError`, `ValueError`, etc.)

Outputs a deterministic JSON report driving measured specialist roster expansion / hardening.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


DEFAULT_REPORTS: List[Tuple[str, Path]] = [
    (
        "QA11",
        Path(r"C:\Users\jmc53\OneDrive\Documents\ChatGPT\LLM_to_NCM_Platform\first-milestone-ssm-handoff\v11_qwen35_4b_b1024_json_qa_holdout_v11_e2e_bwrap_live.json"),
    ),
    (
        "QA12",
        Path(r"C:\Users\jmc53\OneDrive\Documents\ChatGPT\LLM_to_NCM_Platform\first-milestone-ssm-handoff\v14_qwen35_4b_b1024_json_src_retain_qa_holdout_v12_e2e_bwrap_live.json"),
    ),
    (
        "QA13-serve",
        Path(r"C:\Users\jmc53\OneDrive\Documents\ChatGPT\LLM_to_NCM_Platform\serving-promotion-handoff\serving_promotion_e2e_qa13_live.json"),
    ),
]


def _classify_error(raw_err: str) -> str:
    txt = (raw_err or "").strip()
    for prefix in ("NameError", "AssertionError", "ValueError", "TypeError", "AttributeError", "IndexError", "KeyError", "SyntaxError", "ZeroDivisionError"):
        if prefix in txt:
            return prefix
    if not txt:
        return "Unknown"
    return txt.splitlines()[0][:48]


def run_capability_gap_audit(reports: List[Tuple[str, Path]]) -> Dict[str, Any]:
    by_spec: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "turn1_pass": 0,
            "route_fail": 0,
            "capability_gap": 0,
            "error_categories": Counter(),
            "failed_case_ids": [],
        }
    )
    total_tasks = 0
    total_pass = 0
    total_route_fail = 0
    total_cap_gap = 0

    for tag, path in reports:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("per_case") or []:
            spec = str(row.get("expected_specialist") or "unknown")
            t1 = row.get("turn1") or {}
            st = by_spec[spec]
            st["total"] += 1
            total_tasks += 1
            if t1.get("hidden_tests_passed") is True:
                st["turn1_pass"] += 1
                total_pass += 1
            else:
                if t1.get("routing_ok") is not True:
                    st["route_fail"] += 1
                    total_route_fail += 1
                else:
                    st["capability_gap"] += 1
                    total_cap_gap += 1
                err_raw = str(t1.get("hidden_error") or t1.get("ncm_error") or "")
                st["error_categories"][_classify_error(err_raw)] += 1
                st["failed_case_ids"].append(f"{tag}:{row.get('case_id')}")

    ranked = []
    for spec, st in sorted(by_spec.items(), key=lambda kv: kv[1]["capability_gap"], reverse=True):
        pass_rate = round(100.0 * st["turn1_pass"] / max(1, st["total"]), 2)
        ranked.append({
            "specialist": spec,
            "total": st["total"],
            "turn1_pass": st["turn1_pass"],
            "turn1_pass_pct": pass_rate,
            "route_fail": st["route_fail"],
            "capability_gap": st["capability_gap"],
            "error_categories": dict(st["error_categories"].most_common()),
            "failed_case_ids": st["failed_case_ids"],
        })

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reports_audited": [tag for tag, p in reports if p.is_file()],
        "overall": {
            "total_tasks": total_tasks,
            "turn1_pass": total_pass,
            "turn1_pass_pct": round(100.0 * total_pass / max(1, total_tasks), 2),
            "route_fail": total_route_fail,
            "capability_gap": total_cap_gap,
        },
        "by_specialist_ranked_by_gap": ranked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Roadmap Step 3 Capability-Gap Audit across QA11-QA13.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = run_capability_gap_audit(DEFAULT_REPORTS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ov = result["overall"]
    print(f"OVERALL ({ov['total_tasks']} tasks): pass={ov['turn1_pass']} ({ov['turn1_pass_pct']}%) | route_fail={ov['route_fail']} | cap_gap={ov['capability_gap']}", flush=True)
    for r in result["by_specialist_ranked_by_gap"]:
        print(
            f"  {r['specialist']:24s} pass={r['turn1_pass']:2d}/{r['total']:2d} ({r['turn1_pass_pct']:5.1f}%) | route_fail={r['route_fail']:2d} | cap_gap={r['capability_gap']:2d} | errs={r['error_categories']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
