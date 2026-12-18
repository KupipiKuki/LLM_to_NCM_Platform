"""Aggregate pilot evaluation JSONs and compute paired wins/regressions vs Qwen control."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


def mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 4)


def paired_compare(cand_cases: List[Dict[str, Any]], ctrl_cases: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    ctrl_map = {c["id"]: bool(c[key]) for c in ctrl_cases}
    wins, losses, both_pass, both_fail = 0, 0, 0, 0
    win_ids, loss_ids = [], []
    for c in cand_cases:
        cid = c["id"]
        if cid not in ctrl_map:
            continue
        a = bool(c[key])
        b = ctrl_map[cid]
        if a and not b:
            wins += 1
            win_ids.append(cid)
        elif (not a) and b:
            losses += 1
            loss_ids.append(cid)
        elif a and b:
            both_pass += 1
        else:
            both_fail += 1
    return {
        "wins": wins,
        "regressions": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net": wins - losses,
        "mcnemar_p": mcnemar_exact_p(wins, losses),
        "win_ids": win_ids,
        "regression_ids": loss_ids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize all pilot evaluation arms vs Qwen promoted control.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--control", default="eval_qwen_promoted.json")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    ctrl = json.loads((args.results_dir / args.control).read_text(encoding="utf-8"))
    arms: List[Dict[str, Any]] = []
    for p in sorted(args.results_dir.glob("eval_*.json")):
        arms.append(json.loads(p.read_text(encoding="utf-8")))

    summary_rows: List[Dict[str, Any]] = []
    for arm in arms:
        row: Dict[str, Any] = {
            "arm_name": arm["arm_name"],
            "base_model": arm["base_model"],
            "quantization": arm["quantization"],
            "peak_gpu_alloc_mb": arm["peak_gpu_alloc_mb"],
            "peak_host_rss_mb": arm["peak_host_rss_mb"],
            "two_adapter_ok": (arm.get("two_adapter_reload_check") or {}).get("ok"),
            "splits": {},
        }
        for split in ("public", "hidden"):
            row["splits"][split] = {}
            for dom in ("regex_parsing", "data"):
                d = arm[split][dom]
                cd = ctrl[split][dom]
                row["splits"][split][dom] = {
                    "n": d["n_cases"],
                    "pass_at_1": f"{d['pass_at_1']}/{d['n_cases']}",
                    "pass_at_1_rate": d["pass_at_1_rate"],
                    "pass_at_1_ci95": d["pass_at_1_ci95"],
                    "pass_at_4": f"{d['pass_at_4']}/{d['n_cases']}",
                    "pass_at_4_rate": d["pass_at_4_rate"],
                    "pass_at_4_ci95": d["pass_at_4_ci95"],
                    "p50_ms": d["p50_latency_ms"],
                    "p95_ms": d["p95_latency_ms"],
                    "paired_vs_ctrl_p1": paired_compare(d["cases"], cd["cases"], "pass_at_1"),
                    "paired_vs_ctrl_p4": paired_compare(d["cases"], cd["cases"], "pass_at_4"),
                }
        summary_rows.append(row)

    out = {"control_arm": ctrl["arm_name"], "arms": summary_rows}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
