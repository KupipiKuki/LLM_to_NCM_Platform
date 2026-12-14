"""Official Linux EvalPlus Runner (executed inside WSL Ubuntu `~/.evalplus-venv`).

Uses official `evalplus.eval.untrusted_check` (with POSIX `reliability_guard`,
`resource.setrlimit`, and `SIGALRM`) and `evalplus.evaluate.get_groundtruth`
to grade both full datasets (164 HumanEval+ / 378 MBPP+) and partial subsets.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import evalplus
from evalplus.data import (
    get_human_eval_plus,
    get_human_eval_plus_hash,
    get_mbpp_plus,
    get_mbpp_plus_hash,
)
from evalplus.eval import PASS, untrusted_check
from evalplus.evaluate import MBPP_OUTPUT_NOT_NONE_TASKS, get_groundtruth


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: wsl_official_evalplus_runner.py <humaneval|mbpp> <samples.jsonl>", file=sys.stderr)
        return 2
    dataset = sys.argv[1]
    samples_file = Path(sys.argv[2])
    rows = [json.loads(line) for line in samples_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    if dataset == "humaneval":
        problems = get_human_eval_plus()
        dhash = get_human_eval_plus_hash()
        not_none = []
    elif dataset == "mbpp":
        problems = get_mbpp_plus()
        dhash = get_mbpp_plus_hash()
        not_none = list(MBPP_OUTPUT_NOT_NONE_TASKS)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    expected_output = get_groundtruth(problems, dhash, not_none)
    per_case = []
    base_pass = 0
    plus_pass = 0
    timeout_count = 0

    for row in rows:
        tid = row["task_id"]
        sol = row["solution"]
        prob = problems[tid]
        exp = expected_output[tid]
        b_stat, _ = untrusted_check(
            dataset,
            sol,
            prob["base_input"],
            prob["entry_point"],
            expected=exp["base"],
            atol=prob["atol"],
            ref_time=exp["base_time"],
            fast_check=True,
            min_time_limit=1.0,
            gt_time_limit_factor=4.0,
        )
        base_ok = (b_stat == PASS)
        if base_ok:
            p_stat, _ = untrusted_check(
                dataset,
                sol,
                prob["plus_input"],
                prob["entry_point"],
                expected=exp["plus"],
                atol=prob["atol"],
                ref_time=exp["plus_time"],
                fast_check=True,
                min_time_limit=1.0,
                gt_time_limit_factor=4.0,
            )
            plus_ok = (p_stat == PASS)
            final_stat = p_stat
        else:
            plus_ok = False
            final_stat = b_stat

        if base_ok:
            base_pass += 1
        if plus_ok:
            plus_pass += 1
        if final_stat == "timeout":
            timeout_count += 1
        per_case.append({
            "task_id": tid,
            "base_ok": base_ok,
            "plus_ok": plus_ok,
            "base_status": b_stat,
            "final_status": final_stat,
        })

    n = len(rows)
    print(json.dumps({
        "evaluator": "official_evalplus_linux_wsl",
        "evalplus_version": str(evalplus.__version__),
        "dataset": dataset,
        "dataset_hash": dhash,
        "is_full_dataset": n == len(problems),
        "dataset_total_tasks": len(problems),
        "total": n,
        "base_passed": base_pass,
        "base_pass_pct": round(base_pass / max(1, n) * 100.0, 2),
        "plus_passed": plus_pass,
        "plus_pass_pct": round(plus_pass / max(1, n) * 100.0, 2),
        "timeout_count": timeout_count,
        "per_case": per_case,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
