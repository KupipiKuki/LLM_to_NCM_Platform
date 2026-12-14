"""Re-grade exported EvalPlus `samples/*.jsonl` artifacts via official Linux EvalPlus in WSL Ubuntu."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evalplus_isolated_grader import compute_file_sha256, grade_samples_official_wsl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Officially re-grade exported EvalPlus samples.jsonl via WSL Linux EvalPlus.")
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    jobs = [
        ("fullstack_falcon_he50_contract", "humaneval", args.samples_dir / "fullstack_falcon_he50_contract.jsonl"),
        ("mbpp50_qwen32b", "mbpp", args.samples_dir / "mbpp50_qwen32b.jsonl"),
        ("mbpp50_ncm_single", "mbpp", args.samples_dir / "mbpp50_ncm_single.jsonl"),
        ("mbpp50_ncm_verifier_public", "mbpp", args.samples_dir / "mbpp50_ncm_verifier_public.jsonl"),
        ("closure4_core_49", "humaneval", args.samples_dir / "core.jsonl"),
        ("closure4_algo_competitive_49", "humaneval", args.samples_dir / "algo_competitive.jsonl"),
        ("closure4_domain_matched_49", "humaneval", args.samples_dir / "domain_matched.jsonl"),
    ]
    out = {
        "schema_version": 1,
        "evaluator": "official_evalplus_linux_wsl",
        "runner_sha256": compute_file_sha256(Path(__file__)),
        "results": {},
    }
    for name, ds, p in jobs:
        if not p.exists():
            continue
        r = grade_samples_official_wsl(dataset=ds, samples_jsonl=p)
        out["results"][name] = r
        print(
            f"{name}: Base {r['base_passed']}/{r['total']} ({r['base_pass_pct']}%) | "
            f"Plus {r['plus_passed']}/{r['total']} ({r['plus_pass_pct']}%) | "
            f"to={r['timeout_count']} | {r['grading_wall_s']}s",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
