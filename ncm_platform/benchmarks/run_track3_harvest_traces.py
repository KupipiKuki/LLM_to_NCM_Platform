"""Track 3 CLI: Harvest Verified Multi-Turn Teacher Traces into Compressed SFT JSONL Datasets.

Reads one or more `--pair <report_json>::<cases_json>` inputs, filters strictly for schema-valid,
route-qualified, verified Turn-1 & recovery traces (zero hidden-test leakage), deduplicates by
`(prompt_sha256, turn)`, splits 80/20 by `prompt_sha256` (0% overlap), and writes a SHA-256
manifest ready for Track 3 QLoRA / compressed-reasoning distillation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.distillation.teacher_trace_pipeline import (  # noqa: E402
    VerifiedTeacherTrace,
    build_compressed_sft_dataset,
    filter_verified_teacher_traces,
)


def _load_cases_by_id(cases_path: Path) -> Dict[str, Dict[str, Any]]:
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    rows = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
    return {str(c["case_id"]): c for c in rows if isinstance(c, dict) and "case_id" in c}


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 3 Teacher Trace Harvester -> Compressed SFT JSONL.")
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="Input pair in format '<report_json>::<cases_json>' (may be repeated).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    args = parser.parse_args()

    all_traces: List[VerifiedTeacherTrace] = []
    per_source_stats: List[Dict[str, Any]] = []
    for spec in args.pair:
        if "::" not in spec:
            raise ValueError(f"Invalid --pair '{spec}'; expected '<report_json>::<cases_json>'")
        rep_str, cas_str = spec.split("::", 1)
        rep_path = Path(rep_str)
        cas_path = Path(cas_str)
        report = json.loads(rep_path.read_text(encoding="utf-8"))
        cases_by_id = _load_cases_by_id(cas_path)
        traces, stats = filter_verified_teacher_traces(
            report, cases_by_id=cases_by_id, source_name=rep_path.name
        )
        all_traces.extend(traces)
        per_source_stats.append({"report": rep_path.name, "cases": cas_path.name, **stats})

    ds_info = build_compressed_sft_dataset(all_traces, out_dir=args.out_dir, train_ratio=args.train_ratio)
    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": per_source_stats,
        "dataset": ds_info,
    }
    manifest_path = args.out_dir / "track3_distill_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
