r"""
Tier 3 Evaluator (`v3.1.0`): `stem_mcq_cot` Zero-Shot ARC-Easy & ARC-Challenge Evaluation.
Evaluates the 13th specialist (`stem_mcq_cot`) on the first `--limit 100` test items of
`allenai/ai2_arc` (`ARC-Easy` & `ARC-Challenge`) with zero test leakage (`unit_tests=[]`)
and scores returned answers locally via `verify_logic_qa_candidate`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List

from datasets import load_dataset
import httpx

from runtime.engine.verifiers import verify_logic_qa_candidate


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
LABEL_MAP = {"1": "A", "2": "B", "3": "C", "4": "D"}


def format_arc_prompt(row: Dict[str, Any]) -> tuple[str, str]:
    """Formats an AI2 ARC row identically to the `stem_mcq_cot` training contract."""
    choices = row["choices"]
    labels = [LABEL_MAP.get(str(lbl), str(lbl)) for lbl in choices["label"]]
    texts = choices["text"]
    ans_key = LABEL_MAP.get(str(row["answerKey"]), str(row["answerKey"])).strip()
    opt_lines = "\n".join(f"{l}. {t.strip()}" for l, t in zip(labels, texts))
    hdr = f"Question: {row['question'].strip()}\n{opt_lines}\nReasoning:"
    return hdr, ans_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate stem_mcq_cot zero-shot on ARC-Easy & ARC-Challenge.")
    parser.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    headers = {"X-NCM-No-Log": "1"}
    is_local = any(h in args.daemon_url for h in ("127.0.0.1", "localhost", "::1"))
    latencies: List[float] = []
    tasks_summary: Dict[str, Dict[str, Any]] = {}

    with httpx.Client(base_url=args.daemon_url, timeout=120.0, trust_env=not is_local) as client:
        health = client.get("/health", headers=headers).json()
        for subset_key, hf_cfg in (("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")):
            ds = load_dataset("allenai/ai2_arc", hf_cfg, split=f"test[:{args.limit}]")
            passed = 0
            total = 0
            for row in ds:
                hdr, ans_key = format_arc_prompt(row)
                t0 = time.perf_counter()
                resp = client.post(
                    "/v1/ncm/generate",
                    headers=headers,
                    json={
                        "expert": "stem_mcq_cot",
                        "header": hdr,
                        "unit_tests": [],
                        "num_candidates": 1,
                        "temperature": 0.0,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
                latencies.append((time.perf_counter() - t0) * 1000.0)
                ver = verify_logic_qa_candidate(body.get("code", ""), [f"expected:{ans_key}"])
                if ver.tests_passed:
                    passed += 1
                total += 1
            tasks_summary[subset_key] = {
                "passed": passed,
                "total": total,
                "pct": round(100.0 * passed / max(1, total), 2),
            }

    out: Dict[str, Any] = {
        "expert": "stem_mcq_cot",
        "zero_test_leakage": True,
        "tasks": tasks_summary,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "health": health,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (RESULTS_DIR / "tier3_stem_mcq_cot_arc100.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
