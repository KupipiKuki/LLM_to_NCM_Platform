"""
Controlled 1-by-1 Specialist Incremental Ablation Runner (`v2.4.0` Phase 3):
Evaluates a fixed deterministic slice across live `:8765`:
  - `50` MBPP-252 holdout tasks (Ensemble)
  - `50` EvalPlus HumanEval / HumanEval+ tasks (Zero-Leak Ensemble via .venv-bench)
  - `50` EvalPlus MBPP / MBPP+ tasks (Zero-Leak Ensemble via .venv-bench)
  - `48` 8-Domain auto-router & verified pass tasks (`ncm-auto`)
  - `30` Logic-30 tasks
  - `/health` `memory_gb` and loaded expert roster
Logs each stage to `benchmarks/results/ablation_stage_<stage>.json` and aggregates
marginal deltas vs. `stage_0_baseline_12` into `benchmarks/results/v240_ablation_matrix.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Optional

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
BENCH_PY = ROOT_DIR / ".venv-bench" / "Scripts" / "python.exe"

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import run_domain_verifier


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _run_evalplus_slice(dataset: str, limit: int, out_path: Path, daemon_url: str) -> Dict[str, Any]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)

    py_exe = str(BENCH_PY) if BENCH_PY.exists() else sys.executable
    cmd = [
        py_exe,
        str(ROOT_DIR / "benchmarks" / "run_evalplus_windows.py"),
        "--daemon-url",
        daemon_url,
        "--dataset",
        dataset,
        "--limit",
        str(limit),
        "--include-ensemble",
        "--skip-raw-baselines",
        "--out",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR), env=env)
    return json.loads(out_path.read_text(encoding="utf-8"))


def run_ablation_stage(
    stage_name: str,
    daemon_url: str = "http://127.0.0.1:8765",
    slice_limit: int = 50,
    coding_experts: Optional[List[str]] = None,
    mcq_expert: str = "logic_reasoner",
    arc_limit: int = 0,
) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"X-NCM-No-Log": "1"}
    is_local = any(h in daemon_url for h in ("127.0.0.1", "localhost", "::1"))

    mbpp_items = _load_jsonl(ROOT_DIR / "benchmarks" / "mbpp_test_holdout.jsonl")[:slice_limit]
    domain_items = _load_jsonl(ROOT_DIR / "benchmarks" / "eval_domains_pool_a_b.jsonl")
    logic_items = _load_jsonl(ROOT_DIR / "benchmarks" / "eval_logic_reasoner.jsonl")

    with httpx.Client(base_url=daemon_url, timeout=360.0, trust_env=not is_local) as client:
        health = client.get("/health").json()
        experts_loaded = set(health["loaded_experts"])
        ens_list = coding_experts if coding_experts is not None else ["auto"]

        # 1. MBPP slice (Ensemble)
        mbpp_pass = 0
        mbpp_lats: List[float] = []
        mbpp_wins: Dict[str, int] = {}
        for item in mbpp_items:
            r = client.post(
                "/v1/ncm/ensemble",
                headers=headers,
                json={
                    "header": item["header"],
                    "unit_tests": item.get("unit_tests", []),
                    "experts": ens_list,
                    "candidates_per_expert": 2,
                    "temperature": 0.45,
                    "max_iterations": 2,
                    "target_score": 70.0,
                    "fast_path_primary": True,
                },
            )
            r.raise_for_status()
            b = r.json()
            mbpp_lats.append(float(b["total_latency_ms"]))
            if b["success"]:
                mbpp_pass += 1
                w = b.get("winning_expert") or "unknown"
                mbpp_wins[w] = mbpp_wins.get(w, 0) + 1

        # 2. 48-Domain Auto Router check
        routed_ok = 0
        dom_pass = 0
        for item in domain_items:
            pred = NCMInferenceEngine.route_expert(item["header"], experts_loaded)
            if pred == item["domain"]:
                routed_ok += 1
            r = client.post(
                "/v1/ncm/generate",
                headers=headers,
                json={
                    "expert": "auto",
                    "header": item["header"],
                    "unit_tests": item.get("unit_tests", []),
                    "required_selectors": item.get("required_selectors"),
                    "num_candidates": 4,
                },
            )
            r.raise_for_status()
            b = r.json()
            if b["ast_valid"] and b["tests_passed"]:
                dom_pass += 1

        # 3. Logic-30 (routes MCQs to `mcq_expert` if overridden; swap Answer: -> Reasoning: for stem_mcq_cot)
        logic_pass = 0
        for item in logic_items:
            hdr = item["header"]
            is_mcq = bool("MCQ-" in item.get("id", ""))
            exp_use = mcq_expert if (is_mcq and mcq_expert in experts_loaded) else "logic_reasoner"
            use_cot = exp_use == "stem_mcq_cot"
            if use_cot and hdr.rstrip().endswith("Answer:"):
                hdr = hdr.rstrip()[: -len("Answer:")] + "Reasoning:"
            req_payload: Dict[str, Any] = {
                "expert": exp_use,
                "header": hdr,
                "unit_tests": [] if use_cot else item.get("unit_tests", []),
                "num_candidates": 1 if use_cot else 4,
            }
            if use_cot:
                req_payload["temperature"] = 0.0
            r = client.post("/v1/ncm/generate", headers=headers, json=req_payload)
            r.raise_for_status()
            b = r.json()
            if use_cot:
                ver = run_domain_verifier("logic_qa", b["code"], unit_tests=item.get("unit_tests", []))
                if ver.ast_valid and ver.tests_passed:
                    logic_pass += 1
            elif b["ast_valid"] and b["tests_passed"]:
                logic_pass += 1

        # 3b. Optional blind ARC-Challenge slice (zero test leakage: empty unit_tests, client-side check)
        arc_rep: Optional[Dict[str, Any]] = None
        if arc_limit > 0:
            from datasets import load_dataset

            arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{arc_limit}]")
            label_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
            exp_arc = mcq_expert if mcq_expert in experts_loaded else "logic_reasoner"
            arc_suffix = "Reasoning:" if exp_arc == "stem_mcq_cot" else "Answer:"
            arc_pass = 0
            arc_total = 0
            for row in arc_ds:
                labels = [label_map.get(str(lbl), str(lbl)) for lbl in row["choices"]["label"]]
                texts = row["choices"]["text"]
                ans_key = label_map.get(str(row["answerKey"]), str(row["answerKey"])).strip()
                if ans_key not in labels:
                    continue
                opt_lines = "\n".join(f"{l}. {t.strip()}" for l, t in zip(labels, texts))
                arc_hdr = f"Question: {row['question'].strip()}\n{opt_lines}\n{arc_suffix}"
                r = client.post(
                    "/v1/ncm/generate",
                    headers=headers,
                    json={
                        "expert": exp_arc,
                        "header": arc_hdr,
                        "unit_tests": [],
                        "num_candidates": 1,
                        "temperature": 0.0,
                    },
                )
                r.raise_for_status()
                b = r.json()
                ver = run_domain_verifier("logic_qa", b["code"], unit_tests=[f"expected:{ans_key}"])
                arc_total += 1
                if ver.ast_valid and ver.tests_passed:
                    arc_pass += 1
            arc_rep = {
                "expert": exp_arc,
                "passed": arc_pass,
                "tasks": arc_total,
                "pct": round(100.0 * arc_pass / max(1, arc_total), 2),
            }

    # 4. EvalPlus HumanEval+ & MBPP+ 50-task zero-leakage slices
    he_res = _run_evalplus_slice(
        "humaneval", slice_limit, RESULTS_DIR / f"_tmp_{stage_name}_he.json", daemon_url
    )
    mb_res = _run_evalplus_slice(
        "mbpp", slice_limit, RESULTS_DIR / f"_tmp_{stage_name}_mb.json", daemon_url
    )

    he_ens = he_res["modes"]["ncm_ensemble_zero_leak"]
    mb_ens = mb_res["modes"]["ncm_ensemble_zero_leak"]

    stage_rep = {
        "stage": stage_name,
        "memory_gb": health["memory_gb"],
        "loaded_experts": health["loaded_experts"],
        "coding_ensemble_experts": ens_list,
        "mbpp_slice_50": {
            "passed": mbpp_pass,
            "tasks": len(mbpp_items),
            "pct": round(100.0 * mbpp_pass / max(1, len(mbpp_items)), 2),
            "wins_by_expert": mbpp_wins,
            "median_ms": round(statistics.median(mbpp_lats), 2) if mbpp_lats else 0.0,
        },
        "humaneval_slice_50": {
            "base_pct": he_ens["base_pct"],
            "plus_pct": he_ens["plus_pct"],
            "n4_base_pct": he_res["modes"]["ncm_core_n4_doctest"]["base_pct"],
            "n4_plus_pct": he_res["modes"]["ncm_core_n4_doctest"]["plus_pct"],
        },
        "evalplus_mbpp_slice_50": {
            "base_pct": mb_ens["base_pct"],
            "plus_pct": mb_ens["plus_pct"],
            "n4_base_pct": mb_res["modes"]["ncm_core_n4_doctest"]["base_pct"],
            "n4_plus_pct": mb_res["modes"]["ncm_core_n4_doctest"]["plus_pct"],
        },
        "domains_48": {
            "router_accuracy_pct": round(100.0 * routed_ok / max(1, len(domain_items)), 2),
            "pass_pct": round(100.0 * dom_pass / max(1, len(domain_items)), 2),
        },
        "logic_30": {
            "passed": logic_pass,
            "pct": round(100.0 * logic_pass / max(1, len(logic_items)), 2),
        },
        "arc_challenge_slice": arc_rep,
    }
    stage_path = RESULTS_DIR / f"ablation_stage_{stage_name}.json"
    stage_path.write_text(json.dumps(stage_rep, indent=2), encoding="utf-8")

    # Rebuild consolidated matrix file
    stages = [
        json.loads(fp.read_text(encoding="utf-8"))
        for fp in sorted(RESULTS_DIR.glob("ablation_stage_*.json"))
    ]
    matrix_path = RESULTS_DIR / "v240_ablation_matrix.json"
    matrix_path.write_text(json.dumps({"stages": stages}, indent=2), encoding="utf-8")
    print(json.dumps(stage_rep, indent=2))
    return stage_rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1-by-1 specialist ablation slice.")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--coding-experts", nargs="*", default=None)
    parser.add_argument("--mcq-expert", default="logic_reasoner")
    parser.add_argument("--arc-limit", type=int, default=0)
    args = parser.parse_args()
    run_ablation_stage(
        stage_name=args.stage,
        daemon_url=args.daemon_url,
        slice_limit=args.limit,
        coding_experts=args.coding_experts,
        mcq_expert=args.mcq_expert,
        arc_limit=args.arc_limit,
    )


if __name__ == "__main__":
    main()
