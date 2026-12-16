"""Track 2 Scaled Telemetry Harvest & Stop Gate 1/2 Evaluation (Committed in Git for Provenance).

Scales offline coarse-latent telemetry collection against the pinned 27-expert `hf_lora`
`NCMInferenceEngine` (`registry_v32_15b_27experts.json`) to test Stop Gate 1 (>= 5,000 verified
trajectories, >= 25% each class, 0% prompt overlap) and Stop Gate 2 (>= 98% passing-trajectory
recall at >= 40% prune rate, plus AUROC comparison at k=4 vs k=16):

  - Sources (strictly non-blinded local corpora; NEVER includes qa_holdout_v11..v13 or EvalPlus):
      1. `benchmarks/mbpp_test_holdout.jsonl` (252 Python unit-tested tasks)
      2. `benchmarks/eval_specialists_v25.jsonl` (60 Python unit-tested tasks)
      3. `benchmarks/eval_v26_new_specialists_60.jsonl` (60 Python unit-tested tasks)
      4. `data/clean/core_verified_replay_clean.jsonl` (155 unit-tested tasks from hold worktree)
      5. `MULTI_TURN_25_CASES + FRESH + HOLDOUT_V5 + HOLDOUT_V9 + HOLDOUT_V10` (125 tasks)
  - Deduplicates strictly by `prompt_sha256` before harvesting.
  - Generates `num_candidates=8` at `temperature=0.7` in a single batched `hf_lora` call per task
    with `capture_coarse_latents=True` (no greedy short-circuit) and verifies every candidate.
  - Trains and calibrates `LatentCoarseJudge` on disjoint 70/30 `prompt_sha256` train/cal splits
    at both `k=4` (l2 proxy) and `k=16` (l4 proxy), reporting exact AUROC, recall, and prune rate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_step2_multiturn_recovery import (  # noqa: E402
    MULTI_TURN_25_CASES,
    MULTI_TURN_FRESH_25_CASES,
    MULTI_TURN_HOLDOUT_V5_25_CASES,
    MULTI_TURN_HOLDOUT_V9_25_CASES,
    MULTI_TURN_HOLDOUT_V10_25_CASES,
)
from runtime.engine.inference import NCMInferenceEngine  # noqa: E402
from runtime.engine.latent_coarse_judge import (  # noqa: E402
    save_calibrated_judge,
    train_and_calibrate_coarse_judge,
)
from runtime.engine.loader import NCMModelRegistry  # noqa: E402
from runtime.engine.recovery_policy import assemble_authoritative_header, extract_source_contract  # noqa: E402
from runtime.engine.verifiers import verify_python_candidates_batch  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _load_python_tasks(root_dir: Path, ncm_hold: Path, allowed_experts: set[str]) -> List[Dict[str, Any]]:
    """Aggregate deduplicated unit-tested Python tasks from non-blinded local corpora."""
    tasks: List[Dict[str, Any]] = []
    seen_prompt_sha: set[str] = set()

    def _add(expert: str, header: str, unit_tests: List[str], source: str) -> None:
        hdr = (header or "").strip()
        tests = [t.strip() for t in (unit_tests or []) if isinstance(t, str) and t.strip()]
        if not hdr or not tests:
            return
        exp = expert if expert in allowed_experts else "core"
        if exp not in ("core", "data", "scimath", "grid", "algo_competitive", "security_sast_hardening", "regex_parsing", "bugfix_diff_patch"):
            exp = "core"
        psha = _sha256_str(hdr)
        if psha in seen_prompt_sha:
            return
        seen_prompt_sha.add(psha)
        tasks.append({"expert": exp, "header": hdr, "unit_tests": tests, "prompt_sha256": psha, "source": source})

    # 1. Local benchmark JSONL files
    jsonl_sources = [
        (root_dir / "benchmarks" / "mbpp_test_holdout.jsonl", "mbpp_test_holdout"),
        (root_dir / "benchmarks" / "eval_specialists_v25.jsonl", "eval_specialists_v25"),
        (root_dir / "benchmarks" / "eval_v26_new_specialists_60.jsonl", "eval_v26_new_specialists_60"),
        (ncm_hold / "data" / "clean" / "core_verified_replay_clean.jsonl", "core_verified_replay_clean"),
    ]
    for fp, src_name in jsonl_sources:
        if not fp.is_file():
            continue
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            ut = obj.get("unit_tests") or obj.get("tests") or obj.get("test_list")
            if not isinstance(ut, list) or not ut:
                continue
            dom = str(obj.get("domain") or "core")
            # Keep Python-executable tasks only
            hdr = str(obj.get("header") or "")
            if "def " not in hdr:
                continue
            if dom == "regex_parsing" and "import re" not in hdr:
                hdr = f"import re\n\n{hdr}"
            _add(dom, hdr, ut, src_name)

    # 2. Multi-turn suites (strictly excluding qa_holdout_v11..v13)
    mt_cases = (
        list(MULTI_TURN_25_CASES)
        + list(MULTI_TURN_FRESH_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V5_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V9_25_CASES)
        + list(MULTI_TURN_HOLDOUT_V10_25_CASES)
    )
    for c in mt_cases:
        spec = str(c["expected_specialist"])
        hdr = assemble_authoritative_header(
            c["signature"],
            source_contract=extract_source_contract(c["instruction"]),
            specialist=spec,
            deterministic_regex_import=True,
        )
        tests = list(c["public_tests"]) + list(c["hidden_tests"])
        _add(spec, hdr, tests, "multiturn_non_qa")

    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 2 Scaled Coarse-Latent Harvest & Stop Gate 1/2 Evaluation.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tasks", type=int, default=0, help="0 = use all deduplicated tasks")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()
    os.chdir(str(args.ncm_hold))
    try:
        # Use fast local subprocess verification for offline trusted benchmark labeling
        os.environ["NCM_BWRAP_VERIFY"] = "0"
        registry_path = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
        reg = NCMModelRegistry(str(registry_path))
        reg.load_all()
        engine = NCMInferenceEngine(reg)
        expert_to_id = {name: idx for idx, name in enumerate(sorted(reg.experts.keys()))}

        tasks = _load_python_tasks(ROOT_DIR, args.ncm_hold, set(reg.experts.keys()))
        if args.max_tasks > 0:
            tasks = tasks[: args.max_tasks]
        print(f"LOADED_TASKS: {len(tasks)} unique tasks (target trajectories ~ {len(tasks) * args.num_candidates})", flush=True)

        records: List[Dict[str, Any]] = []
        run_id = f"track2_scale_{int(time.time())}"
        t0 = time.perf_counter()

        for idx, task in enumerate(tasks, start=1):
            spec = task["expert"]
            hdr = task["header"]
            tests = task["unit_tests"]
            try:
                cond = engine.pack_header_condition(spec, hdr, num_candidates=args.num_candidates)
                expert = reg.get_expert(spec)
                pool = reg.get_pool_for_expert(spec)
                cands = engine._generate_hf_lora_candidates(
                    expert,
                    pool,
                    cond,
                    temperature=args.temperature,
                    num_candidates=args.num_candidates,
                    capture_coarse_latents=True,
                )
                feats = list(engine._last_hf_coarse_features)
                ver_results = verify_python_candidates_batch(cands, unit_tests=tests)
                for c_idx, (feat, vres) in enumerate(zip(feats, ver_results)):
                    records.append({
                        "run_id": run_id,
                        "prompt_sha256": task["prompt_sha256"],
                        "source": task["source"],
                        "expert": spec,
                        "candidate_index": c_idx,
                        "z_coarse": feat["z_coarse"],
                        "level_entropy": feat["level_entropy"],
                        "ast_valid": bool(vres.ast_valid),
                        "tests_passed": bool(vres.ast_valid and vres.tests_passed),
                    })
            except Exception as exc:
                print(f"[WARN] task {idx} skipped: {exc}", flush=True)
                continue

            if idx % 50 == 0 or idx == len(tasks):
                elapsed = time.perf_counter() - t0
                pos_now = sum(1 for r in records if r["tests_passed"])
                print(
                    f"[{idx:03d}/{len(tasks)}] trajectories={len(records)} pass={pos_now} ({100.0*pos_now/max(1,len(records)):.1f}%) elapsed={elapsed:.1f}s",
                    flush=True,
                )

        harvest_s = round(time.perf_counter() - t0, 3)
        shard_path = args.out_dir / "track2_scale_coarse_latents_shard.pt"
        torch.save({"run_id": run_id, "records": records}, str(shard_path))

        # Disjoint 70/30 prompt_sha256 split (strictly 0% overlap)
        unique_prompts = sorted(set(r["prompt_sha256"] for r in records))
        split_idx = max(1, int(len(unique_prompts) * 0.70))
        train_prompts = set(unique_prompts[:split_idx])
        cal_prompts = set(unique_prompts[split_idx:])
        assert len(train_prompts & cal_prompts) == 0

        train_recs = [r for r in records if r["prompt_sha256"] in train_prompts]
        cal_recs = [r for r in records if r["prompt_sha256"] in cal_prompts]

        def _pack(recs: List[Dict[str, Any]], k_steps: int):
            z = torch.tensor([r["z_coarse"][:k_steps] for r in recs], dtype=torch.float32)
            ent = torch.tensor([r["level_entropy"] for r in recs], dtype=torch.float32)
            y_pass = torch.tensor([1.0 if r["tests_passed"] else 0.0 for r in recs], dtype=torch.float32)
            y_ast = torch.tensor([1.0 if r["ast_valid"] else 0.0 for r in recs], dtype=torch.float32)
            y_exp = torch.tensor([expert_to_id.get(r["expert"], 0) for r in recs], dtype=torch.long)
            return z, ent, y_pass, y_ast, y_exp

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Compare k=4 (l2 early-exit proxy) vs k=16 (l4 early-exit proxy)
        z4_tr, e_tr, p_tr, a_tr, x_tr = _pack(train_recs, 4)
        z4_ca, e_ca, p_ca, _, _ = _pack(cal_recs, 4)
        t_k4 = time.perf_counter()
        _, cal_k4 = train_and_calibrate_coarse_judge(
            z_train=z4_tr, ent_train=e_tr, pass_train=p_tr, ast_train=a_tr, expert_train=x_tr,
            z_cal=z4_ca, ent_cal=e_ca, pass_cal=p_ca,
            num_experts=len(expert_to_id), epochs=30, device=device, seed=42,
        )
        cal_k4["train_wall_s"] = round(time.perf_counter() - t_k4, 3)

        z16_tr, e_tr, p_tr, a_tr, x_tr = _pack(train_recs, 16)
        z16_ca, e_ca, p_ca, _, _ = _pack(cal_recs, 16)
        t_k16 = time.perf_counter()
        model_k16, cal_k16 = train_and_calibrate_coarse_judge(
            z_train=z16_tr, ent_train=e_tr, pass_train=p_tr, ast_train=a_tr, expert_train=x_tr,
            z_cal=z16_ca, ent_cal=e_ca, pass_cal=p_ca,
            num_experts=len(expert_to_id), epochs=30, device=device, seed=42,
        )
        cal_k16["train_wall_s"] = round(time.perf_counter() - t_k16, 3)

        ckpt_path = args.out_dir / "latent_coarse_judge_scale_k16.pt"
        save_calibrated_judge(model_k16, cal_k16, ckpt_path)

        pos_count = sum(1 for r in records if r["tests_passed"])
        neg_count = len(records) - pos_count
        pos_pct = round(100.0 * pos_count / max(1, len(records)), 2)
        neg_pct = round(100.0 * neg_count / max(1, len(records)), 2)

        stop_gate_1 = bool(len(records) >= 5000 and pos_pct >= 25.0 and neg_pct >= 25.0 and len(train_prompts & cal_prompts) == 0)
        stop_gate_2 = bool(cal_k16.get("stop_gate_2_passed"))

        summary = {
            "schema_version": 1,
            "benchmark": "track2_latent_coarse_judge_scaled_evaluation",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runner_sha256": _sha256_file(Path(__file__)),
            "registry_sha256": _sha256_file(registry_path),
            "harvest": {
                "run_id": run_id,
                "unique_task_count": len(tasks),
                "num_candidates_per_task": args.num_candidates,
                "temperature": args.temperature,
                "total_trajectories": len(records),
                "passing_trajectories": pos_count,
                "failing_trajectories": neg_count,
                "passing_pct": pos_pct,
                "failing_pct": neg_pct,
                "class_balance_ge_25pct_each": bool(pos_pct >= 25.0 and neg_pct >= 25.0),
                "train_prompt_count": len(train_prompts),
                "cal_prompt_count": len(cal_prompts),
                "prompt_overlap_count": len(train_prompts & cal_prompts),
                "harvest_wall_s": harvest_s,
                "shard_path": str(shard_path),
                "shard_sha256": _sha256_file(shard_path),
            },
            "stop_gate_1_passed": stop_gate_1,
            "stop_gate_2_passed": stop_gate_2,
            "live_learned_pruning_recommendation": "ENABLE_ONLY_AFTER_SHADOW_TEST" if (stop_gate_1 and stop_gate_2) else "KEEP_OFF",
            "calibration_k4_l2_proxy": cal_k4,
            "calibration_k16_l4_proxy": {
                "device": device,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": _sha256_file(ckpt_path),
                **cal_k16,
            },
        }
        out_json = args.out_dir / "track2_scale_evaluation_live.json"
        out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    raise SystemExit(main())
