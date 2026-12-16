"""Track 2 Pilot: Non-Invasive Coarse Latent Telemetry Harvest, Zero-Drift Check, & LatentCoarseJudge Calibration.

Runs live against the pinned 27-expert `hf_lora` `NCMInferenceEngine` (`registry_v32_15b_27experts.json`):
  1. Verifies 0% numerical/output drift between `capture_coarse_latents=False` and `True` at `temperature=0.0`.
  2. Harvests real 16-step coarse token-entropy/logprob/margin trajectories across 75 frozen tasks
     (`default25 + fresh25 + holdout_v5`) at `num_candidates=4`, `temperature=0.6`, labeled by `verifiers.py`.
  3. Enforces strict 0% `prompt_sha256` overlap between train (70%) and held-out calibration (30%) splits.
  4. Trains `LatentCoarseJudge` offline, calibrates recall-first `tau_prune` (`target_recall=0.98`),
     saves the `.pt` shard + calibrated checkpoint, and reports exact pilot metrics against Stop Gates 1 & 2.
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
)
from runtime.engine.inference import NCMInferenceEngine  # noqa: E402
from runtime.engine.latent_coarse_judge import (  # noqa: E402
    save_calibrated_judge,
    train_and_calibrate_coarse_judge,
)
from runtime.engine.loader import NCMModelRegistry  # noqa: E402
from runtime.engine.recovery_policy import assemble_authoritative_header, extract_source_contract  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 2 Live Coarse-Latent Pilot & Calibration.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--limit", type=int, default=75)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()
    os.chdir(str(args.ncm_hold))
    try:
        registry_path = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
        reg = NCMModelRegistry(str(registry_path))
        reg.load_all()
        engine = NCMInferenceEngine(reg)
        expert_to_id = {name: idx for idx, name in enumerate(sorted(reg.experts.keys()))}

        cases = (MULTI_TURN_25_CASES + MULTI_TURN_FRESH_25_CASES + MULTI_TURN_HOLDOUT_V5_25_CASES)[: args.limit]

        # 1. Zero-drift verification (capture_coarse_latents=False vs True at temperature=0.0)
        drift_checks: List[bool] = []
        for c in cases[:3]:
            spec = c["expected_specialist"]
            hdr = assemble_authoritative_header(
                c["signature"],
                source_contract=extract_source_contract(c["instruction"]),
                specialist=spec,
                deterministic_regex_import=True,
            )
            cond = engine.pack_header_condition(spec, hdr, num_candidates=1)
            r_off = engine.generate_candidates(spec, cond, unit_tests=c["public_tests"], temperature=0.0, capture_coarse_latents=False)
            r_on = engine.generate_candidates(spec, cond, unit_tests=c["public_tests"], temperature=0.0, capture_coarse_latents=True, run_id="drift_check")
            drift_checks.append(r_off.code == r_on.code and r_off.ast_valid == r_on.ast_valid and r_off.tests_passed == r_on.tests_passed)
        engine.drain_coarse_latent_telemetry()
        zero_drift_verified = all(drift_checks)
        print(f"ZERO_DRIFT_VERIFIED: {zero_drift_verified} ({sum(drift_checks)}/{len(drift_checks)})", flush=True)

        # 2. Live telemetry harvesting
        t0 = time.perf_counter()
        run_id = f"track2_pilot_{int(time.time())}"
        for c in cases:
            spec = c["expected_specialist"]
            hdr = assemble_authoritative_header(
                c["signature"],
                source_contract=extract_source_contract(c["instruction"]),
                specialist=spec,
                deterministic_regex_import=True,
            )
            cond = engine.pack_header_condition(spec, hdr, num_candidates=args.num_candidates)
            # Use combined public+hidden offline labels ONLY for offline telemetry labeling (never in serving)
            eval_tests = list(c["public_tests"]) + list(c["hidden_tests"])
            engine.generate_candidates(
                spec,
                cond,
                unit_tests=eval_tests,
                temperature=args.temperature,
                enable_branching=False,
                capture_coarse_latents=True,
                run_id=run_id,
            )
        records = engine.drain_coarse_latent_telemetry()
        harvest_s = round(time.perf_counter() - t0, 3)

        shard_path = args.out_dir / "track2_pilot_coarse_latents_shard.pt"
        torch.save({"run_id": run_id, "records": records}, str(shard_path))

        # 3. Strict 0% prompt_sha256 overlap train/cal split
        unique_prompts = sorted(set(r["prompt_sha256"] for r in records))
        split_idx = max(1, int(len(unique_prompts) * 0.70))
        train_prompts = set(unique_prompts[:split_idx])
        cal_prompts = set(unique_prompts[split_idx:])
        assert len(train_prompts & cal_prompts) == 0

        train_recs = [r for r in records if r["prompt_sha256"] in train_prompts]
        cal_recs = [r for r in records if r["prompt_sha256"] in cal_prompts]

        def _pack(recs: List[Dict[str, Any]]):
            z = torch.tensor([r["z_coarse"] for r in recs], dtype=torch.float32)
            ent = torch.tensor([r["level_entropy"] for r in recs], dtype=torch.float32)
            y_pass = torch.tensor([1.0 if r["tests_passed"] else 0.0 for r in recs], dtype=torch.float32)
            y_ast = torch.tensor([1.0 if r["ast_valid"] else 0.0 for r in recs], dtype=torch.float32)
            y_exp = torch.tensor([expert_to_id.get(r["expert"], 0) for r in recs], dtype=torch.long)
            return z, ent, y_pass, y_ast, y_exp

        z_tr, e_tr, p_tr, a_tr, x_tr = _pack(train_recs)
        z_ca, e_ca, p_ca, _, _ = _pack(cal_recs)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        t_tr0 = time.perf_counter()
        model, cal_report = train_and_calibrate_coarse_judge(
            z_train=z_tr,
            ent_train=e_tr,
            pass_train=p_tr,
            ast_train=a_tr,
            expert_train=x_tr,
            z_cal=z_ca,
            ent_cal=e_ca,
            pass_cal=p_ca,
            num_experts=len(expert_to_id),
            epochs=25,
            device=device,
        )
        train_s = round(time.perf_counter() - t_tr0, 3)

        ckpt_path = args.out_dir / "latent_coarse_judge_pilot.pt"
        save_calibrated_judge(model, cal_report, ckpt_path)

        pos_count = sum(1 for r in records if r["tests_passed"])
        neg_count = len(records) - pos_count
        pos_pct = round(100.0 * pos_count / max(1, len(records)), 2)
        neg_pct = round(100.0 * neg_count / max(1, len(records)), 2)

        summary = {
            "schema_version": 1,
            "benchmark": "track2_latent_coarse_judge_live_pilot",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runner_sha256": _sha256_file(Path(__file__)),
            "registry_sha256": _sha256_file(registry_path),
            "zero_drift_verified": zero_drift_verified,
            "harvest": {
                "run_id": run_id,
                "task_count": len(cases),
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
                "stop_gate_1_full_5000_reached": len(records) >= 5000,
            },
            "training_and_calibration": {
                "device": device,
                "train_wall_s": train_s,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": _sha256_file(ckpt_path),
                **cal_report,
            },
        }
        out_json = args.out_dir / "track2_latent_coarse_judge_pilot_live.json"
        out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    raise SystemExit(main())
