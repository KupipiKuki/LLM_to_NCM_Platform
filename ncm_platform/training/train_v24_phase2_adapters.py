"""
Phase 2 Targeted Existing-Specialist Retraining (`v2.4.0`):
Retrains 5 existing specialists using subprocess-isolated CUDA runs (`batch_size=2`, gradient checkpointing):
  - `data` (`pool_a_data_v24.jsonl`, epochs=2, fim_ratio=0.15)
  - `grid` (`pool_a_grid.jsonl`, epochs=3, fim_ratio=0.20)
  - `scimath` (`pool_a_scimath_v23.jsonl`, epochs=2, fim_ratio=0.20)
  - `logic_reasoner` (`pool_a_logic_reasoner_v24.jsonl`, epochs=1, lr=1.2e-4)
  - `core` (resume-polish on 6,000 unseen `pool_a_core_v24_rft.jsonl` rows, epochs=1, lr=6e-5, fim_ratio=0.15)
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List


ROOT_DIR = Path(__file__).resolve().parents[1]


def run_phase2_retraining(base_model_dir: Path, adapters_root: Path, device: str = "cuda") -> Dict[str, Any]:
    specs: List[Dict[str, Any]] = [
        {
            "expert": "data",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_data_v24.jsonl"],
            "max_samples": 0,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.15,
            "resume": False,
        },
        {
            "expert": "grid",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_grid.jsonl"],
            "max_samples": 0,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 4,
            "lr": 1.5e-4,
            "fim_ratio": 0.20,
            "resume": False,
        },
        {
            "expert": "scimath",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_scimath_v23.jsonl"],
            "max_samples": 0,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.20,
            "resume": False,
        },
        {
            "expert": "logic_reasoner",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_logic_reasoner_v24.jsonl"],
            "max_samples": 0,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.2e-4,
            "fim_ratio": 0.0,
            "resume": False,
        },
        {
            "expert": "core",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_core_v24_rft.jsonl"],
            "max_samples": 6000,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 6.0e-5,
            "fim_ratio": 0.15,
            "resume": True,
        },
    ]

    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for sp in specs:
        exp = sp["expert"]
        out_dir = adapters_root / exp
        t_exp = time.perf_counter()
        cmd = [
            sys.executable,
            "-m",
            "training.train_lora_specialist",
            "--expert",
            exp,
            "--inputs",
            *[str(p) for p in sp["inputs"]],
            "--out-dir",
            str(out_dir),
            "--base-model",
            str(base_model_dir),
            "--max-samples",
            str(sp["max_samples"]),
            "--max-len",
            "512",
            "--epochs",
            str(sp["epochs"]),
            "--batch-size",
            str(sp["batch_size"]),
            "--grad-accum",
            str(sp["grad_accum"]),
            "--lr",
            str(sp["lr"]),
            "--fim-ratio",
            str(sp["fim_ratio"]),
            "--device",
            device,
        ]
        if sp["resume"] and (out_dir / "adapter_config.json").exists():
            cmd.extend(["--resume-adapter-dir", str(out_dir)])
        subprocess.run(cmd, check=True)
        results.append(
            {
                "expert": exp,
                "resumed": bool(sp["resume"]),
                "elapsed_sec": round(time.perf_counter() - t_exp, 2),
                "saved": (out_dir / "adapter_model.safetensors").exists(),
                "out_dir": str(out_dir),
            }
        )
        gc.collect()

    summary = {
        "phase": "v2.4.0_phase2_targeted_retraining",
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    report_path = ROOT_DIR / "qaqc" / "reports" / "v24_phase2_training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 targeted LoRA retraining for 5 specialists.")
    parser.add_argument("--base-model-dir", default="checkpoints/coder_05b_instruct/base")
    parser.add_argument("--adapters-root", default="checkpoints/coder_05b_instruct/adapters")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_phase2_retraining(ROOT_DIR / args.base_model_dir, ROOT_DIR / args.adapters_root, device=args.device)


if __name__ == "__main__":
    main()
