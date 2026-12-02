"""
Phase C.2 Batch LoRA Trainer (`v2.3.0`):
Trains all 12 domain specialists (`core`, `algo_competitive`, `logic_reasoner`, `math_pot`,
`data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`)
on the upgraded `checkpoints/coder_05b_instruct/base` (`Qwen/Qwen2.5-Coder-0.5B-Instruct`)
backbone with full `max_len=512`, mixed FIM conditioning where beneficial, and saves results to
`checkpoints/coder_05b_instruct/adapters/<expert>/`.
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


def train_all_v23(
    base_model_dir: Path,
    adapters_root: Path,
    device: str = "cuda",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    specs: List[Dict[str, Any]] = [
        {
            "expert": "core",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_core.jsonl"],
            "max_samples": 15000,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.15,
        },
        {
            "expert": "algo_competitive",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_algo_competitive.jsonl"],
            "max_samples": 4500,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.15,
        },
        {
            "expert": "logic_reasoner",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_logic_reasoner_v23.jsonl"],
            "max_samples": 6700,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.2e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "math_pot",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_math_pot.jsonl"],
            "max_samples": 3500,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "data",
            "inputs": [
                ROOT_DIR / "data" / "train_v5" / "pool_a_data.jsonl",
                ROOT_DIR / "data" / "clean" / "data_list_conversions.jsonl",
            ],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.10,
        },
        {
            "expert": "scimath",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_scimath_v23.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.10,
        },
        {
            "expert": "grid",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_grid.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "godot_4_7",
            "inputs": [ROOT_DIR / "data" / "train_v5" / "pool_a_godot_4_7.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "web_ui",
            "inputs": [ROOT_DIR / "data" / "train_pool_b" / "pool_b_web_ui.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "web_js",
            "inputs": [ROOT_DIR / "data" / "train_pool_b" / "pool_b_web_js.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.10,
        },
        {
            "expert": "java_core",
            "inputs": [ROOT_DIR / "data" / "train_pool_b" / "pool_b_java_core.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.10,
        },
        {
            "expert": "matlab_sim",
            "inputs": [ROOT_DIR / "data" / "train_pool_b" / "pool_b_matlab_sim.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
    ]

    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for sp in specs:
        exp = sp["expert"]
        out_dir = adapters_root / exp
        if skip_existing and (out_dir / "adapter_model.safetensors").exists():
            print(f"[LoRA '{exp}'] skipping existing adapter -> {out_dir}", flush=True)
            results.append({"expert": exp, "skipped_existing": True, "saved": True})
            continue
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
            str(sp["max_len"]),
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
        subprocess.run(cmd, check=True)
        elapsed_sec = round(time.perf_counter() - t_exp, 2)
        saved = (out_dir / "adapter_model.safetensors").exists()
        results.append(
            {
                "expert": exp,
                "elapsed_sec": elapsed_sec,
                "saved": saved,
                "out_dir": str(out_dir),
            }
        )
        gc.collect()

    summary = {
        "version": "2.3.0",
        "base_model": str(base_model_dir),
        "adapters_trained": len(results),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    report_path = ROOT_DIR / "qaqc" / "reports" / "v23_training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all 12 v2.3.0 NCM LoRA adapters on 0.5B-Instruct.")
    parser.add_argument("--base-model-dir", default="checkpoints/coder_05b_instruct/base")
    parser.add_argument("--adapters-root", default="checkpoints/coder_05b_instruct/adapters")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()
    train_all_v23(
        ROOT_DIR / args.base_model_dir,
        ROOT_DIR / args.adapters_root,
        device=args.device,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == "__main__":
    main()
