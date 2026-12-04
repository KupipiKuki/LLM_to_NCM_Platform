r"""
Unattended Local Batch QLoRA Trainer (`v3.0.0` <= 2.50 GB Tier):
Trains all 14 domain LoRA specialists (`r=16`, 4-bit NF4 double-quantized backbone)
on `checkpoints/coder_15b_instruct/base` (`Qwen/Qwen2.5-Coder-1.5B-Instruct`),
with automatic resume (`--skip-existing` on by default), offline HF enforcement,
and optional post-training local validation (`--run-validation`).

Usage examples (zero agent credits):
    .\.venv\Scripts\python.exe training\train_all_v30_15b_25gb.py
    .\.venv\Scripts\python.exe training\train_all_v30_15b_25gb.py --run-validation ablation
    .\.venv\Scripts\python.exe training\train_all_v30_15b_25gb.py --experts core algo_competitive sql_analytics
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional


ROOT_DIR = Path(__file__).resolve().parents[1]


def build_v30_specs(root_dir: Path = ROOT_DIR) -> List[Dict[str, Any]]:
    """Returns the verified 14-specialist QLoRA training schedule for NCM v3.0 (<= 2.50 GB)."""
    return [
        {
            "expert": "core",
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_core.jsonl"],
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
            "inputs": [
                root_dir / "data" / "train_v5" / "pool_a_algo_competitive.jsonl",
                root_dir / "data" / "train_v6" / "v26_algo_v26_polish.jsonl",
            ],
            "max_samples": 5000,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.15,
        },
        {
            "expert": "data",
            "inputs": [
                root_dir / "data" / "train_v5" / "pool_a_data_v24.jsonl",
                root_dir / "data" / "clean" / "data_list_conversions.jsonl",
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
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_scimath_v23.jsonl"],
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
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_grid.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 7e-5,
            "fim_ratio": 0.0,
        },
        {
            "expert": "godot_4_7",
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_godot_4_7.jsonl"],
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
            "inputs": [root_dir / "data" / "train_pool_b" / "pool_b_web_ui.jsonl"],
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
            "inputs": [
                root_dir / "data" / "train_pool_b" / "pool_b_web_js.jsonl",
                root_dir / "data" / "train_v6" / "v26_web_js_v26_polish.jsonl",
            ],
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
            "inputs": [root_dir / "data" / "train_pool_b" / "pool_b_java_core.jsonl"],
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
            "inputs": [root_dir / "data" / "train_pool_b" / "pool_b_matlab_sim.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "logic_reasoner",
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_logic_reasoner_v23.jsonl"],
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
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_math_pot.jsonl"],
            "max_samples": 3500,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "stem_mcq_cot",
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_stem_mcq_cot.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "sql_analytics",
            "inputs": [root_dir / "data" / "train_v5" / "pool_a_sql_analytics.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 16,
            "lr": 1.5e-4,
            "fim_ratio": 0.0,
        },
    ]


def _offline_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "torch_cache"))
    return env


def train_all_v30(
    base_model_dir: Path,
    adapters_root: Path,
    device: str = "cuda",
    lora_r: int = 16,
    quantization: str = "4bit",
    skip_existing: bool = True,
    selected_experts: Optional[List[str]] = None,
    run_validation: str = "none",
) -> Dict[str, Any]:
    specs = build_v30_specs(ROOT_DIR)
    if selected_experts:
        wanted = set(selected_experts)
        known = {sp["expert"] for sp in specs}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"Unknown expert(s): {unknown}. Available: {sorted(known)}")
        specs = [sp for sp in specs if sp["expert"] in wanted]

    env = _offline_env()
    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, sp in enumerate(specs, 1):
        exp = sp["expert"]
        out_dir = adapters_root / exp
        if skip_existing and (out_dir / "adapter_model.safetensors").exists():
            print(f"[{idx}/{len(specs)}][QLoRA '{exp}'] skipping existing -> {out_dir}", flush=True)
            results.append({"expert": exp, "skipped_existing": True, "saved": True, "out_dir": str(out_dir)})
            continue

        for inp in sp["inputs"]:
            if not Path(inp).exists():
                raise FileNotFoundError(f"Training input missing for '{exp}': {inp}")

        print(
            f"[{idx}/{len(specs)}][QLoRA '{exp}'] training r={lora_r} quant={quantization} -> {out_dir}",
            flush=True,
        )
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
            "--lora-r",
            str(lora_r),
            "--fim-ratio",
            str(sp["fim_ratio"]),
            "--quantization",
            quantization,
            "--device",
            device,
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT_DIR), env=env)
        elapsed_sec = round(time.perf_counter() - t_exp, 2)
        saved = (out_dir / "adapter_model.safetensors").exists()
        results.append(
            {
                "expert": exp,
                "elapsed_sec": elapsed_sec,
                "saved": saved,
                "lora_r": lora_r,
                "quantization": quantization,
                "out_dir": str(out_dir),
            }
        )
        gc.collect()

    summary: Dict[str, Any] = {
        "version": "3.0.0",
        "base_model": str(base_model_dir),
        "lora_r": lora_r,
        "quantization": quantization,
        "adapters_processed": len(results),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }

    report_path = ROOT_DIR / "benchmarks" / "results" / "v300_15b_training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    if run_validation != "none":
        val_cmd = [
            sys.executable,
            str(ROOT_DIR / "benchmarks" / "run_local_validation.py"),
            "--profile",
            run_validation,
            "--registry",
            str(ROOT_DIR / "config" / "registry_v30_15b_25gb.json"),
        ]
        print(f"[v3.0] Running local validation profile='{run_validation}'...", flush=True)
        subprocess.run(val_cmd, check=True, cwd=str(ROOT_DIR), env=env)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train all 14 v3.0.0 NCM QLoRA adapters on Qwen2.5-Coder-1.5B-Instruct (<= 2.50 GB)."
    )
    parser.add_argument("--base-model-dir", default="checkpoints/coder_15b_instruct/base")
    parser.add_argument("--adapters-root", default="checkpoints/coder_15b_instruct/adapters")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--quantization", choices=("4bit", "8bit", "none"), default="4bit")
    parser.add_argument("--experts", nargs="+", default=None, help="Optional subset of experts to train.")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument(
        "--run-validation",
        choices=("none", "fast", "ablation", "full"),
        default="none",
        help="Optionally run benchmarks/run_local_validation.py after training finishes.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_all_v30(
        base_model_dir=ROOT_DIR / args.base_model_dir,
        adapters_root=ROOT_DIR / args.adapters_root,
        device=args.device,
        lora_r=args.lora_r,
        quantization=args.quantization,
        skip_existing=not args.no_skip_existing,
        selected_experts=args.experts,
        run_validation=args.run_validation,
    )


if __name__ == "__main__":
    main()
