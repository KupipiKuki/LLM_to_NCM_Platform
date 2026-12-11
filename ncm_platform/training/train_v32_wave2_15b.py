r"""
Unattended Local Wave-2 QLoRA Batch Trainer (`v3.2.0` <= 2.50 GB Tier):
Trains the 7 Wave-2 specialists (`typescript_strict`, `unit_test_synth`,
`fastapi_backend`, `regex_parsing`, `git_workflow_ops`, `task_planner_router`,
`code_review_critique`) on `checkpoints/coder_15b_instruct/base` (4-bit NF4).

Usage examples (zero agent credits):
    .\.venv\Scripts\python.exe training\train_v32_wave2_15b.py
    .\.venv\Scripts\python.exe training\train_v32_wave2_15b.py --run-compare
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


def build_v32_wave2_specs(root_dir: Path = ROOT_DIR) -> List[Dict[str, Any]]:
    """Returns the verified 7-specialist Wave-2 QLoRA training schedule for NCM v3.2.0."""
    return [
        {
            "expert": "typescript_strict",
            "inputs": [root_dir / "data" / "train_v7" / "v32_typescript_strict.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "unit_test_synth",
            "inputs": [root_dir / "data" / "train_v7" / "v32_unit_test_synth.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "fastapi_backend",
            "inputs": [root_dir / "data" / "train_v7" / "v32_fastapi_backend.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "regex_parsing",
            "inputs": [root_dir / "data" / "train_v7" / "v32_regex_parsing.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "git_workflow_ops",
            "inputs": [root_dir / "data" / "train_v7" / "v32_git_workflow_ops.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "task_planner_router",
            "inputs": [root_dir / "data" / "train_v7" / "v32_task_planner_router.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 3,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
        {
            "expert": "code_review_critique",
            "inputs": [root_dir / "data" / "train_v7" / "v32_code_review_critique.jsonl"],
            "max_samples": 0,
            "max_len": 512,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 8,
            "lr": 1.0e-4,
            "fim_ratio": 0.0,
        },
    ]


def _offline_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "torch_cache"))
    return env


def train_v32_wave2(
    base_model_dir: Path,
    adapters_root: Path,
    device: str = "cuda",
    lora_r: int = 16,
    quantization: str = "4bit",
    skip_existing: bool = True,
    selected_experts: Optional[List[str]] = None,
    run_compare: bool = False,
    run_wave2_fast: bool = False,
) -> Dict[str, Any]:
    specs = build_v32_wave2_specs(ROOT_DIR)
    if selected_experts:
        wanted = set(selected_experts)
        known = {sp["expert"] for sp in specs}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"Unknown Wave-2 expert(s): {unknown}. Available: {sorted(known)}")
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
        "version": "3.2.0",
        "base_model": str(base_model_dir),
        "lora_r": lora_r,
        "quantization": quantization,
        "adapters_processed": len(results),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }

    report_path = ROOT_DIR / "benchmarks" / "results" / "v320_wave2_training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    if run_compare:
        cmp_cmd = [
            sys.executable,
            str(ROOT_DIR / "benchmarks" / "run_local_validation.py"),
            "--profile",
            "compare_v32",
            "--skip-pytest",
        ]
        print("[v3.2.0] Running local validation profile='compare_v32'...", flush=True)
        subprocess.run(cmp_cmd, check=True, cwd=str(ROOT_DIR), env=env)
    elif run_wave2_fast:
        fast_cmd = [
            sys.executable,
            str(ROOT_DIR / "benchmarks" / "run_local_validation.py"),
            "--profile",
            "wave2_fast",
            "--skip-pytest",
        ]
        print("[v3.2.1] Running fast local validation profile='wave2_fast'...", flush=True)
        subprocess.run(fast_cmd, check=True, cwd=str(ROOT_DIR), env=env)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train all 7 v3.2.0 Wave-2 NCM QLoRA adapters on Qwen2.5-Coder-1.5B-Instruct (<= 2.50 GB)."
    )
    parser.add_argument("--base-model-dir", default="checkpoints/coder_15b_instruct/base")
    parser.add_argument("--adapters-root", default="checkpoints/coder_15b_instruct/adapters")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--quantization", choices=("4bit", "8bit", "none"), default="4bit")
    parser.add_argument("--experts", nargs="+", default=None, help="Optional subset of Wave-2 experts to train.")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument(
        "--run-compare",
        action="store_true",
        help="Run benchmarks/run_local_validation.py --profile compare_v32 --skip-pytest after training finishes.",
    )
    parser.add_argument(
        "--run-wave2-fast",
        action="store_true",
        help="Run benchmarks/run_local_validation.py --profile wave2_fast --skip-pytest after training finishes.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_v32_wave2(
        base_model_dir=ROOT_DIR / args.base_model_dir,
        adapters_root=ROOT_DIR / args.adapters_root,
        device=args.device,
        lora_r=args.lora_r,
        quantization=args.quantization,
        skip_existing=not args.no_skip_existing,
        selected_experts=args.experts,
        run_compare=args.run_compare,
        run_wave2_fast=args.run_wave2_fast,
    )


if __name__ == "__main__":
    main()
