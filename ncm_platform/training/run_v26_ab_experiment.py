r"""
Local Unattended `v2.6.0` Option A vs. Option B Training & A/B Benchmarking Orchestrator:

Executes completely on local GPU/CPU without burning Antigravity agent turns:
  1. Ensures `data/train_v6` + `benchmarks/eval_v26_new_specialists_60.jsonl` and passes Gate 1.
  2. Polishes shared `algo_competitive` & `web_js` LoRA adapters (targeting 95-100% on Expanded 100).
  3. Trains Option A (`r=16`, 3 adapters -> 17 total experts inside <= 1.50 GB VRAM).
  4. Trains Option B (`r=8`, 5 adapters + shared r=16 bugfix -> 20 total experts inside <= 1.50 GB VRAM).
  5. Invokes `benchmarks/run_local_validation.py --profile compare_ab` to benchmark Base (`v2.5.0`)
     vs. Option A vs. Option B side-by-side and write `benchmarks/results/v260_option_a_vs_b_comparison.{json,md}`.

Usage:
    .\.venv\Scripts\python.exe training\run_v26_ab_experiment.py
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import torch

from training.train_lora_specialist import train_lora_specialist


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_V6 = ROOT_DIR / "data" / "train_v6"
DATA_V5 = ROOT_DIR / "data" / "train_v5"
ADAPTERS_V25 = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "adapters"
ADAPTERS_SHARED = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "adapters_v26_shared"
ADAPTERS_OPT_A = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "adapters_v26_a"
ADAPTERS_OPT_B = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "adapters_v26_b"
BASE_MODEL = str(ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "base")


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_data_and_gate1(rebuild_data: bool = False) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    needed = [
        ROOT_DIR / "benchmarks" / "eval_v26_new_specialists_60.jsonl",
        DATA_V6 / "v26_bugfix_diff_patch.jsonl",
        DATA_V6 / "v26_shell_cli_ops.jsonl",
        DATA_V6 / "v26_devops_config_yaml.jsonl",
        DATA_V6 / "v26_api_schema_contracts.jsonl",
        DATA_V6 / "v26_security_sast_hardening.jsonl",
        DATA_V6 / "v26_structured_data_extract.jsonl",
        DATA_V6 / "v26_algo_v26_polish.jsonl",
        DATA_V6 / "v26_web_js_v26_polish.jsonl",
    ]
    if rebuild_data or not all(p.exists() for p in needed):
        print(">>> Building data/train_v6 and 60-task holdout...", flush=True)
        subprocess.run(
            [sys.executable, "data_pipeline/build_v26_option_ab_corpora.py"],
            cwd=str(ROOT_DIR),
            check=True,
        )
    print(">>> Running Gate 1 data hygiene audit on data/train_v6...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "qaqc.run_qaqc_gates",
            "--gate",
            "1",
            "--data-dir",
            "data/train_v6",
            "--pool-prefix",
            "v26_",
            "--seq-len",
            "512",
            "--tokenizer",
            "checkpoints/coder_05b_instruct/base/tokenizer.json",
        ],
        cwd=str(ROOT_DIR),
        check=True,
    )


def train_shared_and_option_ab(device: str = "cuda") -> Dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []

    # 1. Shared specialist polish (`algo_competitive`, `web_js`) preserving v2.5 weights via resume
    algo_inputs = [DATA_V6 / "v26_algo_v26_polish.jsonl"]
    if (DATA_V5 / "pool_a_algo_competitive.jsonl").exists():
        algo_inputs.append(DATA_V5 / "pool_a_algo_competitive.jsonl")
    results.append(
        {
            "group": "shared_polish_r16",
            **train_lora_specialist(
                expert_name="algo_competitive",
                jsonl_files=algo_inputs,
                output_dir=ADAPTERS_SHARED / "algo_competitive",
                base_model=BASE_MODEL,
                resume_adapter_dir=ADAPTERS_V25 / "algo_competitive",
                max_samples=1600,
                max_len=512,
                epochs=1,
                lr=8e-5,
                lora_r=16,
                device=device,
                legacy_replay=True,
            ),
        }
    )
    _clear_cuda()

    js_inputs = [DATA_V6 / "v26_web_js_v26_polish.jsonl"]
    if (DATA_V5 / "pool_a_web_js.jsonl").exists():
        js_inputs.append(DATA_V5 / "pool_a_web_js.jsonl")
    results.append(
        {
            "group": "shared_polish_r16",
            **train_lora_specialist(
                expert_name="web_js",
                jsonl_files=js_inputs,
                output_dir=ADAPTERS_SHARED / "web_js",
                base_model=BASE_MODEL,
                resume_adapter_dir=ADAPTERS_V25 / "web_js",
                max_samples=1200,
                max_len=512,
                epochs=1,
                lr=8e-5,
                lora_r=16,
                device=device,
                legacy_replay=True,
            ),
        }
    )
    _clear_cuda()

    # 2. Option A (`r=16`, 3 new specialists; bugfix_diff_patch is shared with Option B)
    option_a_specs = [
        ("bugfix_diff_patch", "v26_bugfix_diff_patch.jsonl"),
        ("shell_cli_ops", "v26_shell_cli_ops.jsonl"),
        ("devops_config_yaml", "v26_devops_config_yaml.jsonl"),
    ]
    for exp_name, fname in option_a_specs:
        results.append(
            {
                "group": "option_a_r16",
                "lora_r": 16,
                **train_lora_specialist(
                    expert_name=exp_name,
                    jsonl_files=[DATA_V6 / fname],
                    output_dir=ADAPTERS_OPT_A / exp_name,
                    base_model=BASE_MODEL,
                    max_samples=1200,
                    max_len=512,
                    epochs=2,
                    lr=1.5e-4,
                    lora_r=16,
                    device=device,
                    legacy_replay=True,
                ),
            }
        )
        _clear_cuda()

    # 3. Option B (`r=8`, 5 new specialists alongside r=16 bugfix_diff_patch)
    option_b_specs = [
        ("shell_cli_ops", "v26_shell_cli_ops.jsonl"),
        ("devops_config_yaml", "v26_devops_config_yaml.jsonl"),
        ("api_schema_contracts", "v26_api_schema_contracts.jsonl"),
        ("security_sast_hardening", "v26_security_sast_hardening.jsonl"),
        ("structured_data_extract", "v26_structured_data_extract.jsonl"),
    ]
    for exp_name, fname in option_b_specs:
        results.append(
            {
                "group": "option_b_r8",
                "lora_r": 8,
                **train_lora_specialist(
                    expert_name=exp_name,
                    jsonl_files=[DATA_V6 / fname],
                    output_dir=ADAPTERS_OPT_B / exp_name,
                    base_model=BASE_MODEL,
                    max_samples=1200,
                    max_len=512,
                    epochs=2,
                    lr=2e-4,
                    lora_r=8,
                    device=device,
                    legacy_replay=True,
                ),
            }
        )
        _clear_cuda()

    summary = {"total_train_s": round(time.perf_counter() - t0, 2), "adapters": results}
    out = ROOT_DIR / "benchmarks" / "results" / "v260_ab_training_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f">>> Saved A/B training summary -> {out} ({summary['total_train_s']}s)", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unattended local Option A vs Option B trainer & A/B benchmark runner.")
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    ensure_data_and_gate1(rebuild_data=args.rebuild_data)
    if not args.skip_train:
        train_shared_and_option_ab(device=args.device)
    if not args.skip_bench:
        cmd = [
            sys.executable,
            "benchmarks/run_local_validation.py",
            "--profile",
            "compare_ab",
            "--port",
            str(args.port),
        ]
        if args.skip_pytest:
            cmd.append("--skip-pytest")
        subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)


if __name__ == "__main__":
    main()
