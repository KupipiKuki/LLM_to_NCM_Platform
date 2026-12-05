"""
20-vs-27 Adapter Serving Latency Profiler (`v3.2.1`):
Profiles `registry_v31_15b_20experts.json` vs `registry_v32_15b_27experts.json` locally on identical prompts,
measuring cold/warm `set_adapter_ms`, generation-only exact token throughput (`gen_only_ms`, `gen_tokens_exact`),
verifier latency (`verifier_ms`), end-to-end call latency, and provenance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "torch_cache"))

import peft
import torch

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry
from runtime.engine.verifiers import run_domain_verifier


def _collect_provenance(reg_path: Path) -> Dict[str, Any]:
    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT_DIR.parent), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    return {
        "git_commit": git_commit,
        "registry_sha256": hashlib.sha256(reg_path.read_bytes()).hexdigest()[:16],
        "torch_version": torch.__version__,
        "peft_version": peft.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _benchmark_registry(label: str, reg_path: Path) -> Dict[str, Any]:
    reg = NCMModelRegistry(registry_path=str(reg_path))
    reg.load_all(skip_missing_experts=False)
    engine = NCMInferenceEngine(reg)
    memory_gib = round(reg.get_memory_footprint_gb(), 4)

    # Warmup once on core
    warm_cond = engine.pack_header_condition("core", "def _warm(x: int) -> int:\n    \"\"\"Return x.\"\"\"", num_candidates=1)
    engine.generate_candidates("core", warm_cond, temperature=0.0, enable_branching=False)

    prompts = [
        ("same_1", "core", "def sum_sq(n: int) -> int:\n    \"\"\"Return sum of squares 1..n.\"\"\"", ["assert sum_sq(3) == 14"]),
        ("same_2", "core", "def clamp_hi(x: int, hi: int) -> int:\n    \"\"\"Clamp x at most hi.\"\"\"", ["assert clamp_hi(9, 5) == 5"]),
        ("same_3", "core", "def is_even(n: int) -> bool:\n    \"\"\"Return True if n is even.\"\"\"", ["assert is_even(4) is True"]),
        ("switch_sci", "scimath", "import numpy as np\n# SciMath: Compute L2 norm of vector v\ndef l2_norm(v):", ["assert abs(l2_norm([3, 4]) - 5.0) < 1e-6"]),
        ("switch_sql", "sql_analytics", "-- SQL: Count rows in items\nSELECT", []),
        ("switch_bug", "bugfix_diff_patch", "# Bugfix: return 0 on empty xs\ndef safe_head(xs):\n    return xs[0] if xs else 0", ["assert safe_head([]) == 0"]),
        ("switch_js", "web_js", "/** JavaScript: reverse string */\nfunction revStr(s) {", ["assert.strictEqual(revStr('abc'), 'cba');"]),
    ]

    records: List[Dict[str, Any]] = []
    pool = next(iter(reg.pools.values()))
    hf_model = pool.hf_model
    hf_tok = pool.hf_tokenizer
    eos_ids = engine._get_eos_token_ids(hf_tok)

    for tag, exp_name, hdr, uts in prompts:
        exp = reg.get_expert(exp_name)
        cond = engine.pack_header_condition(exp_name, hdr, num_candidates=1)
        inputs = hf_tok(cond.prompt_text, return_tensors="pt", add_special_tokens=False).to(reg.device)
        prompt_len = int(inputs["input_ids"].size(1))
        stopping = engine._make_boundary_stopper(exp.verifier_type, cond.prefix_text, prompt_len, hf_tok)

        with pool.lock:
            t_sw0 = time.perf_counter()
            switched = engine._ensure_active_adapter(hf_model, exp.adapter_name)
            set_adapter_ms = round((time.perf_counter() - t_sw0) * 1000.0, 3)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_gen0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = hf_model.generate(
                    **inputs,
                    max_new_tokens=160,
                    pad_token_id=hf_tok.pad_token_id,
                    eos_token_id=eos_ids,
                    do_sample=False,
                    use_cache=True,
                    stopping_criteria=stopping,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gen_only_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        gen_tokens_exact = max(0, int(out_ids.size(1)) - prompt_len)
        comp_text = hf_tok.decode(out_ids[0][prompt_len:], skip_special_tokens=True)
        trimmed_code = engine._trim_hf_completion(exp.verifier_type, cond.prefix_text, comp_text)

        t_ver0 = time.perf_counter()
        ver = run_domain_verifier(exp.verifier_type, trimmed_code, unit_tests=uts)
        verifier_ms = round((time.perf_counter() - t_ver0) * 1000.0, 2)
        total_ms = round(set_adapter_ms + gen_only_ms + verifier_ms, 2)
        gen_only_tps = round(gen_tokens_exact / max(1e-4, gen_only_ms / 1000.0), 2)

        records.append(
            {
                "tag": tag,
                "expert": exp_name,
                "adapter_switched": switched,
                "set_adapter_ms": set_adapter_ms,
                "gen_only_ms": gen_only_ms,
                "gen_tokens_exact": gen_tokens_exact,
                "gen_only_tokens_per_sec": gen_only_tps,
                "verifier_ms": verifier_ms,
                "total_ms": total_ms,
                "passed": bool(ver.ast_valid and ver.tests_passed),
            }
        )

    del engine
    del reg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    switched_ms = [r["set_adapter_ms"] for r in records if r["adapter_switched"]]
    cold_switch_ms = switched_ms[0] if switched_ms else 0.0
    warm_switches = switched_ms[1:] if len(switched_ms) > 1 else switched_ms
    warm_switch_median_ms = round(statistics.median(warm_switches), 3) if warm_switches else 0.0

    return {
        "label": label,
        "registry": str(reg_path.relative_to(ROOT_DIR)),
        "provenance": _collect_provenance(reg_path),
        "memory_gb": memory_gib,
        "memory_gib": memory_gib,
        "cold_switch_ms": cold_switch_ms,
        "warm_switch_median_ms": warm_switch_median_ms,
        "avg_total_ms": round(sum(r["total_ms"] for r in records) / len(records), 2),
        "avg_gen_only_tokens_per_sec": round(sum(r["gen_only_tokens_per_sec"] for r in records) / len(records), 2),
        "samples": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile 20-vs-27 PEFT adapter serving latency.")
    parser.add_argument("--out", default="benchmarks/results/v321_adapter_latency_profile.json")
    args = parser.parse_args()

    out_report = {
        "report": "v321_adapter_latency_profile",
        "variants": [
            _benchmark_registry("v310_20_experts", ROOT_DIR / "config" / "registry_v31_15b_20experts.json"),
            _benchmark_registry("v320_27_experts", ROOT_DIR / "config" / "registry_v32_15b_27experts.json"),
        ],
    }
    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(json.dumps(out_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
