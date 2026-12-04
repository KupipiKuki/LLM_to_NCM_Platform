"""
20-vs-27 Adapter Serving Latency Profiler (`v3.2.1`):
Profiles `registry_v31_15b_20experts.json` vs `registry_v32_15b_27experts.json` locally on identical prompts,
measuring `set_adapter_ms`, generation `tokens_per_sec`, `verifier_ms`, total call latency, and active VRAM.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "torch_cache"))

import torch

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry


def _benchmark_registry(label: str, reg_path: Path) -> Dict[str, Any]:
    reg = NCMModelRegistry(registry_path=str(reg_path))
    reg.load_all(skip_missing_experts=False)
    engine = NCMInferenceEngine(reg)
    memory_gb = round(reg.get_memory_footprint_gb(), 4)

    # Warmup once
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

    for tag, exp_name, hdr, uts in prompts:
        exp = reg.get_expert(exp_name)
        t_sw0 = time.perf_counter()
        switched = engine._ensure_active_adapter(hf_model, exp.adapter_name)
        set_adapter_ms = round((time.perf_counter() - t_sw0) * 1000.0, 3)

        cond = engine.pack_header_condition(exp_name, hdr, num_candidates=1)
        prompt_ids = hf_tok(cond.prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        t_gen0 = time.perf_counter()
        res = engine.generate_candidates(
            expert_name=exp_name,
            cond_tokens=cond,
            unit_tests=uts,
            temperature=0.0,
            enable_branching=False,
        )
        total_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)
        out_toks = max(1, len(hf_tok(res.code, add_special_tokens=False)["input_ids"]) - int(prompt_ids.size(1)))
        tps = round(out_toks / max(1e-4, total_ms / 1000.0), 2)
        records.append(
            {
                "tag": tag,
                "expert": exp_name,
                "adapter_switched": switched,
                "set_adapter_ms": set_adapter_ms,
                "total_ms": total_ms,
                "gen_tokens": out_toks,
                "tokens_per_sec": tps,
                "passed": bool(res.ast_valid and res.tests_passed),
            }
        )

    del engine
    del reg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    avg_ms = round(sum(r["total_ms"] for r in records) / len(records), 2)
    avg_tps = round(sum(r["tokens_per_sec"] for r in records) / len(records), 2)
    avg_sw_ms = round(sum(r["set_adapter_ms"] for r in records if r["adapter_switched"]) / max(1, sum(1 for r in records if r["adapter_switched"])), 3)
    return {
        "label": label,
        "registry": str(reg_path.relative_to(ROOT_DIR)),
        "memory_gb": memory_gb,
        "avg_total_ms": avg_ms,
        "avg_tokens_per_sec": avg_tps,
        "avg_switched_set_adapter_ms": avg_sw_ms,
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
