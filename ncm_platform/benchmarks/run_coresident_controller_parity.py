"""Measure co-resident device VRAM and controller-to-specialist parity on the target GPU.

Launches the production NCM controller (`Qwen3.5-4B-Q4_K_M.gguf` via `llama-server` at
8K context, q8_0 KV cache, matching `config/serving_profile_m1_qwen35_4b.json`), loads a
candidate specialist pool with both `regex_parsing` and `data` adapters on the same GPU,
and measures:
1. Baseline idle device VRAM (`nvidia-smi`).
2. Controller-only device VRAM after health check.
3. Co-resident device VRAM (controller + loaded specialist pool) and peak device VRAM
   during live controller-routed specialist inference.
4. End-to-end controller-to-specialist routing + verified execution parity for both roles.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from benchmarks.run_backbone_pilot_eval import (
    build_scratch_registry,
    dir_sha256,
    get_git_identity,
    get_host_rss_mb,
    get_nvidia_smi_used_mb,
)
from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry


def wait_for_health(base_url: str, timeout_s: float = 90.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def ask_controller_route(base_url: str, prompt_text: str) -> Dict[str, Any]:
    body = {
        "model": "Qwen3.5-4B",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the NCM specialist router. Choose exactly one expert from "
                    "['regex_parsing', 'data'] for the user's Python task and reply ONLY with "
                    'JSON: {"expert": "<name>", "reason": "<short>"}.'
                ),
            },
            {"role": "user", "content": prompt_text},
        ],
        "temperature": 0.0,
        "max_tokens": 1536,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read().decode("utf-8"))
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    content = resp["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return {"expert": parsed.get("expert"), "raw": parsed, "controller_latency_ms": lat_ms}


def main() -> int:
    parser = argparse.ArgumentParser(description="Co-resident VRAM and controller-to-specialist parity check.")
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--controller-gguf", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--model-repo", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quantization", default="4bit")
    parser.add_argument("--fix-mistral-regex", action="store_true")
    parser.add_argument("--regex-adapter", type=Path, default=None)
    parser.add_argument("--data-adapter", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    idle_vram_mb = get_nvidia_smi_used_mb()
    base_url = f"http://127.0.0.1:{args.port}"
    srv_cmd = [
        str(args.llama_server),
        "serve",
        "-m", str(args.controller_gguf),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", "8192",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-ngl", "99",
        "--reasoning-budget", "1024",
        "--jinja",
    ]
    srv = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if not wait_for_health(base_url, timeout_s=90.0):
            raise RuntimeError("llama-server controller failed to become healthy within 90s")
        controller_only_vram_mb = get_nvidia_smi_used_mb()

        torch.cuda.reset_peak_memory_stats()
        reg_payload = build_scratch_registry(
            base_model=args.base_model,
            revision=args.revision,
            quantization=args.quantization,
            fix_mistral_regex=args.fix_mistral_regex,
            regex_adapter=args.regex_adapter,
            data_adapter=args.data_adapter,
        )
        with tempfile.TemporaryDirectory(prefix="ncm-coresident-") as tmpdir:
            reg_path = Path(tmpdir) / "scratch_registry.json"
            reg_path.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")
            registry = NCMModelRegistry(str(reg_path), device="cuda")
            registry.load_all()
            engine = NCMInferenceEngine(registry)

            coresident_loaded_vram_mb = get_nvidia_smi_used_mb()
            peak_device_vram_mb = coresident_loaded_vram_mb or 0.0

            tasks = [
                {
                    "expected_expert": "regex_parsing",
                    "header": "import re\n# Regex: Extract all @mentions without the '@' sign.\ndef extract_mentions(text: str) -> list[str]:",
                    "unit_tests": ["assert extract_mentions('hi @alice and @bob_2!') == ['alice', 'bob_2']"],
                },
                {
                    "expected_expert": "data",
                    "header": "def top_n_by_column(rows: list[dict], col: str, n: int) -> list[dict]:\n    \"\"\"Return the top n rows sorted descending by col.\"\"\"",
                    "unit_tests": ["res = top_n_by_column([{'id': 1, 's': 10}, {'id': 2, 's': 30}, {'id': 3, 's': 20}], 's', 2); assert [r['id'] for r in res] == [2, 3]"],
                },
            ]

            parity_rows: List[Dict[str, Any]] = []
            for t in tasks:
                route = ask_controller_route(base_url, t["header"])
                v1 = get_nvidia_smi_used_mb() or 0.0
                peak_device_vram_mb = max(peak_device_vram_mb, v1)
                routed_expert = route["expert"]
                cond = engine.pack_header_condition(routed_expert, t["header"], num_candidates=4)
                t0 = time.perf_counter()
                resp = engine.generate_candidates(
                    routed_expert, cond, unit_tests=t["unit_tests"], enable_branching=False
                )
                spec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                v2 = get_nvidia_smi_used_mb() or 0.0
                peak_device_vram_mb = max(peak_device_vram_mb, v2)
                parity_rows.append({
                    "expected_expert": t["expected_expert"],
                    "routed_expert": routed_expert,
                    "route_correct": routed_expert == t["expected_expert"],
                    "controller_latency_ms": route["controller_latency_ms"],
                    "specialist_latency_ms": spec_ms,
                    "executed_expert": resp.executed_expert,
                    "ast_valid": bool(resp.ast_valid),
                    "tests_passed": bool(resp.tests_passed),
                    "error": resp.error,
                })

            peak_torch_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            peak_host_rss_mb = get_host_rss_mb()

        git_info = get_git_identity(_NCM_ROOT.parent)
        report = {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arm_name": args.arm_name,
            "git_commit": git_info["git_commit"],
            "git_dirty": git_info["git_dirty"],
            "model_repo": args.model_repo or args.base_model,
            "model_revision": args.revision,
            "fix_mistral_regex": bool(args.fix_mistral_regex),
            "regex_adapter_sha256": dir_sha256(args.regex_adapter),
            "data_adapter_sha256": dir_sha256(args.data_adapter),
            "controller_gguf": str(args.controller_gguf),
            "controller_ctx_size": 8192,
            "vram_device_mb": {
                "idle": idle_vram_mb,
                "controller_only": controller_only_vram_mb,
                "coresident_loaded": coresident_loaded_vram_mb,
                "coresident_peak": peak_device_vram_mb,
                "specialist_torch_peak_alloc": peak_torch_alloc_mb,
                "within_14_5_gib_gate": bool(peak_device_vram_mb < 14848.0),
            },
            "peak_host_rss_mb": peak_host_rss_mb,
            "controller_parity": {
                "all_routes_correct": all(r["route_correct"] for r in parity_rows),
                "all_verified_passed": all(r["ast_valid"] and r["tests_passed"] for r in parity_rows),
                "rows": parity_rows,
            },
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    raise SystemExit(main())
