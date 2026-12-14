"""Sol v3/v4 Closure Runner A: Tokenizer-Calibrated Matched Context Slope (4K/8K/16K/32K) + Fresh 25-Prompt Recovery Retest.

Committed in Git (`ncm_platform/benchmarks/`) for full provenance binding.
Evaluates both `Falcon-H1R-7B` and `gemma-3-12b-it` co-resident with 27-Expert NCM under:
  1. Model-tokenizer-calibrated prompts via live `/tokenize` at 4096, 8192, 16384, and 32768 tokens
     (with chat-template + 256-token output headroom inside `--ctx-size 40960`), recording accepted
     `usage.prompt_tokens` and in-flight VRAM (`InFlightTelemetryPoller`).
  2. Fresh unseen 25-prompt + 10-turn `AssertionError` recovery suite (`MULTI_TURN_FRESH_25_CASES`)
     under the identical `authoritative_specialist_immutable_signature` dispatch contract.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evalplus_isolated_grader import compute_file_sha256  # noqa: E402
from benchmarks.run_step2_multiturn_recovery import (  # noqa: E402
    MULTI_TURN_FRESH_25_CASES,
    MULTI_TURN_HOLDOUT_V5_25_CASES,
    run_step2_multiturn_benchmark,
)
from benchmarks.telemetry_poller import InFlightTelemetryPoller, sample_gpu_vram, sample_host_ram  # noqa: E402


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _kill_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _wait_http(url: str, timeout_s: float = 180.0) -> dict:
    opener = _no_proxy_opener()
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            with opener.open(url, timeout=5.0) as resp:  # noqa: S310
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def _live_tokenize_count(base_url: str, text: str) -> int:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text, "add_special": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _no_proxy_opener().open(req, timeout=30.0) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    toks = body.get("tokens")
    return len(toks) if isinstance(toks, list) else int(toks or 0)


def build_calibrated_prompt(base_url: str, target_tokens: int, headroom_tokens: int = 128) -> tuple[str, int]:
    """Binary-search repeat count using the live model tokenizer so rendered prompt hits target_tokens."""
    header = f"Context probe target={target_tokens}. Read the code blocks below and respond ONLY with valid JSON.\n"
    footer = '\nRespond ONLY with JSON: {"role":"ncm-delivery","specialist":"core","tool":"ncm_generate_function","arguments":{"guidance":"ok"}}'
    unit = "def helper_ctx_block(x: int) -> int:\n    return x + 1\n"
    effective_target = max(256, target_tokens - headroom_tokens)

    lo, hi = 1, 8000
    best_prompt = header + unit + footer
    best_toks = _live_tokenize_count(base_url, best_prompt)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = header + (unit * mid) + footer
        n_toks = _live_tokenize_count(base_url, cand)
        if n_toks <= effective_target:
            best_prompt = cand
            best_toks = n_toks
            lo = mid + 1
        else:
            hi = mid - 1
    return best_prompt, best_toks


def measure_calibrated_context_slope(
    base_url: str,
    model_id: str,
    buckets: tuple[int, ...] = (4096, 8192, 16384, 32768),
) -> Dict[str, Any]:
    """Run tokenizer-calibrated context probes and record exact accepted prompt_tokens + in-flight VRAM."""
    points: Dict[str, Any] = {}
    for target_k in buckets:
        prompt, est_tokens = build_calibrated_prompt(base_url, target_k, headroom_tokens=160)
        with InFlightTelemetryPoller(interval_s=0.25) as poller:
            t0 = time.perf_counter()
            ok = False
            accepted_prompt_tokens: Optional[int] = None
            err: Optional[str] = None
            try:
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/v1/chat/completions",
                    data=json.dumps({
                        "model": model_id,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 128,
                        "temperature": 0.0,
                        "stream": False,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _no_proxy_opener().open(req, timeout=240.0) as resp:  # noqa: S310
                    body = json.loads(resp.read().decode("utf-8"))
                usage = body.get("usage") or {}
                accepted_prompt_tokens = int(usage.get("prompt_tokens", 0))
                ok = accepted_prompt_tokens >= int(target_k * 0.90)
            except Exception as exc:
                err = f"{type(exc).__name__}:{exc}"[:180]
            dt = time.perf_counter() - t0
        ps = poller.summary()
        points[str(target_k)] = {
            "ok": ok,
            "error": err,
            "calibrated_est_tokens": est_tokens,
            "accepted_prompt_tokens": accepted_prompt_tokens,
            "latency_s": round(dt, 4),
            "in_flight_peak_vram_gib": ps.get("in_flight_peak_vram_gib"),
            "in_flight_peak_vram_pct": ps.get("in_flight_peak_vram_pct"),
            "in_flight_peak_host_ram_gib": ps.get("in_flight_peak_host_ram_gib"),
            "samples": ps.get("gpu_sample_count"),
        }

    v_first = points[str(buckets[0])]["in_flight_peak_vram_gib"]
    v_last = points[str(buckets[-1])]["in_flight_peak_vram_gib"]
    delta_first_to_last = round(v_last - v_first, 4) if (v_first is not None and v_last is not None) else None
    all_ok = all(p["ok"] and (p["in_flight_peak_vram_pct"] or 100.0) <= 85.0 for p in points.values())
    return {
        "buckets": list(buckets),
        "points": points,
        "delta_first_to_last_gib": delta_first_to_last,
        "delta_4k_to_32k_gib": (
            round(points["32768"]["in_flight_peak_vram_gib"] - points["4096"]["in_flight_peak_vram_gib"], 4)
            if ("4096" in points and "32768" in points and points["4096"]["in_flight_peak_vram_gib"] is not None and points["32768"]["in_flight_peak_vram_gib"] is not None)
            else None
        ),
        "all_buckets_accepted_and_le_85pct": all_ok,
        "slope_ok": bool(all_ok and delta_first_to_last is not None and delta_first_to_last <= 2.5),
    }


def _find_model_gguf(hf_hub: Path, repo_dir_name: str) -> Path:
    snap_dir = hf_hub / repo_dir_name / "snapshots"
    ggufs = [p for p in sorted(snap_dir.rglob("*.gguf")) if "mmproj" not in p.name.lower()]
    if not ggufs:
        raise FileNotFoundError(f"No non-mmproj GGUF found under {snap_dir}")
    return ggufs[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Sol v4/v5 Matched Context Slope + Independent Holdout Recovery Retest.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=("fresh25", "holdout_v5"), default="holdout_v5")
    parser.add_argument("--ctx-size", type=int, default=73728)
    parser.add_argument("--buckets", type=str, default="4096,8192,16384,32768,65536")
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    args = parser.parse_args()

    buckets = tuple(int(x.strip()) for x in args.buckets.split(",") if x.strip())
    case_set = MULTI_TURN_HOLDOUT_V5_25_CASES if args.suite == "holdout_v5" else MULTI_TURN_FRESH_25_CASES
    prefix = "v5" if args.suite == "holdout_v5" else "v4"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"
    reg_sha = compute_file_sha256(registry_27)
    runner_sha = compute_file_sha256(Path(__file__))

    falcon_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--Falcon-H1R-7B-GGUF")
    gemma_gguf = _find_model_gguf(args.hf_hub, "models--unsloth--gemma-3-12b-it-GGUF")
    falcon_sha = compute_file_sha256(falcon_gguf)
    gemma_sha = compute_file_sha256(gemma_gguf)

    print(f"GPU_IDLE: {sample_gpu_vram()} | HOST_IDLE: {sample_host_ram()}", flush=True)
    ncm_proc = None
    ncm_log = open(args.out_dir / "v4_slope_ncm.log", "w", encoding="utf-8")
    summaries: Dict[str, Any] = {}
    try:
        ncm_env = os.environ.copy()
        ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
        ncm_env["NCM_BENCHMARK_MODE"] = "1"
        ncm_env["HF_HUB_OFFLINE"] = "1"
        ncm_env["USE_HUB_KERNELS"] = "0"
        ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
        ncm_env["PYTHONPATH"] = str(ROOT_DIR)
        ncm_proc = subprocess.Popen(
            [str(venv_py), "-B", "-m", "uvicorn", "runtime.server.api:create_app", "--factory", "--host", "127.0.0.1", "--port", "18765"],
            cwd=str(args.ncm_hold),
            env=ncm_env,
            stdout=ncm_log,
            stderr=subprocess.STDOUT,
        )
        _wait_http("http://127.0.0.1:18765/health", timeout_s=180.0)
        print(f"NCM_READY: vram={sample_gpu_vram()}", flush=True)

        for alias, gguf, g_sha, max_toks, out_name in (
            ("Falcon-H1R-7B", falcon_gguf, falcon_sha, 4096, f"{prefix}_falcon_h1r_calibrated_slope_and_{args.suite}_live.json"),
            ("gemma-3-12b-it", gemma_gguf, gemma_sha, 2048, f"{prefix}_gemma3_12b_calibrated_slope_and_{args.suite}_live.json"),
        ):
            llama_proc = None
            llama_log = open(args.out_dir / f"{prefix}_slope_{alias.lower().replace('-', '_')}.log", "w", encoding="utf-8")
            try:
                llama_proc = subprocess.Popen(
                    [
                        str(args.llama_exe), "serve",
                        "-m", str(gguf),
                        "--alias", alias,
                        "--host", "127.0.0.1",
                        "--port", "19932",
                        "--ctx-size", str(args.ctx_size),
                        "--cache-type-k", "q8_0",
                        "--cache-type-v", "q8_0",
                        "--jinja",
                        "--log-colors", "off",
                    ],
                    stdout=llama_log,
                    stderr=subprocess.STDOUT,
                )
                _wait_http("http://127.0.0.1:19932/health", timeout_s=180.0)
                print(f"\n=== {alias} READY (ctx={args.ctx_size}, q8_0): vram={sample_gpu_vram()} ===", flush=True)

                slope_report = measure_calibrated_context_slope("http://127.0.0.1:19932", alias, buckets=buckets)
                print(f"{alias} CALIBRATED SLOPE: {json.dumps(slope_report)}", flush=True)

                rep = run_step2_multiturn_benchmark(
                    mode="live",
                    live_url="http://127.0.0.1:19932",
                    model_id=alias,
                    ncm_url="http://127.0.0.1:18765",
                    max_tokens=max_toks,
                    timeout_s=240.0,
                    contract_mode="authoritative_specialist_immutable_signature",
                    matched_context_slope_ok=slope_report["slope_ok"],
                    registry_path=str(registry_27),
                    cases=case_set,
                    serving_config={
                        "gguf_file": gguf.name,
                        "gguf_bytes": gguf.stat().st_size,
                        "gguf_sha256": g_sha,
                        "ctx_size": args.ctx_size,
                        "cache_type_k": "q8_0",
                        "cache_type_v": "q8_0",
                        "max_tokens": max_toks,
                        "suite": args.suite,
                        "registry_sha256": reg_sha,
                        "runner_sha256": runner_sha,
                        "llama_cpp_build": "1.1.1-dev (build 13112)",
                    },
                )
                rep["matched_context_slope"] = slope_report
                (args.out_dir / out_name).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                summaries[alias] = {
                    "slope": {
                        "delta_4k_to_32k_gib": slope_report["delta_4k_to_32k_gib"],
                        "slope_ok": slope_report["slope_ok"],
                        "accepted_tokens": {k: v["accepted_prompt_tokens"] for k, v in slope_report["points"].items()},
                        "peak_vram_gib": {k: v["in_flight_peak_vram_gib"] for k, v in slope_report["points"].items()},
                    },
                    "summary": rep["summary"],
                    "latency": rep["latency"],
                    "in_flight_telemetry": rep["in_flight_telemetry"],
                    "gates": rep["gates"],
                }
                print(f"DONE {alias}: {json.dumps(summaries[alias], indent=2)}", flush=True)
            finally:
                _kill_tree(llama_proc)
                llama_log.close()
                time.sleep(3.0)

        print("\n=== V4_SLOPE_AND_FRESH25_COMPLETE ===", flush=True)
        print(json.dumps(summaries, indent=2), flush=True)
        return 0
    finally:
        _kill_tree(ncm_proc)
        ncm_log.close()
        time.sleep(2.0)
        print(f"GPU_AFTER_TEARDOWN: {sample_gpu_vram()}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
