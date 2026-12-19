"""Sustained 8K Production-API Soak Harness for NCM Specialist Backbone Qualification.

Runs BOTH:
1. Production `Qwen3.5-4B-Q4_K_M.gguf` controller via `llama.exe serve` (`-c 8192 -ctk q8_0 -ctv q8_0 -ngl 99 --reasoning-budget 1024 --jinja`)
2. Production FastAPI/uvicorn NCM serving API (`runtime.server.api:create_app`) with the locked 2-adapter scratch registry

While a continuous background telemetry thread polls `nvidia-smi` GPU VRAM + utilization
and host RSS of both processes every 250 ms to capture transient peaks.

Exercises:
- 16 alternating end-to-end routed requests (8 `regex_parsing`, 8 `data`), including
  long-context 8K-window-exercising controller prompts.
- Mid-soak live `POST /v1/ncm/reload` + `/health` + `/v1/ncm/serving-profile` check.
- Post-reload alternating functional verification on both `regex_parsing` and `data`.
- Live ranked recovery retention request (`incumbent_code` + `public_tests` + `unit_tests`).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from benchmarks.run_backbone_pilot_eval import (
    build_scratch_registry,
    dir_sha256,
    get_git_identity,
    percentile,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    timeout: float = 180.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw_error": body[:500]}
        return int(e.code), parsed


def _wait_http_ok(url: str, timeout_s: float = 180.0) -> Tuple[bool, Dict[str, Any]]:
    deadline = time.time() + timeout_s
    last: Dict[str, Any] = {}
    while time.time() < deadline:
        try:
            code, obj = _http_json(url, None, timeout=5.0)
            if code == 200:
                return True, obj
            last = {"http_status": code, "body": obj}
        except Exception as e:
            last = {"error": str(e)}
        time.sleep(0.5)
    return False, last


def _query_gpu_telemetry() -> Tuple[Optional[float], Optional[float]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return float(parts[0]), float(parts[1])
    except Exception:
        return None, None


def _proc_rss_mb(pid: Optional[int]) -> float:
    if pid is None:
        return 0.0
    try:
        import psutil

        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for ch in proc.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except Exception:
                pass
        return round(total / (1024 * 1024), 2)
    except Exception:
        return 0.0


class ContinuousTelemetryMonitor:
    """Background 250 ms sampler for device VRAM, GPU util, and controller/API host RSS."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.controller_pid: Optional[int] = None
        self.api_pid: Optional[int] = None
        self.phase: str = "init"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, Any]] = []
        self._t0 = time.perf_counter()

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            vram, util = _query_gpu_telemetry()
            ctrl_rss = _proc_rss_mb(self.controller_pid)
            api_rss = _proc_rss_mb(self.api_pid)
            self.samples.append({
                "t_s": round(time.perf_counter() - self._t0, 2),
                "phase": self.phase,
                "device_vram_mib": vram,
                "gpu_util_pct": util,
                "controller_rss_mib": ctrl_rss,
                "api_rss_mib": api_rss,
                "combined_rss_mib": round(ctrl_rss + api_rss, 2),
            })
            self._stop.wait(self.interval_s)

    def summarize(self) -> Dict[str, Any]:
        vrams = [s["device_vram_mib"] for s in self.samples if s["device_vram_mib"] is not None]
        utils = [s["gpu_util_pct"] for s in self.samples if s["gpu_util_pct"] is not None]
        comb_rss = [s["combined_rss_mib"] for s in self.samples]
        ctrl_rss = [s["controller_rss_mib"] for s in self.samples]
        api_rss = [s["api_rss_mib"] for s in self.samples]
        peak_sample = max(
            (s for s in self.samples if s["device_vram_mib"] is not None),
            key=lambda s: float(s["device_vram_mib"]),
            default=None,
        )
        return {
            "n_samples": len(self.samples),
            "interval_s": self.interval_s,
            "duration_s": self.samples[-1]["t_s"] if self.samples else 0.0,
            "peak_device_vram_mib": round(max(vrams), 2) if vrams else None,
            "peak_device_vram_gib": round(max(vrams) / 1024.0, 4) if vrams else None,
            "mean_device_vram_mib": round(statistics.mean(vrams), 2) if vrams else None,
            "peak_vram_phase": peak_sample["phase"] if peak_sample else None,
            "peak_vram_t_s": peak_sample["t_s"] if peak_sample else None,
            "peak_gpu_util_pct": round(max(utils), 2) if utils else None,
            "peak_combined_rss_mib": round(max(comb_rss), 2) if comb_rss else 0.0,
            "peak_combined_rss_gib": round(max(comb_rss) / 1024.0, 4) if comb_rss else 0.0,
            "peak_controller_rss_mib": round(max(ctrl_rss), 2) if ctrl_rss else 0.0,
            "peak_api_rss_mib": round(max(api_rss), 2) if api_rss else 0.0,
        }


def _build_8k_context_padding(turn_idx: int) -> str:
    """Deterministic ~2,600-token realistic log/codebase context block to exercise the 8K controller KV cache."""
    lines = [f"[CONTEXT_ARCHIVE turn={turn_idx} window_exercise=8k]"]
    for i in range(60):
        lines.append(
            f"service=ncm-gateway shard={i:02d} region=us-east-1 latency_ms={12 + (i * 7 + turn_idx) % 89} "
            f"status=OK route={'regex_parsing' if i % 2 == 0 else 'data'} "
            f"note='verified specialist contract checkpoint alpha_{i:02d} deterministic replay safe'"
        )
    return "\n".join(lines)


def _route_via_controller(
    ctrl_url: str,
    task_desc: str,
    target_header: str,
    long_context: bool,
    turn_idx: int,
) -> Tuple[Optional[str], float, Optional[str]]:
    sys_prompt = (
        "You are the NCM Specialist Controller. Available specialists: regex_parsing, data.\n"
        "Respond ONLY with a single JSON object: {\"expert\": \"regex_parsing\"|\"data\", \"header\": \"...\"}."
    )
    user_msg = f"Route this Python task to the best specialist and echo the exact function header.\nTask: {task_desc}\nHeader:\n{target_header}"
    if long_context:
        user_msg = _build_8k_context_padding(turn_idx) + "\n\n" + user_msg

    t0 = time.perf_counter()
    code, resp = _http_json(
        f"{ctrl_url}/v1/chat/completions",
        {
            "model": "qwen3.5-4b",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 1536,
        },
        timeout=120.0,
    )
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if code != 200:
        return None, lat_ms, f"controller_http_{code}"
    content = str(resp.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
    routed: Optional[str] = None
    try:
        s = content.find("{")
        e = content.rfind("}")
        if s != -1 and e != -1 and e > s:
            obj = json.loads(content[s : e + 1])
            exp = str(obj.get("expert", "")).strip()
            if exp in ("regex_parsing", "data"):
                routed = exp
    except Exception:
        pass
    if routed is None:
        low = content.lower()
        if "regex_parsing" in low:
            routed = "regex_parsing"
        elif '"data"' in low or "expert: data" in low:
            routed = "data"
    return routed, lat_ms, None if routed else f"unparseable_route:{content[:120]}"


# Deterministic alternating soak fixtures (known-clean public smoke tests for both roles)
SOAK_FIXTURES: List[Dict[str, Any]] = [
    {
        "id": "SOAK-RX-01",
        "expected_expert": "regex_parsing",
        "task_desc": "Extract all positive integers from a string using regular expressions.",
        "header": "import re\n\ndef extract_ints(text: str) -> list[int]:\n    \"\"\"Return all non-negative integers appearing in text as ints.\"\"\"\n",
        "unit_tests": [
            "assert extract_ints('a12 b340 c0') == [12, 340, 0]",
            "assert extract_ints('no digits') == []",
        ],
    },
    {
        "id": "SOAK-DA-01",
        "expected_expert": "data",
        "task_desc": "Aggregate dictionary records by group key and sum their numeric values.",
        "header": "def sum_by_group(rows: list[dict]) -> dict[str, int]:\n    \"\"\"Return mapping from each row['group'] to the sum of row['value'].\"\"\"\n",
        "unit_tests": [
            "assert sum_by_group([{'group': 'a', 'value': 2}, {'group': 'b', 'value': 5}, {'group': 'a', 'value': 3}]) == {'a': 5, 'b': 5}",
            "assert sum_by_group([]) == {}",
        ],
    },
    {
        "id": "SOAK-RX-02",
        "expected_expert": "regex_parsing",
        "task_desc": "Extract unique lowercase hashtag names without the leading hash symbol using regex.",
        "header": "import re\n\ndef extract_hashtags(text: str) -> list[str]:\n    \"\"\"Return sorted unique lowercase hashtags (without '#') found in text.\"\"\"\n",
        "unit_tests": [
            "assert extract_hashtags('Hello #Python and #AI and #python!') == ['ai', 'python']",
            "assert extract_hashtags('none here') == []",
        ],
    },
    {
        "id": "SOAK-DA-02",
        "expected_expert": "data",
        "task_desc": "Compute the arithmetic mean per category from a list of (category, score) pairs.",
        "header": "def mean_by_category(pairs: list[tuple[str, float]]) -> dict[str, float]:\n    \"\"\"Return mean score per category rounded to 2 decimal places.\"\"\"\n",
        "unit_tests": [
            "assert mean_by_category([('x', 1.0), ('x', 3.0), ('y', 2.5)]) == {'x': 2.0, 'y': 2.5}",
            "assert mean_by_category([]) == {}",
        ],
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Sustained 8K Production-API Soak for NCM Specialist Qualification.")
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--model-repo", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit", "native"), default="4bit")
    parser.add_argument("--fix-mistral-regex", action="store_true")
    parser.add_argument("--regex-adapter", type=Path, required=True)
    parser.add_argument("--data-adapter", type=Path, required=True)
    parser.add_argument(
        "--controller-gguf",
        type=Path,
        default=Path(r"C:\Users\jmc53\OneDrive\Documents\LM Studio\models\unsloth\Qwen3.5-4B-GGUF\Qwen3.5-4B-Q4_K_M.gguf"),
    )
    parser.add_argument(
        "--llama-exe",
        type=Path,
        default=Path(r"C:\Git\LLM_to_NCM_Platform\tools\llama\llama.exe"),
    )
    parser.add_argument("--soak-turns", type=int, default=16)
    parser.add_argument("--telemetry-interval-s", type=float, default=0.25)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    ctrl_port = _find_free_port()
    api_port = _find_free_port()
    ctrl_url = f"http://127.0.0.1:{ctrl_port}"
    api_url = f"http://127.0.0.1:{api_port}"

    monitor = ContinuousTelemetryMonitor(interval_s=args.telemetry_interval_s)
    monitor.start()

    ctrl_proc: Optional[subprocess.Popen] = None
    api_proc: Optional[subprocess.Popen] = None
    turns: List[Dict[str, Any]] = []
    http_errors = 0

    try:
        monitor.phase = "controller_start"
        ctrl_cmd = [
            str(args.llama_exe),
            "serve",
            "-m", str(args.controller_gguf),
            "--host", "127.0.0.1",
            "--port", str(ctrl_port),
            "-c", "8192",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-ngl", "99",
            "--reasoning-budget", "1024",
            "--jinja",
        ]
        ctrl_proc = subprocess.Popen(
            ctrl_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        monitor.controller_pid = ctrl_proc.pid
        ok_ctrl, ctrl_health = _wait_http_ok(f"{ctrl_url}/health", timeout_s=120.0)
        if not ok_ctrl:
            raise RuntimeError(f"Controller failed to start: {ctrl_health}")

        with tempfile.TemporaryDirectory(prefix="ncm-qual-soak-") as tmpdir:
            reg_path = Path(tmpdir) / "locked_gemma_registry.json"
            reg_payload = build_scratch_registry(
                base_model=args.base_model,
                revision=args.revision,
                quantization=args.quantization,
                fix_mistral_regex=args.fix_mistral_regex,
                regex_adapter=args.regex_adapter,
                data_adapter=args.data_adapter,
            )
            reg_path.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")

            monitor.phase = "api_start"
            env = dict(os.environ)
            env["NCM_REGISTRY_PATH"] = str(reg_path)
            env["NCM_BENCHMARK_MODE"] = "1"
            api_cmd = [
                sys.executable,
                "-m", "uvicorn",
                "runtime.server.api:create_app",
                "--factory",
                "--host", "127.0.0.1",
                "--port", str(api_port),
            ]
            api_proc = subprocess.Popen(
                api_cmd,
                cwd=str(_NCM_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            monitor.api_pid = api_proc.pid
            ok_api, initial_health = _wait_http_ok(f"{api_url}/health", timeout_s=180.0)
            if not ok_api:
                raise RuntimeError(f"Production NCM API failed to start: {initial_health}")

            _, serving_profile = _http_json(f"{api_url}/v1/ncm/serving-profile", None, timeout=15.0)

            mid_point = args.soak_turns // 2
            reload_result: Dict[str, Any] = {}
            pre_reload_vram: Optional[float] = None
            post_reload_vram: Optional[float] = None

            for idx in range(args.soak_turns):
                if idx == mid_point:
                    monitor.phase = "mid_soak_reload"
                    pre_reload_vram, _ = _query_gpu_telemetry()
                    t_rel0 = time.perf_counter()
                    rel_code, rel_body = _http_json(
                        f"{api_url}/v1/ncm/reload",
                        {"registry_path": str(reg_path)},
                        timeout=120.0,
                    )
                    rel_ms = round((time.perf_counter() - t_rel0) * 1000.0, 2)
                    if rel_code != 200:
                        http_errors += 1
                    post_reload_vram, _ = _query_gpu_telemetry()
                    _, post_rel_health = _http_json(f"{api_url}/health", None, timeout=15.0)
                    vram_drift = (
                        round(post_reload_vram - pre_reload_vram, 2)
                        if (pre_reload_vram is not None and post_reload_vram is not None)
                        else None
                    )
                    reload_result = {
                        "http_status": rel_code,
                        "reload_ms": rel_ms,
                        "status": rel_body.get("status"),
                        "registry_sha256_match": (
                            rel_body.get("registry_sha256") == initial_health.get("registry_sha256")
                        ),
                        "loaded_experts": rel_body.get("loaded_experts"),
                        "pre_reload_vram_mib": pre_reload_vram,
                        "post_reload_vram_mib": post_reload_vram,
                        "vram_drift_mib": vram_drift,
                        "post_reload_health_ready": post_rel_health.get("ready"),
                    }

                fix = SOAK_FIXTURES[idx % len(SOAK_FIXTURES)]
                long_ctx = (idx % 2 == 1)  # 50% of turns exercise long 8K context on controller
                phase_tag = "post_reload" if idx >= mid_point else "pre_reload"
                monitor.phase = f"turn_{idx + 1:02d}_{phase_tag}_{fix['expected_expert']}"

                t_e2e0 = time.perf_counter()
                routed_exp, ctrl_ms, ctrl_err = _route_via_controller(
                    ctrl_url,
                    fix["task_desc"],
                    fix["header"],
                    long_context=long_ctx,
                    turn_idx=idx,
                )
                route_ok = (routed_exp == fix["expected_expert"])
                call_exp = routed_exp or fix["expected_expert"]

                t_api0 = time.perf_counter()
                api_code, api_body = _http_json(
                    f"{api_url}/v1/ncm/generate",
                    {
                        "expert": call_exp,
                        "header": fix["header"],
                        "unit_tests": fix["unit_tests"],
                        "num_candidates": 4,
                        "enable_branching": False,
                    },
                    timeout=180.0,
                )
                api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
                e2e_ms = round((time.perf_counter() - t_e2e0) * 1000.0, 2)
                if api_code != 200:
                    http_errors += 1

                turns.append({
                    "turn": idx + 1,
                    "phase": phase_tag,
                    "fixture_id": fix["id"],
                    "long_8k_context": long_ctx,
                    "expected_expert": fix["expected_expert"],
                    "routed_expert": routed_exp,
                    "route_correct": route_ok,
                    "controller_error": ctrl_err,
                    "controller_latency_ms": ctrl_ms,
                    "api_http_status": api_code,
                    "api_latency_ms": api_ms,
                    "e2e_latency_ms": e2e_ms,
                    "executed_expert": api_body.get("executed_expert"),
                    "ast_valid": bool(api_body.get("ast_valid")),
                    "tests_passed": bool(api_body.get("tests_passed")),
                    "error": api_body.get("error"),
                })

            # Ranked recovery retention turn through live production API
            monitor.phase = "recovery_turn"
            rec_fix = SOAK_FIXTURES[1]  # SOAK-DA-01
            incumbent_src = (
                "def sum_by_group(rows: list[dict]) -> dict[str, int]:\n"
                "    out = {}\n"
                "    for r in rows:\n"
                "        out[r['group']] = out.get(r['group'], 0) + r['value']\n"
                "    return out\n"
            )
            t_rec0 = time.perf_counter()
            rec_code, rec_body = _http_json(
                f"{api_url}/v1/ncm/generate",
                {
                    "expert": "data",
                    "header": rec_fix["header"],
                    "public_tests": [rec_fix["unit_tests"][0]],
                    "unit_tests": rec_fix["unit_tests"],
                    "incumbent_code": incumbent_src,
                    "incumbent_route_ok": True,
                    "num_candidates": 4,
                    "enable_branching": False,
                },
                timeout=180.0,
            )
            rec_ms = round((time.perf_counter() - t_rec0) * 1000.0, 2)
            if rec_code != 200:
                http_errors += 1
            recovery_result = {
                "http_status": rec_code,
                "latency_ms": rec_ms,
                "selected_candidate": rec_body.get("selected_candidate"),
                "tests_passed": bool(rec_body.get("tests_passed")),
                "ast_valid": bool(rec_body.get("ast_valid")),
                "selected_passed_recovery_assertions": rec_body.get("selected_passed_recovery_assertions"),
            }

            _, final_health = _http_json(f"{api_url}/health", None, timeout=15.0)
    finally:
        monitor.stop()
        for p in (api_proc, ctrl_proc):
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=10)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass

    tel = monitor.summarize()
    e2e_s = [t["e2e_latency_ms"] / 1000.0 for t in turns]
    api_s = [t["api_latency_ms"] / 1000.0 for t in turns]
    ctrl_s = [t["controller_latency_ms"] / 1000.0 for t in turns]
    p50_e2e_s = percentile(e2e_s, 50.0)
    p95_e2e_s = percentile(e2e_s, 95.0)
    routes_ok = sum(1 for t in turns if t["route_correct"])
    post_rx = [t for t in turns if t["phase"] == "post_reload" and t["expected_expert"] == "regex_parsing"]
    post_data = [t for t in turns if t["phase"] == "post_reload" and t["expected_expert"] == "data"]
    post_rx_ok = bool(post_rx) and all(t["tests_passed"] for t in post_rx)
    post_data_ok = bool(post_data) and all(t["tests_passed"] for t in post_data)

    # Predeclared qualification soak limits (from specialist_backbone_qualification_protocol.md)
    gates = {
        "continuous_vram_under_14_5_gib": (
            tel["peak_device_vram_mib"] is not None and tel["peak_device_vram_mib"] < 14848.0
        ),
        "combined_rss_under_8_gib": tel["peak_combined_rss_mib"] < 8192.0,
        "zero_http_errors": http_errors == 0,
        "e2e_p50_le_30s": p50_e2e_s <= 30.0,
        "e2e_p95_le_60s": p95_e2e_s <= 60.0,
        "routing_100pct": routes_ok == len(turns),
        "reload_ok": (
            reload_result.get("http_status") == 200
            and bool(reload_result.get("registry_sha256_match"))
            and (reload_result.get("vram_drift_mib") is None or abs(float(reload_result["vram_drift_mib"])) < 200.0)
        ),
        "post_reload_functional_both_roles": bool(post_rx_ok and post_data_ok),
        "recovery_retention_ok": (
            recovery_result.get("http_status") == 200
            and bool(recovery_result.get("tests_passed"))
        ),
    }
    gates["all_soak_gates_passed"] = all(gates.values())

    git_info = get_git_identity(_NCM_ROOT.parent)
    report = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_name": args.arm_name,
        "receipt": {
            "git_commit": git_info["git_commit"],
            "git_dirty": git_info["git_dirty"],
            "model_repo": args.model_repo or args.base_model,
            "base_model_path": args.base_model,
            "model_revision": args.revision,
            "quantization": args.quantization,
            "fix_mistral_regex": bool(args.fix_mistral_regex),
            "regex_adapter_path": str(args.regex_adapter),
            "regex_adapter_sha256": dir_sha256(args.regex_adapter),
            "data_adapter_path": str(args.data_adapter),
            "data_adapter_sha256": dir_sha256(args.data_adapter),
            "controller_gguf": str(args.controller_gguf),
            "controller_context": 8192,
            "soak_turns": args.soak_turns,
            "serving_profile": serving_profile,
        },
        "initial_health": initial_health,
        "final_health": final_health,
        "continuous_telemetry": tel,
        "latency_summary_s": {
            "e2e_p50_s": p50_e2e_s,
            "e2e_p95_s": p95_e2e_s,
            "e2e_mean_s": round(statistics.mean(e2e_s), 2) if e2e_s else 0.0,
            "api_p50_s": percentile(api_s, 50.0),
            "api_p95_s": percentile(api_s, 95.0),
            "controller_p50_s": percentile(ctrl_s, 50.0),
            "controller_p95_s": percentile(ctrl_s, 95.0),
        },
        "routing_correct": f"{routes_ok}/{len(turns)}",
        "http_errors": http_errors,
        "mid_soak_reload": reload_result,
        "post_reload_regex_all_passed": post_rx_ok,
        "post_reload_data_all_passed": post_data_ok,
        "recovery_turn": recovery_result,
        "gates": gates,
        "turns": turns,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "arm_name": args.arm_name,
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "peak_device_vram_gib": tel["peak_device_vram_gib"],
        "peak_vram_phase": tel["peak_vram_phase"],
        "peak_combined_rss_gib": tel["peak_combined_rss_gib"],
        "e2e_p50_s": p50_e2e_s,
        "e2e_p95_s": p95_e2e_s,
        "routing_correct": f"{routes_ok}/{len(turns)}",
        "http_errors": http_errors,
        "reload_status": reload_result.get("http_status"),
        "post_reload_both_roles": bool(post_rx_ok and post_data_ok),
        "recovery_ok": gates["recovery_retention_ok"],
        "all_soak_gates_passed": gates["all_soak_gates_passed"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
