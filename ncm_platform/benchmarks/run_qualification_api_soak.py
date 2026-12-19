"""Sustained 8K Production-API Soak Harness for NCM Specialist Backbone Qualification (v1.1).

Runs BOTH:
1. Production FastAPI/uvicorn NCM serving API (`runtime.server.api:create_app`) with the locked
   2-adapter scratch registry under the PROMOTED verifier posture (`NCM_BWRAP_VERIFY=1`,
   `NCM_BENCHMARK_MODE=0`), failing fast at startup if effective posture differs.
2. Production `Qwen3.5-4B-Q4_K_M.gguf` controller via `llama.exe serve`
   (`-c 8192 -ctk q8_0 -ctv q8_0 -ngl 99 --reasoning-budget 1024 --jinja`).

Continuous background telemetry polls `nvidia-smi` GPU VRAM + utilization and per-process
host RSS (API + controller) at wall-clock-compensated 250 ms cadence, retaining all
timestamped samples, realized cadence stats, invalid-sample counts, and per-phase/per-process
memory peaks.

Exercises:
- 16 alternating routed requests (8 `regex_parsing`, 8 `data`, 50% long-context 8K-exercising),
  capturing actual controller `prompt_tokens` and `completion_tokens` on every turn.
- Fixed deterministic `T=0.0` functional checks on BOTH sides of mid-soak `POST /v1/ncm/reload`
  (2 verified `regex_parsing` + 2 verified `data` fixtures) to isolate reload integrity from
  default-sampling variance.
- Separate default-sampling workload reporting and `W2-RX-001` regression tracking.
- Live ranked recovery retention request verifying `selected_candidate == "incumbent"`.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from benchmarks.run_backbone_pilot_eval import (
    build_scratch_registry,
    dir_sha256,
    get_git_identity,
    percentile,
)
from runtime.engine.loader import compute_file_sha256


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


def assert_promoted_verifier_posture(serving_profile: Dict[str, Any]) -> Dict[str, Any]:
    """Fail fast at startup if live serving-profile posture deviates from promoted settings."""
    posture = dict((serving_profile or {}).get("runtime_posture") or {})
    bwrap_on = bool(posture.get("bwrap_verify_enabled"))
    bench_on = bool(posture.get("benchmark_mode"))
    if not bwrap_on or bench_on:
        raise RuntimeError(
            "Startup verifier posture check failed: expected bwrap_verify_enabled=True and "
            f"benchmark_mode=False, got bwrap_verify_enabled={bwrap_on}, benchmark_mode={bench_on}"
        )
    return posture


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


def _proc_rss_mb(pid: Optional[int]) -> Optional[float]:
    if pid is None:
        return 0.0
    try:
        import psutil

        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        seen = {pid}
        for ch in proc.children(recursive=True):
            if ch.pid in seen:
                continue
            seen.add(ch.pid)
            try:
                total += ch.memory_info().rss
            except Exception:
                pass
        return round(total / (1024 * 1024), 2)
    except Exception:
        return None


class ContinuousTelemetryMonitor:
    """Wall-clock-compensated 250 ms sampler retaining full timestamped samples & phase peaks."""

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
        tick = 0
        while not self._stop.is_set():
            t_now = time.perf_counter()
            vram, util = _query_gpu_telemetry()
            ctrl_rss = _proc_rss_mb(self.controller_pid)
            api_rss = _proc_rss_mb(self.api_pid)
            comb_rss = (
                round(ctrl_rss + api_rss, 2)
                if (ctrl_rss is not None and api_rss is not None)
                else None
            )
            self.samples.append({
                "t_s": round(t_now - self._t0, 3),
                "phase": self.phase,
                "device_vram_mib": vram,
                "gpu_util_pct": util,
                "controller_rss_mib": ctrl_rss,
                "api_rss_mib": api_rss,
                "combined_rss_mib": comb_rss,
            })
            tick += 1
            next_t = self._t0 + tick * self.interval_s
            wait_s = max(0.0, next_t - time.perf_counter())
            self._stop.wait(wait_s)

    def summarize(self) -> Dict[str, Any]:
        vrams = [s["device_vram_mib"] for s in self.samples if s["device_vram_mib"] is not None]
        invalid_vram = sum(1 for s in self.samples if s["device_vram_mib"] is None)
        utils = [s["gpu_util_pct"] for s in self.samples if s["gpu_util_pct"] is not None]
        comb_rss = [s["combined_rss_mib"] for s in self.samples if s["combined_rss_mib"] is not None]
        invalid_rss = sum(1 for s in self.samples if s["combined_rss_mib"] is None)
        ctrl_rss = [s["controller_rss_mib"] for s in self.samples if s["controller_rss_mib"] is not None]
        api_rss = [s["api_rss_mib"] for s in self.samples if s["api_rss_mib"] is not None]

        intervals = [
            round(self.samples[i]["t_s"] - self.samples[i - 1]["t_s"], 4)
            for i in range(1, len(self.samples))
        ]
        peak_vram_sample = max(
            (s for s in self.samples if s["device_vram_mib"] is not None),
            key=lambda s: float(s["device_vram_mib"]),
            default=None,
        )
        peak_rss_sample = max(
            (s for s in self.samples if s["combined_rss_mib"] is not None),
            key=lambda s: float(s["combined_rss_mib"]),
            default=None,
        )

        # Per-phase, per-process peak breakdown
        by_phase: Dict[str, Dict[str, Any]] = {}
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for s in self.samples:
            grouped.setdefault(s["phase"], []).append(s)
        for ph, rows in grouped.items():
            pv = [r["device_vram_mib"] for r in rows if r["device_vram_mib"] is not None]
            pa = [r["api_rss_mib"] for r in rows if r["api_rss_mib"] is not None]
            pc = [r["controller_rss_mib"] for r in rows if r["controller_rss_mib"] is not None]
            pb = [r["combined_rss_mib"] for r in rows if r["combined_rss_mib"] is not None]
            by_phase[ph] = {
                "n_samples": len(rows),
                "peak_device_vram_mib": round(max(pv), 2) if pv else None,
                "peak_api_rss_mib": round(max(pa), 2) if pa else None,
                "peak_controller_rss_mib": round(max(pc), 2) if pc else None,
                "peak_combined_rss_mib": round(max(pb), 2) if pb else None,
            }

        return {
            "n_samples": len(self.samples),
            "nominal_interval_s": self.interval_s,
            "achieved_mean_interval_s": round(statistics.mean(intervals), 4) if intervals else 0.0,
            "achieved_max_interval_s": round(max(intervals), 4) if intervals else 0.0,
            "invalid_vram_samples": invalid_vram,
            "invalid_rss_samples": invalid_rss,
            "duration_s": self.samples[-1]["t_s"] if self.samples else 0.0,
            "peak_device_vram_mib": round(max(vrams), 2) if vrams else None,
            "peak_device_vram_gib": round(max(vrams) / 1024.0, 4) if vrams else None,
            "mean_device_vram_mib": round(statistics.mean(vrams), 2) if vrams else None,
            "peak_vram_phase": peak_vram_sample["phase"] if peak_vram_sample else None,
            "peak_vram_t_s": peak_vram_sample["t_s"] if peak_vram_sample else None,
            "peak_gpu_util_pct": round(max(utils), 2) if utils else None,
            "peak_combined_rss_mib": round(max(comb_rss), 2) if comb_rss else None,
            "peak_combined_rss_gib": round(max(comb_rss) / 1024.0, 4) if comb_rss else None,
            "peak_rss_phase": peak_rss_sample["phase"] if peak_rss_sample else None,
            "peak_rss_t_s": peak_rss_sample["t_s"] if peak_rss_sample else None,
            "peak_controller_rss_mib": round(max(ctrl_rss), 2) if ctrl_rss else None,
            "peak_api_rss_mib": round(max(api_rss), 2) if api_rss else None,
            "by_phase_process_peaks": by_phase,
        }


def _build_8k_context_padding(turn_idx: int) -> str:
    """Realistic long-context log/codebase prefix (~4,200–5,200 tokens) exercising the 8K controller window."""
    lines = [f"[CONTEXT_ARCHIVE turn={turn_idx} window_exercise=8k]"]
    for i in range(110):
        lines.append(
            f"service=ncm-gateway shard={i:03d} region=us-east-1 latency_ms={12 + (i * 7 + turn_idx) % 89} "
            f"status=OK route={'regex_parsing' if i % 2 == 0 else 'data'} "
            f"note='verified specialist contract checkpoint alpha_{i:03d} deterministic replay safe audit_ok'"
        )
    return "\n".join(lines)


def _route_via_controller(
    ctrl_url: str,
    task_desc: str,
    target_header: str,
    long_context: bool,
    turn_idx: int,
) -> Tuple[Optional[str], float, Optional[str], Dict[str, Any]]:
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
    usage = dict(resp.get("usage") or {}) if isinstance(resp, dict) else {}
    if code != 200:
        return None, lat_ms, f"controller_http_{code}", usage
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
    return routed, lat_ms, None if routed else f"unparseable_route:{content[:120]}", usage


# Publicly verified deterministic soak fixtures for BOTH roles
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
        "id": "SOAK-RX-03",
        "expected_expert": "regex_parsing",
        "task_desc": "Replace every sequence of whitespace characters with a single space and strip ends using regex.",
        "header": "import re\n\ndef collapse_whitespace(text: str) -> str:\n    \"\"\"Collapse runs of whitespace to single spaces and strip leading/trailing whitespace.\"\"\"\n",
        "unit_tests": [
            "assert collapse_whitespace('  hello\\t\\n  world  ') == 'hello world'",
            "assert collapse_whitespace('   ') == ''",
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

# Frozen v1.2 deterministic pre/post-reload integrity fixtures (4/4 required both sides).
# W2-RX-004 selected and frozen by GLM 5.3 Flash (ncm-qaqc, session 45546dd8-584b-0f1e-74df-c83548e13534)
# from public_eval_regex_parsing.jsonl (SHA-256 25f41b839c7f603e85475bd7430daa8e5bf2d6162e5ba090398294a46ee8c168).
DETERMINISTIC_RELOAD_FIXTURES: List[Dict[str, Any]] = [
    {
        "id": "W2-RX-004",
        "expected_expert": "regex_parsing",
        "source_dataset": "public_eval_regex_parsing.jsonl",
        "header": "import re\n# Regex: Extract all IPv4 dotted quads from text.\ndef find_ipv4(text: str) -> list[str]:\n",
        "unit_tests": [
            "assert find_ipv4('src=10.0.0.1 dst=192.168.1.5') == ['10.0.0.1', '192.168.1.5']",
        ],
    },
    SOAK_FIXTURES[1],  # SOAK-DA-01
    SOAK_FIXTURES[2],  # SOAK-RX-03
    SOAK_FIXTURES[3],  # SOAK-DA-02
]

# Tracked capability regression probes (reported separately from reload integrity gate)
REGRESSION_PROBE_W2_RX_001: Dict[str, Any] = {
    "id": "W2-RX-001",
    "expected_expert": "regex_parsing",
    "header": "import re\n\ndef extract_emails(text: str) -> list[str]:\n    \"\"\"Extract all valid email addresses from text in order of appearance.\"\"\"\n",
    "unit_tests": [
        "assert extract_emails('Contact alice@example.com or bob.smith@sub.domain.org!') == ['alice@example.com', 'bob.smith@sub.domain.org']",
        "assert extract_emails('no email here') == []",
    ],
}


def evaluate_soak_gates(
    *,
    expected_soak_turns: int,
    turns: Sequence[Dict[str, Any]],
    telemetry: Dict[str, Any],
    posture: Dict[str, Any],
    http_errors: int,
    p50_e2e_s: float,
    p95_e2e_s: float,
    reload_result: Dict[str, Any],
    pre_reload_det: Sequence[Dict[str, Any]],
    post_reload_det: Sequence[Dict[str, Any]],
    recovery_result: Dict[str, Any],
) -> Dict[str, bool]:
    """Evaluate all predeclared qualification soak gates strictly (no silent passes)."""
    routes_ok = sum(1 for t in turns if t.get("route_correct"))
    vram_mib = telemetry.get("peak_device_vram_mib")
    rss_mib = telemetry.get("peak_combined_rss_mib")
    valid_mem = bool(
        telemetry.get("n_samples", 0) > 0
        and telemetry.get("invalid_vram_samples", 1) == 0
        and telemetry.get("invalid_rss_samples", 1) == 0
        and vram_mib is not None
        and float(vram_mib) > 0.0
        and rss_mib is not None
        and float(rss_mib) > 0.0
    )
    pre_det_ok = len(pre_reload_det) == len(DETERMINISTIC_RELOAD_FIXTURES) and all(bool(r.get("tests_passed")) for r in pre_reload_det)
    post_det_ok = len(post_reload_det) == len(DETERMINISTIC_RELOAD_FIXTURES) and all(bool(r.get("tests_passed")) for r in post_reload_det)
    gates = {
        "promoted_verifier_posture": bool(
            posture.get("bwrap_verify_enabled") is True and posture.get("benchmark_mode") is False
        ),
        "complete_turn_count": len(turns) == expected_soak_turns,
        "valid_memory_telemetry": valid_mem,
        "continuous_vram_under_14_5_gib": bool(valid_mem and float(vram_mib) < 14848.0),
        "combined_rss_under_8_gib": bool(valid_mem and float(rss_mib) < 8192.0),
        "zero_http_errors": http_errors == 0,
        "e2e_p50_le_30s": len(turns) == expected_soak_turns and p50_e2e_s <= 30.0,
        "e2e_p95_le_60s": len(turns) == expected_soak_turns and p95_e2e_s <= 60.0,
        "routing_100pct": len(turns) == expected_soak_turns and routes_ok == expected_soak_turns,
        "reload_ok": bool(
            reload_result.get("http_status") == 200
            and reload_result.get("registry_sha256_match") is True
            and reload_result.get("vram_drift_mib") is not None
            and abs(float(reload_result["vram_drift_mib"])) < 200.0
        ),
        "deterministic_reload_both_roles": bool(pre_det_ok and post_det_ok),
        "recovery_incumbent_retained": bool(
            recovery_result.get("http_status") == 200
            and recovery_result.get("selected_candidate") == "incumbent"
            and recovery_result.get("tests_passed") is True
            and recovery_result.get("selected_passed_recovery_assertions") is True
        ),
    }
    gates["all_soak_gates_passed"] = all(gates.values())
    return gates


def _run_deterministic_fixture_pass(
    api_url: str,
    fixtures: Sequence[Dict[str, Any]],
    monitor: ContinuousTelemetryMonitor,
    phase_prefix: str,
) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    errs = 0
    for fix in fixtures:
        monitor.phase = f"{phase_prefix}_{fix['id']}"
        t0 = time.perf_counter()
        code, body = _http_json(
            f"{api_url}/v1/ncm/generate",
            {
                "expert": fix["expected_expert"],
                "header": fix["header"],
                "unit_tests": fix["unit_tests"],
                "num_candidates": 1,
                "temperature": 0.0,
                "enable_branching": False,
            },
            timeout=180.0,
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if code != 200:
            errs += 1
        rows.append({
            "fixture_id": fix["id"],
            "expert": fix["expected_expert"],
            "temperature": 0.0,
            "http_status": code,
            "latency_ms": lat_ms,
            "executed_expert": body.get("executed_expert"),
            "ast_valid": bool(body.get("ast_valid")),
            "tests_passed": bool(body.get("tests_passed")),
            "error": body.get("error"),
        })
    return rows, errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Sustained 8K Production-API Soak (v1.1 promoted posture).")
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
        default=Path(r"C:\Users\jmc53\.cache\huggingface\hub\models--unsloth--Qwen3.5-4B-GGUF\snapshots\e87f176479d0855a907a41277aca2f8ee7a09523\Qwen3.5-4B-Q4_K_M.gguf"),
    )
    parser.add_argument(
        "--llama-exe",
        type=Path,
        default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"),
    )
    parser.add_argument("--soak-turns", type=int, default=16)
    parser.add_argument("--telemetry-interval-s", type=float, default=0.25)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    ctrl_port = _find_free_port()
    api_port = _find_free_port()
    ctrl_url = f"http://127.0.0.1:{ctrl_port}"
    api_url = f"http://127.0.0.1:{api_port}"
    controller_gguf_sha256 = compute_file_sha256(args.controller_gguf)

    monitor = ContinuousTelemetryMonitor(interval_s=args.telemetry_interval_s)
    monitor.start()

    ctrl_proc: Optional[subprocess.Popen] = None
    api_proc: Optional[subprocess.Popen] = None
    turns: List[Dict[str, Any]] = []
    pre_reload_det: List[Dict[str, Any]] = []
    post_reload_det: List[Dict[str, Any]] = []
    regression_probe_result: Dict[str, Any] = {}
    http_errors = 0

    try:
        with tempfile.TemporaryDirectory(prefix="ncm-qual-soak-") as tmpdir:
            reg_path = Path(tmpdir) / "locked_candidate_registry.json"
            reg_payload = build_scratch_registry(
                base_model=args.base_model,
                revision=args.revision,
                quantization=args.quantization,
                fix_mistral_regex=args.fix_mistral_regex,
                regex_adapter=args.regex_adapter,
                data_adapter=args.data_adapter,
            )
            reg_path.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")

            # Staggered startup: launch NCM API FIRST (streaming non-mmap load settles to ~0.9 GiB RSS)
            # under PROMOTED verifier posture: NCM_BWRAP_VERIFY=1, NCM_BENCHMARK_MODE=0
            monitor.phase = "api_start"
            env = dict(os.environ)
            env["NCM_REGISTRY_PATH"] = str(reg_path)
            env["NCM_BWRAP_VERIFY"] = "1"
            env["NCM_BENCHMARK_MODE"] = "0"
            env["NCM_DISABLE_SAFETENSORS_MMAP"] = "1"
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
            ok_api, initial_health = _wait_http_ok(f"{api_url}/health", timeout_s=240.0)
            if not ok_api:
                raise RuntimeError(f"Production NCM API failed to start: {initial_health}")

            # Fail fast if effective verifier posture differs from promoted settings
            _, serving_profile = _http_json(f"{api_url}/v1/ncm/serving-profile", None, timeout=15.0)
            effective_posture = assert_promoted_verifier_posture(serving_profile)

            # Now launch co-resident Qwen3.5-4B controller at 8K context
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

            mid_point = args.soak_turns // 2
            reload_result: Dict[str, Any] = {}

            for idx in range(args.soak_turns):
                if idx == mid_point:
                    # Deterministic T=0.0 pre-reload functional baseline on all 4 frozen reload-integrity fixtures
                    pre_reload_det, d_err = _run_deterministic_fixture_pass(
                        api_url, DETERMINISTIC_RELOAD_FIXTURES, monitor, "pre_reload_det"
                    )
                    http_errors += d_err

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

                    # Deterministic T=0.0 post-reload functional verification on identical 4 frozen fixtures
                    post_reload_det, d_err2 = _run_deterministic_fixture_pass(
                        api_url, DETERMINISTIC_RELOAD_FIXTURES, monitor, "post_reload_det"
                    )
                    http_errors += d_err2

                fix = SOAK_FIXTURES[idx % len(SOAK_FIXTURES)]
                long_ctx = (idx % 2 == 1)
                phase_tag = "post_reload" if idx >= mid_point else "pre_reload"
                monitor.phase = f"turn_{idx + 1:02d}_{phase_tag}_{fix['expected_expert']}"

                t_e2e0 = time.perf_counter()
                routed_exp, ctrl_ms, ctrl_err, usage = _route_via_controller(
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
                    "controller_prompt_tokens": usage.get("prompt_tokens"),
                    "controller_completion_tokens": usage.get("completion_tokens"),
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

            # Tracked capability regression probes: W2-RX-001 (default sampling) and SOAK-RX-01 (greedy T=0.0)
            monitor.phase = "regression_probe_w2_rx_001"
            p_code, p_body = _http_json(
                f"{api_url}/v1/ncm/generate",
                {
                    "expert": "regex_parsing",
                    "header": REGRESSION_PROBE_W2_RX_001["header"],
                    "unit_tests": REGRESSION_PROBE_W2_RX_001["unit_tests"],
                    "num_candidates": 4,
                    "enable_branching": False,
                },
                timeout=180.0,
            )
            regression_probe_result = {
                "fixture_id": "W2-RX-001",
                "http_status": p_code,
                "ast_valid": bool(p_body.get("ast_valid")),
                "tests_passed": bool(p_body.get("tests_passed")),
                "error": p_body.get("error"),
            }

            monitor.phase = "regression_probe_soak_rx_01_t0"
            s_code, s_body = _http_json(
                f"{api_url}/v1/ncm/generate",
                {
                    "expert": "regex_parsing",
                    "header": SOAK_FIXTURES[0]["header"],
                    "unit_tests": SOAK_FIXTURES[0]["unit_tests"],
                    "num_candidates": 1,
                    "temperature": 0.0,
                    "enable_branching": False,
                },
                timeout=180.0,
            )
            soak_rx_01_t0_probe = {
                "fixture_id": "SOAK-RX-01",
                "temperature": 0.0,
                "num_candidates": 1,
                "http_status": s_code,
                "ast_valid": bool(s_body.get("ast_valid")),
                "tests_passed": bool(s_body.get("tests_passed")),
                "error": s_body.get("error"),
            }

            # Ranked recovery retention turn through live production API (asserting incumbent retention)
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

    std_toks = [t["controller_prompt_tokens"] for t in turns if not t["long_8k_context"] and t["controller_prompt_tokens"] is not None]
    long_toks = [t["controller_prompt_tokens"] for t in turns if t["long_8k_context"] and t["controller_prompt_tokens"] is not None]

    rx_turns = [t for t in turns if t["expected_expert"] == "regex_parsing"]
    da_turns = [t for t in turns if t["expected_expert"] == "data"]
    default_sampling_workload = {
        "regex_passed": f"{sum(1 for t in rx_turns if t['tests_passed'])}/{len(rx_turns)}",
        "data_passed": f"{sum(1 for t in da_turns if t['tests_passed'])}/{len(da_turns)}",
        "total_passed": f"{sum(1 for t in turns if t['tests_passed'])}/{len(turns)}",
    }

    gates = evaluate_soak_gates(
        expected_soak_turns=args.soak_turns,
        turns=turns,
        telemetry=tel,
        posture=effective_posture,
        http_errors=http_errors,
        p50_e2e_s=p50_e2e_s,
        p95_e2e_s=p95_e2e_s,
        reload_result=reload_result,
        pre_reload_det=pre_reload_det,
        post_reload_det=post_reload_det,
        recovery_result=recovery_result,
    )

    git_info = get_git_identity(_NCM_ROOT.parent)
    report = {
        "schema_version": 2,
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
            "controller_gguf_sha256": controller_gguf_sha256,
            "controller_effective_settings": {
                "ctx_size": 8192,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "reasoning_budget": 1024,
                "max_tokens": 1536,
                "jinja": True,
            },
            "soak_turns": args.soak_turns,
            "serving_profile": serving_profile,
        },
        "initial_health": initial_health,
        "final_health": final_health,
        "continuous_telemetry": tel,
        "controller_prompt_tokens_summary": {
            "standard_turns": {"min": min(std_toks), "mean": round(statistics.mean(std_toks), 1), "max": max(std_toks)} if std_toks else None,
            "long_context_turns": {"min": min(long_toks), "mean": round(statistics.mean(long_toks), 1), "max": max(long_toks)} if long_toks else None,
        },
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
        "default_sampling_workload": default_sampling_workload,
        "deterministic_reload_checks": {
            "pre_reload": pre_reload_det,
            "post_reload": post_reload_det,
        },
        "mid_soak_reload": reload_result,
        "regression_probe_w2_rx_001": regression_probe_result,
        "capability_regression_soak_rx_01_t0": soak_rx_01_t0_probe,
        "recovery_turn": recovery_result,
        "gates": gates,
        "turns": turns,
        "telemetry_samples": monitor.samples,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "arm_name": args.arm_name,
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "bwrap_verify_enabled": effective_posture.get("bwrap_verify_enabled"),
        "benchmark_mode": effective_posture.get("benchmark_mode"),
        "peak_device_vram_gib": tel["peak_device_vram_gib"],
        "peak_vram_phase": tel["peak_vram_phase"],
        "peak_combined_rss_gib": tel["peak_combined_rss_gib"],
        "peak_rss_phase": tel["peak_rss_phase"],
        "achieved_mean_interval_s": tel["achieved_mean_interval_s"],
        "invalid_vram_samples": tel["invalid_vram_samples"],
        "invalid_rss_samples": tel["invalid_rss_samples"],
        "long_ctx_prompt_tokens": report["controller_prompt_tokens_summary"]["long_context_turns"],
        "e2e_p50_s": p50_e2e_s,
        "e2e_p95_s": p95_e2e_s,
        "routing_correct": f"{routes_ok}/{len(turns)}",
        "http_errors": http_errors,
        "default_sampling_workload": default_sampling_workload,
        "det_pre_reload_passed": f"{sum(1 for r in pre_reload_det if r['tests_passed'])}/{len(pre_reload_det)}",
        "det_post_reload_passed": f"{sum(1 for r in post_reload_det if r['tests_passed'])}/{len(post_reload_det)}",
        "reload_status": reload_result.get("http_status"),
        "recovery_selected": recovery_result.get("selected_candidate"),
        "all_soak_gates_passed": gates["all_soak_gates_passed"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
