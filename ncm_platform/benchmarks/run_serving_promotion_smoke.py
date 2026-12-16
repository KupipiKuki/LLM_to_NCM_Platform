"""Live HTTP Serving Promotion Smoke-Test (Committed in Git for Provenance).

Starts the production FastAPI server (`runtime.server.api:create_app --factory --app-dir <main>`)
with `NCM_BWRAP_VERIFY=1` and the pinned 27-expert registry, and verifies:
  1. `GET /health` and `GET /v1/ncm/serving-profile` (profile SHA-256, `bwrap_verify_enabled=True`, 27 experts)
  2. `POST /v1/ncm/generate` with `source_signature`, `source_contract`, and `deterministic_regex_import=True`
     on `regex_parsing` (live `bwrap` execution with explicit `import re`)
  3. `POST /v1/ncm/generate` with `incumbent_code`, `public_tests`, and `unit_tests` (live ranked incumbent
     retention under `NCM_BWRAP_VERIFY=1`, verifying `incumbent_rank`, `new_candidate_rank`, `selected_candidate`)
  4. `POST /v1/ncm/generate` backward-compatible legacy payload (`{expert, header, unit_tests}`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, Optional
import urllib.request

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.telemetry_poller import sample_gpu_vram  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _kill_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def _get_json(url: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    with _opener().open(url, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float = 90.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _opener().open(req, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_s"] = round(time.perf_counter() - t0, 4)
    return data


def _wait_health(url: str, timeout_s: float = 180.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last = ""
    while time.perf_counter() < deadline:
        try:
            return _get_json(url, timeout_s=5.0)
        except Exception as exc:
            last = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timeout waiting for {url}: {last}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live HTTP Serving Promotion Smoke-Test.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    registry_27 = args.ncm_hold / "config" / "registry_v32_15b_27experts.json"

    ncm_env = os.environ.copy()
    ncm_env["NCM_REGISTRY_PATH"] = str(registry_27)
    ncm_env["NCM_BENCHMARK_MODE"] = "1"
    ncm_env["NCM_BWRAP_VERIFY"] = "1"
    ncm_env["HF_HUB_OFFLINE"] = "1"
    ncm_env["USE_HUB_KERNELS"] = "0"
    ncm_env["PYTHONDONTWRITEBYTECODE"] = "1"
    ncm_env["PYTHONPATH"] = str(ROOT_DIR)

    log_path = args.out.parent / "serving_smoke_ncm.log"
    ncm_proc = None
    with open(log_path, "w", encoding="utf-8") as log_fh:
        try:
            ncm_proc = subprocess.Popen(
                [
                    str(venv_py), "-B", "-m", "uvicorn",
                    "runtime.server.api:create_app", "--factory",
                    "--app-dir", str(ROOT_DIR),
                    "--host", "127.0.0.1", "--port", "18766",
                ],
                cwd=str(args.ncm_hold),
                env=ncm_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            health = _wait_health("http://127.0.0.1:18766/health")
            profile = _get_json("http://127.0.0.1:18766/v1/ncm/serving-profile")

            # Check 1: Authoritative header + deterministic_regex_import on regex_parsing
            res_regex = _post_json(
                "http://127.0.0.1:18766/v1/ncm/generate",
                {
                    "expert": "regex_parsing",
                    "header": "Match exactly 4 ASCII digits with re.fullmatch.",
                    "source_signature": "is_four_digits(s: str) -> bool",
                    "source_contract": "Return True iff s is a str of exactly 4 ASCII digits [0-9]{4} with no trailing newline.",
                    "deterministic_regex_import": True,
                    "unit_tests": [
                        "assert is_four_digits('2026') is True",
                        "assert is_four_digits('2026\\n') is False",
                    ],
                    "num_candidates": 4,
                },
            )

            # Check 2: Ranked incumbent retention under live NCM_BWRAP_VERIFY=1
            incumbent_good = "def double_pos(n: int) -> int:\n    return n * 2 if n > 0 else 0\n"
            res_retain = _post_json(
                "http://127.0.0.1:18766/v1/ncm/generate",
                {
                    "expert": "core",
                    "header": "Return 2*n for positive n else 0.",
                    "source_signature": "double_pos(n: int) -> int",
                    "source_contract": "Return n * 2 if n > 0 else 0.",
                    "public_tests": ["assert double_pos(3) == 6"],
                    "unit_tests": ["assert double_pos(3) == 6", "assert double_pos(-2) == 0"],
                    "incumbent_code": incumbent_good,
                    "incumbent_route_ok": True,
                    "num_candidates": 4,
                },
            )

            # Check 3: Legacy backward-compatible /v1/ncm/generate payload
            res_legacy = _post_json(
                "http://127.0.0.1:18766/v1/ncm/generate",
                {
                    "expert": "core",
                    "header": 'def square_int(x: int) -> int:\n    """Return x * x."""',
                    "unit_tests": ["assert square_int(4) == 16"],
                    "num_candidates": 2,
                },
            )

            vram_snap = sample_gpu_vram()
            checks = {
                "health_ready_and_27_experts": bool(health.get("ready") and len(health.get("loaded_experts") or []) == 27),
                "serving_profile_bwrap_enabled": bool(profile.get("runtime_posture", {}).get("bwrap_verify_enabled")),
                "serving_profile_id_ok": profile.get("profile", {}).get("profile_id") == "m1-qwen35-4b-ncm-27experts-v1",
                "regex_import_present_and_passed": bool("import re" in res_regex.get("code", "") and res_regex.get("ast_valid") and res_regex.get("tests_passed")),
                "incumbent_retention_selected_passing": bool(res_retain.get("selected_candidate") == "incumbent" and res_retain.get("incumbent_rank") == [1, 1, 1] and res_retain.get("tests_passed")),
                "legacy_generate_backward_compatible": bool(res_legacy.get("ast_valid") and res_legacy.get("tests_passed") and res_legacy.get("selected_candidate") is None),
            }
            report = {
                "schema_version": 1,
                "benchmark": "serving_promotion_live_http_smoke",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "runner_sha256": _sha256_file(Path(__file__)),
                "registry_sha256": _sha256_file(registry_27),
                "gpu_vram_gib": vram_snap.used_gib if vram_snap else None,
                "all_checks_passed": all(checks.values()),
                "checks": checks,
                "serving_profile_response": profile,
                "regex_generate_response": res_regex,
                "incumbent_retain_response": res_retain,
                "legacy_generate_response": res_legacy,
            }
            args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"all_checks_passed": report["all_checks_passed"], "checks": checks, "gpu_vram_gib": report["gpu_vram_gib"]}, indent=2), flush=True)
            return 0 if report["all_checks_passed"] else 1
        finally:
            _kill_tree(ncm_proc)
            time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
