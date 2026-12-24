"""Unified Production Serving Stack Launcher for `m1-qwen35-4b-ncm-27experts-v1` (v1.1-serving-promoted).

Reads `config/serving_profile_m1_qwen35_4b.json`, verifies pinned SHA-256 digests for both the
`Qwen3.5-4B-Q4_K_M.gguf` controller and the 27-expert NCM registry, and launches:
  1. Production FastAPI NCM specialist server (`runtime.server.api:create_app --factory`,
     `NCM_BWRAP_VERIFY=1`, `NCM_BENCHMARK_MODE` unset, 27 experts)
  2. Pinned `llama.exe serve` controller (`Qwen3.5-4B`, `ctx=8192` in `--mode 8k` or `ctx=73728`
     in `--mode 64k`, `q8_0` KV cache, `--reasoning-budget 1024`, `--jinja`)

Supports `--check-only` to perform a full startup + `/health` + `/v1/ncm/serving-profile` +
`llama /health` readiness check, write a startup receipt JSON, and tear down cleanly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
import urllib.request

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.recovery_policy import load_serving_profile  # noqa: E402

SCOPED_MINISTRAL_PROFILE_ID = "m2-qwen35-4b-ministral3-3b-26experts-scoped"
NAMED_SERVING_PROFILES: Dict[str, Optional[Path]] = {
    "default": None,
    "m1-qwen35-4b-ncm-27experts-v1": None,
    SCOPED_MINISTRAL_PROFILE_ID: ROOT_DIR / "config" / "serving_profile_m2_ministral3_3b_26experts_scoped.json",
}


def resolve_serving_profile_path(
    profile_name: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[Path]:
    """Resolve an explicit opt-in serving profile; returns None for the unchanged m1 default."""
    raw = profile_name
    if raw is None:
        source_env = os.environ if env is None else env
        raw = source_env.get("NCM_SERVING_PROFILE", "").strip() or None
    if raw is None:
        return None
    key = raw.strip()
    if key in NAMED_SERVING_PROFILES:
        return NAMED_SERVING_PROFILES[key]
    raise ValueError(
        f"Unsupported serving profile '{raw}': expected one of {sorted(NAMED_SERVING_PROFILES.keys())}"
    )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_controller_gguf(hf_hub: Path, gguf_name: str = "Qwen3.5-4B-Q4_K_M.gguf") -> Path:
    """Locate the pinned controller GGUF under the local HuggingFace hub cache."""
    snap_root = hf_hub / "models--unsloth--Qwen3.5-4B-GGUF" / "snapshots"
    if snap_root.is_dir():
        for p in sorted(snap_root.rglob("*.gguf")):
            if p.name == gguf_name:
                return p
        for p in sorted(snap_root.rglob("*.gguf")):
            if "mmproj" not in p.name.lower():
                return p
    raise FileNotFoundError(f"Pinned controller GGUF '{gguf_name}' not found under {snap_root}")


def validate_profile_digests(
    profile: Mapping[str, Any],
    *,
    gguf_path: Path,
    registry_path: Path,
) -> Dict[str, str]:
    """Verify raw SHA-256 digests of the controller GGUF and NCM registry against the promoted profile."""
    expected_gguf = str(profile["controller"]["model_sha256"]).lower()
    expected_reg = str(profile["ncm_runtime"]["registry_sha256"]).lower()

    actual_gguf = compute_sha256(gguf_path).lower()
    if actual_gguf != expected_gguf:
        raise ValueError(
            f"Controller GGUF SHA-256 mismatch for {gguf_path.name}: "
            f"expected {expected_gguf}, got {actual_gguf}"
        )

    actual_reg = compute_sha256(registry_path).lower()
    if actual_reg != expected_reg:
        raise ValueError(
            f"Registry SHA-256 mismatch for {registry_path.name}: "
            f"expected {expected_reg}, got {actual_reg}"
        )

    return {
        "controller_gguf_sha256": actual_gguf,
        "registry_file_sha256": actual_reg,
        "serving_profile_sha256": str(profile["profile_sha256"]),
    }


def build_ncm_command(
    *,
    venv_python: Path,
    app_dir: Path,
    registry_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    base_env: Optional[Mapping[str, str]] = None,
    controller_url: Optional[str] = None,
    controller_model: Optional[str] = None,
    controller_executor: Optional[str] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Construct the exact Sol-approved production FastAPI NCM command and environment."""
    cmd = [
        str(venv_python),
        "-B",
        "-m",
        "uvicorn",
        "runtime.server.api:create_app",
        "--factory",
        "--app-dir",
        str(app_dir),
        "--host",
        host,
        "--port",
        str(port),
    ]
    env = dict(os.environ if base_env is None else base_env)
    env.pop("NCM_BENCHMARK_MODE", None)
    env["NCM_REGISTRY_PATH"] = str(registry_path)
    env["NCM_BWRAP_VERIFY"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["USE_HUB_KERNELS"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(app_dir)
    if controller_url:
        env["NCM_CONTROLLER_PLANNER_URL"] = str(controller_url)
    if controller_model:
        env["NCM_CONTROLLER_PLANNER_MODEL"] = str(controller_model)
    if controller_executor:
        env["NCM_CONTROLLER_PLANNER_EXECUTOR"] = str(controller_executor)
    return cmd, env


def build_llama_command(
    profile: Mapping[str, Any],
    *,
    llama_exe: Path,
    gguf_path: Path,
    mode: str = "8k",
    host: str = "127.0.0.1",
    port: int = 19932,
) -> List[str]:
    """Construct the exact Sol-approved `llama.exe serve` command for 8K or 64K mode."""
    ctrl = profile["controller"]
    mode_norm = mode.strip().lower()
    if mode_norm == "8k":
        ctx_size = int(ctrl["default_ctx_size"])
    elif mode_norm == "64k":
        ctx_size = int(ctrl["long_context_ctx_size"])
    else:
        raise ValueError(f"Unsupported mode '{mode}': expected '8k' or '64k'")

    cmd = [
        str(llama_exe),
        "serve",
        "-m",
        str(gguf_path),
        "--alias",
        str(ctrl["model_alias"]),
        "--host",
        host,
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--cache-type-k",
        str(ctrl["cache_type_k"]),
        "--cache-type-v",
        str(ctrl["cache_type_v"]),
    ]
    if ctrl.get("cache_ram_mb") is not None:
        cmd.extend(["--cache-ram", str(int(ctrl["cache_ram_mb"]))])
    if bool(ctrl.get("no_cache_idle_slots", False)):
        cmd.append("--no-cache-idle-slots")
    cmd.extend([
        "--reasoning-budget",
        str(int(ctrl["reasoning_budget"])),
    ])
    if bool(ctrl.get("jinja_enabled", True)):
        cmd.append("--jinja")
    cmd.extend(["--log-colors", "off"])
    return cmd


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_json(url: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    with _opener().open(url, timeout=timeout_s) as resp:  # noqa: S310
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _wait_http(url: str, timeout_s: float = 180.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last = ""
    while time.perf_counter() < deadline:
        try:
            return _get_json(url, timeout_s=5.0)
        except Exception as exc:
            last = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for {url}: {last}")


def _kill_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the Sol-approved Qwen3.5-4B + NCM serving stack.")
    parser.add_argument(
        "--profile",
        default=None,
        choices=sorted(NAMED_SERVING_PROFILES.keys()),
        help="Optional opt-in serving profile (default: m1-qwen35-4b-ncm-27experts-v1; or set NCM_SERVING_PROFILE).",
    )
    parser.add_argument("--mode", choices=["8k", "64k"], default="8k", help="Context profile: 8k (8192) or 64k (73728).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--ncm-port", type=int, default=8765)
    parser.add_argument("--llama-port", type=int, default=19932)
    parser.add_argument("--ncm-hold", type=Path, default=Path(r"C:\Git\LLM_to_NCM_Platform-worktrees\2.5gb-model\ncm_platform"))
    parser.add_argument("--llama-exe", type=Path, default=Path(r"C:\Users\jmc53\AppData\Local\Microsoft\WindowsApps\llama.exe"))
    parser.add_argument("--hf-hub", type=Path, default=Path(r"C:\Users\jmc53\.cache\huggingface\hub"))
    parser.add_argument("--gguf-path", type=Path, default=None, help="Optional explicit path to Qwen3.5-4B-Q4_K_M.gguf.")
    parser.add_argument("--skip-digest-check", action="store_true", help="Skip startup SHA-256 verification (not recommended).")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for server logs (default: <ncm-hold>/logs).")
    parser.add_argument("--check-only", action="store_true", help="Start both servers, verify readiness & profile, then tear down.")
    parser.add_argument("--receipt-out", type=Path, default=None, help="Optional path to write startup readiness receipt JSON.")
    args = parser.parse_args()

    profile_path = resolve_serving_profile_path(args.profile)
    profile = load_serving_profile(profile_path)
    venv_py = args.ncm_hold / ".venv" / "Scripts" / "python.exe"
    raw_reg_path = Path(profile["ncm_runtime"]["registry_path"])
    registry_path = raw_reg_path if raw_reg_path.is_absolute() else (args.ncm_hold / raw_reg_path)
    gguf_path = args.gguf_path or find_controller_gguf(args.hf_hub, profile["controller"]["model_gguf"])

    digests: Dict[str, str] = {}
    if not args.skip_digest_check:
        print(f"Verifying pinned SHA-256 digests against {Path(profile['profile_path']).name}...", flush=True)
        digests = validate_profile_digests(profile, gguf_path=gguf_path, registry_path=registry_path)
        print("DIGESTS_VERIFIED: OK", flush=True)

    log_dir = args.log_dir or (args.ncm_hold / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    planner_executor = profile["controller"].get("planner_executor")
    llama_url = f"http://{args.host}:{args.llama_port}"
    ncm_cmd, ncm_env = build_ncm_command(
        venv_python=venv_py,
        app_dir=ROOT_DIR,
        registry_path=registry_path,
        host=args.host,
        port=args.ncm_port,
        controller_url=llama_url if planner_executor else None,
        controller_model=str(profile["controller"]["model_alias"]) if planner_executor else None,
        controller_executor=str(planner_executor) if planner_executor else None,
    )
    llama_cmd = build_llama_command(
        profile,
        llama_exe=args.llama_exe,
        gguf_path=gguf_path,
        mode=args.mode,
        host=args.host,
        port=args.llama_port,
    )

    ncm_url = f"http://{args.host}:{args.ncm_port}"
    llama_url = f"http://{args.host}:{args.llama_port}"

    ncm_log_fh = open(log_dir / f"ncm_serving_{args.mode}.log", "w", encoding="utf-8")
    llama_log_fh = open(log_dir / f"llama_serving_{args.mode}.log", "w", encoding="utf-8")
    ncm_proc: Optional[subprocess.Popen] = None
    llama_proc: Optional[subprocess.Popen] = None

    def _handle_sig(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        t0 = time.perf_counter()
        ncm_proc = subprocess.Popen(
            ncm_cmd,
            cwd=str(args.ncm_hold),
            env=ncm_env,
            stdout=ncm_log_fh,
            stderr=subprocess.STDOUT,
        )
        health = _wait_http(f"{ncm_url}/health", timeout_s=180.0)
        prof_resp = _get_json(f"{ncm_url}/v1/ncm/serving-profile")
        posture = prof_resp.get("runtime_posture") or {}
        expected_experts = int(profile["ncm_runtime"].get("expected_expert_count", 27))
        if not (health.get("ready") and len(health.get("loaded_experts") or []) == expected_experts):
            raise RuntimeError(f"NCM server not ready with {expected_experts} experts: {health}")
        if not (posture.get("bwrap_verify_enabled") is True and posture.get("benchmark_mode") is False):
            raise RuntimeError(f"NCM runtime posture mismatch: {posture}")

        llama_proc = subprocess.Popen(
            llama_cmd,
            stdout=llama_log_fh,
            stderr=subprocess.STDOUT,
        )
        llama_health = _wait_http(f"{llama_url}/health", timeout_s=180.0)
        startup_s = round(time.perf_counter() - t0, 2)

        receipt = {
            "schema_version": 1,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "profile_id": profile["profile_id"],
            "mode": args.mode,
            "ctx_size": int(profile["controller"]["default_ctx_size"] if args.mode == "8k" else profile["controller"]["long_context_ctx_size"]),
            "ncm_url": ncm_url,
            "llama_url": llama_url,
            "startup_wall_s": startup_s,
            "digests_verified": not args.skip_digest_check,
            "digests": digests,
            "ncm_experts_loaded": len(health.get("loaded_experts") or []),
            "ncm_posture": posture,
            "llama_health": llama_health,
        }
        if args.receipt_out:
            args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
            args.receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)

        if args.check_only:
            print("CHECK_ONLY_PASSED: tearing down cleanly.", flush=True)
            return 0

        print(f"STACK_LIVE ({args.mode}): NCM={ncm_url} | Controller={llama_url} (Ctrl+C to stop)", flush=True)
        while True:
            if ncm_proc.poll() is not None:
                raise RuntimeError(f"NCM server exited unexpectedly with code {ncm_proc.returncode}")
            if llama_proc.poll() is not None:
                raise RuntimeError(f"llama.exe server exited unexpectedly with code {llama_proc.returncode}")
            time.sleep(2.0)
    except KeyboardInterrupt:
        print("Shutting down serving stack...", flush=True)
        return 0
    finally:
        _kill_tree(llama_proc)
        _kill_tree(ncm_proc)
        llama_log_fh.close()
        ncm_log_fh.close()
        time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
