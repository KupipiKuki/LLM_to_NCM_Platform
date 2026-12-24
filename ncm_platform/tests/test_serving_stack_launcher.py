"""Focused Unit Tests for the Unified Production Serving Stack Launcher."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.inference import NCMInferenceEngine  # noqa: E402
from runtime.engine.recovery_policy import load_serving_profile  # noqa: E402
from scripts.start_ncm_serving_stack import (  # noqa: E402
    SCOPED_MINISTRAL_PROFILE_ID,
    build_llama_command,
    build_ncm_command,
    compute_sha256,
    resolve_serving_profile_path,
    validate_profile_digests,
)


def test_build_ncm_command_enforces_production_posture() -> None:
    cmd, env = build_ncm_command(
        venv_python=Path("/venv/python.exe"),
        app_dir=Path("/repo/ncm_platform"),
        registry_path=Path("/hold/config/registry_v32_15b_27experts.json"),
        host="127.0.0.1",
        port=8765,
        base_env={"NCM_BENCHMARK_MODE": "1", "PATH": "/usr/bin"},
    )
    assert "runtime.server.api:create_app" in cmd
    assert "--factory" in cmd
    assert "--app-dir" in cmd
    assert env["NCM_BWRAP_VERIFY"] == "1"
    assert "NCM_BENCHMARK_MODE" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["USE_HUB_KERNELS"] == "0"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_build_llama_command_8k_and_64k_modes() -> None:
    prof = load_serving_profile()
    cmd_8k = build_llama_command(
        prof,
        llama_exe=Path("llama.exe"),
        gguf_path=Path("Qwen3.5-4B-Q4_K_M.gguf"),
        mode="8k",
        port=19932,
    )
    assert "--ctx-size" in cmd_8k
    assert cmd_8k[cmd_8k.index("--ctx-size") + 1] == "8192"
    assert cmd_8k[cmd_8k.index("--cache-type-k") + 1] == "q8_0"
    assert cmd_8k[cmd_8k.index("--cache-type-v") + 1] == "q8_0"
    assert cmd_8k[cmd_8k.index("--reasoning-budget") + 1] == "1024"
    assert "--jinja" in cmd_8k

    cmd_64k = build_llama_command(
        prof,
        llama_exe=Path("llama.exe"),
        gguf_path=Path("Qwen3.5-4B-Q4_K_M.gguf"),
        mode="64k",
        port=19932,
    )
    assert cmd_64k[cmd_64k.index("--ctx-size") + 1] == "73728"

    with pytest.raises(ValueError, match="Unsupported mode"):
        build_llama_command(prof, llama_exe=Path("llama.exe"), gguf_path=Path("x.gguf"), mode="128k")


def test_validate_profile_digests_passes_and_rejects_mismatch(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    reg = tmp_path / "registry.json"
    gguf.write_bytes(b"fake-gguf-bytes")
    reg.write_bytes(b'{"experts": {}}')

    fake_profile = {
        "profile_sha256": "a" * 64,
        "controller": {"model_sha256": hashlib.sha256(gguf.read_bytes()).hexdigest()},
        "ncm_runtime": {"registry_sha256": hashlib.sha256(reg.read_bytes()).hexdigest()},
    }
    res = validate_profile_digests(fake_profile, gguf_path=gguf, registry_path=reg)
    assert res["controller_gguf_sha256"] == fake_profile["controller"]["model_sha256"]
    assert res["registry_file_sha256"] == fake_profile["ncm_runtime"]["registry_sha256"]

    # Tampered GGUF must fail immediately
    gguf.write_bytes(b"tampered-gguf-bytes")
    with pytest.raises(ValueError, match="Controller GGUF SHA-256 mismatch"):
        validate_profile_digests(fake_profile, gguf_path=gguf, registry_path=reg)


def test_opt_in_scoped_profile_selection_vs_default() -> None:
    # Default path (no flag, unset env) must stay on unchanged m1 profile
    assert resolve_serving_profile_path(None, env={}) is None
    default_prof = load_serving_profile(resolve_serving_profile_path(None, env={}))
    assert default_prof["profile_id"] == "m1-qwen35-4b-ncm-27experts-v1"
    assert default_prof["ncm_runtime"]["registry_path"] == "config/registry_v32_15b_27experts.json"
    assert "cache_ram_mb" not in default_prof["controller"]
    assert "no_cache_idle_slots" not in default_prof["controller"]

    # Explicit opt-in via CLI flag or env var selects scoped m2 profile
    cli_path = resolve_serving_profile_path(SCOPED_MINISTRAL_PROFILE_ID, env={})
    env_path = resolve_serving_profile_path(None, env={"NCM_SERVING_PROFILE": SCOPED_MINISTRAL_PROFILE_ID})
    assert cli_path is not None and cli_path == env_path and cli_path.is_file()
    scoped_prof = load_serving_profile(cli_path)
    assert scoped_prof["profile_id"] == SCOPED_MINISTRAL_PROFILE_ID
    assert scoped_prof["architecture_label"] == "one_controller_planner_plus_26_ministral_specialists"
    assert scoped_prof["controller"]["model_sha256"] == "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
    assert scoped_prof["ncm_runtime"]["registry_sha256"] == "535733c723f2af9cc2c00a8934c7b962d0c5dcc80b64b96de8e0b760be49dab7"
    assert scoped_prof["ncm_runtime"]["expected_expert_count"] == 26
    assert scoped_prof["ncm_runtime"]["excluded_downstream_roles"] == ["task_planner_router"]

    with pytest.raises(ValueError, match="Unsupported serving profile"):
        resolve_serving_profile_path("nonexistent-profile", env={})


def test_scoped_profile_llama_command_matches_validated_flags() -> None:
    default_cmd = build_llama_command(
        load_serving_profile(),
        llama_exe=Path("llama.exe"),
        gguf_path=Path("Qwen3.5-4B-Q4_K_M.gguf"),
        mode="8k",
        port=19932,
    )
    assert "--cache-ram" not in default_cmd
    assert "--no-cache-idle-slots" not in default_cmd

    scoped_prof = load_serving_profile(resolve_serving_profile_path(SCOPED_MINISTRAL_PROFILE_ID, env={}))
    scoped_cmd = build_llama_command(
        scoped_prof,
        llama_exe=Path("llama.exe"),
        gguf_path=Path("Qwen3.5-4B-Q4_K_M.gguf"),
        mode="8k",
        port=19932,
    )
    assert scoped_cmd[scoped_cmd.index("--ctx-size") + 1] == "8192"
    assert scoped_cmd[scoped_cmd.index("--cache-type-k") + 1] == "q8_0"
    assert scoped_cmd[scoped_cmd.index("--cache-type-v") + 1] == "q8_0"
    assert scoped_cmd[scoped_cmd.index("--cache-ram") + 1] == "512"
    assert "--no-cache-idle-slots" in scoped_cmd
    assert scoped_cmd[scoped_cmd.index("--reasoning-budget") + 1] == "1024"
    assert "--jinja" in scoped_cmd


def test_promoted_registry_pin_gate_sha256() -> None:
    reg_path = ROOT_DIR / "config" / "registry_v32_15b_27experts.json"
    assert reg_path.is_file()
    assert compute_sha256(reg_path).lower() == "c5c1ab8c06465608f6614145e7a5b12dab0e12fc8f21dfec13fd414b21c72a79"


def test_route_expert_restored_fastapi_and_api_schema_routes() -> None:
    assert NCMInferenceEngine.route_expert("from fastapi import FastAPI\napp = FastAPI()\n@app.get('/ping')\n") == "fastapi_backend"
    assert NCMInferenceEngine.route_expert("from pydantic import BaseModel\nclass Payload(BaseModel):\n    id: int\n") == "api_schema_contracts"
