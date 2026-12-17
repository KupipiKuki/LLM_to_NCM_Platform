"""Focused Unit Tests for the Unified Production Serving Stack Launcher."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.recovery_policy import load_serving_profile  # noqa: E402
from scripts.start_ncm_serving_stack import (  # noqa: E402
    build_llama_command,
    build_ncm_command,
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
