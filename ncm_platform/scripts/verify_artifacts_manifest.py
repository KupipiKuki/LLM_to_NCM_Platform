"""
Artifact & Environment Manifest Generator/Verifier (`v3.2.0`):
- Generates a SHA-256 manifest of base checkpoints, adapters, and corpora configured in a registry.
- Strictly rejects incomplete artifact inventories by default (`strict=True`).
- Verifies provisioned environments and Python package availability cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
REQUIRED_MODULES = ("torch", "transformers", "peft", "yaml", "bitsandbytes", "fastapi", "uvicorn", "pydantic", "httpx")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(rel_or_abs: str, root_dir: Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root_dir / p).resolve()


def collect_environment_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {"python": sys.version.split()[0]}
    for mod_name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[mod_name] = None
    return versions


def build_manifest(
    registry_path: Path,
    root_dir: Path = ROOT_DIR,
    strict: bool = True,
) -> Dict[str, Any]:
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    files: Dict[str, Dict[str, Any]] = {}
    missing_artifacts: List[str] = []

    def _add_file(label: str, path: Path, required: bool = True) -> bool:
        if path.exists() and path.is_file():
            files[label] = {
                "path": str(path.relative_to(root_dir)) if path.is_relative_to(root_dir) else str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            return True
        if required:
            missing_artifacts.append(f"{label} ({path})")
        return False

    for pid, pool_cfg in reg.get("pools", {}).items():
        if not pool_cfg.get("enabled", True):
            continue
        if pool_cfg.get("base_model"):
            base_dir = _resolve(pool_cfg["base_model"], root_dir)
            if not base_dir.exists() or not base_dir.is_dir():
                missing_artifacts.append(f"pool:{pid}:base_model ({base_dir})")
                continue
            _add_file(f"pool:{pid}:config.json", base_dir / "config.json", required=True)
            tok_candidates = [base_dir / fn for fn in ("tokenizer.json", "vocab.json", "tokenizer.model") if (base_dir / fn).is_file()]
            if tok_candidates:
                for tp in tok_candidates:
                    _add_file(f"pool:{pid}:{tp.name}", tp, required=True)
            else:
                missing_artifacts.append(f"pool:{pid}:tokenizer ({base_dir / 'tokenizer.json'})")

            single_st = base_dir / "model.safetensors"
            sharded_st = sorted(base_dir.glob("model-*.safetensors"))
            single_bin = base_dir / "pytorch_model.bin"
            if single_st.is_file():
                _add_file(f"pool:{pid}:model.safetensors", single_st, required=True)
            elif sharded_st:
                idx_file = base_dir / "model.safetensors.index.json"
                _add_file(f"pool:{pid}:model.safetensors.index.json", idx_file, required=True)
                for shard in sharded_st:
                    _add_file(f"pool:{pid}:{shard.name}", shard, required=True)
            elif single_bin.is_file():
                _add_file(f"pool:{pid}:pytorch_model.bin", single_bin, required=True)
            else:
                missing_artifacts.append(f"pool:{pid}:weights ({base_dir / 'model.safetensors'})")
        elif pool_cfg.get("tokenizer_path"):
            _add_file(f"pool:{pid}:tokenizer", _resolve(pool_cfg["tokenizer_path"], root_dir), required=True)
            if pool_cfg.get("shared_vq_path"):
                _add_file(f"pool:{pid}:vq", _resolve(pool_cfg["shared_vq_path"], root_dir), required=True)

    for exp_name, meta in reg.get("experts", {}).items():
        if not meta.get("enabled", True):
            continue
        if meta.get("adapter_path"):
            ad_dir = _resolve(meta["adapter_path"], root_dir)
            if not ad_dir.exists() or not ad_dir.is_dir():
                missing_artifacts.append(f"expert:{exp_name}:adapter_dir ({ad_dir})")
                continue
            _add_file(f"expert:{exp_name}:adapter_config.json", ad_dir / "adapter_config.json", required=True)
            ad_st = ad_dir / "adapter_model.safetensors"
            ad_bin = ad_dir / "adapter_model.bin"
            if ad_st.is_file():
                _add_file(f"expert:{exp_name}:adapter_model.safetensors", ad_st, required=True)
            elif ad_bin.is_file():
                _add_file(f"expert:{exp_name}:adapter_model.bin", ad_bin, required=True)
            else:
                missing_artifacts.append(f"expert:{exp_name}:adapter_weights ({ad_st})")
        elif meta.get("checkpoint_path"):
            _add_file(f"expert:{exp_name}:checkpoint", _resolve(meta["checkpoint_path"], root_dir), required=True)

    if strict and missing_artifacts:
        preview = ", ".join(missing_artifacts[:8])
        more = f" (+{len(missing_artifacts) - 8} more)" if len(missing_artifacts) > 8 else ""
        raise FileNotFoundError(
            f"Incomplete artifact inventory ({len(missing_artifacts)} missing): {preview}{more}"
        )

    return {
        "runtime_version": reg.get("runtime_version"),
        "registry": str(registry_path.relative_to(root_dir)) if registry_path.is_relative_to(root_dir) else str(registry_path),
        "complete": len(missing_artifacts) == 0,
        "missing_artifacts": missing_artifacts,
        "environment": collect_environment_versions(),
        "artifacts": files,
    }


def verify_manifest(manifest_path: Path, root_dir: Path = ROOT_DIR) -> Dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    env_ok = {k: v is not None for k, v in collect_environment_versions().items()}
    missing_pkgs = [k for k, ok in env_ok.items() if not ok]
    mismatches: List[str] = []
    missing_files: List[str] = list(data.get("missing_artifacts", []))
    artifacts = data.get("artifacts", {})
    for label, entry in artifacts.items():
        p = _resolve(entry["path"], root_dir)
        if not p.exists():
            missing_files.append(f"{label} ({entry['path']})")
            continue
        if _sha256_file(p) != entry["sha256"]:
            mismatches.append(f"{label} ({entry['path']})")
    ok = (
        bool(data.get("complete", True))
        and len(artifacts) > 0
        and not missing_pkgs
        and not missing_files
        and not mismatches
    )
    return {
        "ok": ok,
        "missing_packages": missing_pkgs,
        "missing_files": missing_files,
        "sha256_mismatches": mismatches,
        "checked_artifacts": len(artifacts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify NCM artifact & environment manifest.")
    parser.add_argument("--registry", default="config/registry_v32_15b_27experts.json")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--verify", default=None, help="Path to manifest JSON to verify.")
    parser.add_argument("--out", default="config/artifacts_manifest.local.json")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow writing/printing a manifest even when referenced artifacts are missing.",
    )
    args = parser.parse_args()

    if args.verify:
        res = verify_manifest(_resolve(args.verify, ROOT_DIR), ROOT_DIR)
        print(json.dumps(res, indent=2))
        if not res["ok"]:
            sys.exit(1)
        return

    reg_path = _resolve(args.registry, ROOT_DIR)
    try:
        manifest = build_manifest(reg_path, ROOT_DIR, strict=not args.allow_incomplete)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.generate:
        out_path = _resolve(args.out, ROOT_DIR)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Wrote manifest ({len(manifest['artifacts'])} artifacts) -> {out_path}")
    else:
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
