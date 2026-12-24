"""
Continual-Learning Replay Runner:
1. Exports verified runtime samples from `ncm_knowledge.db` for a target specialist.
2. Deduplicates and checks benchmark leakage against `benchmarks/*.jsonl`.
3. By default (`staged_only=True`), trains a staged candidate adapter into a new versioned
   directory WITHOUT overwriting `adapter_out_dir` and WITHOUT calling `/v1/ncm/reload`.
4. Live hot-reload is reserved for explicit opt-in (`staged_only=False` / `--allow-live-reload`).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

try:
    import httpx
except ImportError:  # pragma: no cover - optional in stdlib-only environments
    httpx = None

try:
    from data_pipeline.dedup_and_validate import dedup_and_validate_jsonl
except ImportError:  # pragma: no cover - optional when tokenizers is absent
    dedup_and_validate_jsonl = None

from runtime.telemetry.knowledge_db import NCMKnowledgeDB

try:
    from training.train_lora_specialist import train_lora_specialist
except ImportError:  # pragma: no cover - optional when torch/transformers/peft are absent
    train_lora_specialist = None


def run_continual_replay(
    expert: str,
    db_path: Path,
    base_train_jsonl: Path,
    adapter_out_dir: Path,
    base_model: str = "checkpoints/coder_05b/base",
    daemon_url: str = "http://127.0.0.1:8765",
    min_verified: int = 1,
    epochs: int = 1,
    device: str = "cuda",
    staged_only: bool = True,
    staged_output_dir: Optional[Path] = None,
    legacy_replay: bool = False,
) -> dict:
    pkg_root = Path(__file__).resolve().parents[1]

    def _resolve(p: Path) -> Path:
        return p if p.is_absolute() else (pkg_root / p)

    db_path = _resolve(db_path)
    base_train_jsonl = _resolve(base_train_jsonl)
    adapter_out_dir = _resolve(adapter_out_dir)
    base_model_path = Path(base_model)
    if not base_model_path.is_absolute() and (pkg_root / base_model_path).exists():
        base_model = str(pkg_root / base_model_path)

    db = NCMKnowledgeDB(db_path)
    resume_dir = adapter_out_dir if (adapter_out_dir / "adapter_config.json").exists() else None
    if staged_only:
        if staged_output_dir is not None:
            target_dir = _resolve(staged_output_dir)
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            target_dir = adapter_out_dir.parent / f"{adapter_out_dir.name}_staged_{stamp}"
        replay_dir = target_dir / "corpus"
    else:
        target_dir = adapter_out_dir
        replay_dir = pkg_root / "data" / "clean"
    target_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)

    replay_raw = replay_dir / f"{expert}_verified_replay_raw.jsonl"
    replay_clean = replay_dir / f"{expert}_verified_replay_clean.jsonl"

    exported = db.export_verified_jsonl(replay_raw, domain=expert)
    if exported < min_verified:
        return {"status": "skipped", "reason": f"Only {exported} verified samples (< {min_verified})", "expert": expert}

    benchmarks = sorted((pkg_root / "benchmarks").glob("*.jsonl"))
    dedup_stats = dedup_and_validate_jsonl(
        input_files=[base_train_jsonl, replay_raw] if base_train_jsonl.exists() else [replay_raw],
        output_jsonl=replay_clean,
        held_out_benchmarks=benchmarks,
    )

    train_stats = train_lora_specialist(
        expert_name=expert,
        jsonl_files=[replay_clean],
        output_dir=target_dir,
        base_model=base_model,
        max_samples=2000,
        epochs=epochs,
        batch_size=4,
        lr=5e-5 if resume_dir is not None else 2e-4,
        device=device,
        resume_adapter_dir=resume_dir,
        legacy_replay=legacy_replay,
    )

    reloaded = False
    if not staged_only:
        try:
            is_local = any(h in daemon_url for h in ("127.0.0.1", "localhost", "::1"))
            with httpx.Client(base_url=daemon_url, timeout=30.0, trust_env=not is_local) as client:
                r = client.post("/v1/ncm/reload")
                reloaded = r.status_code == 200
        except Exception:
            reloaded = False

    summary = {
        "status": "staged" if staged_only else "updated",
        "expert": expert,
        "staged_only": staged_only,
        "live_reload_bypassed": staged_only,
        "previous_adapter_dir": str(adapter_out_dir),
        "staged_adapter_dir": str(target_dir),
        "exported_verified": exported,
        "dedup_kept": dedup_stats["kept"],
        "train": train_stats,
        "daemon_reloaded": reloaded,
    }
    manifest_path = target_dir / "replay_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["replay_manifest_path"] = str(manifest_path)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run continual-learning replay from ncm_knowledge.db.")
    parser.add_argument("--expert", type=str, required=True)
    parser.add_argument("--db", type=str, default="ncm_knowledge.db")
    parser.add_argument("--base-train", type=str, required=True)
    parser.add_argument("--adapter-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="checkpoints/coder_05b/base")
    parser.add_argument("--daemon-url", type=str, default="http://127.0.0.1:8765")
    parser.add_argument("--min-verified", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--staged-output-dir", type=str, default=None)
    parser.add_argument(
        "--allow-live-reload",
        action="store_true",
        help="Bypass default staged-only behavior and overwrite/reload live adapter.",
    )
    parser.add_argument("--legacy-replay", action="store_true", help="reproduce a historical pre-contract run")
    args = parser.parse_args()

    run_continual_replay(
        expert=args.expert,
        db_path=Path(args.db),
        base_train_jsonl=Path(args.base_train),
        adapter_out_dir=Path(args.adapter_dir),
        base_model=args.base_model,
        daemon_url=args.daemon_url,
        min_verified=args.min_verified,
        epochs=args.epochs,
        device=args.device,
        staged_only=not args.allow_live_reload,
        staged_output_dir=Path(args.staged_output_dir) if args.staged_output_dir else None,
        legacy_replay=args.legacy_replay,
    )


if __name__ == "__main__":
    main()
