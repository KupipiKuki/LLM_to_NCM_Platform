"""
Phase 5 Continual-Learning Replay Runner:
1. Exports verified runtime samples from `ncm_knowledge.db` for a target specialist.
2. Deduplicates and checks benchmark leakage against `benchmarks/*.jsonl`.
3. Incrementally fine-tunes the specialist's Qwen2.5-Coder-0.5B LoRA adapter.
4. Triggers live hot-reload (`POST /v1/ncm/reload`) on the running FastAPI daemon (`:8765`).
"""
import argparse
import json
from pathlib import Path
import httpx

from data_pipeline.dedup_and_validate import dedup_and_validate_jsonl
from runtime.telemetry.knowledge_db import NCMKnowledgeDB
from training.train_lora_specialist import train_lora_specialist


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
    replay_raw = pkg_root / "data" / "clean" / f"{expert}_verified_replay_raw.jsonl"
    replay_clean = pkg_root / "data" / "clean" / f"{expert}_verified_replay_clean.jsonl"
    replay_raw.parent.mkdir(parents=True, exist_ok=True)

    exported = db.export_verified_jsonl(replay_raw, domain=expert)
    if exported < min_verified:
        return {"status": "skipped", "reason": f"Only {exported} verified samples (< {min_verified})", "expert": expert}

    benchmarks = sorted((pkg_root / "benchmarks").glob("*.jsonl"))
    dedup_stats = dedup_and_validate_jsonl(
        input_files=[base_train_jsonl, replay_raw] if base_train_jsonl.exists() else [replay_raw],
        output_jsonl=replay_clean,
        held_out_benchmarks=benchmarks,
    )

    resume_dir = adapter_out_dir if (adapter_out_dir / "adapter_config.json").exists() else None
    train_stats = train_lora_specialist(
        expert_name=expert,
        jsonl_files=[replay_clean],
        output_dir=adapter_out_dir,
        base_model=base_model,
        max_samples=2000,
        epochs=epochs,
        batch_size=4,
        lr=5e-5 if resume_dir is not None else 2e-4,
        device=device,
        resume_adapter_dir=resume_dir,
    )

    reloaded = False
    try:
        is_local = any(h in daemon_url for h in ("127.0.0.1", "localhost", "::1"))
        with httpx.Client(base_url=daemon_url, timeout=30.0, trust_env=not is_local) as client:
            r = client.post("/v1/ncm/reload")
            reloaded = r.status_code == 200
    except Exception:
        reloaded = False

    summary = {
        "status": "updated",
        "expert": expert,
        "exported_verified": exported,
        "dedup_kept": dedup_stats["kept"],
        "train": train_stats,
        "daemon_reloaded": reloaded,
    }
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
    )


if __name__ == "__main__":
    main()
