"""
Phase 2 Trainer: Stage 1 Shared Multiscale VQ-VAE (`NCMTokenizerVQVAE`).
- Supports BF16 AMP on CUDA (RTX 5080 16GB) and CPU fallback.
- Evaluates Stop Gate 2 criteria:
  * Level-K token reconstruction accuracy >= 99.0%
  * Per-scale codebook perplexity > 70% of codebook_size
- Saves hash-locked `vq_shared_*.pt` checkpoint bundling `config` and `tokenizer_sha256`.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tokenizers import Tokenizer

from runtime.engine.loader import NCMModelRegistry, compute_file_sha256
from runtime.engine.models import NCMConfig, NCMTokenizerVQVAE, compute_codebook_perplexity
from training.dataset_collators import PAD_ID, Stage1VQVAECodeDataset, load_jsonl_records


def _safe_torch_save(payload: Dict, output_ckpt: Path) -> Path:
    """Saves checkpoint atomically with Windows lock-retry backoff; falls back to %TEMP% on drive OSError."""
    try:
        output_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_ckpt.with_suffix(output_ckpt.suffix + ".tmp")
        torch.save(payload, tmp_path)
        for attempt in range(5):
            try:
                tmp_path.replace(output_ckpt)
                return output_ckpt
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.3 * (attempt + 1))
        return output_ckpt
    except OSError as exc:
        backup_dir = Path(tempfile.gettempdir()) / "ncm_checkpoints_backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        fallback = backup_dir / output_ckpt.name
        torch.save(payload, fallback)
        print(f"[WARN] Primary save to {output_ckpt} failed ({exc}); saved backup to {fallback}")
        return fallback


@torch.no_grad()
def evaluate_stage1(model: NCMTokenizerVQVAE, loader: DataLoader, device: str) -> Dict:
    model.eval()
    total_correct = 0
    total_tokens = 0
    total_loss = 0.0
    batches = 0
    scale_codes: List[List[torch.Tensor]] = [[] for _ in model.cfg.scales]

    for batch in loader:
        batch = batch.to(device)
        z_hat, codes_list, _, commit_loss = model.encode_and_quantize(batch, use_nested_dropout=False)
        logits = model.decode_latents(z_hat)
        recon_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch.reshape(-1), ignore_index=PAD_ID)
        total_loss += float(recon_loss.item() + commit_loss.item())
        batches += 1

        preds = torch.argmax(logits, dim=-1)
        valid_mask = batch != PAD_ID
        total_correct += int((preds[valid_mask] == batch[valid_mask]).sum().item())
        total_tokens += int(valid_mask.sum().item())

        for k, r_k in enumerate(codes_list):
            scale_codes[k].append(r_k.cpu())

    recon_acc = total_correct / max(1, total_tokens)
    perplexities = {}
    for k, s in enumerate(model.cfg.scales):
        all_codes = torch.cat(scale_codes[k], dim=0) if scale_codes[k] else torch.empty(0, dtype=torch.long)
        perp = compute_codebook_perplexity(all_codes, model.cfg.codebook_size)
        perplexities[f"scale_{s}"] = round(perp, 2)

    min_perp_ratio = min(perplexities.values()) / max(1, model.cfg.codebook_size)
    return {
        "val_loss": round(total_loss / max(1, batches), 5),
        "recon_accuracy": round(recon_acc, 5),
        "perplexities": perplexities,
        "min_perplexity_ratio": round(min_perp_ratio, 4),
    }


def train_stage1_vqvae(
    jsonl_files: List[Path],
    tokenizer_path: Path,
    output_ckpt: Path,
    cfg: NCMConfig,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    device: str = "auto",
    legacy_replay: bool = False,
) -> Dict:
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    use_amp = resolved_device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    NCMModelRegistry.verify_tokenizer_contract(tokenizer)
    tok_sha = compute_file_sha256(tokenizer_path)
    cfg.vocab_size = tokenizer.get_vocab_size()

    records = load_jsonl_records(jsonl_files, legacy_replay=legacy_replay)
    if len(records) < 2:
        raise ValueError("Need at least 2 records to train/validate Stage 1 VQ-VAE.")

    dataset = Stage1VQVAECodeDataset(records, tokenizer, cfg.seq_len)
    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, train_size), shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, val_size), shuffle=False)

    model = NCMTokenizerVQVAE(cfg).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_epochs = min(3, max(1, epochs // 10))
    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    metrics = {}
    best_acc = -1.0
    best_state = None
    best_metrics = {}
    num_levels = len(cfg.scales)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            batch = batch.to(resolved_device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                z_hat, _, _, commit_loss = model.encode_and_quantize(batch, use_nested_dropout=True)
                logits = model.decode_latents(z_hat)
                recon_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    batch.reshape(-1),
                    ignore_index=PAD_ID,
                )
                loss = recon_loss + commit_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            metrics = evaluate_stage1(model, val_loader, resolved_device)
            if metrics["recon_accuracy"] >= best_acc:
                best_acc = metrics["recon_accuracy"]
                best_metrics = dict(metrics)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                _safe_torch_save(
                    {
                        "ncm_version": "2.1",
                        "stage": "stage1_vqvae",
                        "config": cfg.to_dict(),
                        "tokenizer_sha256": tok_sha,
                        "val_metrics": best_metrics,
                        "state_dict": best_state,
                    },
                    output_ckpt,
                )
            print(
                f"[Stage 1 Epoch {epoch:03d}/{epochs}] train_loss={running_loss / max(1, steps):.4f} "
                f"val_loss={metrics['val_loss']:.4f} recon_acc={metrics['recon_accuracy']:.4f} "
                f"min_perp_ratio={metrics['min_perplexity_ratio']:.4f}"
            )

    saved_to = _safe_torch_save(
        {
            "ncm_version": "2.1",
            "stage": "stage1_vqvae",
            "config": cfg.to_dict(),
            "tokenizer_sha256": tok_sha,
            "val_metrics": best_metrics or metrics,
            "state_dict": best_state if best_state is not None else model.state_dict(),
        },
        output_ckpt,
    )
    print(f"Saved best Stage 1 VQ-VAE (recon_acc={best_acc:.4f}) -> {saved_to}")
    return best_metrics or metrics


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 Shared Multiscale VQ-VAE.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--config", type=str, required=True, help="pool_a_config.json or pool_b_config.json")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--legacy-replay", action="store_true", help="reproduce a historical pre-contract run")
    args = parser.parse_args()

    raw_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ncm_cfg = NCMConfig.from_dict(raw_cfg)
    s1 = raw_cfg.get("stage1", {})
    hw = raw_cfg.get("hardware_profile", {})

    train_stage1_vqvae(
        jsonl_files=[Path(p) for p in args.inputs],
        tokenizer_path=Path(args.tokenizer),
        output_ckpt=Path(args.out),
        cfg=ncm_cfg,
        epochs=args.epochs or int(s1.get("epochs", 40)),
        batch_size=args.batch_size or int(hw.get("stage1_batch_size", 64)),
        lr=float(s1.get("lr", 3e-4)),
        weight_decay=float(s1.get("weight_decay", 0.01)),
        device=args.device,
        legacy_replay=args.legacy_replay,
    )


if __name__ == "__main__":
    main()
