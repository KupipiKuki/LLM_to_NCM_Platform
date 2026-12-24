"""
Phase 3 Trainer: Stage 2 Specialist Generator (`NCMGenerator`).
- Loads frozen Stage 1 VQ-VAE (`vq_shared_*.pt`) and verifies SHA-256 tokenizer lock.
- Supports training base specialist (`ncm-py-core`) from scratch OR transfer fine-tuning
  domain specialists (`--init-from checkpoints/pool_a/ncm_py_core.pt` + `--replay-jsonl` 20% replay).
- Uses mixed conditioning (60% Header Completion / 40% Random Span Infilling) and BF16 AMP.
- Exports hash-locked checkpoint with `tokenizer_sha256` and `vq_sha256`.
"""
import argparse
import json
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tokenizers import Tokenizer

from runtime.engine.loader import NCMModelRegistry, compute_file_sha256
from runtime.engine.models import NCMConfig, NCMGenerator, NCMTokenizerVQVAE
from training.dataset_collators import PAD_ID, Stage2ConditionedDataset, load_jsonl_records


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


def _weighted_multiscale_and_causal_loss(
    gen: NCMGenerator,
    vq: NCMTokenizerVQVAE,
    cond_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    codes_list: List[torch.Tensor],
    z_hat_history: List[torch.Tensor],
    z_hat_gt: torch.Tensor,
    cfg: NCMConfig,
    label_smoothing: float,
    scheduled_sampling: bool = True,
    pad_weight: float = 0.15,
    latent_dropout_p: float = 0.30,
) -> torch.Tensor:
    B, L = cond_tokens.shape
    cond_memory = gen.encode_condition(cond_tokens)
    active_full = (target_tokens != PAD_ID).float().unsqueeze(1)  # (B, 1, L)
    total_vq_loss = torch.zeros((), device=cond_tokens.device, dtype=torch.float32)

    # Always roll out z_hat_roll autoregressively across scales (zero ground-truth z_hat_history leakage)
    z_hat_roll = torch.zeros((B, L, cfg.dim), device=cond_tokens.device, dtype=z_hat_gt.dtype)
    for k, l_k in enumerate(cfg.scales):
        logits_k = gen.forward_level(z_hat_roll, cond_tokens, k, vq, cond_memory=cond_memory)
        target_r_k = codes_list[k]
        per_pos = F.cross_entropy(
            logits_k.reshape(-1, cfg.codebook_size),
            target_r_k.reshape(-1),
            label_smoothing=label_smoothing,
            reduction="none",
        ).view(B, l_k)

        if l_k == cfg.seq_len:
            active_k = active_full.squeeze(1)
        else:
            active_k = (F.adaptive_max_pool1d(active_full, l_k).squeeze(1) > 0.0).float()
        weights_k = pad_weight + (1.0 - pad_weight) * active_k
        scale_loss = (per_pos * weights_k).sum() / weights_k.sum().clamp_min(1.0)
        total_vq_loss = total_vq_loss + scale_loss

        probs_k = F.softmax(logits_k, dim=-1)
        soft_e_k = probs_k @ vq.codebooks[k].weight.to(probs_k.dtype)
        hard_e_k = F.embedding(torch.argmax(logits_k, dim=-1), vq.codebooks[k].weight).to(probs_k.dtype)
        ste_e_k = hard_e_k + (soft_e_k - soft_e_k.detach())
        z_hat_roll = z_hat_roll + vq.upsample(ste_e_k, k)

    vq_loss = total_vq_loss / len(cfg.scales)

    # Latent plan dropout forces causal_blocks to ground directly on cond_memory rather than over-relying on z_hat
    if gen.training and latent_dropout_p > 0.0 and random.random() < latent_dropout_p:
        z_hat_for_causal = torch.zeros_like(z_hat_roll)
    else:
        z_hat_for_causal = z_hat_roll

    causal_logits = gen.forward_causal_tokens(target_tokens[:, :-1], z_hat_for_causal, cond_memory)
    shifted_targets = target_tokens[:, 1:].clone()
    # Ignore unmasked header/suffix positions & PAD_ID so 100% of causal gradient trains masked body + <EOS>
    shifted_targets[(cond_tokens[:, 1:] != 0) | (shifted_targets == PAD_ID)] = -100
    if (shifted_targets != -100).any():
        causal_loss = F.cross_entropy(
            causal_logits.reshape(-1, cfg.vocab_size),
            shifted_targets.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )
    else:
        causal_loss = torch.zeros((), device=cond_tokens.device, dtype=torch.float32)

    return 0.5 * vq_loss + causal_loss


def train_stage2_specialist(
    expert_name: str,
    domain_jsonl_files: List[Path],
    tokenizer_path: Path,
    vq_ckpt_path: Path,
    output_ckpt: Path,
    init_from_ckpt: Optional[Path] = None,
    replay_jsonl_files: Optional[List[Path]] = None,
    replay_ratio: float = 0.20,
    header_completion_ratio: float = 0.60,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.05,
    device: str = "auto",
    legacy_replay: bool = False,
) -> Dict:
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    use_amp = resolved_device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Audit tokenizer & frozen Stage 1 VQ-VAE
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    NCMModelRegistry.verify_tokenizer_contract(tokenizer)
    tok_sha = compute_file_sha256(tokenizer_path)
    vq_sha = compute_file_sha256(vq_ckpt_path)

    vq_ckpt = torch.load(vq_ckpt_path, map_location=resolved_device, weights_only=True)
    if vq_ckpt.get("tokenizer_sha256") != tok_sha:
        raise RuntimeError("Stage 1 VQ-VAE tokenizer_sha256 mismatch against provided tokenizer.json")

    cfg = NCMConfig.from_dict(vq_ckpt["config"])
    vq = NCMTokenizerVQVAE(cfg).to(resolved_device)
    vq.load_state_dict(vq_ckpt["state_dict"])
    vq.eval()
    for p in vq.parameters():
        p.requires_grad_(False)

    # 2. Build Stage 2 Generator (optionally cloning base specialist weights)
    gen = NCMGenerator(cfg).to(resolved_device)
    if init_from_ckpt is not None:
        base_ckpt = torch.load(init_from_ckpt, map_location=resolved_device, weights_only=True)
        if base_ckpt.get("vq_sha256") != vq_sha:
            raise RuntimeError(f"Base checkpoint {init_from_ckpt} was trained on a different Stage 1 VQ-VAE.")
        gen.load_state_dict(base_ckpt["state_dict"])
        print(f"Initialized '{expert_name}' from base specialist weights: {init_from_ckpt}")

    # 3. Deterministic 90/10 domain-only validation split BEFORE mixing replay records into train_ds
    domain_records = load_jsonl_records(domain_jsonl_files, legacy_replay=legacy_replay)
    replay_records = load_jsonl_records(replay_jsonl_files, legacy_replay=legacy_replay) if replay_jsonl_files else None
    rng = random.Random(42)
    shuffled_domain = list(domain_records)
    rng.shuffle(shuffled_domain)

    val_size = max(1, int(len(shuffled_domain) * 0.1)) if len(shuffled_domain) >= 10 else 0
    if val_size > 0:
        val_domain_records = shuffled_domain[:val_size]
        train_domain_records = shuffled_domain[val_size:]
    else:
        val_domain_records = []
        train_domain_records = shuffled_domain

    train_ds = Stage2ConditionedDataset(
        domain_records=train_domain_records,
        tokenizer=tokenizer,
        seq_len=cfg.seq_len,
        replay_records=replay_records,
        replay_ratio=replay_ratio if replay_records else 0.0,
        header_completion_ratio=header_completion_ratio,
    )
    val_ds = (
        Stage2ConditionedDataset(
            domain_records=val_domain_records,
            tokenizer=tokenizer,
            seq_len=cfg.seq_len,
            replay_records=None,
            replay_ratio=0.0,
            header_completion_ratio=1.0,
        )
        if val_domain_records
        else None
    )

    loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False) if val_ds is not None else None

    # Exclude 1D parameters (plan_gate, LayerNorm, biases) and embeddings from weight decay
    decay_params, no_decay_params = [], []
    for name, param in gen.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "emb" in name or "norm" in name or "bias" in name or "plan_gate" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    warmup_epochs = min(3, max(1, epochs // 10))
    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    last_loss = 0.0
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        gen.train()
        running_loss = 0.0
        steps = 0

        for cond_tokens, target_tokens in loader:
            cond_tokens = cond_tokens.to(resolved_device)
            target_tokens = target_tokens.to(resolved_device)

            with torch.no_grad():
                z_hat_gt, codes_list, z_hat_history, _ = vq.encode_and_quantize(target_tokens, use_nested_dropout=False)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss = _weighted_multiscale_and_causal_loss(
                    gen, vq, cond_tokens, target_tokens, codes_list, z_hat_history, z_hat_gt, cfg,
                    label_smoothing=label_smoothing, scheduled_sampling=True, latent_dropout_p=0.15,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            optimizer.step()
            if hasattr(gen, "plan_gate"):
                gen.plan_gate.data.clamp_(min=0.15, max=2.0)
            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        last_loss = running_loss / max(1, steps)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            val_msg = ""
            if val_loader is not None:
                gen.eval()
                v_loss, v_steps = 0.0, 0
                with torch.no_grad():
                    for c_tok, t_tok in val_loader:
                        c_tok, t_tok = c_tok.to(resolved_device), t_tok.to(resolved_device)
                        z_gt, clist, zhist, _ = vq.encode_and_quantize(t_tok, use_nested_dropout=False)
                        v_loss += float(
                            _weighted_multiscale_and_causal_loss(
                                gen, vq, c_tok, t_tok, clist, zhist, z_gt, cfg,
                                label_smoothing=0.0, scheduled_sampling=True,
                            ).item()
                        )
                        v_steps += 1
                avg_val = v_loss / max(1, v_steps)
                val_msg = f" val_loss={avg_val:.4f}"
                if avg_val < best_val_loss:
                    best_val_loss = avg_val
                    best_state = {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}
                    _safe_torch_save(
                        {
                            "ncm_version": "2.1",
                            "stage": "stage2_generator",
                            "expert_name": expert_name,
                            "config": cfg.to_dict(),
                            "tokenizer_sha256": tok_sha,
                            "vq_sha256": vq_sha,
                            "final_train_loss": round(last_loss, 5),
                            "best_val_loss": round(best_val_loss, 5),
                            "state_dict": best_state,
                        },
                        output_ckpt,
                    )
            print(f"[Stage 2 '{expert_name}' Epoch {epoch:03d}/{epochs}] train_loss={last_loss:.4f}{val_msg}")

    saved_to = _safe_torch_save(
        {
            "ncm_version": "2.1",
            "stage": "stage2_generator",
            "expert_name": expert_name,
            "config": cfg.to_dict(),
            "tokenizer_sha256": tok_sha,
            "vq_sha256": vq_sha,
            "final_train_loss": round(last_loss, 5),
            "best_val_loss": round(best_val_loss, 5) if best_state is not None else None,
            "state_dict": best_state if best_state is not None else gen.state_dict(),
        },
        output_ckpt,
    )
    print(f"Saved hash-locked Stage 2 specialist '{expert_name}' -> {saved_to}")
    return {"expert_name": expert_name, "final_train_loss": round(last_loss, 5), "records": len(train_ds)}


def main():
    parser = argparse.ArgumentParser(description="Train or transfer fine-tune a Stage 2 NCM specialist.")
    parser.add_argument("--expert", type=str, required=True)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--replay", nargs="*", default=[])
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--vq-ckpt", type=str, required=True)
    parser.add_argument("--init-from", type=str, default=None, help="Base specialist checkpoint for transfer fine-tuning")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--legacy-replay", action="store_true", help="reproduce a historical pre-contract run")
    args = parser.parse_args()

    s2, hw = {}, {}
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        s2 = raw.get("stage2", {})
        hw = raw.get("hardware_profile", {})

    lr = float(s2.get("transfer_lr", 1.5e-4) if args.init_from else s2.get("lr", 3e-4))
    train_stage2_specialist(
        expert_name=args.expert,
        domain_jsonl_files=[Path(p) for p in args.inputs],
        tokenizer_path=Path(args.tokenizer),
        vq_ckpt_path=Path(args.vq_ckpt),
        output_ckpt=Path(args.out),
        init_from_ckpt=Path(args.init_from) if args.init_from else None,
        replay_jsonl_files=[Path(p) for p in args.replay] if args.replay else None,
        replay_ratio=float(s2.get("replay_ratio", 0.20)),
        header_completion_ratio=float(s2.get("header_completion_ratio", 0.60)),
        epochs=args.epochs or int(s2.get("epochs", 30)),
        batch_size=args.batch_size or int(hw.get("stage2_batch_size", 64)),
        lr=lr,
        weight_decay=float(s2.get("weight_decay", 0.01)),
        label_smoothing=float(s2.get("label_smoothing", 0.05)),
        device=args.device,
        legacy_replay=args.legacy_replay,
    )


if __name__ == "__main__":
    main()
