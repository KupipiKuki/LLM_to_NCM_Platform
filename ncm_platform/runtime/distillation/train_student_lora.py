"""Track 3A: Compressed-Reasoning PEFT LoRA Student Trainer (`Qwen2.5-Coder-1.5B-Instruct`).

Trains a compact 1.5B student orchestrator directly on the verified, zero-overlap compressed SFT
JSONL dataset (`distill_sft_train.jsonl` / `distill_sft_val.jsonl`) harvested from `Qwen3.5-4B`:
  - Masks cross-entropy loss strictly to the final assistant JSON tool-call tokens (`label = -100`
    on system/user/prior-turn tokens).
  - Trains `r=16, alpha=32` LoRA adapters on attention + MLP projections in `bfloat16` on CUDA
    (under 60 seconds on RTX 5080, ~3.5 GiB VRAM).
  - Saves the PEFT adapter + tokenizer + `training_summary.json` (with dataset SHA-256 bindings).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def _encode_example(tokenizer: Any, messages: List[Dict[str, str]], max_len: int = 1024) -> Tuple[List[int], List[int]]:
    """Encode ChatML conversation with loss masked (-100) everywhere except the final assistant reply."""
    prompt_msgs = messages[:-1]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    mask_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * mask_len + full_ids[mask_len:]
    return full_ids, labels


def _collate(batch: List[Tuple[List[int], List[int]]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_t = max(len(x[0]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for ids, lbl in batch:
        pad_n = max_t - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attn_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(lbl + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 3A PEFT LoRA Student Trainer (Qwen2.5-Coder-1.5B-Instruct).")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_raw = _load_jsonl(args.train_jsonl)
    val_raw = _load_jsonl(args.val_jsonl)
    train_enc = [_encode_example(tok, r["messages"]) for r in train_raw]
    val_enc = [_encode_example(tok, r["messages"]) for r in val_raw]

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_enc) / (args.batch_size * args.grad_accum)) * args.epochs)

    def _eval_loss() -> Optional[float]:
        if not val_enc:
            return None
        model.eval()
        losses = []
        with torch.inference_mode():
            for i in range(0, len(val_enc), args.batch_size):
                b = _collate(val_enc[i : i + args.batch_size], tok.pad_token_id)
                b = {k: v.to(device) for k, v in b.items()}
                out = model(**b)
                losses.append(float(out.loss.item()))
        return round(sum(losses) / max(1, len(losses)), 5)

    t0 = time.perf_counter()
    init_val_loss = _eval_loss()
    best_val_loss = init_val_loss if init_val_loss is not None else float("inf")
    best_epoch = 0
    adapter_dir = args.out_dir / "adapter"
    step = 0
    final_train_loss = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_enc)).tolist()
        opt.zero_grad()
        ep_losses = []
        for idx_i in range(0, len(perm), args.batch_size):
            batch_items = [train_enc[j] for j in perm[idx_i : idx_i + args.batch_size]]
            b = _collate(batch_items, tok.pad_token_id)
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss / float(args.grad_accum)
            loss.backward()
            ep_losses.append(float(loss.item() * args.grad_accum))
            if ((idx_i // args.batch_size) + 1) % args.grad_accum == 0 or (idx_i + args.batch_size) >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                step += 1
                lr_mult = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / float(total_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * max(0.05, lr_mult)
                opt.step()
                opt.zero_grad()
        final_train_loss = round(sum(ep_losses) / max(1, len(ep_losses)), 5)
        cur_val = _eval_loss()
        print(f"[ep {ep}/{args.epochs}] train_loss={final_train_loss} val_loss={cur_val}", flush=True)
        if cur_val is not None and cur_val < best_val_loss:
            best_val_loss = cur_val
            best_epoch = ep
            model.save_pretrained(str(adapter_dir))
            tok.save_pretrained(str(adapter_dir))

    train_wall_s = round(time.perf_counter() - t0, 2)
    if best_epoch == 0:
        model.save_pretrained(str(adapter_dir))
        tok.save_pretrained(str(adapter_dir))

    summary = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_model": args.base_model,
        "device": device,
        "train_jsonl": str(args.train_jsonl),
        "train_sha256": _sha256_file(args.train_jsonl),
        "val_jsonl": str(args.val_jsonl),
        "val_sha256": _sha256_file(args.val_jsonl),
        "train_examples": len(train_enc),
        "val_examples": len(val_enc),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
        "lora_r": args.lora_r,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "init_val_loss": init_val_loss,
        "final_train_loss": final_train_loss,
        "final_val_loss": _eval_loss(),
        "train_wall_s": train_wall_s,
        "adapter_dir": str(adapter_dir),
    }
    (args.out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
