"""Backbone-agnostic specialist QLoRA/LoRA trainer for the NCM replacement pilot.

Features:
- Loads any HF causal or multimodal-text backbone via `hf_backbone_utils.load_hf_backbone`
  with pinned `revision` and optional `4bit` NF4 double-quantization.
- Restricts LoRA targets cleanly to text decoder projections (skipping vision/audio towers).
- Masks loss strictly on prompt header tokens (`labels[:header_len] = -100`) and validates
  prompt/target tokenization boundaries.
- Enforces a matched optimizer update budget (`max_steps` or `epochs`), records exact
  examples and target tokens consumed, peak GPU VRAM, and peak host RSS.
- Saves the PEFT adapter + `training_summary.json` and immediately runs a save/reload
  verification pass.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.hf_backbone_utils import (
    load_hf_backbone,
    load_hf_tokenizer,
    resolve_lora_target_regex_or_list,
)


def get_host_rss_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def dir_sha256(directory: Path) -> str:
    h = hashlib.sha256()
    for fpath in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = fpath.relative_to(directory).as_posix()
        fh = hashlib.sha256(fpath.read_bytes()).hexdigest()
        h.update(f"{rel}:{fpath.stat().st_size}:{fh}\n".encode("utf-8"))
    return h.hexdigest()


class PilotHeaderCompletionDataset(Dataset):
    """Tokenizes (header -> body + EOS) pairs with strict prompt-masking and boundary check."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        max_len: int = 512,
    ) -> None:
        self.items: List[Tuple[List[int], List[int]]] = []
        self.boundary_exact_matches = 0
        self.total_target_tokens = 0

        bos_id = tokenizer.bos_token_id
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            eos_id = tokenizer.pad_token_id

        for rec in records:
            raw_hdr = str(rec["header"]).rstrip()
            full = str(rec["full_code"]).rstrip()
            hdr = raw_hdr + "\n"
            if full.startswith(raw_hdr):
                body = full[len(raw_hdr) :].lstrip("\r\n")
            else:
                body = full

            hdr_ids = tokenizer.encode(hdr, add_special_tokens=False)
            body_ids = tokenizer.encode(body, add_special_tokens=False)
            if eos_id is not None and (not body_ids or body_ids[-1] != eos_id):
                body_ids = body_ids + [int(eos_id)]

            # Check if full tokenization preserves header prefix cleanly
            full_ids_check = tokenizer.encode(hdr + body, add_special_tokens=False)
            if full_ids_check[: len(hdr_ids)] == hdr_ids:
                self.boundary_exact_matches += 1

            prefix = [int(bos_id)] if (bos_id is not None and (not hdr_ids or hdr_ids[0] != bos_id)) else []
            input_ids = (prefix + hdr_ids + body_ids)[:max_len]
            hdr_mask_len = len(prefix) + len(hdr_ids)
            labels = ([-100] * hdr_mask_len + body_ids)[:max_len]

            target_toks = sum(1 for t in labels if t != -100)
            if target_toks > 0:
                self.items.append((input_ids, labels))
                self.total_target_tokens += target_toks

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.items[idx]


def _collate(batch: List[Tuple[List[int], List[int]]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_t = max(len(x[0]) for x in batch)
    inp, lbl, attn = [], [], []
    for ids, labs in batch:
        pad_n = max_t - len(ids)
        inp.append(ids + [pad_id] * pad_n)
        lbl.append(labs + [-100] * pad_n)
        attn.append([1] * len(ids) + [0] * pad_n)
    return {
        "input_ids": torch.tensor(inp, dtype=torch.long),
        "labels": torch.tensor(lbl, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def train_pilot_adapter(
    *,
    expert_name: str,
    base_model: str,
    revision: Optional[str],
    train_jsonl: Path,
    val_jsonl: Optional[Path],
    output_dir: Path,
    quantization: str = "4bit",
    max_len: int = 512,
    epochs: int = 3,
    max_steps: int = 0,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 2e-4,
    lora_r: int = 16,
    seed: int = 42,
    device: str = "cuda",
    fix_mistral_regex: bool = False,
) -> Dict[str, Any]:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training

    t0 = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_records = load_jsonl(train_jsonl)
    val_records = load_jsonl(val_jsonl) if (val_jsonl and val_jsonl.exists()) else []

    tokenizer = load_hf_tokenizer(
        base_model,
        revision=revision,
        padding_side="right",
        fix_mistral_regex=fix_mistral_regex,
    )
    train_ds = PilotHeaderCompletionDataset(train_records, tokenizer, max_len=max_len)
    val_ds = PilotHeaderCompletionDataset(val_records, tokenizer, max_len=max_len) if val_records else None
    assert len(train_ds) > 0, "Empty training dataset after tokenization"

    model, config, model_cls_name = load_hf_backbone(
        base_model,
        device=device,
        quantization=quantization,
        revision=revision,
        attn_implementation="sdpa",
    )
    if str(quantization).lower() in ("4bit", "8bit"):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.config.use_cache = False

    target_modules = resolve_lora_target_regex_or_list(model)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    if str(quantization).lower() not in ("4bit", "8bit") and not getattr(model, "hf_device_map", None):
        model = model.to(device)

    model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        collate_fn=lambda b: _collate(b, tokenizer.pad_token_id),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=min(batch_size, len(val_ds)),
            shuffle=False,
            collate_fn=lambda b: _collate(b, tokenizer.pad_token_id),
        )
        if val_ds and len(val_ds) > 0
        else None
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, grad_accum)))
    total_opt_steps = max_steps if max_steps > 0 else (steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_opt_steps * 0.08))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    def _eval_val_loss() -> Optional[float]:
        if val_loader is None:
            return None
        model.eval()
        losses: List[float] = []
        with torch.inference_mode():
            for vb in val_loader:
                vb = {k: v.to(device) for k, v in vb.items()}
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_bf16):
                    losses.append(float(model(**vb).loss.item()))
        return round(sum(losses) / max(1, len(losses)), 5)

    init_val_loss = _eval_val_loss()
    best_val_loss = init_val_loss if init_val_loss is not None else float("inf")
    best_step = 0
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    opt_step = 0
    examples_consumed = 0
    target_tokens_consumed = 0
    last_train_loss = 0.0
    peak_host_rss_mb = get_host_rss_mb()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        micro_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for idx, batch in enumerate(loader, 1):
            bsz = int(batch["input_ids"].size(0))
            examples_consumed += bsz
            target_tokens_consumed += int((batch["labels"] != -100).sum().item())
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_bf16):
                out = model(**batch)
                loss_val = float(out.loss.item())
                loss = out.loss / float(grad_accum)
            loss.backward()
            running_loss += loss_val
            micro_steps += 1
            del out, loss

            if idx % grad_accum == 0 or idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                peak_host_rss_mb = max(peak_host_rss_mb, get_host_rss_mb())
                if max_steps > 0 and opt_step >= max_steps:
                    break

        last_train_loss = round(running_loss / max(1, micro_steps), 5)
        cur_val = _eval_val_loss()
        print(
            f"[{expert_name} ep={ep}/{epochs} opt_step={opt_step}/{total_opt_steps}] "
            f"train_loss={last_train_loss} val_loss={cur_val}",
            flush=True,
        )
        if cur_val is not None and cur_val < best_val_loss:
            best_val_loss = cur_val
            best_step = opt_step
            model.save_pretrained(str(adapter_dir))
        if max_steps > 0 and opt_step >= max_steps:
            break

    if best_step == 0:
        model.save_pretrained(str(adapter_dir))

    peak_gpu_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )
    peak_gpu_res_mb = (
        round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )
    wall_s = round(time.perf_counter() - t0, 2)

    # Clean up training model and verify save/reload cleanly
    del model, optimizer, scheduler, loader, val_loader
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    reload_ok = False
    reload_err: Optional[str] = None
    try:
        base_reload, _, _ = load_hf_backbone(
            base_model,
            device=device,
            quantization=quantization,
            revision=revision,
            attn_implementation="sdpa",
        )
        peft_reload = PeftModel.from_pretrained(base_reload, str(adapter_dir), adapter_name=expert_name, is_trainable=False)
        peft_reload.eval()
        with torch.inference_mode():
            tok_in = tokenizer("def f(x):\n", return_tensors="pt", add_special_tokens=False).to(device)
            _ = peft_reload(**tok_in)
        reload_ok = True
        del peft_reload, base_reload
    except Exception as exc:
        reload_err = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    adapter_bytes = sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file())
    summary = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expert": expert_name,
        "base_model": base_model,
        "revision": revision,
        "model_class": model_cls_name,
        "quantization": quantization,
        "fix_mistral_regex": bool(fix_mistral_regex),
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "target_modules": target_modules,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl) if val_jsonl else None,
        "train_examples_dataset": len(train_ds),
        "val_examples_dataset": len(val_ds) if val_ds else 0,
        "boundary_exact_match_rate": round(train_ds.boundary_exact_matches / max(1, len(train_records)), 4),
        "examples_consumed": examples_consumed,
        "target_tokens_consumed": target_tokens_consumed,
        "optimizer_steps": opt_step,
        "epochs_configured": epochs,
        "max_steps_configured": max_steps,
        "lr": lr,
        "seed": seed,
        "init_val_loss": init_val_loss,
        "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
        "best_step": best_step,
        "final_train_loss": last_train_loss,
        "wall_s": wall_s,
        "peak_gpu_alloc_mb": peak_gpu_alloc_mb,
        "peak_gpu_reserved_mb": peak_gpu_res_mb,
        "peak_host_rss_mb": peak_host_rss_mb,
        "adapter_dir": str(adapter_dir),
        "adapter_bytes": adapter_bytes,
        "adapter_sha256": dir_sha256(adapter_dir),
        "reload_verified": reload_ok,
        "reload_error": reload_err,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a specialist LoRA adapter on a candidate backbone.")
    parser.add_argument("--expert", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit", "native"), default="4bit")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fix-mistral-regex", action="store_true")
    args = parser.parse_args()

    summary = train_pilot_adapter(
        expert_name=args.expert,
        base_model=args.base_model,
        revision=args.revision,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.out_dir,
        quantization=args.quantization,
        max_len=args.max_len,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        seed=args.seed,
        device=args.device,
        fix_mistral_regex=args.fix_mistral_regex,
    )
    return 0 if summary["reload_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
