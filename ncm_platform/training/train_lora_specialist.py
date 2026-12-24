"""
Compact Pretrained Backbone LoRA Specialist Trainer (`Qwen/Qwen2.5-Coder-0.5B` BF16):
- Trains a lightweight per-domain LoRA adapter (~17 MB) on curated `.jsonl` datasets (`header` -> body).
- Masks loss strictly to completion body + `<|endoftext|>` (`labels[:header_len] = -100`) so 100% of
  gradient trains accurate function-body synthesis under our immutable header contract.
"""
import argparse
import gc
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from training.dataset_collators import load_jsonl_records


class HeaderCompletionLoraDataset(Dataset):
    def __init__(
        self,
        records: List[Dict],
        tokenizer,
        max_len: int = 512,
        fim_ratio: float = 0.0,
        seed: int = 42,
    ):
        self.items: List[Tuple[List[int], List[int]]] = []
        eos_id = tokenizer.eos_token_id
        eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        stop_id = eot_id if isinstance(eot_id, int) and eot_id >= 0 and eos_id != eot_id else eos_id
        # Prefer model eos_token_id so <|im_end|> or <|endoftext|> aligns with tokenizer.eos_token_id
        primary_eos = eos_id if eos_id is not None else stop_id
        rng = random.Random(seed)

        for rec in records:
            raw_hdr = rec["header"].rstrip()
            full = rec["full_code"].rstrip()
            if raw_hdr.endswith("Answer:") and full.startswith(raw_hdr + " "):
                hdr = raw_hdr
                body = full[len(raw_hdr) :]
            else:
                hdr = raw_hdr + "\n"
                if full.startswith(raw_hdr):
                    body = full[len(raw_hdr) :].lstrip("\r\n")
                else:
                    body = full

            is_logic = ("Reasoning:" in hdr) or ("Answer:" in hdr) or (rec.get("domain") == "logic_reasoner")
            body_lines = body.splitlines()
            if fim_ratio > 0.0 and (not is_logic) and len(body_lines) >= 4 and rng.random() < fim_ratio:
                span_len = rng.randint(1, min(3, len(body_lines) - 2))
                s_idx = rng.randint(0, len(body_lines) - span_len)
                e_idx = s_idx + span_len
                fim_prefix = hdr + ("\n".join(body_lines[:s_idx]) + "\n" if s_idx > 0 else "")
                fim_suffix = ("\n" if e_idx < len(body_lines) else "") + "\n".join(body_lines[e_idx:])
                fim_middle = "\n".join(body_lines[s_idx:e_idx])
                prompt_text = f"<|fim_prefix|>{fim_prefix}<|fim_suffix|>{fim_suffix}<|fim_middle|>"
                p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                m_ids = tokenizer.encode(fim_middle, add_special_tokens=False) + [primary_eos]
                input_ids = (p_ids + m_ids)[:max_len]
                labels = ([-100] * len(p_ids) + m_ids)[:max_len]
                if any(x != -100 for x in labels):
                    self.items.append((input_ids, labels))
                continue

            hdr_ids = tokenizer.encode(hdr, add_special_tokens=False)
            body_ids = tokenizer.encode(body, add_special_tokens=False) + [primary_eos]
            input_ids = (hdr_ids + body_ids)[:max_len]
            labels = ([-100] * len(hdr_ids) + body_ids)[:max_len]
            if any(x != -100 for x in labels):
                self.items.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.items[idx]


def _collate_pad(batch: List[Tuple[List[int], List[int]]], pad_id: int) -> Dict[str, torch.Tensor]:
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


def train_lora_specialist(
    expert_name: str,
    jsonl_files: List[Path],
    output_dir: Path,
    base_model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    max_samples: int = 3000,
    max_len: int = 512,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 2e-4,
    lora_r: int = 16,
    fim_ratio: float = 0.0,
    device: str = "cuda",
    resume_adapter_dir: Optional[Path] = None,
    quantization: str = "none",
    legacy_replay: bool = False,
) -> Dict:
    records = load_jsonl_records(jsonl_files, legacy_replay=legacy_replay)
    if not records:
        raise ValueError("No training records found")
    rng = random.Random(42)
    rng.shuffle(records)
    if max_samples > 0 and len(records) > max_samples:
        records = records[:max_samples]

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    quant_mode = str(quantization or "none").strip().lower()
    extra_load_kwargs: Dict[str, Any] = {}
    try:
        from transformers import PreTrainedModel

        if hasattr(PreTrainedModel, "set_use_kernels"):
            extra_load_kwargs["use_kernels"] = False
    except Exception:
        pass
    if quant_mode in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        bnb_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            if quant_mode == "4bit"
            else BitsAndBytesConfig(load_in_8bit=True)
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_cfg,
            device_map={"": device},
            trust_remote_code=False,
            **extra_load_kwargs,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, trust_remote_code=False, **extra_load_kwargs)
    model.config.use_cache = False

    resumed_from_existing = False
    if resume_adapter_dir is not None and (resume_adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(resume_adapter_dir), is_trainable=True)
        if quant_mode not in ("4bit", "8bit"):
            model = model.to(device)
        resumed_from_existing = True
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        if quant_mode not in ("4bit", "8bit"):
            model = model.to(device)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    dataset = HeaderCompletionLoraDataset(records, tokenizer, max_len=max_len, fim_ratio=fim_ratio)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        collate_fn=lambda b: _collate_pad(b, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * epochs) // max(1, grad_accum))
    warmup_steps = max(1, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    model.train()
    last_loss = 0.0
    for ep in range(1, epochs + 1):
        running = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for idx, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_bf16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            running += float(out.loss.item())
            del out, loss
            steps += 1
            if idx % grad_accum == 0 or idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if idx % 250 == 0:
                vram_gb = (
                    (torch.cuda.memory_reserved() / 1e9)
                    if (device.startswith("cuda") and torch.cuda.is_available())
                    else 0.0
                )
                print(
                    f"  [LoRA '{expert_name}' ep={ep}/{epochs} step={idx}/{len(loader)}] "
                    f"loss={running/steps:.4f} vram_res={vram_gb:.2f}GB",
                    flush=True,
                )
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        last_loss = running / max(1, steps)
        print(f"[LoRA '{expert_name}' Epoch {ep}/{epochs}] train_loss={last_loss:.4f} (n={len(dataset)})", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    print(f"Saved LoRA specialist '{expert_name}' -> {output_dir}", flush=True)
    n_records = len(dataset)
    del model, optimizer, scheduler, loader, dataset
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"expert": expert_name, "records": n_records, "final_loss": round(last_loss, 4)}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a compact Qwen2.5-Coder-0.5B LoRA specialist.")
    parser.add_argument("--expert", type=str, required=True)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--fim-ratio", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume-adapter-dir", type=str, default=None)
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit"), default="none")
    parser.add_argument("--legacy-replay", action="store_true", help="reproduce a historical pre-contract run")
    args = parser.parse_args()

    train_lora_specialist(
        expert_name=args.expert,
        jsonl_files=[Path(p) for p in args.inputs],
        output_dir=Path(args.out_dir),
        base_model=args.base_model,
        resume_adapter_dir=Path(args.resume_adapter_dir) if args.resume_adapter_dir else None,
        max_samples=args.max_samples,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        fim_ratio=args.fim_ratio,
        device=args.device,
        quantization=args.quantization,
        legacy_replay=args.legacy_replay,
    )


if __name__ == "__main__":
    main()
