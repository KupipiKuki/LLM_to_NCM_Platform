"""
PyTorch Datasets & Collators for Stage 1 (VQ-VAE) and Stage 2 (NCM Specialist Generator):
- Stage 1: Encodes `full_code` + `<EOS>` (ID 2), pads with `<PAD>` (ID 1) to `seq_len`.
- Stage 2: Mixed conditioning:
  * 60% Header Completion: `header` unmasked, body masked with `<MASK>` (ID 0).
  * 40% Random Span Infilling: ~35% structural anchors retained, remainder masked with `0`.
  * Supports 80% domain + 20% base replay mixing for transfer fine-tuning.
"""
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer

from runtime.io_contract import validate_training_io


MASK_ID = 0
PAD_ID = 1
EOS_ID = 2


def load_jsonl_records(paths: List[Path], *, legacy_replay: bool = False) -> List[Dict]:
    records: List[Dict] = []
    for p in paths:
        for number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"{p}:{number}: expected a record object")
            if rec.get("full_code", "").strip() and rec.get("header", "").strip():
                if rec.get("io_contract") is not None or not legacy_replay:
                    try:
                        validate_training_io(rec)
                    except ValueError as exc:
                        raise ValueError(f"{p}:{number}: {exc}") from exc
                records.append(rec)
            elif not legacy_replay:
                raise ValueError(f"{p}:{number}: expected header and full_code")
    return records


def encode_padded_sequence(tokenizer: Tokenizer, text: str, seq_len: int) -> List[int]:
    ids = tokenizer.encode(text).ids[: seq_len - 1]
    ids.append(EOS_ID)
    if len(ids) < seq_len:
        ids.extend([PAD_ID] * (seq_len - len(ids)))
    return ids


class Stage1VQVAECodeDataset(Dataset):
    def __init__(self, records: List[Dict], tokenizer: Tokenizer, seq_len: int):
        self.seq_len = seq_len
        self.samples: List[List[int]] = [
            encode_padded_sequence(tokenizer, r["full_code"], seq_len) for r in records
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.samples[idx], dtype=torch.long)


class Stage2ConditionedDataset(Dataset):
    def __init__(
        self,
        domain_records: List[Dict],
        tokenizer: Tokenizer,
        seq_len: int,
        replay_records: Optional[List[Dict]] = None,
        replay_ratio: float = 0.20,
        header_completion_ratio: float = 1.0,
        infill_anchor_ratio: float = 0.25,
    ):
        self.seq_len = seq_len
        self.header_completion_ratio = header_completion_ratio
        self.infill_anchor_ratio = infill_anchor_ratio

        combined = list(domain_records)
        if replay_records and replay_ratio > 0.0:
            target_replay = max(1, int(len(domain_records) * (replay_ratio / max(1e-6, 1.0 - replay_ratio))))
            sampled_replay = [random.choice(replay_records) for _ in range(target_replay)]
            combined.extend(sampled_replay)

        self.items: List[Tuple[List[int], int]] = []
        for rec in combined:
            hdr_raw = rec["header"]
            full_raw = rec["full_code"]
            if full_raw.startswith(hdr_raw):
                hdr_ids = tokenizer.encode(hdr_raw.rstrip() + "\n").ids
                body_str = full_raw[len(hdr_raw):].lstrip("\r\n")
                body_ids = tokenizer.encode(body_str).ids
                ids = (hdr_ids + body_ids)[: seq_len - 1]
                ids.append(EOS_ID)
                if len(ids) < seq_len:
                    ids.extend([PAD_ID] * (seq_len - len(ids)))
                target_ids = ids
                header_len = min(len(hdr_ids), seq_len - 8)
            else:
                target_ids = encode_padded_sequence(tokenizer, full_raw, seq_len)
                header_len = min(len(tokenizer.encode(hdr_raw.rstrip() + "\n").ids), seq_len - 8)
            self.items.append((target_ids, max(1, header_len)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        target_ids, header_len = self.items[idx]
        target = torch.tensor(target_ids, dtype=torch.long)
        cond = torch.zeros(self.seq_len, dtype=torch.long)  # 0 == <MASK>

        if random.random() < self.header_completion_ratio:
            # Pure Header Completion: unmask signature + docstring only, mask entire body
            cond[:header_len] = target[:header_len]
        else:
            # Contiguous Suffix Infilling (never scattered random body leaks)
            cond[:header_len] = target[:header_len]
            eos_positions = (target == EOS_ID).nonzero(as_tuple=False)
            seq_end = int(eos_positions[0].item()) if eos_positions.numel() > 0 else self.seq_len
            body_len = max(0, seq_end - header_len)
            suffix_len = int(body_len * self.infill_anchor_ratio)
            if suffix_len >= 4:
                suffix_start = seq_end - suffix_len
                cond[suffix_start:seq_end] = target[suffix_start:seq_end]

        return cond, target
