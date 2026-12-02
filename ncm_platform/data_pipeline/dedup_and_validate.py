"""
Stop Gate 1 Dataset Validator:
- Exact + whitespace-normalized deduplication across `.jsonl` buckets.
- Benchmark contamination / leakage guard (asserts 0% overlap with held-out suites).
- Optional token-window ceiling audit against a trained `tokenizer.json` (<= seq_len after <EOS>).
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

from tokenizers import Tokenizer


def _normalize_code(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _fingerprint(text: str) -> str:
    return hashlib.sha256(_normalize_code(text).encode("utf-8")).hexdigest()


def dedup_and_validate_jsonl(
    input_files: List[Path],
    output_jsonl: Path,
    held_out_benchmarks: Optional[List[Path]] = None,
    tokenizer_path: Optional[Path] = None,
    seq_len: int = 256,
) -> Dict[str, int]:
    held_out_hashes: Set[str] = set()
    for bpath in held_out_benchmarks or []:
        if not bpath.exists():
            continue
        for line in bpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            for key in ("reference_code", "full_code", "header"):
                if item.get(key):
                    held_out_hashes.add(_fingerprint(item[key]))

    tokenizer = Tokenizer.from_file(str(tokenizer_path)) if tokenizer_path and tokenizer_path.exists() else None
    seen_hashes: Set[str] = set()
    stats = {
        "total_in": 0,
        "kept": 0,
        "duplicates_dropped": 0,
        "leakage_dropped": 0,
        "window_exceeded_dropped": 0,
        "invalid_dropped": 0,
    }

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for ipath in input_files:
            for line in ipath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                stats["total_in"] += 1
                rec = json.loads(line)
                code = rec.get("full_code", "")
                header = rec.get("header", "")
                if not isinstance(code, str) or not isinstance(header, str):
                    stats["invalid_dropped"] += 1
                    continue
                code = code.strip()
                header = header.strip()
                if not code or not header:
                    stats["invalid_dropped"] += 1
                    continue

                code_fp = _fingerprint(code)
                hdr_fp = _fingerprint(header)
                if code_fp in held_out_hashes or hdr_fp in held_out_hashes:
                    stats["leakage_dropped"] += 1
                    continue

                if code_fp in seen_hashes:
                    stats["duplicates_dropped"] += 1
                    continue

                if tokenizer is not None:
                    # +1 for <EOS> token
                    if len(tokenizer.encode(code).ids) + 1 > seq_len:
                        stats["window_exceeded_dropped"] += 1
                        continue

                seen_hashes.add(code_fp)
                fout.write(json.dumps(rec) + "\n")
                stats["kept"] += 1

    print(f"Dedup & Validation Summary: {stats}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Deduplicate, check leakage, and validate NCM window bounds.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--benchmarks", nargs="*", default=[])
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    args = parser.parse_args()

    dedup_and_validate_jsonl(
        input_files=[Path(p) for p in args.inputs],
        output_jsonl=Path(args.out),
        held_out_benchmarks=[Path(p) for p in args.benchmarks],
        tokenizer_path=Path(args.tokenizer) if args.tokenizer else None,
        seq_len=args.seq_len,
    )


if __name__ == "__main__":
    main()
