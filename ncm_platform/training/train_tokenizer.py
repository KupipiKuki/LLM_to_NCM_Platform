"""
Phase 2 Tokenizer Trainer:
Trains a shared Byte-Level BPE tokenizer from `.jsonl` datasets with strictly locked
special token IDs: `<MASK> == 0`, `<PAD> == 1`, `<EOS> == 2`, plus domain routing tags.
"""
import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict, List

from tokenizers import ByteLevelBPETokenizer

from runtime.engine.loader import compute_file_sha256


DEFAULT_SPECIAL_TOKENS = [
    "<MASK>",
    "<PAD>",
    "<EOS>",
    "<CALL_SCIMATH>",
    "<CALL_PANDAS>",
    "<CALL_PWR>",
    "<END_CALL>",
]


def train_locked_bpe_tokenizer(
    jsonl_files: List[Path],
    output_path: Path,
    vocab_size: int = 8192,
    min_frequency: int = 2,
    special_tokens: List[str] = DEFAULT_SPECIAL_TOKENS,
) -> Dict:
    if special_tokens[:3] != ["<MASK>", "<PAD>", "<EOS>"]:
        raise ValueError("special_tokens must start with ['<MASK>', '<PAD>', '<EOS>']")

    corpus_lines: List[str] = []
    for jf in jsonl_files:
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            code = rec.get("full_code", "").strip()
            if code:
                corpus_lines.append(code + "\n<EOS>\n")

    if not corpus_lines:
        raise ValueError("No non-empty `full_code` records found in input .jsonl files.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("".join(corpus_lines))
        tmp_corpus = Path(tf.name)

    try:
        bpe = ByteLevelBPETokenizer()
        bpe.train(
            files=[str(tmp_corpus)],
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
        )
        bpe.save(str(output_path))
    finally:
        if tmp_corpus.exists():
            tmp_corpus.unlink()

    # Stop Gate 0 / 2 Special Token ID Lock Audit
    assert bpe.token_to_id("<MASK>") == 0, "Contract violation: <MASK> != 0"
    assert bpe.token_to_id("<PAD>") == 1, "Contract violation: <PAD> != 1"
    assert bpe.token_to_id("<EOS>") == 2, "Contract violation: <EOS> != 2"

    tok_sha = compute_file_sha256(output_path)
    summary = {
        "tokenizer_path": str(output_path),
        "vocab_size": bpe.get_vocab_size(),
        "records_used": len(corpus_lines),
        "tokenizer_sha256": tok_sha,
    }
    print(f"Trained & Verified Tokenizer: {json.dumps(summary, indent=2)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train a locked NCM Byte-Level BPE tokenizer.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input .jsonl dataset files")
    parser.add_argument("--config", type=str, default=None, help="Optional pool_a_config.json / pool_b_config.json")
    parser.add_argument("--out", type=str, required=True, help="Output tokenizer.json path")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    vocab_size = args.vocab_size
    special_tokens = DEFAULT_SPECIAL_TOKENS
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        vocab_size = int(cfg.get("vocab_size", vocab_size))
        special_tokens = cfg.get("special_tokens", special_tokens)

    train_locked_bpe_tokenizer(
        jsonl_files=[Path(p) for p in args.inputs],
        output_path=Path(args.out),
        vocab_size=vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=special_tokens,
    )


if __name__ == "__main__":
    main()
