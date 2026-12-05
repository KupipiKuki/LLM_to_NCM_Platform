"""Shared lightweight offline test fixtures enabling clean-clone test execution without ignored artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_synthetic_test_tokenizer() -> Any:
    """Builds a minimal in-memory BPE PreTrainedTokenizerFast compatible with Qwen2Config & save_pretrained."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=256,
        min_frequency=1,
        special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    )
    corpus = [
        "def add(a, b): return a + b",
        "def f(x): return x * 2",
        "def rolling_max(xs): return xs",
        "from typing import List, Dict, Optional",
        "Question: What is 1+1? Answer: 2",
        "A. option B. option C. option D. option",
        "user assistant system Reasoning: Step 1: 2",
        "assert f(3) == 6",
        "import math, numpy as np, pandas as pd",
        "SELECT COUNT(*) FROM items WHERE active = 1;",
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    return fast_tok


def load_or_build_test_tokenizer(root_dir: Path) -> Any:
    """Loads local checkpoints/coder_05b/base tokenizer if provisioned, else builds an offline fixture tokenizer."""
    cand = root_dir / "checkpoints" / "coder_05b" / "base"
    if (cand / "tokenizer.json").exists() or (cand / "vocab.json").exists():
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(cand), local_files_only=True)
    return build_synthetic_test_tokenizer()

