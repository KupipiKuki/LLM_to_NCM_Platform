"""Step 2 Compact Backbone Compatibility Screen.

Validates a candidate replacement backbone before running full pilot training:
1. Native Transformers + BitsAndBytes 4-bit NF4 load (or BF16) + peak GPU/host memory.
2. Tokenizer contract: BOS/EOS/PAD IDs, prompt/target boundary exact-match rate on
   sample `regex_parsing` and `data` records, and FIM token presence (evaluated separately).
3. Text-only LoRA target discovery + adapter save/reload round-trip via PEFT.
4. Header-to-body completion smoke check at the 512-token specialist limit.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.hf_backbone_utils import (
    get_text_hidden_size,
    load_hf_backbone,
    load_hf_tokenizer,
    resolve_lora_target_regex_or_list,
)
from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import verify_python_candidate


def get_host_rss_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen a candidate backbone for NCM specialist compatibility.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit", "native"), default="4bit")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    result: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate_name": args.name,
        "base_model": args.base_model,
        "revision": args.revision,
        "quantization": args.quantization,
    }

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tok = load_hf_tokenizer(args.base_model, revision=args.revision, padding_side="left")

    # Check FIM tokens (Qwen-style vs native)
    fim_tokens = {}
    for tname in ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|endoftext|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(tname)
        fim_tokens[tname] = tid if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id else None

    # Prompt/target boundary check
    sample_hdr = "import re\n# Regex: Extract digits.\ndef extract_digits(s: str) -> list[str]:\n"
    sample_body = "    return re.findall(r'\\d+', s)"
    h_ids = tok.encode(sample_hdr, add_special_tokens=False)
    f_ids = tok.encode(sample_hdr + sample_body, add_special_tokens=False)
    boundary_exact = f_ids[: len(h_ids)] == h_ids

    result["tokenizer"] = {
        "vocab_size": len(tok),
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "eos_token": tok.eos_token,
        "pad_token": tok.pad_token,
        "boundary_exact_match": boundary_exact,
        "qwen_fim_tokens_present": all(fim_tokens[k] is not None for k in ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")),
        "special_token_probe": fim_tokens,
    }

    model, config, model_cls = load_hf_backbone(
        args.base_model,
        device=args.device,
        quantization=args.quantization,
        revision=args.revision,
        attn_implementation="sdpa",
    )
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    gpu_after_load_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        if (args.device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )

    target_modules = resolve_lora_target_regex_or_list(model)
    result["load"] = {
        "ok": True,
        "model_class": model_cls,
        "model_type": getattr(config, "model_type", None),
        "text_hidden_size": get_text_hidden_size(config),
        "total_params": sum(p.numel() for p in model.parameters()),
        "load_s": load_s,
        "gpu_allocated_mb": gpu_after_load_mb,
        "host_rss_mb": get_host_rss_mb(),
        "lora_target_modules": target_modules,
    }

    # Header-to-body completion smoke check (stock)
    smoke_prompts = [
        (
            "regex_parsing",
            "import re\n# Regex: Extract all integer substrings from text.\ndef find_ints(text: str) -> list[str]:\n",
            ["assert find_ints('a12 b345') == ['12', '345']"],
        ),
        (
            "data",
            "def sum_by_key(records: list[dict], k: str, v: str) -> dict:\n    \"\"\"Return dict mapping each unique k to sum of v using pandas.\"\"\"\n",
            ["import pandas as pd; assert sum_by_key([{'a':'x','b':2},{'a':'x','b':3},{'a':'y','b':5}], 'a', 'b') == {'x': 5, 'y': 5}"],
        ),
    ]
    smoke_out: List[Dict[str, Any]] = []
    for dom, hdr, tests in smoke_prompts:
        inp = tok(hdr, return_tensors="pt", add_special_tokens=True).to(args.device)
        plen = inp["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(
                **inp,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        comp = tok.decode(out_ids[0][plen:], skip_special_tokens=True)
        trimmed = NCMInferenceEngine._trim_hf_completion(dom, hdr, comp)
        vres = verify_python_candidate(trimmed, tests, timeout_sec=5.0)
        smoke_out.append({
            "domain": dom,
            "ast_valid": bool(vres.ast_valid),
            "tests_passed": bool(vres.tests_passed),
            "error": vres.error,
            "generated_preview": trimmed[:300],
        })
    result["completion_smoke"] = smoke_out

    # Adapter save & reload verification
    with tempfile.TemporaryDirectory(prefix="ncm-screen-lora-") as tmpdir:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules,
        )
        peft_m = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
        ad_dir = Path(tmpdir) / "smoke_adapter"
        peft_m.save_pretrained(str(ad_dir))
        ad_bytes = sum(p.stat().st_size for p in ad_dir.rglob("*") if p.is_file())
        del peft_m, model
        gc.collect()
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        base2, _, _ = load_hf_backbone(
            args.base_model,
            device=args.device,
            quantization=args.quantization,
            revision=args.revision,
            attn_implementation="sdpa",
        )
        reloaded = PeftModel.from_pretrained(base2, str(ad_dir), adapter_name="smoke", is_trainable=False)
        reloaded.eval()
        with torch.inference_mode():
            ti = tok("def f(x):\n", return_tensors="pt", add_special_tokens=False).to(args.device)
            _ = reloaded(**ti)
        result["adapter_save_reload"] = {
            "ok": True,
            "trainable_params": trainable,
            "adapter_bytes": ad_bytes,
            "active_adapter": getattr(reloaded, "active_adapter", None),
        }
        del reloaded, base2

    result["peak_gpu_alloc_mb"] = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if (args.device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )
    result["peak_host_rss_mb"] = get_host_rss_mb()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
