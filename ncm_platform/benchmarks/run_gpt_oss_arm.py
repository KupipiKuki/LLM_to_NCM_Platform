"""Separate Research Arm: OpenAI gpt-oss-20b specialization & expert-masking screen.

Implements Section 'gpt-oss-20b specialization and compression' of
`ncm_platform/docs/engineering_cycle/specialist_backbone_research.md`:
1. Stock MXFP4 evaluation on matched `regex_parsing` and `data` public + hidden sets,
   recording disk size, offload map, GPU/host peaks, p50/p95 latency, pass@1, pass@4.
2. Intact task-adapted (LoRA) specialization control on `pilot_v1` train splits.
3. Layer-wise MoE expert routing frequency profiling on calibration (train/val) data,
   followed by router-logit masking (28/32 experts retained per layer, 4 active/token)
   screened on validation BEFORE evaluating on the frozen hidden set.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.hf_backbone_utils import load_hf_backbone, load_hf_tokenizer
from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import verify_python_candidate


def get_host_rss_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (pct / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def load_cases(path: Path, domain: str) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    else:
        obj = json.loads(raw)
        rows = obj["cases"] if isinstance(obj, dict) and "cases" in obj else obj
    return [r for r in rows if r.get("domain") == domain]


def extract_python_from_harmony_or_raw(domain: str, header: str, raw_completion: str) -> str:
    """Reliably extract Python code from gpt-oss completion (handles harmony channels or fences)."""
    text = raw_completion or ""
    # Strip harmony analysis channel if present: keep content after <|channel|>final<|message|>
    if "<|channel|>final<|message|>" in text:
        text = text.split("<|channel|>final<|message|>", 1)[1]
    elif "<|message|>" in text:
        text = text.rsplit("<|message|>", 1)[-1]
    for stop_tok in ("<|return|>", "<|end|>", "<|endoftext|>"):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0]

    # If model emitted a fenced python block containing the full function, extract it
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        block = m.group(1).strip()
        fn_m = re.search(r"(?:^|\n)\s*def\s+([A-Za-z_]\w*)\s*\(", header)
        if fn_m and f"def {fn_m.group(1)}" in block:
            if domain == "regex_parsing" and "import re" not in block:
                return f"import re\n{block}"
            return block
        # Otherwise treat fence content as body
        text = block

    hdr_norm = header.rstrip() + "\n"
    return NCMInferenceEngine._trim_hf_completion(domain, hdr_norm, text)


def generate_and_grade(
    model: Any,
    tok: Any,
    domain: str,
    cases: List[Dict[str, Any]],
    *,
    num_candidates: int = 4,
    temperature: float = 0.35,
    max_new_tokens: int = 384,
    seed: int = 42,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    p1_cnt, p4_cnt, ast_cnt = 0, 0, 0

    for idx, case in enumerate(cases):
        torch.manual_seed(seed + idx)
        header = str(case["header"])
        hdr_norm = header.rstrip() + "\n"
        unit_tests = case.get("unit_tests") or []
        inputs = tok(hdr_norm, return_tensors="pt", add_special_tokens=True).to(dev)
        plen = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        # Stage 1: greedy candidate 0 (pass@1)
        with torch.inference_mode():
            g_out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
            )
        comp0 = tok.decode(g_out[0][plen:], skip_special_tokens=False)
        code0 = extract_python_from_harmony_or_raw(domain, header, comp0)
        v0 = verify_python_candidate(code0, unit_tests, timeout_sec=5.0)
        best_code, best_v, best_idx = code0, v0, 0

        if not (v0.ast_valid and v0.tests_passed) and num_candidates > 1:
            for c_idx in range(1, num_candidates):
                with torch.inference_mode():
                    s_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=0.90,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
                comp_i = tok.decode(s_out[0][plen:], skip_special_tokens=False)
                code_i = extract_python_from_harmony_or_raw(domain, header, comp_i)
                vi = verify_python_candidate(code_i, unit_tests, timeout_sec=5.0)
                if vi.ast_valid and vi.tests_passed:
                    best_code, best_v, best_idx = code_i, vi, c_idx
                    break
                if vi.ast_valid and not best_v.ast_valid:
                    best_code, best_v, best_idx = code_i, vi, c_idx

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(lat_ms)
        passed_any = bool(best_v.ast_valid and best_v.tests_passed)
        passed_1 = bool(passed_any and best_idx == 0)
        if passed_1:
            p1_cnt += 1
        if passed_any:
            p4_cnt += 1
        if best_v.ast_valid:
            ast_cnt += 1
        results.append({
            "id": case.get("id", f"{domain}-{idx}"),
            "domain": domain,
            "pass_at_1": passed_1,
            "pass_at_4": passed_any,
            "ast_valid": bool(best_v.ast_valid),
            "candidate_index": best_idx,
            "latency_ms": lat_ms,
            "error": best_v.error,
            "generated_code": best_code,
        })

    n = len(cases)
    return {
        "domain": domain,
        "n_cases": n,
        "pass_at_1": p1_cnt,
        "pass_at_1_rate": round(p1_cnt / max(1, n), 4),
        "pass_at_1_ci95": wilson_ci95(p1_cnt, n),
        "pass_at_4": p4_cnt,
        "pass_at_4_rate": round(p4_cnt / max(1, n), 4),
        "pass_at_4_ci95": wilson_ci95(p4_cnt, n),
        "ast_valid": ast_cnt,
        "p50_latency_ms": percentile(latencies, 50.0),
        "p95_latency_ms": percentile(latencies, 95.0),
        "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "cases": results,
    }


def profile_expert_frequencies(model: Any, tok: Any, calibration_texts: List[str], top_k: int = 4) -> Dict[str, List[int]]:
    """Attach forward hooks to MoE router modules and count top-k expert selections per layer."""
    counts: Dict[str, torch.Tensor] = {}
    hooks = []

    for name, mod in model.named_modules():
        if name.endswith(".router") or name.endswith(".gate"):
            def _make_hook(layer_name: str):
                def _hook(_module, _inp, output):
                    logits = output[0] if isinstance(output, tuple) else output
                    if not torch.is_tensor(logits) or logits.ndim < 2:
                        return
                    n_exp = logits.shape[-1]
                    if n_exp < 8:
                        return
                    if layer_name not in counts:
                        counts[layer_name] = torch.zeros(n_exp, dtype=torch.long)
                    topk_idx = torch.topk(logits.detach().float(), k=min(top_k, n_exp), dim=-1).indices.reshape(-1).cpu()
                    counts[layer_name].scatter_add_(0, topk_idx, torch.ones_like(topk_idx))
                return _hook
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    dev = next(model.parameters()).device
    with torch.inference_mode():
        for txt in calibration_texts:
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=512).to(dev)
            _ = model(**inp)

    for h in hooks:
        h.remove()
    return {k: v.tolist() for k, v in counts.items()}


def attach_expert_mask_hooks(model: Any, masked_experts_by_layer: Dict[str, List[int]]):
    """Suppress selected experts by masking router logits and recomputing top-k scores & indices."""
    hooks = []
    for name, mod in model.named_modules():
        if name in masked_experts_by_layer and masked_experts_by_layer[name]:
            drop_idx = list(masked_experts_by_layer[name])

            def _make_mask(indices: List[int]):
                def _hook(module, _inp, output):
                    if isinstance(output, tuple) and len(output) >= 3 and torch.is_tensor(output[0]) and torch.is_tensor(output[2]):
                        router_logits, router_scores, router_indices = output[0], output[1], output[2]
                        masked_logits = router_logits.clone()
                        masked_logits[..., indices] = float("-inf")
                        top_k = int(getattr(module, "top_k", router_indices.shape[-1]))
                        top_val, new_indices = torch.topk(masked_logits, top_k, dim=-1)
                        new_scores = torch.nn.functional.softmax(top_val, dim=-1, dtype=router_scores.dtype)
                        return (masked_logits, new_scores, new_indices) + output[3:]
                    if isinstance(output, tuple) and torch.is_tensor(output[0]):
                        logits = output[0].clone()
                        logits[..., indices] = float("-inf")
                        return (logits,) + output[1:]
                    logits = output.clone()
                    logits[..., indices] = float("-inf")
                    return logits

                return _hook

            hooks.append(mod.register_forward_hook(_make_mask(drop_idx)))
    return hooks


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate gpt-oss-20b stock, adapted, and expert-masked arms.")
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--revision", default="6cee5e81ee83917806bbde320786a8fb61efebee")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--public-regex", type=Path, required=True)
    parser.add_argument("--public-data", type=Path, required=True)
    parser.add_argument("--hidden-frozen", type=Path, required=True)
    parser.add_argument("--calib-regex", type=Path, default=None)
    parser.add_argument("--calib-data", type=Path, default=None)
    parser.add_argument("--mask-drop-k", type=int, default=0, help="If >0, mask the k least-frequent experts per layer")
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tok = load_hf_tokenizer(args.model_path, revision=args.revision if not Path(args.model_path).exists() else None)
    model, config, model_cls = load_hf_backbone(
        args.model_path,
        device="cuda",
        quantization="native",
        revision=args.revision if not Path(args.model_path).exists() else None,
        attn_implementation="sdpa",
    )
    if args.adapter_dir and args.adapter_dir.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter_dir), is_trainable=False)
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)

    disk_bytes = 0
    mp = Path(args.model_path)
    if mp.exists():
        disk_bytes = sum(p.stat().st_size for p in mp.rglob("*") if p.is_file())

    expert_mask_info = None
    mask_hooks = []
    if args.mask_drop_k > 0 and args.calib_regex and args.calib_data:
        calib_rows = load_cases(args.calib_regex, "regex_parsing")[:40] + load_cases(args.calib_data, "data")[:40]
        calib_texts = [str(r.get("full_code") or r.get("header")) for r in calib_rows]
        freqs = profile_expert_frequencies(model, tok, calib_texts, top_k=4)
        masked_by_layer: Dict[str, List[int]] = {}
        for lname, cnts in freqs.items():
            ranked = sorted(range(len(cnts)), key=lambda i: cnts[i])
            masked_by_layer[lname] = ranked[: args.mask_drop_k]
        mask_hooks = attach_expert_mask_hooks(model, masked_by_layer)
        expert_mask_info = {
            "drop_k_per_layer": args.mask_drop_k,
            "n_router_layers_hooked": len(mask_hooks),
            "masked_experts_by_layer": masked_by_layer,
            "calibration_samples": len(calib_texts),
        }

    pub_rx = generate_and_grade(model, tok, "regex_parsing", load_cases(args.public_regex, "regex_parsing"), num_candidates=args.num_candidates, temperature=0.35, seed=args.seed)
    pub_data = generate_and_grade(model, tok, "data", load_cases(args.public_data, "data"), num_candidates=args.num_candidates, temperature=0.40, seed=args.seed)
    hid_rx = generate_and_grade(model, tok, "regex_parsing", load_cases(args.hidden_frozen, "regex_parsing"), num_candidates=args.num_candidates, temperature=0.35, seed=args.seed + 1000)
    hid_data = generate_and_grade(model, tok, "data", load_cases(args.hidden_frozen, "data"), num_candidates=args.num_candidates, temperature=0.40, seed=args.seed + 1000)

    for h in mask_hooks:
        h.remove()

    peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    peak_host_mb = get_host_rss_mb()

    report = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_name": args.arm_name,
        "base_model": args.model_path,
        "revision": args.revision,
        "model_class": model_cls,
        "quantization": "native_mxfp4",
        "disk_bytes": disk_bytes,
        "hf_device_map": {str(k): str(v) for k, v in (getattr(model, "hf_device_map", None) or {}).items()},
        "load_s": load_s,
        "peak_gpu_alloc_mb": peak_gpu_mb,
        "peak_gpu_reserved_mb": peak_res_mb,
        "peak_host_rss_mb": peak_host_mb,
        "expert_mask_info": expert_mask_info,
        "public": {"regex_parsing": pub_rx, "data": pub_data},
        "hidden": {"regex_parsing": hid_rx, "data": hid_data},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "arm_name": args.arm_name,
        "disk_gb": round(disk_bytes / 1e9, 2),
        "peak_gpu_alloc_mb": peak_gpu_mb,
        "peak_host_rss_mb": peak_host_mb,
        "pub_rx": f"p@1={pub_rx['pass_at_1']}/{pub_rx['n_cases']} p@4={pub_rx['pass_at_4']}/{pub_rx['n_cases']}",
        "pub_data": f"p@1={pub_data['pass_at_1']}/{pub_data['n_cases']} p@4={pub_data['pass_at_4']}/{pub_data['n_cases']}",
        "hid_rx": f"p@1={hid_rx['pass_at_1']}/{hid_rx['n_cases']} p@4={hid_rx['pass_at_4']}/{hid_rx['n_cases']}",
        "hid_data": f"p@1={hid_data['pass_at_1']}/{hid_data['n_cases']} p@4={hid_data['pass_at_4']}/{hid_data['n_cases']}",
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
