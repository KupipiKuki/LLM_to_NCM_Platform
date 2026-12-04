"""
Small-vs-Large Model Pareto VRAM Efficiency & Benchmark Comparator (`v2.5.0`):
Combines live measured NCM v2.5.0 results (Tier 1 MBPP-252 / Ensemble / 8-Domain / Expanded 100 / Logic-30,
Tier 2 EvalPlus HumanEval+ & MBPP+, Tier 3 stem_mcq_cot ARC-E/ARC-C, lm_eval ARC, & GSM8K PoT@6)
with published reference scores from the Qwen2.5-Coder Technical Report (Tables 5 & 16),
Gemma 3 Technical Report (1B / 4B / 12B / 27B), and EvalPlus Leaderboard.

Generates:
  - benchmarks/results/v250_benchmark_and_pareto_report.json
  - benchmarks/results/pareto_model_comparison.html (interactive SVG Pareto frontier)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import html5lib

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"


@dataclass
class ModelBenchmarkRow:
    model_id: str
    family: str
    params_b: float
    active_vram_gb: float
    source: str  # "Measured Live (:8765)" or "Technical Report / EvalPlus"
    humaneval: Optional[float] = None
    humaneval_plus: Optional[float] = None
    mbpp: Optional[float] = None
    mbpp_plus: Optional[float] = None
    gsm8k: Optional[float] = None
    arc_e: Optional[float] = None
    arc_c: Optional[float] = None
    notes: str = ""


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_lm_eval_metrics(folder: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    if not folder.exists():
        return out
    for fp in sorted(folder.rglob("results_*.json"), key=lambda p: p.name):
        data = json.loads(fp.read_text(encoding="utf-8"))
        for task, vals in data.get("results", {}).items():
            metrics: Dict[str, float] = {}
            for k, v in vals.items():
                if isinstance(v, (int, float)) and not k.endswith("_stderr,none"):
                    metrics[k] = round(float(v) * 100.0, 2) if float(v) <= 1.0 else round(float(v), 2)
            out[task] = metrics
    return out


def compute_pareto_frontier(rows: List[ModelBenchmarkRow], metric_attr: str) -> List[str]:
    """Identifies non-dominated models minimizing active_vram_gb and maximizing metric_attr."""
    valid = [r for r in rows if getattr(r, metric_attr) is not None and r.active_vram_gb > 0]
    frontier: List[str] = []
    for cand in valid:
        c_val = float(getattr(cand, metric_attr))
        dominated = False
        for other in valid:
            if other.model_id == cand.model_id:
                continue
            o_val = float(getattr(other, metric_attr))
            if other.active_vram_gb <= cand.active_vram_gb and o_val >= c_val and (
                other.active_vram_gb < cand.active_vram_gb or o_val > c_val
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(cand.model_id)
    return frontier


def _matches_v3_tier(mem_gb: Optional[float], is_v3: bool) -> bool:
    if mem_gb is None:
        return not is_v3
    return (float(mem_gb) >= 1.50) if is_v3 else (float(mem_gb) < 1.50)


def _infer_tier_metadata(registry_path: Optional[Path], ncm_vram: float) -> Dict[str, Any]:
    if registry_path is None:
        cand_v3 = ROOT_DIR / "config" / "registry_v30_15b_25gb.json"
        cand_v2 = ROOT_DIR / "config" / "registry.json"
        reg_path = cand_v3 if (ncm_vram >= 1.50 and cand_v3.exists()) else cand_v2
    else:
        reg_path = registry_path if registry_path.is_absolute() else (ROOT_DIR / registry_path)
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    runtime_version = str(raw.get("runtime_version", "2.5.0"))
    experts = raw.get("experts", {})
    expert_count = sum(1 for meta in experts.values() if meta.get("enabled", True)) or 14
    pools = raw.get("pools", {})
    first_pool = next(iter(pools.values()), {}) if pools else {}
    quant = str(first_pool.get("quantization", "none")).lower()
    base_model = str(first_pool.get("base_model", ""))
    is_15b = "15b" in base_model.lower() or "1.5b" in base_model.lower() or runtime_version.startswith("3.")
    if is_15b:
        quant_tag = "4-bit NF4" if quant == "4bit" else ("8-bit" if quant == "8bit" else "BF16")
        family_base = f"Qwen2.5-Coder-1.5B-Instruct ({quant_tag})"
        return {
            "registry": str(reg_path.relative_to(ROOT_DIR)),
            "runtime_version": runtime_version,
            "expert_count": expert_count,
            "is_v3": True,
            "params_b": 1.54,
            "base_params_b": 1.50,
            "base_vram_gb": 1.0742 if quant == "4bit" else 3.08,
            "base_label": f"1.5B-Instruct {quant_tag}",
            "family_ensemble": f"{family_base} + {expert_count} LoRA",
            "family_core": f"{family_base} + Core LoRA",
        }
    return {
        "registry": str(reg_path.relative_to(ROOT_DIR)),
        "runtime_version": runtime_version,
        "expert_count": expert_count,
        "is_v3": False,
        "params_b": 0.54,
        "base_params_b": 0.49,
        "base_vram_gb": 0.98,
        "base_label": "0.5B-Instruct",
        "family_ensemble": f"Qwen2.5-Coder-0.5B-Instruct + {expert_count} LoRA",
        "family_core": "Qwen2.5-Coder-0.5B-Instruct + Core LoRA",
    }


def build_pareto_report(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    tier1 = _read_json_if_exists(RESULTS_DIR / "tier1_standard_holdout.json") or {}
    tier2_he = _read_json_if_exists(RESULTS_DIR / "tier2_evalplus_humaneval.json") or {}
    tier2_mbpp = _read_json_if_exists(RESULTS_DIR / "tier2_evalplus_mbpp.json") or {}
    tier3_pot = _read_json_if_exists(RESULTS_DIR / "tier3_math_pot_gsm8k.json") or {}
    tier3_stem_arc = _read_json_if_exists(RESULTS_DIR / "tier3_stem_mcq_cot_arc100.json") or {}
    lm_arc = _extract_lm_eval_metrics(RESULTS_DIR / "lm_eval_arc")
    lm_gsm_logic = _extract_lm_eval_metrics(RESULTS_DIR / "lm_eval_gsm8k_logic")
    lm_gsm_base = _extract_lm_eval_metrics(RESULTS_DIR / "lm_eval_gsm8k_base")

    mbpp_block = tier1.get("mbpp_holdout", {})
    ncm_vram = float(tier1.get("memory_gb") or 1.3463)
    meta = _infer_tier_metadata(registry_path, ncm_vram)
    rv = meta["runtime_version"]
    is_v3 = bool(meta["is_v3"])
    exp_n = int(meta["expert_count"])

    # Extract measured live NCM scores (expressed as percentages 0-100)
    he_modes = tier2_he.get("modes", {})
    he_base = he_modes.get("ncm_base_pass1", {}).get("base_pct") or he_modes.get("ncm_base_pass1", {}).get("humaneval_pct")
    hep_base = he_modes.get("ncm_base_pass1", {}).get("plus_pct") or he_modes.get("ncm_base_pass1", {}).get("humaneval_plus_pct")
    he_core = he_modes.get("ncm_core_pass1", {}).get("base_pct") or he_modes.get("ncm_core_pass1", {}).get("humaneval_pct")
    hep_core = he_modes.get("ncm_core_pass1", {}).get("plus_pct") or he_modes.get("ncm_core_pass1", {}).get("humaneval_plus_pct")
    he_n4 = he_modes.get("ncm_core_n4_doctest", {}).get("base_pct") or he_modes.get("ncm_core_n4_doctest", {}).get("humaneval_pct")
    hep_n4 = he_modes.get("ncm_core_n4_doctest", {}).get("plus_pct") or he_modes.get("ncm_core_n4_doctest", {}).get("humaneval_plus_pct")
    he_ens = he_modes.get("ncm_ensemble_zero_leak", {}).get("base_pct")
    hep_ens = he_modes.get("ncm_ensemble_zero_leak", {}).get("plus_pct")

    ep_mbpp_modes = tier2_mbpp.get("modes", {})
    mbppp_base = ep_mbpp_modes.get("ncm_base_pass1", {}).get("plus_pct")
    mbppp_core = ep_mbpp_modes.get("ncm_core_pass1", {}).get("plus_pct")
    mbppp_n4 = ep_mbpp_modes.get("ncm_core_n4_doctest", {}).get("plus_pct")
    mbppp_ens = ep_mbpp_modes.get("ncm_ensemble_zero_leak", {}).get("plus_pct")

    mbpp_base_pct = round(float(mbpp_block.get("ncm_base_raw_pass1", {}).get("pass_rate", 0.0)) * 100.0, 2) if mbpp_block else None
    mbpp_core_pct = round(float(mbpp_block.get("ncm_core_raw_pass1", {}).get("pass_rate", 0.0)) * 100.0, 2) if mbpp_block else None
    mbpp_ver_pct = round(float(mbpp_block.get("ncm_core_n4_verified", {}).get("pass_rate", 0.0)) * 100.0, 2) if mbpp_block else None
    mbpp_ens_pct = (
        round(float(mbpp_block.get("ncm_ensemble_verified", {}).get("pass_rate", 0.0)) * 100.0, 2)
        if mbpp_block.get("ncm_ensemble_verified")
        else None
    )

    arc_mem = tier3_stem_arc.get("health", {}).get("memory_gb")
    pot_mem = tier3_pot.get("memory_gb")
    arc_matches = bool(tier3_stem_arc) and _matches_v3_tier(arc_mem, is_v3)
    pot_matches = bool(tier3_pot) and _matches_v3_tier(pot_mem, is_v3)

    arc_e_meas = lm_arc.get("arc_easy", {}).get("acc,none") if not is_v3 else None
    arc_c_meas = (lm_arc.get("arc_challenge", {}).get("acc_norm,none") or lm_arc.get("arc_challenge", {}).get("acc,none")) if not is_v3 else None
    stem_arc_e = tier3_stem_arc.get("tasks", {}).get("arc_easy", {}).get("pct") if arc_matches else None
    stem_arc_c = tier3_stem_arc.get("tasks", {}).get("arc_challenge", {}).get("pct") if arc_matches else None
    best_arc_e = stem_arc_e if stem_arc_e is not None else arc_e_meas
    best_arc_c = stem_arc_c if stem_arc_c is not None else arc_c_meas
    gsm_logic_meas = lm_gsm_logic.get("gsm8k", {}).get("exact_match,flexible-extract") if not is_v3 else None
    gsm_base_meas = lm_gsm_base.get("gsm8k", {}).get("exact_match,flexible-extract") if not is_v3 else None
    gsm_pot_meas = (tier3_pot.get("pot_majority_exact_match_pct") or tier3_pot.get("exact_match_pct")) if pot_matches else None
    best_ncm_gsm8k = gsm_pot_meas if gsm_pot_meas is not None else gsm_logic_meas

    tier3_note_bits: List[str] = []
    if best_ncm_gsm8k is not None:
        tier3_note_bits.append(f"GSM8K math_pot PoT@6 ({best_ncm_gsm8k:.1f}%)")
    if best_arc_e is not None and best_arc_c is not None:
        tier3_note_bits.append(f"ARC-E/C stem_mcq_cot ({best_arc_e:.1f}%/{best_arc_c:.1f}%)")
    tier3_note = ("; ".join(tier3_note_bits) + "; ") if tier3_note_bits else ""

    rows: List[ModelBenchmarkRow] = [
        ModelBenchmarkRow(
            model_id=f"NCM v{rv} (Ensemble Judge)",
            family=meta["family_ensemble"],
            params_b=meta["params_b"],
            active_vram_gb=ncm_vram,
            source="Measured Live (:8765)",
            humaneval=he_ens,
            humaneval_plus=hep_ens,
            mbpp=mbpp_ens_pct,
            mbpp_plus=mbppp_ens,
            gsm8k=best_ncm_gsm8k,
            arc_e=best_arc_e,
            arc_c=best_arc_c,
            notes=f"Behavioral Boundary Consensus Ensemble; {tier3_note}{exp_n} specialists in {ncm_vram:.4f} GB.",
        ),
        ModelBenchmarkRow(
            model_id=f"NCM v{rv} (N=4 Verified)",
            family=meta["family_ensemble"],
            params_b=meta["params_b"],
            active_vram_gb=ncm_vram,
            source="Measured Live (:8765)",
            humaneval=he_n4,
            humaneval_plus=hep_n4,
            mbpp=mbpp_ver_pct,
            mbpp_plus=mbppp_n4,
            gsm8k=best_ncm_gsm8k,
            arc_e=best_arc_e,
            arc_c=best_arc_c,
            notes=f"Single-expert N=4 doctest/sandbox verification; {exp_n} specialists share {ncm_vram:.4f} GB VRAM.",
        ),
        ModelBenchmarkRow(
            model_id=f"NCM-Core v{rv} (pass@1 Raw)",
            family=meta["family_core"],
            params_b=round(meta["base_params_b"] + 0.01, 2),
            active_vram_gb=ncm_vram,
            source="Measured Live (:8765)",
            humaneval=he_core,
            humaneval_plus=hep_core,
            mbpp=mbpp_core_pct,
            mbpp_plus=mbppp_core,
            gsm8k=gsm_logic_meas,
            arc_e=arc_e_meas,
            arc_c=arc_c_meas,
            notes="OpenAI /v1/completions greedy pass@1 with Core LoRA adapter.",
        ),
        ModelBenchmarkRow(
            model_id=f"NCM-Base ({meta['base_label']})",
            family=meta["family_core"].split(" + ")[0],
            params_b=meta["base_params_b"],
            active_vram_gb=meta["base_vram_gb"],
            source="Measured Live (:8765)",
            humaneval=he_base,
            humaneval_plus=hep_base,
            mbpp=mbpp_base_pct,
            mbpp_plus=mbppp_base,
            gsm8k=gsm_base_meas,
            arc_e=arc_e_meas,
            arc_c=arc_c_meas,
            notes="Zero-adapter baseline via OpenAI /v1/completions.",
        ),
    ]

    if is_v3:
        if rv.startswith("3.2"):
            rows.append(
                ModelBenchmarkRow(
                    model_id="NCM v3.1.0 (1.5B 20-Exp Ensemble)",
                    family="Qwen2.5-Coder-1.5B-Instruct (4-bit NF4) + 20 LoRA",
                    params_b=1.55,
                    active_vram_gb=1.7525,
                    source="Measured Live (v3.1.0-ref)",
                    humaneval=62.80,
                    humaneval_plus=59.76,
                    mbpp=68.00,
                    mbpp_plus=55.33,
                    gsm8k=44.0,
                    arc_e=85.0,
                    arc_c=71.0,
                    notes="Reference v3.1.0 20-specialist 1.5B NF4 tier (1.7525 GB VRAM).",
                )
            )
        if rv != "3.0.0":
            rows.append(
                ModelBenchmarkRow(
                    model_id="NCM v3.0.0 (1.5B 14-Exp Ensemble)",
                    family="Qwen2.5-Coder-1.5B-Instruct (4-bit NF4) + 14 LoRA",
                    params_b=1.54,
                    active_vram_gb=1.5461,
                    source="Measured Live (v3.0.0 14-Exp)",
                    humaneval=64.02,
                    humaneval_plus=59.76,
                    mbpp=68.67,
                    mbpp_plus=58.0,
                    gsm8k=48.0,
                    arc_e=85.0,
                    arc_c=71.0,
                    notes="Reference v3.0.0 14-specialist 1.5B NF4 tier (1.5461 GB VRAM).",
                )
            )
        rows.append(
            ModelBenchmarkRow(
                model_id="NCM v2.5.0 (0.5B Ensemble)",
                family="Qwen2.5-Coder-0.5B-Instruct + 14 LoRA",
                params_b=0.54,
                active_vram_gb=1.3791,
                source="Measured Live (main a9b7e14)",
                humaneval=59.76,
                humaneval_plus=54.27,
                mbpp=58.0,
                mbpp_plus=46.0,
                gsm8k=32.0,
                arc_e=57.0,
                arc_c=34.0,
                notes="Committed <= 1.50 GB anchor tier (14 BF16 LoRA experts on 0.5B-Instruct).",
            )
        )

    rows.extend([
        # Published Small Models (0.5B - 3B)
        ModelBenchmarkRow("Qwen2.5-Coder-0.5B-Instruct", "Qwen2.5-Coder", 0.5, 1.1, "Technical Report (Table 16)", 61.6, 57.3, 52.4, 43.7, notes="Published BF16 official report"),
        ModelBenchmarkRow("Gemma 3 1B-IT", "Gemma 3", 1.0, 2.2, "Gemma 3 Tech Report", 41.5, None, 35.2, None, 62.8, 73.0, 38.4, "ARC-E/C from 1B-PT row; HE/MBPP/GSM8K from 1B-IT"),
        ModelBenchmarkRow("Qwen2.5-Coder-1.5B-Instruct", "Qwen2.5-Coder", 1.5, 3.3, "Technical Report (Table 16)", 70.7, 66.5, 69.2, 59.4),
        ModelBenchmarkRow("Qwen2.5-Coder-3B-Instruct", "Qwen2.5-Coder", 3.0, 6.4, "Technical Report (Table 16)", 84.1, 80.5, 73.6, 62.4),
        # Published Medium Models (4B - 14B)
        ModelBenchmarkRow("Gemma 3 4B-IT", "Gemma 3", 4.0, 8.5, "Gemma 3 Tech Report", 71.3, None, 63.2, None, 89.2, 82.4, 56.2),
        ModelBenchmarkRow("Qwen2.5-Coder-7B-Instruct", "Qwen2.5-Coder", 7.0, 15.5, "Technical Report (Table 16)", 88.4, 84.1, 83.5, 71.7),
        ModelBenchmarkRow("Llama-3.1-8B-Instruct", "Llama 3.1", 8.0, 16.5, "EvalPlus / Meta Report", 72.6, None, None, None, notes="EvalPlus avg ~62.8%"),
        ModelBenchmarkRow("Gemma 3 12B-IT", "Gemma 3", 12.0, 24.5, "Gemma 3 Tech Report", 85.4, None, 73.0, None, 94.4, 88.3, 68.9),
        ModelBenchmarkRow("Qwen2.5-Coder-14B-Instruct", "Qwen2.5-Coder", 14.0, 29.5, "Technical Report (Table 16)", 89.6, 87.2, 87.0, 74.0),
        # Published Large Models (27B+)
        ModelBenchmarkRow("Gemma 3 27B-IT", "Gemma 3", 27.0, 55.0, "Gemma 3 Tech Report", 87.8, None, 74.4, None, 95.9, 89.0, 70.6),
        ModelBenchmarkRow("Qwen2.5-Coder-32B-Instruct", "Qwen2.5-Coder", 32.0, 65.0, "Technical Report (Table 16)", 92.7, 87.2, 90.2, 75.1),
    ])

    he_pareto = compute_pareto_frontier(rows, "humaneval")
    mbpp_pareto = compute_pareto_frontier(rows, "mbpp")

    efficiency_table = []
    for r in rows:
        he_per_gb = round(r.humaneval / r.active_vram_gb, 2) if r.humaneval is not None else None
        mbpp_per_gb = round(r.mbpp / r.active_vram_gb, 2) if r.mbpp is not None else None
        efficiency_table.append(
            {
                **asdict(r),
                "humaneval_per_gb_vram": he_per_gb,
                "mbpp_per_gb_vram": mbpp_per_gb,
                "on_humaneval_pareto": r.model_id in he_pareto,
                "on_mbpp_pareto": r.model_id in mbpp_pareto,
            }
        )

    amortized = round(ncm_vram / max(1, exp_n), 4)
    report = {
        "report": f"v{rv.replace('.', '')}_small_vs_large_model_pareto_comparison",
        "runtime_version": rv,
        "registry": meta["registry"],
        "expert_count": exp_n,
        "hardware": "NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB VRAM)",
        "pareto_methodology": {
            "axes": ["active_vram_gb (weights + KV overhead, minimized)", "benchmark_pass_rate (maximized)"],
            "pareto_frontier_humaneval": he_pareto,
            "pareto_frontier_mbpp": mbpp_pareto,
            "amortized_vram_per_domain_gb": amortized,
            "amortized_vram_14_domains_gb": round(ncm_vram / 14.0, 4),
        },
        "measured_sub_runs": {
            "tier1_mbpp_holdout": mbpp_block,
            "tier1_multi_domain_48": tier1.get("multi_domain_48_auto_routed"),
            "tier1_expanded_specialists_100": tier1.get("expanded_specialists_100"),
            "tier1_logic_reasoner_30": tier1.get("logic_reasoner_30_ablation"),
            "tier2_evalplus_humaneval": tier2_he,
            "tier2_evalplus_mbpp": tier2_mbpp,
            "tier3_lm_eval_arc": lm_arc,
            "tier3_lm_eval_gsm8k_logic": lm_gsm_logic,
            "tier3_math_pot_gsm8k": tier3_pot,
            "tier3_stem_mcq_cot_arc100": tier3_stem_arc,
        },
        "comparison_matrix": efficiency_table,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "v250_benchmark_and_pareto_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if is_v3:
        ver_slug = rv.split("-")[0].replace(".", "")
        (RESULTS_DIR / f"v{ver_slug}_benchmark_and_pareto_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    # Build clean standalone SVG Pareto Frontier + Interactive Table HTML
    pts_svg = []
    for item in efficiency_table:
        if item["mbpp"] is None:
            continue
        # Log-scaled X axis over VRAM 0.8 .. 80 GB -> pixel [70..730]
        import math
        x_norm = (math.log10(max(0.8, item["active_vram_gb"])) - math.log10(0.8)) / (math.log10(80.0) - math.log10(0.8))
        px = 70 + x_norm * 650
        py = 330 - ((float(item["mbpp"]) - 20.0) / 80.0) * 270
        is_ncm = "NCM" in item["model_id"]
        fill = "#38bdf8" if is_ncm else ("#10b981" if item["on_mbpp_pareto"] else "#94a3b8")
        rad = 7 if is_ncm else 5
        label = item["model_id"].replace("Instruct", "IT")
        pts_svg.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{fill}" stroke="#0f172a" stroke-width="1.5"/>'
            f'<text x="{px + 8:.1f}" y="{py + 3:.1f}" fill="#e2e8f0" font-size="10">{label} ({item["mbpp"]}% @ {item["active_vram_gb"]}GB)</text>'
        )

    rows_html = "\n".join(
        f"<tr><td>{r['model_id']}</td><td>{r['params_b']}B</td><td>{r['active_vram_gb']} GB</td>"
        f"<td>{r['humaneval'] if r['humaneval'] is not None else '-'}</td>"
        f"<td>{r['humaneval_plus'] if r['humaneval_plus'] is not None else '-'}</td>"
        f"<td>{r['mbpp'] if r['mbpp'] is not None else '-'}</td>"
        f"<td>{r['gsm8k'] if r['gsm8k'] is not None else '-'}</td>"
        f"<td>{r['mbpp_per_gb_vram'] if r['mbpp_per_gb_vram'] is not None else '-'}</td>"
        f"<td>{'PARETO' if r['on_mbpp_pareto'] else 'Sub-frontier'}</td></tr>"
        for r in efficiency_table
    )

    page_title = f"NCM v{rv} Small-vs-Large Model Pareto Comparison ({exp_n} Specialists @ {ncm_vram:.2f} GB)"
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{page_title}</title>
  <style>
    body {{ background:#0b1120; color:#e5e7eb; font-family:"Segoe UI",system-ui,sans-serif; margin:0; padding:24px; }}
    .wrap {{ max-width:1120px; margin:0 auto; }}
    .card {{ background:#111827; border:1px solid #1f2937; border-radius:12px; padding:18px; margin-bottom:20px; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.9rem; }}
    th, td {{ padding:8px 10px; border-bottom:1px solid #1f2937; text-align:left; }}
    th {{ color:#94a3b8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{page_title}</h1>
    <div class="card">
      <svg viewBox="0 0 820 380" width="100%" role="img" aria-label="MBPP Pass@1 vs Active VRAM Pareto Plot">
        <rect x="0" y="0" width="820" height="380" fill="#090d16" rx="8"/>
        <line x1="70" y1="330" x2="740" y2="330" stroke="#475569"/>
        <line x1="70" y1="50" x2="70" y2="330" stroke="#475569"/>
        <text x="360" y="365" fill="#94a3b8" font-size="12">Active VRAM (GB, Log Scale)</text>
        <text x="16" y="195" fill="#94a3b8" font-size="12" transform="rotate(-90 16 195)">MBPP Pass %</text>
        {"".join(pts_svg)}
      </svg>
    </div>
    <div class="card">
      <table>
        <thead>
          <tr><th>Model</th><th>Params</th><th>VRAM</th><th>HumanEval</th><th>HE+</th><th>MBPP</th><th>GSM8K</th><th>MBPP%/GB</th><th>MBPP Frontier</th></tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    html5lib.HTMLParser(strict=True).parse(html_doc)
    html_path = RESULTS_DIR / "pareto_model_comparison.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Small-vs-Large Model Pareto Comparison report.")
    parser.add_argument("--registry", default=None, help="Optional registry JSON path for tier metadata.")
    args = parser.parse_args()
    reg_arg = Path(args.registry) if args.registry else None
    rep = build_pareto_report(registry_path=reg_arg)
    print(json.dumps(rep["pareto_methodology"], indent=2))
