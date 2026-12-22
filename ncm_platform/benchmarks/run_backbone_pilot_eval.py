"""Corrected confirmation & pilot evaluation harness for NCM specialist backbones.

Addresses all Sol pilot review findings:
1. Blind post-selection grading: `generate_candidates` sees ONLY `public_unit_tests`
   (visible smoke checks / AST + doctests) during candidate selection. Independent
   `hidden_unit_tests` are executed STRICTLY post-selection on the final chosen artifact.
2. Immutable evaluation receipt: binds every run to `git_commit`, `git_dirty`,
   `model_repo`, `model_revision`, `fix_mistral_regex`, adapter SHA-256 digests,
   dataset SHA-256 digests, verifier posture, and multi-seed settings.
3. Reload check separates `identity_ok` (backbone reuse, adapter mounting, routing)
   from `functional_ok` (pre-reload AND post-reload pass on known passing fixtures
   for both roles), requiring BOTH for `ok=True`.
4. Native multi-seed support (`--seeds 42 137 271`) without reloading the backbone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry, compute_file_sha256
from runtime.engine.verifiers import run_domain_verifier, verify_python_candidate


def get_host_rss_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def get_nvidia_smi_used_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def get_git_identity(repo_dir: Path) -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return {"git_commit": commit, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def dir_sha256(directory: Optional[Path]) -> Optional[str]:
    if directory is None or not directory.exists():
        return None
    h = hashlib.sha256()
    for fpath in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = fpath.relative_to(directory).as_posix()
        h.update(f"{rel}:{fpath.stat().st_size}:{compute_file_sha256(fpath)}\n".encode("utf-8"))
    return h.hexdigest()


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
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def load_cases(path: Path, domain: str) -> List[Dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
    else:
        try:
            obj = json.loads(raw_text)
            rows = obj["cases"] if isinstance(obj, dict) and "cases" in obj else obj
        except json.JSONDecodeError:
            rows = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
    return [r for r in rows if r.get("domain") == domain]


def build_scratch_registry(
    *,
    base_model: str,
    revision: Optional[str],
    quantization: str,
    fix_mistral_regex: bool,
    regex_adapter: Optional[Path],
    data_adapter: Optional[Path],
    seq_len: int = 512,
    max_vram_gb: float = 16.0,
) -> Dict[str, Any]:
    pool_cfg: Dict[str, Any] = {
        "enabled": True,
        "backend": "hf_lora",
        "quantization": quantization,
        "adapter_dtype": "bfloat16",
        "base_model": str(base_model),
        "seq_len": seq_len,
        "fix_mistral_regex": bool(fix_mistral_regex),
        "description": f"Scratch pilot pool for {base_model}",
    }
    if revision:
        pool_cfg["revision"] = revision

    experts: Dict[str, Any] = {
        "regex_parsing": {
            "enabled": True,
            "pool": "pilot_pool",
            "adapter_path": str(regex_adapter) if regex_adapter else None,
            "verifier": "regex_parsing",
            "default_temperature": 0.35,
            "fallback_expert": None,
            "description": "Pilot regex_parsing specialist",
        },
        "data": {
            "enabled": True,
            "pool": "pilot_pool",
            "adapter_path": str(data_adapter) if data_adapter else None,
            "verifier": "python_ast_exec",
            "default_temperature": 0.40,
            "fallback_expert": None,
            "description": "Pilot data specialist",
        },
    }
    return {
        "runtime_version": "3.2.0-confirmation",
        "max_vram_gb": max_vram_gb,
        "entropy_branch_threshold": 4.5,
        "pools": {"pilot_pool": pool_cfg},
        "experts": experts,
    }


def validate_blind_cases(cases: Sequence[Dict[str, Any]], domain: str) -> None:
    """Fail fast at startup if any blind case lacks non-empty hidden_unit_tests."""
    if not cases:
        raise ValueError(f"Blind suite for domain {domain!r} is empty.")
    bad: List[str] = []
    for idx, case in enumerate(cases):
        cid = str(case.get("id", f"{domain}-{idx}"))
        hidden = [str(t).strip() for t in (case.get("hidden_unit_tests") or []) if str(t).strip()]
        if not hidden:
            bad.append(cid)
    if bad:
        raise ValueError(
            f"Malformed blind suite for domain {domain!r}: cases missing non-empty hidden_unit_tests: {bad}"
        )


def evaluate_domain_blind(
    engine: NCMInferenceEngine,
    domain: str,
    cases: List[Dict[str, Any]],
    *,
    num_candidates: int = 4,
    seed: int = 42,
    blind_post_selection: bool = True,
) -> Dict[str, Any]:
    """Evaluate a domain with STRICT separation between visible selection and post-selection hidden grading.

    When `blind_post_selection=True`:
    - Every case MUST provide non-empty `hidden_unit_tests`; malformed cases fail fast at startup.
    - `generate_candidates` receives ONLY `case.get("public_unit_tests")` (or `[]` if none).
      Hidden assertions are NEVER passed into candidate generation or selection.
    - After `generate_candidates` returns the single selected final artifact `resp.code`,
      we execute `hidden_unit_tests` on `resp.code` strictly post-selection.
    """
    if blind_post_selection:
        validate_blind_cases(cases, domain)

    results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    selected_pass_count = 0
    greedy_pass_count = 0
    public_selection_pass_count = 0
    ast_valid_count = 0

    for idx, case in enumerate(cases):
        torch.manual_seed(seed + idx)
        header = str(case["header"])
        public_tests = list(case.get("public_unit_tests") or [])
        hidden_tests = (
            [str(t).strip() for t in (case.get("hidden_unit_tests") or []) if str(t).strip()]
            if blind_post_selection
            else list(case.get("hidden_unit_tests") or case.get("unit_tests") or [])
        )

        # Strictly visible tests only during candidate selection when blind_post_selection=True
        selection_tests = public_tests if blind_post_selection else hidden_tests

        verifier_type = "python_ast_exec"
        try:
            verifier_type = engine.registry.get_expert(domain).verifier_type
        except Exception:
            verifier_type = "python_ast_exec"

        cond = engine.pack_header_condition(domain, header, num_candidates=num_candidates)
        t0 = time.perf_counter()
        if verifier_type.lower() == "web_ui":
            resp = engine.generate_candidates(
                domain,
                cond,
                unit_tests=[],
                required_selectors=selection_tests,
                enable_branching=False,
            )
        else:
            resp = engine.generate_candidates(
                domain,
                cond,
                unit_tests=selection_tests,
                enable_branching=False,
            )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(lat_ms)

        pub_passed = bool(resp.ast_valid and resp.tests_passed)
        if pub_passed:
            public_selection_pass_count += 1

        # Independent post-selection hidden grading on the single chosen artifact (no silent fallback)
        if blind_post_selection:
            if verifier_type.lower() in ("python_ast_exec", "python", "core", "data", "scimath", "grid"):
                h_res = verify_python_candidate(resp.code, hidden_tests, timeout_sec=5.0)
            elif verifier_type.lower() == "web_ui":
                h_res = run_domain_verifier(verifier_type, resp.code, required_selectors=hidden_tests, timeout_sec=5.0)
            else:
                h_res = run_domain_verifier(verifier_type, resp.code, unit_tests=hidden_tests, timeout_sec=10.0)
            hid_passed = bool(h_res.ast_valid and h_res.tests_passed)
            hid_ast_valid = bool(h_res.ast_valid)
            hid_error = h_res.error
        else:
            hid_passed = pub_passed
            hid_ast_valid = bool(resp.ast_valid)
            hid_error = resp.error

        greedy_passed = bool(hid_passed and resp.candidate_index == 0)
        if hid_passed:
            selected_pass_count += 1
        if greedy_passed:
            greedy_pass_count += 1
        if hid_ast_valid:
            ast_valid_count += 1

        results.append({
            "id": case.get("id", f"{domain}-{idx}"),
            "domain": domain,
            "seed": seed,
            "selected_hidden_pass": hid_passed,
            "greedy_hidden_pass": greedy_passed,
            "public_selection_pass": pub_passed,
            "ast_valid": hid_ast_valid,
            "candidate_index": int(resp.candidate_index),
            "executed_expert": resp.executed_expert,
            "latency_ms": lat_ms,
            "error": hid_error,
            "generation_stats": getattr(resp, "generation_stats", None),
            "generated_code": resp.code,
        })

    n = len(cases)
    prompt_toks = [
        r["generation_stats"]["prompt_tokens"]
        for r in results
        if isinstance(r.get("generation_stats"), dict) and "prompt_tokens" in r["generation_stats"]
    ]
    out_toks = [
        r["generation_stats"]["selected_output_tokens"]
        for r in results
        if isinstance(r.get("generation_stats"), dict) and "selected_output_tokens" in r["generation_stats"]
    ]
    sel_length_cap = sum(
        1
        for r in results
        if isinstance(r.get("generation_stats"), dict) and r["generation_stats"].get("selected_stop_reason") == "length_cap"
    )
    sel_eos = sum(
        1
        for r in results
        if isinstance(r.get("generation_stats"), dict) and r["generation_stats"].get("selected_stop_reason") == "eos"
    )
    sel_boundary = sum(
        1
        for r in results
        if isinstance(r.get("generation_stats"), dict) and r["generation_stats"].get("selected_stop_reason") == "boundary_stop"
    )
    sel_asm_empty = sum(
        1
        for r in results
        if isinstance(r.get("generation_stats"), dict) and r["generation_stats"].get("selected_assembly_empty")
    )
    ast_fail_on_cap = sum(
        1
        for r in results
        if (not r["ast_valid"])
        and isinstance(r.get("generation_stats"), dict)
        and r["generation_stats"].get("selected_stop_reason") == "length_cap"
    )
    return {
        "domain": domain,
        "seed": seed,
        "n_cases": n,
        "selection_mode": "public_only_post_selection_hidden_grade" if blind_post_selection else "oracle_selection",
        "selected_hidden_pass": selected_pass_count,
        "selected_hidden_rate": round(selected_pass_count / max(1, n), 4),
        "selected_hidden_ci95": wilson_ci95(selected_pass_count, n),
        "greedy_hidden_pass": greedy_pass_count,
        "greedy_hidden_rate": round(greedy_pass_count / max(1, n), 4),
        "public_selection_pass": public_selection_pass_count,
        "ast_valid": ast_valid_count,
        "ast_fail_count": n - ast_valid_count,
        "ast_fail_on_length_cap": ast_fail_on_cap,
        "prompt_tokens_mean": round(statistics.mean(prompt_toks), 2) if prompt_toks else 0.0,
        "output_tokens_mean": round(statistics.mean(out_toks), 2) if out_toks else 0.0,
        "output_tokens_max": max(out_toks) if out_toks else 0,
        "selected_length_cap_hits": sel_length_cap,
        "selected_eos_hits": sel_eos,
        "selected_boundary_stop_hits": sel_boundary,
        "selected_assembly_empty_count": sel_asm_empty,
        "p50_latency_ms": percentile(latencies, 50.0),
        "p95_latency_ms": percentile(latencies, 95.0),
        "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "cases": results,
    }


def _pick_known_passing_fixture(
    engine: NCMInferenceEngine,
    domain: str,
    candidates: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], bool]:
    """Select the first fixture that passes deterministically pre-reload (temperature=0.0)."""
    for case in candidates:
        tests = list(case.get("unit_tests") or case.get("public_unit_tests") or [])
        cond = engine.pack_header_condition(domain, str(case["header"]), num_candidates=1)
        resp = engine.generate_candidates(domain, cond, unit_tests=tests, temperature=0.0, enable_branching=False)
        if resp.ast_valid and resp.tests_passed:
            return case, True
    return candidates[0], False


def verify_two_adapter_alternation_and_reload(
    registry: NCMModelRegistry,
    engine: NCMInferenceEngine,
    rx_cases: List[Dict[str, Any]],
    data_cases: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify alternation + clean in-place reload, reporting identity_ok and functional_ok separately."""
    pool_before = registry.pools["pilot_pool"]
    backbone_id_before = id(pool_before.hf_model)
    peft_adapters_before = sorted(getattr(pool_before.hf_model, "peft_config", {}).keys())

    rx_fix, rx_pre_found = _pick_known_passing_fixture(engine, "regex_parsing", rx_cases)
    data_fix, data_pre_found = _pick_known_passing_fixture(engine, "data", data_cases)

    sequence: List[Dict[str, Any]] = []
    for step_idx, (dom, case) in enumerate([
        ("regex_parsing", rx_fix),
        ("data", data_fix),
        ("regex_parsing", rx_fix),
        ("data", data_fix),
    ]):
        tests = list(case.get("unit_tests") or case.get("public_unit_tests") or [])
        cond = engine.pack_header_condition(dom, str(case["header"]), num_candidates=1)
        resp = engine.generate_candidates(dom, cond, unit_tests=tests, temperature=0.0, enable_branching=False)
        active = getattr(pool_before.hf_model, "active_adapter", None)
        sequence.append({
            "step": step_idx,
            "fixture_id": case.get("id"),
            "requested_expert": dom,
            "executed_expert": resp.executed_expert,
            "active_adapter_after": active,
            "ast_valid": bool(resp.ast_valid),
            "tests_passed": bool(resp.tests_passed),
            "same_backbone_object": id(registry.pools["pilot_pool"].hf_model) == backbone_id_before,
        })

    reload_t0 = time.perf_counter()
    registry.reload_from_path(registry.registry_path)
    reload_ms = round((time.perf_counter() - reload_t0) * 1000.0, 2)
    pool_after = registry.pools["pilot_pool"]
    backbone_reused = id(pool_after.hf_model) == backbone_id_before
    peft_adapters_after = sorted(getattr(pool_after.hf_model, "peft_config", {}).keys())

    rx_tests = list(rx_fix.get("unit_tests") or rx_fix.get("public_unit_tests") or [])
    data_tests = list(data_fix.get("unit_tests") or data_fix.get("public_unit_tests") or [])
    post_rx = engine.generate_candidates(
        "regex_parsing",
        engine.pack_header_condition("regex_parsing", str(rx_fix["header"]), num_candidates=1),
        unit_tests=rx_tests,
        temperature=0.0,
        enable_branching=False,
    )
    post_data = engine.generate_candidates(
        "data",
        engine.pack_header_condition("data", str(data_fix["header"]), num_candidates=1),
        unit_tests=data_tests,
        temperature=0.0,
        enable_branching=False,
    )

    identity_ok = bool(
        all(s["requested_expert"] == s["executed_expert"] and s["same_backbone_object"] for s in sequence)
        and backbone_reused
        and set(peft_adapters_after) == {"data", "regex_parsing"}
    )
    pre_reload_rx_ok = bool(rx_pre_found and all(s["tests_passed"] for s in sequence if s["requested_expert"] == "regex_parsing"))
    pre_reload_data_ok = bool(data_pre_found and all(s["tests_passed"] for s in sequence if s["requested_expert"] == "data"))
    post_reload_rx_ok = bool(post_rx.ast_valid and post_rx.tests_passed)
    post_reload_data_ok = bool(post_data.ast_valid and post_data.tests_passed)
    functional_ok = bool(pre_reload_rx_ok and pre_reload_data_ok and post_reload_rx_ok and post_reload_data_ok)

    return {
        "ok": bool(identity_ok and functional_ok),
        "identity_ok": identity_ok,
        "functional_ok": functional_ok,
        "backbone_reused_on_reload": backbone_reused,
        "reload_ms": reload_ms,
        "mounted_adapters_before": peft_adapters_before,
        "mounted_adapters_after": peft_adapters_after,
        "regex_fixture_id": rx_fix.get("id"),
        "data_fixture_id": data_fix.get("id"),
        "pre_reload_regex_passed": pre_reload_rx_ok,
        "pre_reload_data_passed": pre_reload_data_ok,
        "post_reload_regex_passed": post_reload_rx_ok,
        "post_reload_data_passed": post_reload_data_ok,
        "alternation_sequence": sequence,
    }


def clustered_case_paired_test(
    arm_seed_runs: Sequence[Dict[str, Any]],
    ctrl_seed_runs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Cluster repeated seeds by unique case ID and compute exact case-level sign-flip p-value."""
    arm_by_case: Dict[str, List[float]] = {}
    ctrl_by_case: Dict[str, List[float]] = {}
    for sr in arm_seed_runs:
        for row in sr.get("cases", []):
            arm_by_case.setdefault(str(row["id"]), []).append(1.0 if row.get("selected_hidden_pass") else 0.0)
    for sr in ctrl_seed_runs:
        for row in sr.get("cases", []):
            ctrl_by_case.setdefault(str(row["id"]), []).append(1.0 if row.get("selected_hidden_pass") else 0.0)

    common_ids = sorted(set(arm_by_case.keys()) & set(ctrl_by_case.keys()))
    diffs: List[float] = []
    arm_means: List[float] = []
    ctrl_means: List[float] = []
    case_wins = 0
    case_regs = 0
    case_ties = 0
    for cid in common_ids:
        am = statistics.mean(arm_by_case[cid])
        cm = statistics.mean(ctrl_by_case[cid])
        d = am - cm
        arm_means.append(am)
        ctrl_means.append(cm)
        diffs.append(d)
        if d > 1e-12:
            case_wins += 1
        elif d < -1e-12:
            case_regs += 1
        else:
            case_ties += 1

    nonzero = [d for d in diffs if abs(d) > 1e-12]
    obs_abs = abs(sum(nonzero))
    m = len(nonzero)
    if m == 0:
        p_val = 1.0
    elif m <= 20:
        extreme = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for bit in range(m):
                s += nonzero[bit] if (mask & (1 << bit)) else -nonzero[bit]
            if abs(s) >= obs_abs - 1e-12:
                extreme += 1
        p_val = round(extreme / total, 4)
    else:
        import random

        rng = random.Random(42)
        n_perm = 20000
        extreme = 0
        for _ in range(n_perm):
            s = sum(d if rng.getrandbits(1) else -d for d in nonzero)
            if abs(s) >= obs_abs - 1e-12:
                extreme += 1
        p_val = round((extreme + 1) / (n_perm + 1), 4)

    mean_diff = statistics.mean(diffs) if diffs else 0.0
    se_diff = (statistics.stdev(diffs) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    return {
        "n_unique_cases": len(common_ids),
        "arm_case_mean_rate": round(statistics.mean(arm_means), 4) if arm_means else 0.0,
        "ctrl_case_mean_rate": round(statistics.mean(ctrl_means), 4) if ctrl_means else 0.0,
        "mean_delta_pp": round(mean_diff * 100.0, 2),
        "se_delta_pp": round(se_diff * 100.0, 2),
        "ci95_delta_pp": [round((mean_diff - 1.96 * se_diff) * 100.0, 2), round((mean_diff + 1.96 * se_diff) * 100.0, 2)],
        "case_wins": case_wins,
        "case_regressions": case_regs,
        "case_ties": case_ties,
        "sign_flip_p_value": p_val,
    }


def _aggregate_multiseed(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    rates = [r["selected_hidden_rate"] for r in seed_runs]
    greedy_rates = [r["greedy_hidden_rate"] for r in seed_runs]
    p50s = [r["p50_latency_ms"] for r in seed_runs]
    p95s = [r["p95_latency_ms"] for r in seed_runs]
    total_pass = sum(r["selected_hidden_pass"] for r in seed_runs)
    total_n = sum(r["n_cases"] for r in seed_runs)
    per_case: Dict[str, List[float]] = {}
    for sr in seed_runs:
        for row in sr.get("cases", []):
            per_case.setdefault(str(row["id"]), []).append(1.0 if row.get("selected_hidden_pass") else 0.0)
    case_means = [statistics.mean(v) for v in per_case.values()]
    n_unique = len(case_means)
    case_se = (statistics.stdev(case_means) / math.sqrt(n_unique)) if n_unique > 1 else 0.0
    case_mean = statistics.mean(case_means) if case_means else 0.0
    all_prompt_toks = [
        row["generation_stats"]["prompt_tokens"]
        for sr in seed_runs
        for row in sr.get("cases", [])
        if isinstance(row.get("generation_stats"), dict) and "prompt_tokens" in row["generation_stats"]
    ]
    all_out_toks = [
        row["generation_stats"]["selected_output_tokens"]
        for sr in seed_runs
        for row in sr.get("cases", [])
        if isinstance(row.get("generation_stats"), dict) and "selected_output_tokens" in row["generation_stats"]
    ]
    return {
        "n_seeds": len(seed_runs),
        "n_unique_cases": n_unique,
        "n_cases_per_seed": seed_runs[0]["n_cases"] if seed_runs else 0,
        "mean_selected_hidden_rate": round(statistics.mean(rates), 4) if rates else 0.0,
        "std_selected_hidden_rate": round(statistics.stdev(rates), 4) if len(rates) > 1 else 0.0,
        "case_clustered_se": round(case_se, 4),
        "case_clustered_ci95": [round(max(0.0, case_mean - 1.96 * case_se), 4), round(min(1.0, case_mean + 1.96 * case_se), 4)],
        "pooled_selected_hidden": f"{total_pass}/{total_n}",
        "pooled_selected_hidden_rate": round(total_pass / max(1, total_n), 4),
        "mean_greedy_hidden_rate": round(statistics.mean(greedy_rates), 4) if greedy_rates else 0.0,
        "mean_p50_latency_ms": round(statistics.mean(p50s), 2) if p50s else 0.0,
        "mean_p95_latency_ms": round(statistics.mean(p95s), 2) if p95s else 0.0,
        "generation_telemetry": {
            "prompt_tokens_mean": round(statistics.mean(all_prompt_toks), 2) if all_prompt_toks else 0.0,
            "output_tokens_mean": round(statistics.mean(all_out_toks), 2) if all_out_toks else 0.0,
            "output_tokens_max": max(all_out_toks) if all_out_toks else 0,
            "selected_length_cap_hits": sum(int(r.get("selected_length_cap_hits", 0)) for r in seed_runs),
            "selected_eos_hits": sum(int(r.get("selected_eos_hits", 0)) for r in seed_runs),
            "selected_boundary_stop_hits": sum(int(r.get("selected_boundary_stop_hits", 0)) for r in seed_runs),
            "selected_assembly_empty_count": sum(int(r.get("selected_assembly_empty_count", 0)) for r in seed_runs),
            "ast_fail_count": sum(int(r.get("ast_fail_count", 0)) for r in seed_runs),
            "ast_fail_on_length_cap": sum(int(r.get("ast_fail_on_length_cap", 0)) for r in seed_runs),
        },
        "per_seed": seed_runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Corrected blind confirmation evaluator for NCM specialist backbones.")
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--model-repo", default=None, help="Canonical HF repo ID for receipt provenance")
    parser.add_argument("--revision", default=None, help="Pinned model snapshot/commit revision")
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit", "native"), default="4bit")
    parser.add_argument("--fix-mistral-regex", action="store_true")
    parser.add_argument("--regex-adapter", type=Path, default=None)
    parser.add_argument("--data-adapter", type=Path, default=None)
    parser.add_argument("--public-regex", type=Path, required=True)
    parser.add_argument("--public-data", type=Path, required=True)
    parser.add_argument("--hidden-frozen", type=Path, required=True)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-two-adapter-reload", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    pub_rx_cases = load_cases(args.public_regex, "regex_parsing")
    pub_data_cases = load_cases(args.public_data, "data")
    hid_rx_cases = load_cases(args.hidden_frozen, "regex_parsing")
    hid_data_cases = load_cases(args.hidden_frozen, "data")
    validate_blind_cases(hid_rx_cases, "regex_parsing")
    validate_blind_cases(hid_data_cases, "data")

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    reg_payload = build_scratch_registry(
        base_model=args.base_model,
        revision=args.revision,
        quantization=args.quantization,
        fix_mistral_regex=args.fix_mistral_regex,
        regex_adapter=args.regex_adapter,
        data_adapter=args.data_adapter,
    )
    with tempfile.TemporaryDirectory(prefix="ncm-confirm-reg-") as tmpdir:
        reg_path = Path(tmpdir) / "scratch_registry.json"
        reg_path.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")

        registry = NCMModelRegistry(str(reg_path), device=args.device)
        registry.load_all()
        load_s = round(time.perf_counter() - t_load0, 2)
        post_load_gpu_alloc_mb = (
            round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            if (args.device.startswith("cuda") and torch.cuda.is_available())
            else 0.0
        )
        post_load_device_vram_mb = get_nvidia_smi_used_mb()
        post_load_host_rss_mb = get_host_rss_mb()

        engine = NCMInferenceEngine(registry)

        rx_seed_runs: List[Dict[str, Any]] = []
        data_seed_runs: List[Dict[str, Any]] = []
        for s in args.seeds:
            rx_seed_runs.append(
                evaluate_domain_blind(
                    engine, "regex_parsing", hid_rx_cases,
                    num_candidates=args.num_candidates, seed=s, blind_post_selection=True,
                )
            )
            data_seed_runs.append(
                evaluate_domain_blind(
                    engine, "data", hid_data_cases,
                    num_candidates=args.num_candidates, seed=s, blind_post_selection=True,
                )
            )

        two_adapter_check = None
        if args.verify_two_adapter_reload and args.regex_adapter and args.data_adapter:
            two_adapter_check = verify_two_adapter_alternation_and_reload(
                registry, engine, pub_rx_cases, pub_data_cases
            )

        peak_gpu_alloc_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if (args.device.startswith("cuda") and torch.cuda.is_available())
            else 0.0
        )
        peak_gpu_res_mb = (
            round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
            if (args.device.startswith("cuda") and torch.cuda.is_available())
            else 0.0
        )
        peak_device_vram_mb = get_nvidia_smi_used_mb()
        peak_host_rss_mb = get_host_rss_mb()

    git_info = get_git_identity(_NCM_ROOT.parent)
    rx_agg = _aggregate_multiseed(rx_seed_runs)
    data_agg = _aggregate_multiseed(data_seed_runs)

    report = {
        "schema_version": 2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_name": args.arm_name,
        "receipt": {
            "git_commit": git_info["git_commit"],
            "git_dirty": git_info["git_dirty"],
            "model_repo": args.model_repo or args.base_model,
            "base_model_path": args.base_model,
            "model_revision": args.revision,
            "quantization": args.quantization,
            "fix_mistral_regex": bool(args.fix_mistral_regex),
            "regex_adapter_path": str(args.regex_adapter) if args.regex_adapter else None,
            "regex_adapter_sha256": dir_sha256(args.regex_adapter),
            "data_adapter_path": str(args.data_adapter) if args.data_adapter else None,
            "data_adapter_sha256": dir_sha256(args.data_adapter),
            "hidden_frozen_path": str(args.hidden_frozen),
            "hidden_frozen_sha256": compute_file_sha256(args.hidden_frozen),
            "public_regex_sha256": compute_file_sha256(args.public_regex),
            "public_data_sha256": compute_file_sha256(args.public_data),
            "verifier_posture": "python_ast_exec_post_selection_blind",
            "selection_mode": "public_only_post_selection_hidden_grade",
            "num_candidates": args.num_candidates,
            "enable_branching": False,
            "seeds": list(args.seeds),
        },
        "load_s": load_s,
        "post_load_gpu_alloc_mb": post_load_gpu_alloc_mb,
        "peak_gpu_alloc_mb": peak_gpu_alloc_mb,
        "peak_gpu_reserved_mb": peak_gpu_res_mb,
        "post_load_device_vram_mb": post_load_device_vram_mb,
        "peak_device_vram_mb": peak_device_vram_mb,
        "post_load_host_rss_mb": post_load_host_rss_mb,
        "peak_host_rss_mb": peak_host_rss_mb,
        "blind_confirmation": {
            "regex_parsing": rx_agg,
            "data": data_agg,
        },
        "two_adapter_reload_check": two_adapter_check,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "arm_name": args.arm_name,
        "git_commit": git_info["git_commit"],
        "peak_gpu_alloc_mb": peak_gpu_alloc_mb,
        "peak_device_vram_mb": peak_device_vram_mb,
        "blind_rx": f"mean={rx_agg['mean_selected_hidden_rate']:.3f}±{rx_agg['std_selected_hidden_rate']:.3f} pooled={rx_agg['pooled_selected_hidden']} p95={rx_agg['mean_p95_latency_ms']}ms",
        "blind_data": f"mean={data_agg['mean_selected_hidden_rate']:.3f}±{data_agg['std_selected_hidden_rate']:.3f} pooled={data_agg['pooled_selected_hidden']} p95={data_agg['mean_p95_latency_ms']}ms",
        "two_adapter_ok": two_adapter_check["ok"] if two_adapter_check else None,
        "two_adapter_identity_ok": two_adapter_check["identity_ok"] if two_adapter_check else None,
        "two_adapter_functional_ok": two_adapter_check["functional_ok"] if two_adapter_check else None,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
