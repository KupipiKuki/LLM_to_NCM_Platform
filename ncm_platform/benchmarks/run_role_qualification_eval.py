"""General per-role blind qualification evaluator for the 27-specialist full-roster rollout.

Inherits all Sol-verified guarantees from `run_backbone_pilot_eval.py`:
- Fail-fast `validate_blind_cases` startup guard (no silent fallback to public assertions).
- Strict post-selection hidden grading (`public_unit_tests` only during candidate selection).
- Immutable receipt binding (`git_commit`, `git_dirty`, `model_repo`, `model_revision`,
  `fix_mistral_regex`, adapter directory SHA-256, frozen blind suite SHA-256, seeds).
- Case-clustered multi-seed aggregation (`n_unique_cases`, `case_clustered_se`, `case_clustered_ci95`).
- Direct expert execution verification (`executed_expert == role`, zero unexpected fallback).
- Optional shared-backbone two-adapter alternation & reload verification (`identity_ok` + `functional_ok`)
  pairing the target role with an anchor role (e.g. `core` or `regex_parsing`).
"""

from __future__ import annotations

import argparse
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

from benchmarks.run_backbone_pilot_eval import (
    _aggregate_multiseed,
    dir_sha256,
    evaluate_domain_blind,
    get_git_identity,
    get_host_rss_mb,
    get_nvidia_smi_used_mb,
    load_cases,
    validate_blind_cases,
)
from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry, compute_file_sha256


def build_role_scratch_registry(
    *,
    role: str,
    verifier: str,
    default_temperature: float,
    base_model: str,
    revision: Optional[str],
    quantization: str,
    fix_mistral_regex: bool,
    adapter_path: Optional[Path],
    anchor_role: Optional[str] = None,
    anchor_adapter_path: Optional[Path] = None,
    anchor_verifier: str = "python_ast_exec",
    max_new_tokens: Optional[int] = None,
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
        "description": f"Isolated qualification scratch pool for {base_model} ({role})",
    }
    if revision:
        pool_cfg["revision"] = revision

    role_entry: Dict[str, Any] = {
        "enabled": True,
        "pool": "qual_pool",
        "adapter_path": str(adapter_path) if adapter_path else None,
        "verifier": verifier,
        "default_temperature": default_temperature,
        "fallback_expert": None,  # Disable fallback so primary role identity is strictly verified
        "description": f"Qualification candidate specialist: {role}",
    }
    if max_new_tokens is not None:
        role_entry["max_new_tokens"] = int(max_new_tokens)

    experts: Dict[str, Any] = {role: role_entry}
    if anchor_role and anchor_role != role:
        experts[anchor_role] = {
            "enabled": True,
            "pool": "qual_pool",
            "adapter_path": str(anchor_adapter_path) if anchor_adapter_path else None,
            "verifier": anchor_verifier,
            "default_temperature": 0.35,
            "fallback_expert": None,
            "description": f"Shared-backbone anchor specialist: {anchor_role}",
        }
    return {
        "runtime_version": "3.2.0-full-roster-qual",
        "max_vram_gb": max_vram_gb,
        "entropy_branch_threshold": 4.5,
        "pools": {"qual_pool": pool_cfg},
        "experts": experts,
    }


def validate_anchor_cases(anchor_role: Optional[str], anchor_cases: Optional[List[Dict[str, Any]]]) -> None:
    """Fail closed when an anchor role is configured without a non-empty, runnable case set."""
    if not anchor_role:
        return
    if not anchor_cases:
        raise ValueError(
            f"Anchor role {anchor_role!r} configured with empty or missing anchor_cases; "
            "provide a non-empty --anchor-public-jsonl containing runnable cases for that role."
        )
    runnable = [
        c for c in anchor_cases
        if [str(t).strip() for t in (c.get("public_unit_tests") or c.get("unit_tests") or []) if str(t).strip()]
    ]
    if not runnable:
        raise ValueError(
            f"Anchor role {anchor_role!r} has {len(anchor_cases)} loaded cases, "
            "but 0 runnable cases with non-empty public_unit_tests/unit_tests."
        )


def verify_role_reload(
    registry: NCMModelRegistry,
    engine: NCMInferenceEngine,
    role: str,
    role_cases: List[Dict[str, Any]],
    anchor_role: Optional[str] = None,
    anchor_cases: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify shared-backbone reload identity and pre/post-reload deterministic functional pass."""
    if anchor_role and anchor_role != role:
        validate_anchor_cases(anchor_role, anchor_cases)

    pool_before = registry.pools["qual_pool"]
    backbone_id_before = id(pool_before.hf_model)
    adapters_before = sorted(getattr(pool_before.hf_model, "peft_config", {}).keys())

    def _find_passing(dom: str, cases: List[Dict[str, Any]], allow_hidden_post_eval: bool = False):
        for c in cases:
            tests = list(c.get("public_unit_tests") or c.get("unit_tests") or [])
            if not tests and allow_hidden_post_eval:
                tests = list(c.get("hidden_unit_tests") or [])
            if not tests:
                continue
            cond = engine.pack_header_condition(dom, str(c["header"]), num_candidates=1)
            resp = engine.generate_candidates(dom, cond, unit_tests=tests, temperature=0.0, enable_branching=False)
            if resp.ast_valid and resp.tests_passed and resp.executed_expert == dom:
                return c, True
        return (cases[0] if cases else None), False

    role_fix, role_pre_ok = _find_passing(role, role_cases, allow_hidden_post_eval=True)
    anc_fix, anc_pre_ok = (None, True)
    need_anchor = bool(anchor_role and anchor_role != role)
    if need_anchor:
        anc_fix, anc_pre_ok = _find_passing(anchor_role, anchor_cases or [])

    t0 = time.perf_counter()
    registry.reload_from_path(registry.registry_path)
    reload_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    pool_after = registry.pools["qual_pool"]
    backbone_reused = id(pool_after.hf_model) == backbone_id_before
    adapters_after = sorted(getattr(pool_after.hf_model, "peft_config", {}).keys())

    post_role_ok = False
    post_role_expert = None
    if role_fix is not None:
        rtests = list(role_fix.get("public_unit_tests") or role_fix.get("unit_tests") or role_fix.get("hidden_unit_tests") or [])
        pr = engine.generate_candidates(
            role,
            engine.pack_header_condition(role, str(role_fix["header"]), num_candidates=1),
            unit_tests=rtests,
            temperature=0.0,
            enable_branching=False,
        )
        post_role_ok = bool(pr.ast_valid and pr.tests_passed and pr.executed_expert == role)
        post_role_expert = pr.executed_expert

    post_anc_ok = not need_anchor
    post_anc_expert = None
    if need_anchor and anc_fix is not None:
        atests = list(anc_fix.get("public_unit_tests") or anc_fix.get("unit_tests") or [])
        pa = engine.generate_candidates(
            anchor_role,
            engine.pack_header_condition(anchor_role, str(anc_fix["header"]), num_candidates=1),
            unit_tests=atests,
            temperature=0.0,
            enable_branching=False,
        )
        post_anc_ok = bool(pa.ast_valid and pa.tests_passed and pa.executed_expert == anchor_role)
        post_anc_expert = pa.executed_expert

    expected_set = {role} | ({anchor_role} if need_anchor else set())
    anchor_identity_ok = (not need_anchor) or (post_anc_expert == anchor_role)
    identity_ok = bool(
        backbone_reused
        and set(adapters_after) == expected_set
        and post_role_expert == role
        and anchor_identity_ok
    )
    functional_ok = bool(role_pre_ok and post_role_ok and anc_pre_ok and post_anc_ok)
    return {
        "ok": bool(identity_ok and functional_ok),
        "identity_ok": identity_ok,
        "functional_ok": functional_ok,
        "backbone_reused_on_reload": backbone_reused,
        "reload_ms": reload_ms,
        "mounted_adapters_before": adapters_before,
        "mounted_adapters_after": adapters_after,
        "role_fixture_id": role_fix.get("id") if role_fix else None,
        "anchor_fixture_id": anc_fix.get("id") if anc_fix else None,
        "post_reload_role_expert": post_role_expert,
        "post_reload_anchor_expert": post_anc_expert,
        "pre_reload_role_passed": role_pre_ok,
        "post_reload_role_passed": post_role_ok,
        "pre_reload_anchor_passed": anc_pre_ok,
        "post_reload_anchor_passed": post_anc_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-role blind qualification evaluator for 27-specialist rollout.")
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--verifier", default="python_ast_exec")
    parser.add_argument("--default-temperature", type=float, default=0.35)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--model-repo", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit", "native"), default="4bit")
    parser.add_argument("--fix-mistral-regex", action="store_true")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--anchor-role", default=None)
    parser.add_argument("--anchor-adapter-path", type=Path, default=None)
    parser.add_argument("--anchor-public-jsonl", type=Path, default=None)
    parser.add_argument("--hidden-frozen", type=Path, required=True)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 271])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-reload", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    # Fail fast before loading GPU weights if any blind case lacks hidden_unit_tests
    hid_cases = load_cases(args.hidden_frozen, args.role)
    validate_blind_cases(hid_cases, args.role)
    if args.verifier.lower() in ("gdscript_static_headless", "godot_4_7", "gdscript"):
        if os.getenv("NCM_GODOT_HEADLESS", "0").strip() != "1":
            raise ValueError(
                "Godot qualification requires NCM_GODOT_HEADLESS=1 (and NCM_GODOT_BIN or godot on PATH)."
            )

    anchor_cases = None
    if args.anchor_role and args.anchor_role != args.role:
        if args.anchor_public_jsonl is None:
            raise ValueError(
                f"Anchor role {args.anchor_role!r} requires --anchor-public-jsonl to be provided."
            )
        anchor_cases = load_cases(args.anchor_public_jsonl, args.anchor_role)
        validate_anchor_cases(args.anchor_role, anchor_cases)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    reg_payload = build_role_scratch_registry(
        role=args.role,
        verifier=args.verifier,
        default_temperature=args.default_temperature,
        base_model=args.base_model,
        revision=args.revision,
        quantization=args.quantization,
        fix_mistral_regex=args.fix_mistral_regex,
        adapter_path=args.adapter_path,
        anchor_role=args.anchor_role,
        anchor_adapter_path=args.anchor_adapter_path,
        max_new_tokens=args.max_new_tokens,
    )
    with tempfile.TemporaryDirectory(prefix=f"ncm-role-{args.role}-") as tmpdir:
        reg_path = Path(tmpdir) / "scratch_registry.json"
        reg_path.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")

        registry = NCMModelRegistry(str(reg_path), device=args.device)
        registry.load_all()
        load_s = round(time.perf_counter() - t_load0, 2)
        engine = NCMInferenceEngine(registry)

        seed_runs: List[Dict[str, Any]] = []
        for s in args.seeds:
            seed_runs.append(
                evaluate_domain_blind(
                    engine,
                    args.role,
                    hid_cases,
                    num_candidates=args.num_candidates,
                    seed=s,
                    blind_post_selection=True,
                )
            )

        reload_check = None
        if args.verify_reload and args.adapter_path is not None:
            reload_check = verify_role_reload(
                registry,
                engine,
                args.role,
                hid_cases,
                anchor_role=args.anchor_role,
                anchor_cases=anchor_cases,
            )

        peak_gpu_alloc_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if (args.device.startswith("cuda") and torch.cuda.is_available())
            else 0.0
        )
        peak_device_vram_mb = get_nvidia_smi_used_mb()
        peak_host_rss_mb = get_host_rss_mb()

    agg = _aggregate_multiseed(seed_runs)
    # Verify zero unexpected fallback across all blind trials
    all_executed_requested = all(
        c.get("executed_expert") == args.role
        for sr in seed_runs
        for c in sr.get("cases", [])
    )
    git_info = get_git_identity(_NCM_ROOT.parent)
    report = {
        "schema_version": 2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_name": args.arm_name,
        "role": args.role,
        "receipt": {
            "git_commit": git_info["git_commit"],
            "git_dirty": git_info["git_dirty"],
            "model_repo": args.model_repo or args.base_model,
            "base_model_path": args.base_model,
            "model_revision": args.revision,
            "quantization": args.quantization,
            "fix_mistral_regex": bool(args.fix_mistral_regex),
            "adapter_path": str(args.adapter_path) if args.adapter_path else None,
            "adapter_sha256": dir_sha256(args.adapter_path),
            "anchor_role": args.anchor_role,
            "anchor_adapter_sha256": dir_sha256(args.anchor_adapter_path),
            "hidden_frozen_path": str(args.hidden_frozen),
            "hidden_frozen_sha256": compute_file_sha256(args.hidden_frozen),
            "verifier": args.verifier,
            "bwrap_enabled": os.getenv("NCM_BWRAP_VERIFY", "0").strip() == "1",
            "godot_headless": os.getenv("NCM_GODOT_HEADLESS", "0").strip() == "1",
            "godot_bin": os.getenv("NCM_GODOT_BIN", "").strip() or None,
            "selection_mode": "public_only_post_selection_hidden_grade",
            "num_candidates": args.num_candidates,
            "max_new_tokens": args.max_new_tokens,
            "enable_branching": False,
            "seeds": list(args.seeds),
        },
        "load_s": load_s,
        "peak_gpu_alloc_mb": peak_gpu_alloc_mb,
        "peak_device_vram_mb": peak_device_vram_mb,
        "peak_host_rss_mb": peak_host_rss_mb,
        "all_executed_requested_expert": all_executed_requested,
        "blind_qualification": agg,
        "reload_check": reload_check,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "arm_name": args.arm_name,
        "role": args.role,
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "pooled": agg["pooled_selected_hidden"],
        "case_mean_rate": agg["mean_selected_hidden_rate"],
        "case_clustered_se": agg["case_clustered_se"],
        "p50_ms": agg["mean_p50_latency_ms"],
        "p95_ms": agg["mean_p95_latency_ms"],
        "all_executed_requested_expert": all_executed_requested,
        "reload_ok": reload_check["ok"] if reload_check else None,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
