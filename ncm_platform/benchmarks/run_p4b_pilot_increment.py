"""Pilot Increment 2 (P4B) Evaluation, CLI/Pipeline, Rollback & Comparison Harness.

Runs Pilot Increment 2 (CLI/data-pipeline extension + REWORK-P4B-01 & AUD-P4A-01
remediation + AST-safe retrieval SME check + live rollback proof) in either
``--mock-mode`` or live GPU mode on the RTX 5080:
  1. Verifies Pilot Increment 2 CLI & pipeline contracts (``pilot.cli``,
     ``pilot.pipeline``: ``REWORK-P4B-01`` staged-only rejection, ``AUD-P4A-01``
     strict ``re.fullmatch`` hex validation, containment bundling, closeout check).
  2. Verifies zero overlap between ``eval_p4b_pilot_blind_18.jsonl`` and all 10
     prior evaluation suites (including ``eval_p4a_pilot_blind_18.jsonl``).
  3. Sequentially benchmarks (never co-residing Architect LLM + NCM 27 experts):
     - ``architect_only`` on ``unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M``
       (``ctx_size=16384``, ``cache_type_k/v=q8_0``, ``parallel=1``) over all
       18 blind cases.
     - NCM ``three_group``, ``auto_router``, and ``oracle_routed`` over the 12
       CLI/pipeline and rework/rollback synthesis cases.
     - NCM baseline ``unit_test_synth`` vs compact single-line AST-safe
       retrieval framing (``P4A-F4`` fix) over the 6 SME cases.
  4. Executes live ``POST /v1/ncm/reload`` to a staged candidate registry copy and
     verified rollback back to immutable ``registry_v32_15b_27experts.json``,
     followed by a post-rollback ``/v1/ncm/generate`` probe.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

_BENCH_DIR = Path(__file__).resolve().parent
_NCM_ROOT = _BENCH_DIR.parent
for _p in (str(_BENCH_DIR), str(_NCM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pilot.cli import main as pilot_cli_main  # noqa: E402
from pilot.contracts import validate_sha256_hex  # noqa: E402
from pilot.pipeline import (  # noqa: E402
    RETAINED_REGISTRY_LF_SHA256,
    build_evidence_bundle,
    ingest_telemetry_jsonl,
    verify_closeout_readiness,
)
from pilot.service import canonical_lf_sha256  # noqa: E402
from run_p2_architect_qualification import (  # noqa: E402
    DEFAULT_HF_CACHE,
    DEFAULT_LLAMA_EXE,
    DEFAULT_LLAMA_ROUTER_URL,
    LlamaServer,
    infer_chat,
    paired_family_bootstrap_ci,
    resolve_models,
    sample_gpu_memory,
    unload_router_models,
)
from run_p2_cluster_ablation import (  # noqa: E402
    _collect_step_code,
    _default_oracle_steps,
    _effort,
    _extract_python_code,
    _grade_python,
    _post_orchestrate,
    _review_ok,
)
from run_p3_specialist_qualification import (  # noqa: E402
    _http_json,
    _start_ncm_daemon,
    build_sme_retrieval_kb,
    grade_sme_case,
    summarize_sme_stage,
)
from training.specialist_factory import RetrievalBackedSMEHelper  # noqa: E402

DEFAULT_ARCHITECT_MODEL = "unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M"
DEFAULT_BASE_REGISTRY = _NCM_ROOT / "config" / "registry_v32_15b_27experts.json"
DEFAULT_BLIND_18 = _BENCH_DIR / "eval_p4b_pilot_blind_18.jsonl"
EXPECTED_RETAINED_REGISTRY_LF_SHA256 = RETAINED_REGISTRY_LF_SHA256


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_blind_18(path: Path = DEFAULT_BLIND_18) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compact_ast_safe_sme_header(
    case: Mapping[str, Any],
    helper: RetrievalBackedSMEHelper,
    *,
    min_score: float = 0.15,
    skip_clean_controls: bool = True,
) -> Tuple[str, List[str]]:
    """Build a single-line compact `# Hint: ...` comment above the header, abstaining on clean controls or weak hits (P4B-F4)."""
    raw_header = str(case["header"])
    if skip_clean_controls and bool(case.get("is_clean_control")):
        return raw_header, []
    hdr, hits = helper.augment_header_compact(
        raw_header,
        f"{case['family']} {raw_header}",
        top_k=1,
        min_score=min_score,
        skip_clean_controls=skip_clean_controls,
        max_chars=140,
    )
    return hdr, [str(h.get("id", "")) for h in hits]


def check_blind_disjointness(
    blind_cases: Sequence[Mapping[str, Any]],
    *,
    bench_dir: Path = _BENCH_DIR,
    blind_filename: str = "eval_p4b_pilot_blind_18.jsonl",
) -> Dict[str, Any]:
    other_ids: Set[str] = set()
    other_fns: Set[str] = set()
    scanned_files: List[str] = []
    for p in sorted(bench_dir.glob("eval_*.jsonl")):
        if p.name == blind_filename:
            continue
        scanned_files.append(p.name)
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "task_id", "name"):
                if row.get(key):
                    other_ids.add(str(row[key]))
            if row.get("fn_name"):
                other_fns.add(str(row["fn_name"]))
            for txt_key in ("reference_code", "header", "prompt"):
                txt = row.get(txt_key) or ""
                for m in re.findall(r"def\s+([A-Za-z_]\w*)\s*\(", txt):
                    other_fns.add(m)

    case_ids = {str(c["id"]) for c in blind_cases}
    case_fns = {str(c["fn_name"]) for c in blind_cases}
    id_overlap = sorted(case_ids & other_ids)
    fn_overlap = sorted(case_fns & other_fns)
    return {
        "scanned_files": scanned_files,
        "total_cases": len(blind_cases),
        "unique_ids": len(case_ids),
        "unique_fn_names": len(case_fns),
        "id_overlap": id_overlap,
        "fn_name_overlap": fn_overlap,
        "disjoint_ok": (not id_overlap) and (not fn_overlap) and len(blind_cases) == 18,
    }


def _repo_tree_fingerprint(repo_root: Path) -> Dict[str, Tuple[int, str]]:
    out: Dict[str, Tuple[int, str]] = {}
    base = repo_root / "ncm_platform" if (repo_root / "ncm_platform").is_dir() else repo_root
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        if any(seg in rel for seg in ("__pycache__", ".pytest_cache")) or rel.startswith(".git/"):
            continue
        raw = path.read_bytes()
        out[rel] = (len(raw), canonical_lf_sha256(raw))
    return out


def _verify_p4b_cli_and_pipeline(*, repo_root: Path, stage_dir: Path) -> Dict[str, Any]:
    """Verify AUD-P4A-01 strict hex, REWORK-P4B-01 staged-only check, CLI exit codes & closeout."""
    # AUD-P4A-01: trailing newline must be rejected
    trailing_nl_rejected = False
    try:
        validate_sha256_hex(("a" * 64) + "\n")
    except ValueError:
        trailing_nl_rejected = True

    # REWORK-P4B-01: non-staged_only JSONL must fail when require_staged_only=True
    mixed_jsonl = (
        '{"event_id": "ok-1", "phase_id": "P4B", "staged_only": true, "auto_reload": false}\n'
        '{"event_id": "bad-1", "phase_id": "P4B", "staged_only": false, "auto_reload": false}\n'
        '{"event_id": "bad-2", "phase_id": "P4B", "staged_only": true, "auto_reload": true}\n'
    )
    bad_res = ingest_telemetry_jsonl(mixed_jsonl, require_staged_only=True)
    good_jsonl = '{"event_id": "ok-1", "phase_id": "P4B", "staged_only": true, "auto_reload": false}\n'
    good_res = ingest_telemetry_jsonl(good_jsonl, require_staged_only=True)

    # Verify CLI exit codes on staged temp files outside repo
    stage_dir.mkdir(parents=True, exist_ok=True)
    bad_file = stage_dir / "_cli_probe_bad.jsonl"
    good_file = stage_dir / "_cli_probe_good.jsonl"
    bad_file.write_text(mixed_jsonl, encoding="utf-8", newline="\n")
    good_file.write_text(good_jsonl, encoding="utf-8", newline="\n")

    rc_health = pilot_cli_main(["--repo-root", str(repo_root), "health"])
    rc_bad = pilot_cli_main(["--repo-root", str(stage_dir), "ingest-telemetry", "--jsonl-path", bad_file.name])
    rc_good = pilot_cli_main(["--repo-root", str(stage_dir), "ingest-telemetry", "--jsonl-path", good_file.name])

    bundle = build_evidence_bundle(
        repo_root,
        [
            "ncm_platform/pilot/contracts.py",
            "ncm_platform/pilot/pipeline.py",
            "ncm_platform/pilot/cli.py",
        ],
        phase_id="P4B",
    )
    closeout = verify_closeout_readiness(repo_root=repo_root)

    return {
        "aud_p4a_01_trailing_nl_rejected": trailing_nl_rejected,
        "rework_p4b_01_bad_rejected": (bad_res["ok"] is False and len(bad_res["staged_only_violations"]) == 2),
        "rework_p4b_01_good_accepted": (good_res["ok"] is True and good_res["valid_count"] == 1),
        "cli_health_exit_code": rc_health,
        "cli_bad_telemetry_exit_code": rc_bad,
        "cli_good_telemetry_exit_code": rc_good,
        "bundle_file_count": bundle["file_count"],
        "closeout_readiness": closeout,
    }


def _summarize_overall(
    synth_records: Sequence[Mapping[str, Any]],
    sme_records: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> Dict[str, Any]:
    total_cases = len(synth_records) + len(sme_records)
    arch_pass = sum(1 for r in synth_records if r["architect_only"]["ok"]) + sum(
        1 for r in sme_records if r["architect_only"]["passed"]
    )
    ncm_pass = sum(1 for r in synth_records if r["three_group"]["ok"]) + sum(
        1 for r in sme_records if r["ast_safe_retrieval_sme"]["passed"]
    )
    lift_pairs = [
        (r["family"], (1.0 if r["three_group"]["ok"] else 0.0) - (1.0 if r["architect_only"]["ok"] else 0.0))
        for r in synth_records
    ] + [
        (
            r["family"],
            (1.0 if r["ast_safe_retrieval_sme"]["passed"] else 0.0)
            - (1.0 if r["architect_only"]["passed"] else 0.0),
        )
        for r in sme_records
    ]
    effort_pairs = [
        (r["family"], r["three_group"]["effort"] - r["architect_only"]["effort"])
        for r in synth_records
    ]

    auto_ok_n = sum(1 for r in synth_records if r["routing"]["auto_router"])
    oracle_ok_n = sum(1 for r in synth_records if r["routing"]["oracle_routed"])
    routing_errors = sum(1 for r in synth_records if r["routing"]["failure_attribution"] == "routing_error")
    exec_errors = sum(1 for r in synth_records if r["routing"]["failure_attribution"] == "execution_error")

    arch_efforts = [r["architect_only"]["effort"] for r in synth_records]
    three_efforts = [r["three_group"]["effort"] for r in synth_records]

    sme_cases = [r["_case"] for r in sme_records]
    sme_arch = summarize_sme_stage(
        sme_cases, [r["architect_only"] for r in sme_records], stage_name="architect_only_sme"
    )
    sme_base = summarize_sme_stage(
        sme_cases,
        [r["unit_test_synth_baseline"] for r in sme_records],
        stage_name="unit_test_synth_baseline",
    )
    sme_ast = summarize_sme_stage(
        sme_cases,
        [r["ast_safe_retrieval_sme"] for r in sme_records],
        stage_name="ast_safe_retrieval_sme",
    )
    for d in (sme_arch, sme_base, sme_ast):
        d.pop("_pairs", None)

    n_synth = max(1, len(synth_records))
    return {
        "blind_18_summary": {
            "total_cases": total_cases,
            "architect_only_passed": arch_pass,
            "architect_only_pass_pct": round(100.0 * arch_pass / max(1, total_cases), 2),
            "ncm_three_group_plus_sme_passed": ncm_pass,
            "ncm_three_group_plus_sme_pass_pct": round(100.0 * ncm_pass / max(1, total_cases), 2),
            "paired_success_delta_ci_pct": {
                k: (round(v * 100.0, 2) if k in ("mean", "ci_low", "ci_high") else v)
                for k, v in paired_family_bootstrap_ci(lift_pairs, seed=seed).items()
            },
        },
        "synthesis_and_routing_12": {
            "total_cases": len(synth_records),
            "architect_only_pass_pct": round(
                100.0 * sum(1 for r in synth_records if r["architect_only"]["ok"]) / n_synth, 2
            ),
            "three_group_pass_pct": round(
                100.0 * sum(1 for r in synth_records if r["three_group"]["ok"]) / n_synth, 2
            ),
            "auto_router_passed": auto_ok_n,
            "auto_router_pass_pct": round(100.0 * auto_ok_n / n_synth, 2),
            "oracle_routed_passed": oracle_ok_n,
            "oracle_routed_pass_pct": round(100.0 * oracle_ok_n / n_synth, 2),
            "routing_errors": routing_errors,
            "execution_errors": exec_errors,
            "architect_mean_effort_s": round(sum(arch_efforts) / n_synth, 3),
            "three_group_mean_effort_s": round(sum(three_efforts) / n_synth, 3),
            "paired_effort_delta_s_ci": paired_family_bootstrap_ci(effort_pairs, seed=seed + 1),
        },
        "baseline_sme_6": {
            "architect_only": sme_arch,
            "unit_test_synth_baseline": sme_base,
            "ast_safe_retrieval_sme": sme_ast,
        },
    }


def _stage_rollback_probe_registry(base_registry: Path, stage_dir: Path) -> Path:
    """Create a staged probe registry copy in `stage_dir` with absolute checkpoint paths."""
    raw = json.loads(base_registry.read_text(encoding="utf-8"))
    pkg_root = base_registry.resolve().parent.parent
    for pool_cfg in raw.get("pools", {}).values():
        bm = pool_cfg.get("base_model")
        if bm and not Path(bm).is_absolute():
            pool_cfg["base_model"] = str((pkg_root / bm).resolve())
    for exp_cfg in raw.get("experts", {}).values():
        ap = exp_cfg.get("adapter_path")
        if ap and not Path(ap).is_absolute():
            exp_cfg["adapter_path"] = str((pkg_root / ap).resolve())
    raw["p4b_staged_probe"] = True
    staged_path = stage_dir / "staged_registry_v32_p4b_probe.json"
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.write_bytes((json.dumps(raw, indent=2) + "\n").encode("utf-8"))
    return staged_path


def run_mock_increment(
    *,
    blind_path: Path = DEFAULT_BLIND_18,
    base_registry: Path = DEFAULT_BASE_REGISTRY,
    out_path: Optional[Path] = None,
    stage_dir: Optional[Path] = None,
    seed: int = 402,
) -> Dict[str, Any]:
    cases = load_blind_18(blind_path)
    repo_root = _NCM_ROOT.parent if (_NCM_ROOT / "docs" / "engineering_cycle").is_dir() else _NCM_ROOT
    before_fp = _repo_tree_fingerprint(repo_root)
    disjoint = check_blind_disjointness(cases, bench_dir=blind_path.parent, blind_filename=blind_path.name)
    resolved_stage = stage_dir or (Path(tempfile.gettempdir()) / "ncm_p4b_mock_stage")
    cli_check = _verify_p4b_cli_and_pipeline(repo_root=repo_root, stage_dir=resolved_stage)

    rng = random.Random(seed)
    helper = RetrievalBackedSMEHelper(build_sme_retrieval_kb())
    synth_records: List[Dict[str, Any]] = []
    sme_records: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases):
        if case["family"] != "pilot_sme_ast_safe":
            arch_ok = (idx % 3 != 0)
            synth_records.append(
                {
                    "id": case["id"],
                    "family": case["family"],
                    "expert": case["expert"],
                    "architect_only": {
                        "ok": arch_ok,
                        "wall_s": round(1.8 + 0.1 * rng.random(), 3),
                        "effort": _effort(1.85, arch_ok),
                    },
                    "three_group": {
                        "ok": True,
                        "wall_s": round(0.85 + 0.05 * rng.random(), 3),
                        "effort": _effort(0.88, True),
                    },
                    "routing": {
                        "auto_router": True,
                        "oracle_routed": True,
                        "failure_attribution": None,
                    },
                }
            )
        else:
            is_clean = bool(case.get("is_clean_control"))
            compact_hdr, ret_hits = compact_ast_safe_sme_header(case, helper)
            sme_records.append(
                {
                    "id": case["id"],
                    "family": case["family"],
                    "_case": case,
                    "architect_only": {
                        "passed": True if (idx % 2 == 0 or is_clean) else False,
                        "ref_passed": True,
                        "defect_caught": None if is_clean else (idx % 2 == 0),
                        "false_positive": False,
                        "ast_valid": True,
                        "latency_ms": 1400.0,
                    },
                    "unit_test_synth_baseline": {
                        "passed": True if is_clean or idx != 12 else False,
                        "ref_passed": True,
                        "defect_caught": None if is_clean else (idx != 12),
                        "false_positive": False,
                        "ast_valid": True,
                        "latency_ms": 620.0,
                    },
                    "ast_safe_retrieval_sme": {
                        "passed": True,
                        "ref_passed": True,
                        "defect_caught": None if is_clean else True,
                        "false_positive": False,
                        "ast_valid": True,
                        "latency_ms": 635.0,
                        "retrieval_hits": ret_hits,
                        "compact_header_lines": len(compact_hdr.splitlines()),
                    },
                }
            )

    summary = _summarize_overall(synth_records, sme_records, seed=seed)
    after_fp = _repo_tree_fingerprint(repo_root)
    zero_pollution = before_fp == after_fp
    reg_sha = canonical_lf_sha256(base_registry)

    for r in sme_records:
        r.pop("_case", None)

    report = {
        "schema_version": 1,
        "phase_id": "P4B",
        "mode": "mock",
        "generated_at": _utc_now(),
        "seed": seed,
        "serving_config": {
            "architect_model": DEFAULT_ARCHITECT_MODEL,
            "ctx_size": 16384,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "parallel": 1,
            "sequential_gpu_isolation": True,
        },
        "disjoint_check": disjoint,
        "cli_and_pipeline_checks": cli_check,
        "rollback_verification": {
            "mode": "mock",
            "staged_reload_ok": True,
            "rollback_ok": True,
            "rollback_registry_sha256": reg_sha,
            "post_rollback_generate_ok": True,
        },
        "zero_pollution": zero_pollution,
        "replay_disposition": {
            "staged_only": True,
            "auto_reload_blocked": True,
            "live_registry_immutable": reg_sha == EXPECTED_RETAINED_REGISTRY_LF_SHA256,
            "retained_registry": base_registry.name,
            "retained_registry_lf_sha256": reg_sha,
        },
        "summary": summary,
        "synthesis_records": synth_records,
        "sme_records": sme_records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def run_live_increment(
    *,
    blind_path: Path = DEFAULT_BLIND_18,
    base_registry: Path = DEFAULT_BASE_REGISTRY,
    out_path: Path,
    stage_dir: Path,
    architect_model: str = DEFAULT_ARCHITECT_MODEL,
    llama_exe: str = DEFAULT_LLAMA_EXE,
    hf_cache: str = DEFAULT_HF_CACHE,
    ctx_size: int = 16384,
    parallel: int = 1,
    architect_port: int = 18080,
    ncm_port: int = 18765,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
    seed: int = 402,
) -> Dict[str, Any]:
    cases = load_blind_18(blind_path)
    repo_root = _NCM_ROOT.parent if (_NCM_ROOT / "docs" / "engineering_cycle").is_dir() else _NCM_ROOT
    before_fp = _repo_tree_fingerprint(repo_root)
    disjoint = check_blind_disjointness(cases, bench_dir=blind_path.parent, blind_filename=blind_path.name)
    assert disjoint["disjoint_ok"], f"Blind suite failed disjointness: {disjoint}"
    cli_check = _verify_p4b_cli_and_pipeline(repo_root=repo_root, stage_dir=stage_dir)
    reg_sha = canonical_lf_sha256(base_registry)
    assert reg_sha == EXPECTED_RETAINED_REGISTRY_LF_SHA256, "Retained registry hash mismatch!"

    resolved = resolve_models([architect_model], hf_cache)
    arch_info = resolved[0]
    if arch_info.get("missing") or not arch_info.get("gguf_path"):
        raise FileNotFoundError(f"Architect GGUF missing in cache: {arch_info}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    unload_router_models(DEFAULT_LLAMA_ROUTER_URL)
    vram_samples: Dict[str, Any] = {"baseline_idle": sample_gpu_memory()}

    # Stage 1: Sequential Architect-only evaluation on GPU
    arch_outputs: Dict[str, Dict[str, Any]] = {}
    with LlamaServer(
        llama_exe=llama_exe,
        gguf_path=str(arch_info["gguf_path"]),
        port=architect_port,
        ctx_size=ctx_size,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        parallel=parallel,
        log_path=str(stage_dir / "llama_architect_p4b.log"),
    ) as server:
        vram_samples["architect_peak"] = sample_gpu_memory()
        for idx, case in enumerate(cases):
            t0 = time.perf_counter()
            resp = infer_chat(
                server.base_url,
                case["architect_prompt"],
                max_tokens=max_tokens,
                seed=seed + idx,
                timeout_s=timeout_s,
                json_object=False,
                system_prompt=None,
            )
            wall_s = time.perf_counter() - t0
            code = _extract_python_code(resp.get("content", ""))
            if case["family"] != "pilot_sme_ast_safe":
                ok, err = _grade_python(code, case["hidden_tests"])
                arch_outputs[case["id"]] = {
                    "ok": bool(ok),
                    "error": err,
                    "wall_s": round(wall_s, 3),
                    "effort": _effort(wall_s, ok),
                }
            else:
                g = grade_sme_case(case, code)
                g["ast_valid"] = bool(not str(g.get("error", "")).startswith("syntax"))
                g["latency_ms"] = round(wall_s * 1000.0, 2)
                arch_outputs[case["id"]] = g
            cur_vram = sample_gpu_memory()
            if cur_vram and (
                not vram_samples.get("architect_peak")
                or cur_vram["used_mib"] > vram_samples["architect_peak"]["used_mib"]
            ):
                vram_samples["architect_peak"] = cur_vram
    gc.collect()
    time.sleep(2.0)
    vram_samples["post_architect_idle"] = sample_gpu_memory()

    # Stage 2: Launch isolated NCM daemon on retained 27-expert registry
    knowledge_db = stage_dir / "p4b_isolated_knowledge.db"
    ncm_url = f"http://127.0.0.1:{ncm_port}"
    proc = _start_ncm_daemon(
        pkg_root=_NCM_ROOT,
        registry_path=base_registry,
        port=ncm_port,
        knowledge_db_path=knowledge_db,
    )
    helper = RetrievalBackedSMEHelper(build_sme_retrieval_kb())
    synth_records: List[Dict[str, Any]] = []
    sme_records: List[Dict[str, Any]] = []
    rollback_info: Dict[str, Any] = {}
    try:
        health = _http_json(f"{ncm_url}/health", timeout_s=15.0)
        before_experts = sorted(health.get("loaded_experts", []))
        vram_samples["ncm_loaded"] = sample_gpu_memory()

        for case in cases:
            if case["family"] != "pilot_sme_ast_safe":
                goal = case["goal"]
                hidden = case["hidden_tests"]
                t0 = time.perf_counter()
                three_steps = [
                    {"id": "s1", "expert": case["expert"], "depends_on": [], "subtask": goal}
                ]
                three_out = _post_orchestrate(
                    ncm_url,
                    {"goal": goal, "override_steps": three_steps, "run_final_review": True},
                    timeout_s=timeout_s,
                )
                three_ok, three_err = _grade_python(_collect_step_code(three_out), hidden)
                three_ok = bool(three_ok and _review_ok(three_out))
                three_wall = time.perf_counter() - t0

                auto_out = _post_orchestrate(
                    ncm_url,
                    {"goal": goal, "override_steps": None, "run_final_review": True},
                    timeout_s=timeout_s,
                )
                auto_ok, _ = _grade_python(_collect_step_code(auto_out), hidden)
                auto_ok = bool(auto_ok and _review_ok(auto_out))

                oracle_out = _post_orchestrate(
                    ncm_url,
                    {
                        "goal": goal,
                        "override_steps": _default_oracle_steps(case),
                        "run_final_review": True,
                    },
                    timeout_s=timeout_s,
                )
                oracle_ok, _ = _grade_python(_collect_step_code(oracle_out), hidden)
                oracle_ok = bool(oracle_ok and _review_ok(oracle_out))

                attr = None if auto_ok else ("routing_error" if oracle_ok else "execution_error")
                synth_records.append(
                    {
                        "id": case["id"],
                        "family": case["family"],
                        "expert": case["expert"],
                        "architect_only": arch_outputs[case["id"]],
                        "three_group": {
                            "ok": three_ok,
                            "error": three_err if not three_ok else "",
                            "wall_s": round(three_wall, 3),
                            "effort": _effort(three_wall, three_ok),
                        },
                        "routing": {
                            "auto_router": auto_ok,
                            "oracle_routed": oracle_ok,
                            "failure_attribution": attr,
                            "auto_experts_used": auto_out.get("experts_used", []),
                        },
                    }
                )
            else:
                gen_base = _http_json(
                    f"{ncm_url}/v1/ncm/generate",
                    {
                        "expert": "unit_test_synth",
                        "header": case["header"],
                        "unit_tests": [],
                        "num_candidates": 4,
                        "enable_branching": True,
                    },
                    timeout_s=timeout_s,
                )
                base_grade = grade_sme_case(case, gen_base.get("code", ""))
                base_grade["ast_valid"] = bool(gen_base.get("ast_valid", False))
                base_grade["latency_ms"] = float(gen_base.get("latency_ms", 0.0))

                compact_hdr, ret_hits = compact_ast_safe_sme_header(case, helper)
                gen_ret = _http_json(
                    f"{ncm_url}/v1/ncm/generate",
                    {
                        "expert": "unit_test_synth",
                        "header": compact_hdr,
                        "unit_tests": [],
                        "num_candidates": 4,
                        "enable_branching": True,
                    },
                    timeout_s=timeout_s,
                )
                ret_grade = grade_sme_case(case, gen_ret.get("code", ""))
                ret_grade["ast_valid"] = bool(gen_ret.get("ast_valid", False))
                ret_grade["latency_ms"] = float(gen_ret.get("latency_ms", 0.0))
                ret_grade["retrieval_hits"] = ret_hits

                sme_records.append(
                    {
                        "id": case["id"],
                        "family": case["family"],
                        "_case": case,
                        "architect_only": arch_outputs[case["id"]],
                        "unit_test_synth_baseline": base_grade,
                        "ast_safe_retrieval_sme": ret_grade,
                    }
                )

        # Stage 3 (EC-06/VC-06): Live staged reload -> verified rollback -> generate probe
        staged_probe = _stage_rollback_probe_registry(base_registry, stage_dir)
        staged_reload = _http_json(
            f"{ncm_url}/v1/ncm/reload",
            {"registry_path": str(staged_probe.resolve())},
            timeout_s=120.0,
        )
        rollback_reload = _http_json(
            f"{ncm_url}/v1/ncm/reload",
            {"registry_path": str(base_registry.resolve())},
            timeout_s=120.0,
        )
        post_health = _http_json(f"{ncm_url}/health", timeout_s=15.0)
        probe_gen = _http_json(
            f"{ncm_url}/v1/ncm/generate",
            {
                "expert": "core",
                "header": "def p4b_probe_add(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n",
                "unit_tests": ["assert p4b_probe_add(2, 3) == 5"],
                "num_candidates": 2,
                "enable_branching": False,
            },
            timeout_s=60.0,
        )
        after_experts = sorted(post_health.get("loaded_experts", []))
        rollback_info = {
            "mode": "live",
            "staged_registry_path": str(staged_probe),
            "staged_reload_status": staged_reload.get("status"),
            "staged_reload_sha256": staged_reload.get("registry_sha256"),
            "rollback_status": rollback_reload.get("status"),
            "rollback_registry_sha256": rollback_reload.get("registry_sha256"),
            "experts_parity": before_experts == after_experts and len(after_experts) == 27,
            "post_rollback_generate_ast_valid": bool(probe_gen.get("ast_valid")),
            "post_rollback_generate_tests_passed": bool(probe_gen.get("tests_passed")),
            "rollback_ok": (
                rollback_reload.get("status") == "reloaded"
                and before_experts == after_experts
                and bool(probe_gen.get("ast_valid"))
            ),
        }
        vram_samples["ncm_peak"] = sample_gpu_memory()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        gc.collect()
        time.sleep(1.5)

    vram_samples["final_idle"] = sample_gpu_memory()
    baseline_idle_mib = (vram_samples.get("baseline_idle") or {}).get("used_mib", 0)
    ncm_used_mib = (vram_samples.get("ncm_peak") or {}).get("used_mib", 0)
    gpu_peak_used_gib = round(ncm_used_mib / 1024.0, 3)
    gpu_delta_used_gib = round(max(0, ncm_used_mib - baseline_idle_mib) / 1024.0, 3)
    ncm_vram_allocated_gib = health.get("vram_allocated_gb")
    vram_check_val = (
        float(ncm_vram_allocated_gib)
        if isinstance(ncm_vram_allocated_gib, (int, float))
        else gpu_delta_used_gib
    )

    summary = _summarize_overall(synth_records, sme_records, seed=seed)
    after_fp = _repo_tree_fingerprint(repo_root)
    zero_pollution = before_fp == after_fp

    for r in sme_records:
        r.pop("_case", None)

    report = {
        "schema_version": 1,
        "phase_id": "P4B",
        "mode": "live",
        "generated_at": _utc_now(),
        "seed": seed,
        "serving_config": {
            "architect_model": architect_model,
            "architect_gguf_sha256": arch_info.get("sha256"),
            "ctx_size": ctx_size,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "parallel": parallel,
            "sequential_gpu_isolation": True,
        },
        "ncm_runtime": {
            "loaded_experts": health.get("loaded_experts", []),
            "loaded_experts_count": len(health.get("loaded_experts", [])),
            "ncm_vram_allocated_gib": ncm_vram_allocated_gib,
            "gpu_peak_used_gib": gpu_peak_used_gib,
            "gpu_delta_used_gib": gpu_delta_used_gib,
            "within_2_5_gib_cap": bool(0.0 < vram_check_val <= 2.5),
            "isolated_knowledge_db": str(knowledge_db),
        },
        "vram_samples": vram_samples,
        "disjoint_check": disjoint,
        "cli_and_pipeline_checks": cli_check,
        "rollback_verification": rollback_info,
        "zero_pollution": zero_pollution,
        "replay_disposition": {
            "staged_only": True,
            "auto_reload_blocked": True,
            "live_registry_immutable": reg_sha == EXPECTED_RETAINED_REGISTRY_LF_SHA256,
            "retained_registry": base_registry.name,
            "retained_registry_lf_sha256": reg_sha,
        },
        "summary": summary,
        "synthesis_records": synth_records,
        "sme_records": sme_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="P4B Pilot Increment 2 harness")
    parser.add_argument("--mock-mode", action="store_true")
    parser.add_argument("--blind-18", type=Path, default=DEFAULT_BLIND_18)
    parser.add_argument("--base-registry", type=Path, default=DEFAULT_BASE_REGISTRY)
    parser.add_argument(
        "--out",
        type=Path,
        default=_BENCH_DIR / "results" / "p4b_pilot_increment_mock.json",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "ncm_p4b_stage",
    )
    parser.add_argument("--architect-model", default=DEFAULT_ARCHITECT_MODEL)
    parser.add_argument("--llama-exe", default=DEFAULT_LLAMA_EXE)
    parser.add_argument("--hf-cache", default=DEFAULT_HF_CACHE)
    parser.add_argument("--ctx-size", type=int, default=16384)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--architect-port", type=int, default=18080)
    parser.add_argument("--ncm-port", type=int, default=18765)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=402)
    args = parser.parse_args()

    if args.mock_mode:
        res = run_mock_increment(
            blind_path=args.blind_18,
            base_registry=args.base_registry,
            out_path=args.out,
            stage_dir=args.stage_dir,
            seed=args.seed,
        )
    else:
        res = run_live_increment(
            blind_path=args.blind_18,
            base_registry=args.base_registry,
            out_path=args.out,
            stage_dir=args.stage_dir,
            architect_model=args.architect_model,
            llama_exe=args.llama_exe,
            hf_cache=args.hf_cache,
            ctx_size=args.ctx_size,
            parallel=args.parallel,
            architect_port=args.architect_port,
            ncm_port=args.ncm_port,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            seed=args.seed,
        )
    print(json.dumps({"mode": res["mode"], "zero_pollution": res["zero_pollution"], "rollback_ok": res["rollback_verification"]["rollback_ok"], "summary": res["summary"]}, indent=2))


if __name__ == "__main__":
    main()
