r"""
Standalone Zero-Agent Local Validation & A/B Benchmark Runner (`v2.6.0`):

Allows running all QA/QC gates, pytest, demos, EvalPlus slices, full Tier 1 + Tier 2 suites,
and Option A (r=16, 17 experts) vs Option B (r=16 + 5x r=8, 20 experts) benchmarks directly
from PowerShell with ZERO Antigravity agent turns/credits consumed during execution.

Usage examples:
    .\.venv\Scripts\python.exe benchmarks\run_local_validation.py --profile fast
    .\.venv\Scripts\python.exe benchmarks\run_local_validation.py --profile ablation
    .\.venv\Scripts\python.exe benchmarks\run_local_validation.py --profile full
    .\.venv\Scripts\python.exe benchmarks\run_local_validation.py --profile compare_ab
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
LOGS_DIR = RESULTS_DIR / "local_validation_logs"


def _venv_python(venv_name: str = ".venv") -> Path:
    cand = ROOT_DIR / venv_name / "Scripts" / "python.exe"
    if cand.exists():
        return cand
    posix = ROOT_DIR / venv_name / "bin" / "python"
    if posix.exists():
        return posix
    return Path(sys.executable)


def _clean_env(registry_path: Path, port: int) -> Dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["NCM_BENCHMARK_MODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["NCM_REGISTRY_PATH"] = str(registry_path.resolve())
    env["NCM_DAEMON_URL"] = f"http://127.0.0.1:{port}"
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "torch_cache"))
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _registry_max_vram_gb(registry_path: Path, default: float = 1.5) -> float:
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    return float(raw.get("max_vram_gb", default))


def snapshot_db_invocations(root_dir: Path = ROOT_DIR) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for db_path in sorted(root_dir.rglob("ncm_knowledge.db")):
        rel = str(db_path.relative_to(root_dir))
        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute("SELECT COUNT(*) FROM invocations").fetchone()
            counts[rel] = int(row[0]) if row else 0
        except sqlite3.Error:
            counts[rel] = -1
        finally:
            conn.close()
    return counts


def verify_zero_pollution(pre: Dict[str, int], root_dir: Path = ROOT_DIR) -> Dict[str, Any]:
    post = snapshot_db_invocations(root_dir)
    all_keys = set(pre.keys()) | set(post.keys())
    ok = all(v >= 0 for v in post.values()) and all(post.get(k, 0) == pre.get(k, 0) for k in all_keys)
    out = {"pre": pre, "post": post, "zero_pollution": ok}
    if not ok:
        raise RuntimeError(f"Telemetry DB pollution detected! pre={pre}, post={post}")
    return out


def profile_stage_plan(profile: str, include_tier3: bool = False) -> List[str]:
    if profile == "fast":
        return ["gate1", "pytest", "gate4_5", "microgrid_demo", "polyglot_demo", "zero_pollution"]
    if profile == "ablation":
        return [
            "gate1",
            "pytest",
            "gate4_5",
            "microgrid_demo",
            "polyglot_demo",
            "evalplus_50_slice",
            "eval_60_new",
            "zero_pollution",
        ]
    if profile == "full":
        stages = [
            "gate1",
            "pytest",
            "gate4_5",
            "microgrid_demo",
            "polyglot_demo",
            "eval_60_new",
            "tier1_standard",
            "tier2a_humaneval164",
            "tier2b_mbpp150",
        ]
        if include_tier3:
            stages.extend(["tier3_gsm8k_pot", "tier3_stem_mcq_arc"])
        stages.extend(["pareto_report", "zero_pollution"])
        return stages
    if profile == "tier3":
        return [
            "pytest",
            "tier3_gsm8k_pot",
            "tier3_stem_mcq_arc",
            "pareto_report",
            "zero_pollution",
        ]
    if profile == "compare_ab":
        return [
            "pytest",
            "eval_v250_baseline",
            "eval_option_a_r16",
            "eval_option_b_r8",
            "zero_pollution",
        ]
    if profile == "compare_v31":
        return [
            "pytest",
            "eval_v300_14_experts",
            "eval_v310_lean_16_experts",
            "eval_v310_full_20_experts",
            "zero_pollution",
        ]
    if profile == "compare_v32":
        return [
            "pytest",
            "eval_v310_20_experts",
            "eval_v320_27_experts",
            "zero_pollution",
        ]
    if profile == "wave2_fast":
        return [
            "pytest",
            "eval_v320_wave2_70",
            "zero_pollution",
        ]
    if profile == "gate3_matched":
        return [
            "pytest",
            "eval_compact_14_experts",
            "eval_expanded_20_experts",
            "eval_preview_27_experts",
            "zero_pollution",
        ]
    if profile == "blinded_dag":
        return [
            "pytest",
            "eval_v33_blinded_dag",
            "zero_pollution",
        ]
    raise ValueError(f"Unknown validation profile: {profile!r}")


class ManagedNCMDaemon:
    """Starts, health-checks, and cleanly terminates a local ncm-serve daemon."""

    def __init__(self, registry_path: Path, port: int = 8765, log_tag: str = "daemon"):
        self.registry_path = registry_path.resolve()
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = LOGS_DIR / f"{log_tag}_{int(time.time())}.log"
        self.proc: Optional[subprocess.Popen] = None
        self._log_fh = None

    def start(self, timeout_s: float = 150.0) -> Dict[str, Any]:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        env = _clean_env(self.registry_path, self.port)
        py_bin = _venv_python(".venv")
        cmd = [
            str(py_bin),
            "-m",
            "uvicorn",
            "runtime.server.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        self._log_fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
        )
        return self._wait_healthy(timeout_s=timeout_s)

    def _wait_healthy(self, timeout_s: float = 150.0) -> Dict[str, Any]:
        deadline = time.time() + timeout_s
        last_err = None
        with httpx.Client(base_url=self.url, trust_env=False, timeout=5.0) as client:
            while time.time() < deadline:
                if self.proc and self.proc.poll() is not None:
                    raise RuntimeError(
                        f"Daemon exited early with code {self.proc.returncode}. See {self.log_path}"
                    )
                try:
                    r = client.get("/health")
                    if r.status_code == 200:
                        body = r.json()
                        if body.get("status") == "ok" and body.get("loaded_experts"):
                            return body
                except Exception as exc:
                    last_err = repr(exc)
                time.sleep(2.0)
        raise RuntimeError(f"Daemon failed /health within {timeout_s}s: {last_err}")

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5)
            finally:
                self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            finally:
                self._log_fh = None


def _run_cmd(cmd: List[str], env: Dict[str, str], label: str) -> float:
    t0 = time.perf_counter()
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode} after {elapsed}s")
    print(f"<<< [{label}] PASS ({elapsed}s)", flush=True)
    return elapsed


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _collect_run_provenance(registry_path: Path, dataset_paths: List[Path], seed: int = 3200) -> Dict[str, Any]:
    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT_DIR.parent), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    torch_ver = "unknown"
    peft_ver = "unknown"
    try:
        import torch as _t
        import peft as _p
        torch_ver = _t.__version__
        peft_ver = _p.__version__
    except Exception:
        pass
    return {
        "git_commit": git_commit,
        "registry": str(registry_path.relative_to(ROOT_DIR)) if registry_path.is_relative_to(ROOT_DIR) else str(registry_path),
        "registry_sha256": _sha256_file(registry_path),
        "dataset_sha256s": {p.name: _sha256_file(p) for p in dataset_paths},
        "python_version": sys.version.split()[0],
        "torch_version": torch_ver,
        "peft_version": peft_ver,
        "seed": seed,
    }


def evaluate_jsonl_auto_router(
    daemon_url: str,
    jsonl_path: Path,
    num_candidates: int = 4,
    blind: bool = False,
    include_per_task: bool = False,
) -> Dict[str, Any]:
    if not jsonl_path.exists():
        return {"skipped": True, "reason": f"Missing {jsonl_path}"}
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    headers = {"X-NCM-No-Log": "1"}
    per_domain: Dict[str, Dict[str, int]] = {}
    per_task: List[Dict[str, Any]] = []
    latencies: List[float] = []
    router_exact = 0
    executed_exact = 0
    ast_ok = 0
    passed = 0

    from runtime.engine.inference import NCMInferenceEngine
    from runtime.engine.verifiers import run_domain_verifier

    with httpx.Client(base_url=daemon_url, trust_env=False, timeout=120.0) as client:
        loaded_experts = set(client.get("/health").json().get("loaded_experts", []))
        for idx, item in enumerate(rows):
            dom = item["domain"]
            d_stats = per_domain.setdefault(dom, {"tasks": 0, "routed_exact": 0, "executed_exact": 0, "ast_valid": 0, "passed": 0})
            d_stats["tasks"] += 1

            r = client.post(
                "/v1/ncm/generate",
                headers=headers,
                json={
                    "expert": "auto",
                    "header": item["header"],
                    "unit_tests": [] if blind else item.get("unit_tests", []),
                    "required_selectors": item.get("required_selectors"),
                    "num_candidates": num_candidates,
                },
            )
            r.raise_for_status()
            body = r.json()
            latencies.append(float(body["latency_ms"]))
            ver = run_domain_verifier(
                dom,
                body.get("code", ""),
                unit_tests=item.get("unit_tests", []),
                required_selectors=item.get("required_selectors"),
            )
            a_ok = bool(ver.ast_valid)
            t_ok = bool(ver.tests_passed)
            routed = NCMInferenceEngine.route_expert(item["header"], loaded_experts)
            executed = body.get("executed_expert") or body.get("branched_to") or routed
            if routed == dom:
                router_exact += 1
                d_stats["routed_exact"] += 1
            if executed == dom:
                executed_exact += 1
                d_stats["executed_exact"] += 1
            if a_ok:
                ast_ok += 1
                d_stats["ast_valid"] += 1
            if a_ok and t_ok:
                passed += 1
                d_stats["passed"] += 1
            if include_per_task:
                per_task.append({
                    "id": item.get("id", f"row-{idx}"),
                    "domain": dom,
                    "routed": routed,
                    "executed": executed,
                    "ast_valid": a_ok,
                    "tests_passed": t_ok,
                    "passed": a_ok and t_ok,
                    "latency_ms": float(body["latency_ms"]),
                })

    n = max(1, len(rows))
    out: Dict[str, Any] = {
        "dataset": str(jsonl_path.name),
        "mode": "blind" if blind else "verifier_assisted",
        "num_candidates": num_candidates,
        "tasks": len(rows),
        "router_accuracy": round(router_exact / n, 4),
        "executed_accuracy": round(executed_exact / n, 4),
        "ast_rate": round(ast_ok / n, 4),
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "per_domain": per_domain,
    }
    if include_per_task:
        out["per_task"] = per_task
    return out


def evaluate_blinded_dag_suite(daemon_url: str, jsonl_path: Path) -> Dict[str, Any]:
    """Evaluates multi-step workspace integration and failed-dependency blocking on `/v1/ncm/orchestrate`."""
    if not jsonl_path.exists():
        return {"skipped": True, "reason": f"Missing {jsonl_path}", "tasks": 0, "passed": 0}
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    headers = {"X-NCM-No-Log": "1"}
    from runtime.engine.mixture_orchestrator import PYTHON_CODE_EXPERTS, _dedupe_subsumed_blocks, _strip_upstream_comment_header
    from runtime.engine.verifiers import verify_python_candidate

    per_task: List[Dict[str, Any]] = []
    latencies: List[float] = []
    passed = 0
    e2e_total = 0
    e2e_ok = 0
    blk_total = 0
    blk_ok = 0

    with httpx.Client(base_url=daemon_url, trust_env=False, timeout=180.0) as client:
        for item in rows:
            tid = item["id"]
            kind = item.get("kind", "end_to_end")
            resp = client.post("/v1/ncm/orchestrate", headers=headers, json=item["payload"])
            resp.raise_for_status()
            body = resp.json()
            latencies.append(float(body.get("total_latency_ms", 0.0)))
            step_results = body.get("step_results", [])
            by_id = {s.get("step_id"): s for s in step_results}

            err_reason: Optional[str] = None
            task_ok = True
            if kind == "failed_dependency_blocking":
                blk_total += 1
                if bool(body.get("success", True)):
                    task_ok = False
                    err_reason = "Expected blocked DAG to report success=False"
                for sid, exp_status in item.get("expected_statuses", {}).items():
                    got_status = by_id.get(sid, {}).get("status")
                    if got_status != exp_status:
                        task_ok = False
                        err_reason = f"Step {sid} status={got_status}, expected={exp_status}"
                        break
                if task_ok:
                    for sid, exp_deps in item.get("expected_blocked_by", {}).items():
                        got_deps = by_id.get(sid, {}).get("blocked_by") or []
                        if not all(d in got_deps for d in exp_deps):
                            task_ok = False
                            err_reason = f"Step {sid} blocked_by={got_deps}, expected={exp_deps}"
                            break
                if task_ok:
                    blk_ok += 1
            else:
                e2e_total += 1
                if not body.get("plan_valid"):
                    task_ok = False
                    err_reason = body.get("plan_error") or "Invalid DAG plan"
                elif not step_results or any(s.get("status") != "passed" for s in step_results):
                    bad = [f"{s.get('step_id')}:{s.get('status')}" for s in step_results if s.get("status") != "passed"]
                    task_ok = False
                    err_reason = f"Step(s) failed: {bad}"
                elif body.get("review_verdict") not in (None, "PASS"):
                    task_ok = False
                    err_reason = f"Review verdict={body.get('review_verdict')}"
                else:
                    int_tests = item.get("blinded_integration_tests", [])
                    if int_tests:
                        py_artifacts = "\n\n".join(
                            _dedupe_subsumed_blocks([
                                _strip_upstream_comment_header(s.get("code", ""))
                                for s in step_results
                                if s.get("status") == "passed" and s.get("expert") in PYTHON_CODE_EXPERTS and s.get("code", "").strip()
                            ])
                        )
                        if not py_artifacts.strip():
                            task_ok = False
                            err_reason = "No passing Python step artifacts for integration assertions"
                        else:
                            ver = verify_python_candidate(py_artifacts, unit_tests=int_tests, timeout_sec=6.0)
                            if not (ver.ast_valid and ver.tests_passed):
                                task_ok = False
                                err_reason = ver.error or "Integration test failed"
                if task_ok:
                    e2e_ok += 1

            if task_ok:
                passed += 1
            per_task.append({
                "id": tid,
                "kind": kind,
                "passed": task_ok,
                "error": err_reason,
                "latency_ms": float(body.get("total_latency_ms", 0.0)),
                "review_verdict": body.get("review_verdict"),
                "final_review": body.get("final_review"),
                "plan_steps": body.get("plan_steps"),
                "step_statuses": {s.get("step_id"): s.get("status") for s in step_results},
                "step_snippets": {s.get("step_id"): (s.get("code") or "")[:900] for s in step_results},
            })

    n = max(1, len(rows))
    return {
        "dataset": jsonl_path.name,
        "mode": "blinded_dag",
        "tasks": len(rows),
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "end_to_end_tasks": e2e_total,
        "end_to_end_passed": e2e_ok,
        "blocking_tasks": blk_total,
        "blocking_passed": blk_ok,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "per_task": per_task,
    }


def _paired_task_delta(candidate_res: Optional[Dict[str, Any]], baseline_res: Optional[Dict[str, Any]]) -> Dict[str, int]:
    if not candidate_res or not baseline_res:
        return {"wins": 0, "losses": 0, "both_pass": 0, "both_fail": 0, "net_gain": 0}
    c_map = {t["id"]: bool(t.get("passed")) for t in candidate_res.get("per_task", []) if "id" in t}
    b_map = {t["id"]: bool(t.get("passed")) for t in baseline_res.get("per_task", []) if "id" in t}
    wins = losses = both_pass = both_fail = 0
    for tid, cp in c_map.items():
        if tid not in b_map:
            continue
        bp = b_map[tid]
        if cp and not bp:
            wins += 1
        elif not cp and bp:
            losses += 1
        elif cp and bp:
            both_pass += 1
        else:
            both_fail += 1
    return {
        "wins": wins,
        "losses": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_gain": wins - losses,
    }


def evaluate_gate3_criteria(variants: List[Dict[str, Any]], iso: Dict[str, Any]) -> Dict[str, Any]:
    by_label = {v["label"]: v for v in variants}
    v14 = by_label.get("compact_14_experts")
    v20 = by_label.get("expanded_20_experts")
    v27 = by_label.get("preview_27_experts")

    def _plus_pct(v: Optional[Dict[str, Any]], bench: str) -> float:
        if not v:
            return 0.0
        sec = v.get(bench) or v.get(f"{bench}_50") or {}
        modes = sec.get("modes", {})
        m = modes.get("ncm_ensemble_zero_leak") or modes.get("ncm_core_n4_doctest") or {}
        return float(m.get("plus_pct", 0.0))

    he_20 = _plus_pct(v20, "humaneval")
    he_27 = _plus_pct(v27, "humaneval")
    mb_20 = _plus_pct(v20, "mbpp")
    mb_27 = _plus_pct(v27, "mbpp")

    e100_27 = int((v27 or {}).get("existing_specialists_100", {}).get("passed", 0))
    n60_27 = int((v27 or {}).get("new_specialists_60", {}).get("passed", 0))
    w2a_20 = int((v20 or {}).get("wave2_specialists_70", {}).get("passed", 0))
    w2a_27 = int((v27 or {}).get("wave2_specialists_70", {}).get("passed", 0))
    w2b_20 = int((v20 or {}).get("wave2_specialists_70_blind", {}).get("passed", 0))
    w2b_27 = int((v27 or {}).get("wave2_specialists_70_blind", {}).get("passed", 0))
    dag_27 = (v27 or {}).get("blinded_dag_suite", {})
    dag_tasks = int(dag_27.get("tasks", 0))
    dag_passed = int(dag_27.get("passed", 0))

    paired_assisted = _paired_task_delta(
        (v27 or {}).get("wave2_specialists_70"), (v20 or {}).get("wave2_specialists_70")
    )
    paired_blind = _paired_task_delta(
        (v27 or {}).get("wave2_specialists_70_blind"), (v20 or {}).get("wave2_specialists_70_blind")
    )
    he_delta_pp = round(he_27 - he_20, 2)
    mb_delta_pp = round(mb_27 - mb_20, 2)
    vram_ok = bool(v14 and v20 and v27) and all(
        float(v.get("memory_gb", 999.0)) <= float(v.get("vram_cap_gb", 999.0)) for v in (v14, v20, v27)
    )

    checks = {
        "existing_100_ge_97": e100_27 >= 97,
        "wave1_60_ge_54": n60_27 >= 54,
        "wave2_70_assisted_lift": w2a_27 > w2a_20,
        "wave2_70_blind_lift": w2b_27 > w2b_20,
        "humaneval_plus_regression_le_2pp": he_delta_pp >= -2.0,
        "mbpp_plus_regression_le_2pp": mb_delta_pp >= -2.0,
        "blinded_dag_all_passed": dag_tasks > 0 and dag_passed == dag_tasks,
        "vram_within_caps": vram_ok,
        "zero_pollution": bool(iso.get("zero_pollution")),
    }
    return {
        "gate3_passed": all(checks.values()),
        "checks": checks,
        "deltas_vs_20exp": {
            "humaneval_plus_pp": he_delta_pp,
            "mbpp_plus_pp": mb_delta_pp,
            "wave2_assisted_tasks": w2a_27 - w2a_20,
            "wave2_blind_tasks": w2b_27 - w2b_20,
            "paired_wave2_assisted": paired_assisted,
            "paired_wave2_blind": paired_blind,
        },
    }


def _run_evalplus_slice(
    bench_py: Path,
    env: Dict[str, str],
    daemon_url: str,
    dataset: str,
    limit: int,
    out_path: Path,
    skip_raw_baselines: bool = True,
) -> Tuple[Dict[str, Any], float]:
    cmd = [
        str(bench_py),
        "benchmarks/run_evalplus_windows.py",
        "--daemon-url",
        daemon_url,
        "--dataset",
        dataset,
        "--include-ensemble",
        "--seed",
        "3200",
        "--out",
        str(out_path),
    ]
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    if skip_raw_baselines:
        cmd.append("--skip-raw-baselines")
    elapsed = _run_cmd(cmd, env, f"evalplus_{dataset}_{limit or 'full'}")
    return json.loads(out_path.read_text(encoding="utf-8")), elapsed


def _bench_single_registry_ab(
    label: str,
    registry_path: Path,
    port: int,
    py_bin: Path,
    bench_py: Path,
    eval_wave2: bool = False,
    he_limit: int = 50,
    mbpp_limit: int = 50,
    eval_wave2_blind: bool = False,
    eval_blinded_dag: bool = False,
    include_per_task: bool = False,
) -> Dict[str, Any]:
    env = _clean_env(registry_path, port)
    daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag=f"ab_{label}")
    timings: Dict[str, float] = {}
    t_start = time.perf_counter()
    wave2_70: Optional[Dict[str, Any]] = None
    wave2_70_blind: Optional[Dict[str, Any]] = None
    dag_res: Optional[Dict[str, Any]] = None
    try:
        health = daemon.start()
        vram_gb = float(health["memory_gb"])
        experts = list(health["loaded_experts"])
        max_vram_gb = _registry_max_vram_gb(registry_path)
        assert vram_gb <= max_vram_gb, f"[{label}] VRAM {vram_gb:.4f} GB exceeded {max_vram_gb:.2f} GB ceiling!"

        if eval_wave2:
            t0 = time.perf_counter()
            wave2_70 = evaluate_jsonl_auto_router(
                daemon.url, ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl", include_per_task=include_per_task
            )
            timings["eval_70_wave2_s"] = round(time.perf_counter() - t0, 2)
            if eval_wave2_blind:
                t_wb = time.perf_counter()
                wave2_70_blind = evaluate_jsonl_auto_router(
                    daemon.url,
                    ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl",
                    blind=True,
                    include_per_task=include_per_task,
                )
                timings["eval_70_wave2_blind_s"] = round(time.perf_counter() - t_wb, 2)

        t0 = time.perf_counter()
        new60 = evaluate_jsonl_auto_router(
            daemon.url, ROOT_DIR / "benchmarks" / "eval_v26_new_specialists_60.jsonl", include_per_task=include_per_task
        )
        timings["eval_60_new_s"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        v25_100 = evaluate_jsonl_auto_router(
            daemon.url, ROOT_DIR / "benchmarks" / "eval_specialists_v25.jsonl", include_per_task=include_per_task
        )
        timings["eval_100_existing_s"] = round(time.perf_counter() - t0, 2)

        he_arg = 0 if he_limit >= 164 or he_limit <= 0 else he_limit
        he_tag = "164" if he_arg == 0 else str(he_arg)
        he_res, timings[f"humaneval_{he_tag}_s"] = _run_evalplus_slice(
            bench_py,
            env,
            daemon.url,
            "humaneval",
            he_arg,
            RESULTS_DIR / f"_tmp_{label}_he{he_tag}.json",
        )
        mb_arg = mbpp_limit
        mb_tag = "full" if mb_arg <= 0 else str(mb_arg)
        mb_res, timings[f"mbpp_{mb_tag}_s"] = _run_evalplus_slice(
            bench_py,
            env,
            daemon.url,
            "mbpp",
            mb_arg,
            RESULTS_DIR / f"_tmp_{label}_mb{mb_tag}.json",
        )
        if eval_blinded_dag:
            t_dag = time.perf_counter()
            dag_res = evaluate_blinded_dag_suite(daemon.url, ROOT_DIR / "benchmarks" / "eval_v33_blinded_dag_suite.jsonl")
            timings["blinded_dag_s"] = round(time.perf_counter() - t_dag, 2)

        timings["microgrid_s"] = _run_cmd(
            [str(py_bin), "demos/run_microgrid_work_demo.py", "--daemon-url", daemon.url],
            env,
            f"{label}_microgrid",
        )
        timings["polyglot_mcp_s"] = _run_cmd(
            [str(py_bin), "demos/run_mcp_polyglot_demo.py"],
            env,
            f"{label}_polyglot",
        )
    finally:
        daemon.stop()

    timings["total_s"] = round(time.perf_counter() - t_start, 2)
    out_rec = {
        "label": label,
        "registry": str(registry_path.relative_to(ROOT_DIR)),
        "expert_count": len(experts),
        "loaded_experts": experts,
        "memory_gb": vram_gb,
        "vram_cap_gb": max_vram_gb,
        "amortized_vram_gb": round(vram_gb / max(1, len(experts)), 4),
        "new_specialists_60": new60,
        "existing_specialists_100": v25_100,
        "humaneval_50" if he_arg == 50 else "humaneval": he_res,
        "mbpp_50" if mb_arg == 50 else "mbpp": mb_res,
        "timings_s": timings,
    }
    if he_arg != 50:
        out_rec["humaneval_50"] = he_res
    if mb_arg != 50:
        out_rec["mbpp_50"] = mb_res
    if wave2_70 is not None:
        out_rec["wave2_specialists_70"] = wave2_70
    if wave2_70_blind is not None:
        out_rec["wave2_specialists_70_blind"] = wave2_70_blind
    if dag_res is not None:
        out_rec["blinded_dag_suite"] = dag_res
    return out_rec


def _write_ab_markdown(report: Dict[str, Any], md_path: Path, title: Optional[str] = None) -> None:
    heading = title or f"# NCM Multi-Variant (`<= {report.get('vram_cap_gb', 1.5):.2f} GB` Cap) Benchmark Report"
    has_w2 = all("wave2_specialists_70" in cfg for cfg in report["variants"])
    has_w2_blind = all("wave2_specialists_70_blind" in cfg for cfg in report["variants"])
    he_tasks = report["variants"][0].get("humaneval", report["variants"][0].get("humaneval_50", {})).get("tasks", 50)
    mb_tasks = report["variants"][0].get("mbpp", report["variants"][0].get("mbpp_50", {})).get("tasks", 50)
    w2_hdr = " Wave2-70 Pass |" if has_w2 else ""
    w2b_hdr = " Wave2-70 Blind |" if has_w2_blind else ""
    w2_sep = "---:|" if has_w2 else ""
    w2b_sep = "---:|" if has_w2_blind else ""
    lines = [
        heading,
        "",
        f"| Variant | Experts | VRAM (GB) | Amortized/Exp |{w2_hdr}{w2b_hdr} New-60 Pass | Existing-100 Pass | HE-{he_tasks} Base / HE+ (Ens ms) | MBPP-{mb_tasks} Base / MBPP+ (Ens ms) |",
        f"|---|---:|---:|---:|{w2_sep}{w2b_sep}---:|---:|---|---|",
    ]
    for cfg in report["variants"]:
        he_modes = (cfg.get("humaneval") or cfg["humaneval_50"])["modes"]
        mb_modes = (cfg.get("mbpp") or cfg["mbpp_50"])["modes"]
        he_ens = he_modes["ncm_ensemble_zero_leak"]
        mb_ens = mb_modes["ncm_ensemble_zero_leak"]
        n60 = cfg["new_specialists_60"]
        e100 = cfg["existing_specialists_100"]
        w2_cell = ""
        if has_w2:
            w2 = cfg["wave2_specialists_70"]
            w2_cell = f" **{w2['pass_rate']*100:.1f}%** ({w2['passed']}/{w2['tasks']}) |"
        w2b_cell = ""
        if has_w2_blind:
            w2b = cfg["wave2_specialists_70_blind"]
            w2b_cell = f" **{w2b['pass_rate']*100:.1f}%** ({w2b['passed']}/{w2b['tasks']}) |"
        lines.append(
            f"| `{cfg['label']}` | {cfg['expert_count']} | `{cfg['memory_gb']:.4f}` | `{cfg['amortized_vram_gb']:.4f}` |{w2_cell}{w2b_cell} "
            f"**{n60['pass_rate']*100:.1f}%** ({n60['passed']}/{n60['tasks']}) | "
            f"**{e100['pass_rate']*100:.1f}%** ({e100['passed']}/{e100['tasks']}) | "
            f"{he_ens['base_pct']}% / {he_ens['plus_pct']}% ({he_ens['median_latency_ms']:.0f} ms) | "
            f"{mb_ens['base_pct']}% / {mb_ens['plus_pct']}% ({mb_ens['median_latency_ms']:.0f} ms) |"
        )
    if "gate3_verdict" in report:
        g3 = report["gate3_verdict"]
        lines.extend(["", f"## Promotion Gate #3 Verdict: `{'PASS' if g3.get('gate3_passed') else 'FAIL'}`", ""])
        for k, v in g3.get("checks", {}).items():
            lines.append(f"- `{k}`: `{v}`")
        lines.append(f"- Deltas vs 20-exp: `{g3.get('deltas_vs_20exp', {})}`")
    for cfg in report["variants"]:
        if "blinded_dag_suite" in cfg:
            ds = cfg["blinded_dag_suite"]
            lines.extend([
                "",
                f"## Blinded DAG Integration Suite (`{cfg['label']}`): `{ds['passed']}/{ds['tasks']}` "
                f"(end_to_end={ds.get('end_to_end_passed', 0)}/{ds.get('end_to_end_tasks', 0)}, "
                f"blocking={ds.get('blocking_passed', 0)}/{ds.get('blocking_tasks', 0)})",
            ])
    if has_w2:
        lines.extend(["", "## Per-Domain Breakdown on `eval_v32_wave2_70.jsonl`", ""])
        variant_cols = " | ".join(f"`{c['label']}`" for c in report["variants"])
        sep_cols = " | ".join("---:" for _ in report["variants"])
        lines.append(f"| Domain | {variant_cols} |")
        lines.append(f"|---|{sep_cols}|")
        w2_domains = sorted(report["variants"][0]["wave2_specialists_70"]["per_domain"].keys())
        for dom in w2_domains:
            row_cells = [
                f"{c['wave2_specialists_70']['per_domain'][dom]['passed']}/{c['wave2_specialists_70']['per_domain'][dom]['tasks']}"
                for c in report["variants"]
            ]
            lines.append(f"| `{dom}` | {' | '.join(row_cells)} |")
    lines.extend(["", "## Per-Domain Breakdown on `eval_v26_new_specialists_60.jsonl`", ""])
    variant_cols = " | ".join(f"`{c['label']}`" for c in report["variants"])
    sep_cols = " | ".join("---:" for _ in report["variants"])
    lines.append(f"| Domain | {variant_cols} |")
    lines.append(f"|---|{sep_cols}|")
    by_label = {c["label"]: c for c in report["variants"]}
    domains = sorted(by_label[report["variants"][0]["label"]]["new_specialists_60"]["per_domain"].keys())
    for dom in domains:
        row_cells = []
        for c in report["variants"]:
            st = c["new_specialists_60"]["per_domain"][dom]
            row_cells.append(f"{st['passed']}/{st['tasks']}")
        lines.append(f"| `{dom}` | {' | '.join(row_cells)} |")
    lines.append("")
    lines.append(f"- **Zero DB Pollution:** `{report['telemetry_isolation']['zero_pollution']}` (`{report['telemetry_isolation']['pre']}`)")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_validation(
    profile: str,
    registry_path: Path,
    port: int,
    skip_pytest: bool,
    out_path: Path,
    include_tier3: bool = False,
) -> Dict[str, Any]:
    py_bin = _venv_python(".venv")
    bench_py = _venv_python(".venv-bench")
    base_env = _clean_env(registry_path, port)
    pre_db = snapshot_db_invocations(ROOT_DIR)
    timings: Dict[str, float] = {}
    t_total = time.perf_counter()

    if not skip_pytest:
        timings["pytest_s"] = _run_cmd([str(py_bin), "-m", "pytest", "tests/", "-v"], base_env, "pytest")

    if profile in ("compare_ab", "compare_v31", "compare_v32", "gate3_matched"):
        variants = []
        eval_wave2 = False
        eval_wave2_blind = False
        he_limit = 50
        mbpp_limit = 50
        include_per_task = False
        dag_labels: set[str] = set()
        if profile == "compare_ab":
            configs = [
                ("v250_baseline", ROOT_DIR / "config" / "registry.json"),
                ("option_a_r16", ROOT_DIR / "config" / "registry_v26_option_a_r16.json"),
                ("option_b_r8", ROOT_DIR / "config" / "registry_v26_option_b_r8.json"),
            ]
            report_name = "v260_option_a_vs_b_comparison"
            vram_cap = 1.50
            ab_json = RESULTS_DIR / "v260_option_a_vs_b_comparison.json"
            ab_md = RESULTS_DIR / "v260_option_a_vs_b_comparison.md"
            md_title = "# NCM `v2.6.0` Option A vs. Option B (`<= 1.50 GB` Cap) Benchmark Report"
        elif profile == "compare_v31":
            configs = [
                ("v300_14_experts", ROOT_DIR / "config" / "registry_v30_15b_25gb.json"),
                ("v310_lean_16_experts", ROOT_DIR / "config" / "registry_v31_15b_16experts.json"),
                ("v310_full_20_experts", ROOT_DIR / "config" / "registry_v31_15b_20experts.json"),
            ]
            report_name = "v310_wave1_comparison"
            vram_cap = 2.50
            ab_json = RESULTS_DIR / "v310_wave1_comparison.json"
            ab_md = RESULTS_DIR / "v310_wave1_comparison.md"
            md_title = "# NCM `v3.1.0` Wave-1 Expansion (`14` vs `16` Lean vs `20` Full @ `<= 2.50 GB`) Report"
        elif profile == "compare_v32":
            configs = [
                ("v310_20_experts", ROOT_DIR / "config" / "registry_v31_15b_20experts.json"),
                ("v320_27_experts", ROOT_DIR / "config" / "registry_v32_15b_27experts.json"),
            ]
            report_name = "v320_wave2_comparison"
            vram_cap = 2.50
            ab_json = RESULTS_DIR / "v320_wave2_comparison.json"
            ab_md = RESULTS_DIR / "v320_wave2_comparison.md"
            md_title = "# NCM `v3.2.0` Wave-2 Mixture (`20` vs `27` Specialists @ `<= 2.50 GB`) Report"
            eval_wave2 = True
        else:
            configs = [
                ("compact_14_experts", ROOT_DIR / "config" / "registry.json"),
                ("expanded_20_experts", ROOT_DIR / "config" / "registry_v31_15b_20experts.json"),
                ("preview_27_experts", ROOT_DIR / "config" / "registry_v32_15b_27experts.json"),
            ]
            report_name = "v321_gate3_matched_comparison"
            vram_cap = 2.50
            ab_json = RESULTS_DIR / "v321_gate3_matched_comparison.json"
            ab_md = RESULTS_DIR / "v321_gate3_matched_comparison.md"
            md_title = "# NCM Promotion Gate #3 Matched Suite (`Compact-14` vs `Expanded-20` vs `Preview-27`)"
            eval_wave2 = True
            eval_wave2_blind = True
            he_limit = 164
            mbpp_limit = 150
            include_per_task = True
            dag_labels = {"preview_27_experts"}

        for lbl, reg_p in configs:
            if not reg_p.exists():
                raise FileNotFoundError(f"Registry missing for '{lbl}': {reg_p}")
            variants.append(
                _bench_single_registry_ab(
                    lbl,
                    reg_p,
                    port,
                    py_bin,
                    bench_py,
                    eval_wave2=eval_wave2,
                    he_limit=he_limit,
                    mbpp_limit=mbpp_limit,
                    eval_wave2_blind=eval_wave2_blind,
                    eval_blinded_dag=(lbl in dag_labels),
                    include_per_task=include_per_task,
                )
            )

        iso = verify_zero_pollution(pre_db, ROOT_DIR)
        dpaths = [
            ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl",
            ROOT_DIR / "benchmarks" / "eval_v26_new_specialists_60.jsonl",
            ROOT_DIR / "benchmarks" / "eval_specialists_v25.jsonl",
        ]
        if profile == "gate3_matched":
            dpaths.append(ROOT_DIR / "benchmarks" / "eval_v33_blinded_dag_suite.jsonl")
        ab_report = {
            "report": report_name,
            "vram_cap_gb": vram_cap,
            "provenance": _collect_run_provenance(configs[-1][1], dpaths),
            "telemetry_isolation": iso,
            "timings_s": timings,
            "variants": variants,
            "total_wall_s": round(time.perf_counter() - t_total, 2),
        }
        if profile == "gate3_matched":
            verdict = evaluate_gate3_criteria(variants, iso)
            ab_report["gate3_verdict"] = verdict
            per_task_dir = RESULTS_DIR / "gate3_matched_per_task"
            per_task_dir.mkdir(parents=True, exist_ok=True)
            (per_task_dir / "per_task_outcomes.json").write_text(json.dumps(ab_report, indent=2), encoding="utf-8")
        ab_json.write_text(json.dumps(ab_report, indent=2), encoding="utf-8")
        _write_ab_markdown(ab_report, ab_md, title=md_title)
        print(f"\nSaved comparison -> {ab_json}\nSaved Markdown -> {ab_md}", flush=True)
        if profile == "gate3_matched" and not ab_report["gate3_verdict"]["gate3_passed"]:
            raise RuntimeError(f"Promotion Gate #3 FAILED: {ab_report['gate3_verdict']}")
        return ab_report

    if profile == "wave2_fast":
        eff_reg = (
            ROOT_DIR / "config" / "registry_v32_15b_27experts.json"
            if registry_path.resolve() == (ROOT_DIR / "config" / "registry.json").resolve()
            else registry_path
        )
        wave2_path = ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl"
        daemon = ManagedNCMDaemon(registry_path=eff_reg, port=port, log_tag="wave2_fast")
        try:
            health = daemon.start()
            vram_gb = float(health["memory_gb"])
            max_vram_gb = _registry_max_vram_gb(eff_reg)
            assert vram_gb <= max_vram_gb, f"[wave2_fast] VRAM {vram_gb:.4f} GB > {max_vram_gb:.2f} GB ceiling!"
            t0 = time.perf_counter()
            wave2_70 = evaluate_jsonl_auto_router(daemon.url, wave2_path, blind=False)
            timings["eval_70_wave2_s"] = round(time.perf_counter() - t0, 2)
            t1 = time.perf_counter()
            wave2_70_blind = evaluate_jsonl_auto_router(daemon.url, wave2_path, blind=True)
            timings["eval_70_wave2_blind_s"] = round(time.perf_counter() - t1, 2)
        finally:
            daemon.stop()
        iso = verify_zero_pollution(pre_db, ROOT_DIR)
        fast_report = {
            "report": "v321_wave2_fast_eval",
            "provenance": _collect_run_provenance(eff_reg, [wave2_path]),
            "registry": str(eff_reg.relative_to(ROOT_DIR)) if eff_reg.is_relative_to(ROOT_DIR) else str(eff_reg),
            "expert_count": len(health.get("loaded_experts", [])),
            "memory_gb": vram_gb,
            "memory_gib": vram_gb,
            "vram_cap_gb": max_vram_gb,
            "telemetry_isolation": iso,
            "timings_s": timings,
            "wave2_specialists_70": wave2_70,
            "wave2_specialists_70_blind": wave2_70_blind,
            "total_wall_s": round(time.perf_counter() - t_total, 2),
        }
        fast_json = RESULTS_DIR / "v321_wave2_fast_eval.json"
        fast_json.parent.mkdir(parents=True, exist_ok=True)
        fast_json.write_text(json.dumps(fast_report, indent=2), encoding="utf-8")
        print(
            f"\n[wave2_fast] assisted={wave2_70['passed']}/{wave2_70['tasks']} ({wave2_70['pass_rate']*100:.1f}%) "
            f"| blind={wave2_70_blind['passed']}/{wave2_70_blind['tasks']} ({wave2_70_blind['pass_rate']*100:.1f}%) "
            f"| router={wave2_70['router_accuracy']*100:.1f}% | VRAM={vram_gb:.4f} GiB -> {fast_json}",
            flush=True,
        )
        for dom, st in sorted(wave2_70["per_domain"].items()):
            bst = wave2_70_blind["per_domain"].get(dom, {})
            print(
                f"  - {dom}: assisted={st['passed']}/{st['tasks']} | blind={bst.get('passed', 0)}/{bst.get('tasks', st['tasks'])} "
                f"(routed={st['routed_exact']}, executed={st.get('executed_exact', 0)})",
                flush=True,
            )
        return fast_report

    if profile == "blinded_dag":
        eff_reg = (
            ROOT_DIR / "config" / "registry_v32_15b_27experts.json"
            if registry_path.resolve() == (ROOT_DIR / "config" / "registry.json").resolve()
            else registry_path
        )
        dag_path = ROOT_DIR / "benchmarks" / "eval_v33_blinded_dag_suite.jsonl"
        daemon = ManagedNCMDaemon(registry_path=eff_reg, port=port, log_tag="blinded_dag")
        try:
            health = daemon.start()
            vram_gb = float(health["memory_gb"])
            max_vram_gb = _registry_max_vram_gb(eff_reg)
            assert vram_gb <= max_vram_gb, f"[blinded_dag] VRAM {vram_gb:.4f} GB > {max_vram_gb:.2f} GB ceiling!"
            t0 = time.perf_counter()
            dag_res = evaluate_blinded_dag_suite(daemon.url, dag_path)
            timings["blinded_dag_s"] = round(time.perf_counter() - t0, 2)
        finally:
            daemon.stop()
        iso = verify_zero_pollution(pre_db, ROOT_DIR)
        dag_report = {
            "report": "v321_blinded_dag_eval",
            "provenance": _collect_run_provenance(eff_reg, [dag_path]),
            "registry": str(eff_reg.relative_to(ROOT_DIR)) if eff_reg.is_relative_to(ROOT_DIR) else str(eff_reg),
            "expert_count": len(health.get("loaded_experts", [])),
            "memory_gb": vram_gb,
            "vram_cap_gb": max_vram_gb,
            "telemetry_isolation": iso,
            "timings_s": timings,
            "blinded_dag_suite": dag_res,
            "total_wall_s": round(time.perf_counter() - t_total, 2),
        }
        dag_json = RESULTS_DIR / "v321_blinded_dag_eval.json"
        dag_json.parent.mkdir(parents=True, exist_ok=True)
        dag_json.write_text(json.dumps(dag_report, indent=2), encoding="utf-8")
        print(
            f"\n[blinded_dag] {dag_res['passed']}/{dag_res['tasks']} "
            f"(e2e={dag_res.get('end_to_end_passed', 0)}/{dag_res.get('end_to_end_tasks', 0)}, "
            f"blocking={dag_res.get('blocking_passed', 0)}/{dag_res.get('blocking_tasks', 0)}) -> {dag_json}",
            flush=True,
        )
        return dag_report

    if profile == "tier3":
        daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag="tier3")
        summary: Dict[str, Any] = {
            "profile": "tier3",
            "registry": str(registry_path.relative_to(ROOT_DIR)),
            "stages": {},
        }
        try:
            health = daemon.start()
            summary["health_initial"] = health
            max_vram_gb = _registry_max_vram_gb(registry_path)
            assert float(health["memory_gb"]) <= max_vram_gb, (
                f"VRAM {health['memory_gb']} > {max_vram_gb:.2f} GB"
            )
            timings["tier3_gsm8k_pot_s"] = _run_cmd(
                [
                    str(py_bin),
                    "benchmarks/run_math_pot_gsm8k.py",
                    "--daemon-url",
                    daemon.url,
                    "--limit",
                    "50",
                    "--num-samples",
                    "6",
                ],
                base_env,
                "tier3_gsm8k_pot",
            )
            timings["tier3_stem_mcq_arc_s"] = _run_cmd(
                [
                    str(py_bin),
                    "benchmarks/run_stem_mcq_arc.py",
                    "--daemon-url",
                    daemon.url,
                    "--limit",
                    "100",
                ],
                base_env,
                "tier3_stem_mcq_arc",
            )
        finally:
            daemon.stop()

        timings["pareto_s"] = _run_cmd(
            [str(py_bin), "benchmarks/compare_models_pareto.py", "--registry", str(registry_path)],
            base_env,
            "compare_models_pareto",
        )
        summary["stages"]["tier3_gsm8k_pot"] = json.loads(
            (RESULTS_DIR / "tier3_math_pot_gsm8k.json").read_text(encoding="utf-8")
        )
        summary["stages"]["tier3_stem_mcq_arc"] = json.loads(
            (RESULTS_DIR / "tier3_stem_mcq_cot_arc100.json").read_text(encoding="utf-8")
        )
        summary["telemetry_isolation"] = verify_zero_pollution(pre_db, ROOT_DIR)
        summary["timings_s"] = timings
        summary["total_wall_s"] = round(time.perf_counter() - t_total, 2)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nALL TIER 3 CHECKS PASSED -> {out_path} ({summary['total_wall_s']}s)", flush=True)
        return summary

    # Standard profiles: fast / ablation / full
    has_v6 = (ROOT_DIR / "data" / "train_v6").exists() and any((ROOT_DIR / "data" / "train_v6").glob("v26_*.jsonl"))
    data_dir = "data/train_v6" if has_v6 else "data/train_v5"
    pool_prefix = "v26_" if has_v6 else "pool_a_"
    timings["gate1_s"] = _run_cmd(
        [
            str(py_bin),
            "-m",
            "qaqc.run_qaqc_gates",
            "--gate",
            "1",
            "--data-dir",
            data_dir,
            "--pool-prefix",
            pool_prefix,
            "--seq-len",
            "512",
            "--tokenizer",
            "checkpoints/coder_05b_instruct/base/tokenizer.json",
        ],
        base_env,
        "gate1_data_hygiene",
    )

    daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag=profile)
    summary: Dict[str, Any] = {
        "profile": profile,
        "registry": str(registry_path.relative_to(ROOT_DIR)),
        "stages": {},
    }
    try:
        health = daemon.start()
        summary["health_initial"] = health
        max_vram_gb = _registry_max_vram_gb(registry_path)
        assert float(health["memory_gb"]) <= max_vram_gb, (
            f"VRAM {health['memory_gb']} > {max_vram_gb:.2f} GB"
        )

        timings["gate4_5_s"] = _run_cmd(
            [
                str(py_bin),
                "-m",
                "qaqc.run_signoff_gate4_gate5",
                "--daemon-url",
                daemon.url,
                "--max-vram-gb",
                str(max_vram_gb),
            ],
            base_env,
            "gate4_gate5_signoff",
        )
        timings["microgrid_s"] = _run_cmd(
            [str(py_bin), "demos/run_microgrid_work_demo.py", "--daemon-url", daemon.url],
            base_env,
            "microgrid_demo",
        )
        timings["polyglot_mcp_s"] = _run_cmd(
            [str(py_bin), "demos/run_mcp_polyglot_demo.py"],
            base_env,
            "polyglot_mcp_demo",
        )

        if profile == "ablation":
            he50, timings["humaneval50_s"] = _run_evalplus_slice(
                bench_py, base_env, daemon.url, "humaneval", 50, RESULTS_DIR / "_tmp_local_he50.json"
            )
            mb50, timings["mbpp50_s"] = _run_evalplus_slice(
                bench_py, base_env, daemon.url, "mbpp", 50, RESULTS_DIR / "_tmp_local_mb50.json"
            )
            summary["stages"]["evalplus_50"] = {"humaneval_50": he50, "mbpp_50": mb50}
            new60 = evaluate_jsonl_auto_router(daemon.url, ROOT_DIR / "benchmarks" / "eval_v26_new_specialists_60.jsonl")
            summary["stages"]["eval_60_new"] = new60

        elif profile == "full":
            t_new60 = time.perf_counter()
            summary["stages"]["eval_60_new"] = evaluate_jsonl_auto_router(
                daemon.url, ROOT_DIR / "benchmarks" / "eval_v26_new_specialists_60.jsonl"
            )
            timings["eval_60_new_s"] = round(time.perf_counter() - t_new60, 2)
            daemon.stop()

            daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag="full_tier1")
            daemon.start()
            timings["tier1_s"] = _run_cmd(
                [str(py_bin), "benchmarks/run_standard_benchmarks.py", "--include-ensemble", "--daemon-url", daemon.url],
                base_env,
                "tier1_standard_benchmarks",
            )
            daemon.stop()

            daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag="full_tier2a")
            daemon.start()
            he164, timings["tier2a_humaneval164_s"] = _run_evalplus_slice(
                bench_py,
                base_env,
                daemon.url,
                "humaneval",
                0,
                RESULTS_DIR / "tier2_evalplus_humaneval.json",
                skip_raw_baselines=False,
            )
            daemon.stop()

            daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag="full_tier2b")
            daemon.start()
            mb150, timings["tier2b_mbpp150_s"] = _run_evalplus_slice(
                bench_py,
                base_env,
                daemon.url,
                "mbpp",
                150,
                RESULTS_DIR / "tier2_evalplus_mbpp.json",
                skip_raw_baselines=False,
            )
            summary["stages"]["tier2_humaneval_164"] = he164
            summary["stages"]["tier2_mbpp_150"] = mb150

            if include_tier3:
                daemon.stop()
                daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag="full_tier3")
                daemon.start()
                timings["tier3_gsm8k_pot_s"] = _run_cmd(
                    [
                        str(py_bin),
                        "benchmarks/run_math_pot_gsm8k.py",
                        "--daemon-url",
                        daemon.url,
                        "--limit",
                        "50",
                        "--num-samples",
                        "6",
                    ],
                    base_env,
                    "tier3_gsm8k_pot",
                )
                timings["tier3_stem_mcq_arc_s"] = _run_cmd(
                    [
                        str(py_bin),
                        "benchmarks/run_stem_mcq_arc.py",
                        "--daemon-url",
                        daemon.url,
                        "--limit",
                        "100",
                    ],
                    base_env,
                    "tier3_stem_mcq_arc",
                )
                summary["stages"]["tier3_gsm8k_pot"] = json.loads(
                    (RESULTS_DIR / "tier3_math_pot_gsm8k.json").read_text(encoding="utf-8")
                )
                summary["stages"]["tier3_stem_mcq_arc"] = json.loads(
                    (RESULTS_DIR / "tier3_stem_mcq_cot_arc100.json").read_text(encoding="utf-8")
                )

    finally:
        daemon.stop()

    if profile == "full":
        timings["pareto_s"] = _run_cmd(
            [str(py_bin), "benchmarks/compare_models_pareto.py", "--registry", str(registry_path)],
            base_env,
            "compare_models_pareto",
        )

    summary["telemetry_isolation"] = verify_zero_pollution(pre_db, ROOT_DIR)
    summary["timings_s"] = timings
    summary["total_wall_s"] = round(time.perf_counter() - t_total, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL CHECKS PASSED -> {out_path} ({summary['total_wall_s']}s)", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone zero-agent local NCM validation and A/B benchmark runner.")
    parser.add_argument(
        "--profile",
        choices=("fast", "ablation", "full", "tier3", "compare_ab", "compare_v31", "compare_v32", "wave2_fast", "gate3_matched", "blinded_dag"),
        default="fast",
        help="Validation profile to run locally without agent turns.",
    )
    parser.add_argument("--registry", default="config/registry.json", help="Registry JSON path for fast/ablation/full.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument(
        "--include-tier3",
        action="store_true",
        help="Also run Tier 3 GSM8K PoT@6 and ARC-E/ARC-C inside --profile full.",
    )
    parser.add_argument("--out", default="benchmarks/results/latest_validation_summary.json")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    reg = Path(args.registry)
    if not reg.is_absolute():
        reg = ROOT_DIR / reg
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT_DIR / out
    run_validation(
        profile=args.profile,
        registry_path=reg,
        port=args.port,
        skip_pytest=args.skip_pytest,
        out_path=out,
        include_tier3=args.include_tier3,
    )


if __name__ == "__main__":
    main()
