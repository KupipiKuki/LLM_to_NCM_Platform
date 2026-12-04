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
    ok = post == pre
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


def evaluate_jsonl_auto_router(
    daemon_url: str,
    jsonl_path: Path,
    num_candidates: int = 4,
) -> Dict[str, Any]:
    if not jsonl_path.exists():
        return {"skipped": True, "reason": f"Missing {jsonl_path}"}
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    headers = {"X-NCM-No-Log": "1"}
    per_domain: Dict[str, Dict[str, int]] = {}
    latencies: List[float] = []
    router_exact = 0
    ast_ok = 0
    passed = 0

    from runtime.engine.inference import NCMInferenceEngine
    from runtime.engine.verifiers import run_domain_verifier

    with httpx.Client(base_url=daemon_url, trust_env=False, timeout=120.0) as client:
        loaded_experts = set(client.get("/health").json().get("loaded_experts", []))
        for item in rows:
            dom = item["domain"]
            d_stats = per_domain.setdefault(dom, {"tasks": 0, "routed_exact": 0, "ast_valid": 0, "passed": 0})
            d_stats["tasks"] += 1

            r = client.post(
                "/v1/ncm/generate",
                headers=headers,
                json={
                    "expert": "auto",
                    "header": item["header"],
                    "unit_tests": item.get("unit_tests", []),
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
            if routed == dom:
                router_exact += 1
                d_stats["routed_exact"] += 1
            if a_ok:
                ast_ok += 1
                d_stats["ast_valid"] += 1
            if a_ok and t_ok:
                passed += 1
                d_stats["passed"] += 1

    n = max(1, len(rows))
    return {
        "dataset": str(jsonl_path.name),
        "tasks": len(rows),
        "router_accuracy": round(router_exact / n, 4),
        "ast_rate": round(ast_ok / n, 4),
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "per_domain": per_domain,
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
) -> Dict[str, Any]:
    env = _clean_env(registry_path, port)
    daemon = ManagedNCMDaemon(registry_path=registry_path, port=port, log_tag=f"ab_{label}")
    timings: Dict[str, float] = {}
    t_start = time.perf_counter()
    wave2_70: Optional[Dict[str, Any]] = None
    try:
        health = daemon.start()
        vram_gb = float(health["memory_gb"])
        experts = list(health["loaded_experts"])
        max_vram_gb = _registry_max_vram_gb(registry_path)
        assert vram_gb <= max_vram_gb, f"[{label}] VRAM {vram_gb:.4f} GB exceeded {max_vram_gb:.2f} GB ceiling!"

        if eval_wave2:
            t0 = time.perf_counter()
            wave2_70 = evaluate_jsonl_auto_router(daemon.url, ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl")
            timings["eval_70_wave2_s"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        new60 = evaluate_jsonl_auto_router(daemon.url, ROOT_DIR / "benchmarks" / "eval_v26_new_specialists_60.jsonl")
        timings["eval_60_new_s"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        v25_100 = evaluate_jsonl_auto_router(daemon.url, ROOT_DIR / "benchmarks" / "eval_specialists_v25.jsonl")
        timings["eval_100_existing_s"] = round(time.perf_counter() - t0, 2)

        he50, timings["humaneval_50_s"] = _run_evalplus_slice(
            bench_py,
            env,
            daemon.url,
            "humaneval",
            50,
            RESULTS_DIR / f"_tmp_{label}_he50.json",
        )
        mb50, timings["mbpp_50_s"] = _run_evalplus_slice(
            bench_py,
            env,
            daemon.url,
            "mbpp",
            50,
            RESULTS_DIR / f"_tmp_{label}_mb50.json",
        )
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
        "amortized_vram_gb": round(vram_gb / max(1, len(experts)), 4),
        "new_specialists_60": new60,
        "existing_specialists_100": v25_100,
        "humaneval_50": he50,
        "mbpp_50": mb50,
        "timings_s": timings,
    }
    if wave2_70 is not None:
        out_rec["wave2_specialists_70"] = wave2_70
    return out_rec


def _write_ab_markdown(report: Dict[str, Any], md_path: Path, title: Optional[str] = None) -> None:
    heading = title or f"# NCM Multi-Variant (`<= {report.get('vram_cap_gb', 1.5):.2f} GB` Cap) Benchmark Report"
    has_w2 = all("wave2_specialists_70" in cfg for cfg in report["variants"])
    w2_hdr = " Wave2-70 Pass |" if has_w2 else ""
    w2_sep = "---:|" if has_w2 else ""
    lines = [
        heading,
        "",
        f"| Variant | Experts | VRAM (GB) | Amortized/Exp |{w2_hdr} New-60 Pass | Existing-100 Pass | HE-50 Base / HE+ (Ens ms) | MBPP-50 Base / MBPP+ (Ens ms) |",
        f"|---|---:|---:|---:|{w2_sep}---:|---:|---|---|",
    ]
    for cfg in report["variants"]:
        he_modes = cfg["humaneval_50"]["modes"]
        mb_modes = cfg["mbpp_50"]["modes"]
        he_ens = he_modes["ncm_ensemble_zero_leak"]
        mb_ens = mb_modes["ncm_ensemble_zero_leak"]
        n60 = cfg["new_specialists_60"]
        e100 = cfg["existing_specialists_100"]
        w2_cell = ""
        if has_w2:
            w2 = cfg["wave2_specialists_70"]
            w2_cell = f" **{w2['pass_rate']*100:.1f}%** ({w2['passed']}/{w2['tasks']}) |"
        lines.append(
            f"| `{cfg['label']}` | {cfg['expert_count']} | `{cfg['memory_gb']:.4f}` | `{cfg['amortized_vram_gb']:.4f}` |{w2_cell} "
            f"**{n60['pass_rate']*100:.1f}%** ({n60['passed']}/{n60['tasks']}) | "
            f"**{e100['pass_rate']*100:.1f}%** ({e100['passed']}/{e100['tasks']}) | "
            f"{he_ens['base_pct']}% / {he_ens['plus_pct']}% ({he_ens['median_latency_ms']:.0f} ms) | "
            f"{mb_ens['base_pct']}% / {mb_ens['plus_pct']}% ({mb_ens['median_latency_ms']:.0f} ms) |"
        )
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

    if profile in ("compare_ab", "compare_v31", "compare_v32"):
        variants = []
        eval_wave2 = False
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
        else:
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

        for lbl, reg_p in configs:
            if not reg_p.exists():
                raise FileNotFoundError(f"Registry missing for '{lbl}': {reg_p}")
            variants.append(_bench_single_registry_ab(lbl, reg_p, port, py_bin, bench_py, eval_wave2=eval_wave2))

        iso = verify_zero_pollution(pre_db, ROOT_DIR)
        ab_report = {
            "report": report_name,
            "vram_cap_gb": vram_cap,
            "telemetry_isolation": iso,
            "timings_s": timings,
            "variants": variants,
            "total_wall_s": round(time.perf_counter() - t_total, 2),
        }
        ab_json.write_text(json.dumps(ab_report, indent=2), encoding="utf-8")
        _write_ab_markdown(ab_report, ab_md, title=md_title)
        print(f"\nSaved comparison -> {ab_json}\nSaved Markdown -> {ab_md}", flush=True)
        return ab_report

    if profile == "wave2_fast":
        eff_reg = (
            ROOT_DIR / "config" / "registry_v32_15b_27experts.json"
            if registry_path.resolve() == (ROOT_DIR / "config" / "registry.json").resolve()
            else registry_path
        )
        daemon = ManagedNCMDaemon(registry_path=eff_reg, port=port, log_tag="wave2_fast")
        try:
            health = daemon.start()
            vram_gb = float(health["memory_gb"])
            max_vram_gb = _registry_max_vram_gb(eff_reg)
            assert vram_gb <= max_vram_gb, f"[wave2_fast] VRAM {vram_gb:.4f} GB > {max_vram_gb:.2f} GB ceiling!"
            t0 = time.perf_counter()
            wave2_70 = evaluate_jsonl_auto_router(daemon.url, ROOT_DIR / "benchmarks" / "eval_v32_wave2_70.jsonl")
            timings["eval_70_wave2_s"] = round(time.perf_counter() - t0, 2)
        finally:
            daemon.stop()
        iso = verify_zero_pollution(pre_db, ROOT_DIR)
        fast_report = {
            "report": "v321_wave2_fast_eval",
            "registry": str(eff_reg.relative_to(ROOT_DIR)) if eff_reg.is_relative_to(ROOT_DIR) else str(eff_reg),
            "expert_count": len(health.get("loaded_experts", [])),
            "memory_gb": vram_gb,
            "vram_cap_gb": max_vram_gb,
            "telemetry_isolation": iso,
            "timings_s": timings,
            "wave2_specialists_70": wave2_70,
            "total_wall_s": round(time.perf_counter() - t_total, 2),
        }
        fast_json = RESULTS_DIR / "v321_wave2_fast_eval.json"
        fast_json.parent.mkdir(parents=True, exist_ok=True)
        fast_json.write_text(json.dumps(fast_report, indent=2), encoding="utf-8")
        print(
            f"\n[wave2_fast] {wave2_70['passed']}/{wave2_70['tasks']} ({wave2_70['pass_rate']*100:.1f}%) "
            f"| router={wave2_70['router_accuracy']*100:.1f}% | VRAM={vram_gb:.4f} GB -> {fast_json}",
            flush=True,
        )
        for dom, st in sorted(wave2_70["per_domain"].items()):
            print(f"  - {dom}: {st['passed']}/{st['tasks']} (routed={st['routed_exact']}, ast={st['ast_valid']})", flush=True)
        return fast_report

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
        choices=("fast", "ablation", "full", "tier3", "compare_ab", "compare_v31", "compare_v32", "wave2_fast"),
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
