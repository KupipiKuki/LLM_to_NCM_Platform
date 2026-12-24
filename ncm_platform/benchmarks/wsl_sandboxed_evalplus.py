"""Hardened Linux Bubblewrap (`bwrap`) Containment Wrapper for Official EvalPlus Grading in WSL.

Enforces OS-level namespace & filesystem isolation for untrusted candidate execution:
  - `--unshare-all` (unshares network, PID, IPC, UTS, cgroup, and user namespaces -> ZERO network)
  - `--die-with-parent` & `--new-session`
  - Read-only system libraries and either the EvalPlus toolchain and its dataset cache
    or one named package verifier virtual environment.
  - NO `/mnt/c` (Windows host filesystem completely absent)
  - NO `/home` (host/WSL home directory, SSH keys, credentials completely absent)
  - Ephemeral `--tmpfs /tmp` as the only writable directory, with the single input
    `samples.jsonl` mounted read-only at `/input/samples.jsonl`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
PACKAGE_TOOLCHAINS = frozenset({"pandapower", "pypsa"})
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.evalplus_isolated_grader import compute_file_sha256, _to_wsl_path  # noqa: E402


def _bwrap_base_cmd(
    *,
    wsl_runner: str | None = None,
    wsl_samples: str | None = None,
    wsl_home: str = "/home/jmc53",
    toolchain: str | None = None,
) -> List[str]:
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind-try", "/lib64", "/lib64",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", "/tmp",
        "--setenv", "XDG_CACHE_HOME", "/tmp",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--chdir", "/tmp",
    ]
    venv = _verifier_venv(wsl_home, toolchain)
    cmd.extend(["--ro-bind", venv, venv])
    if toolchain is None:
        uv_python = f"{wsl_home}/.local/share/uv/python"
        cmd.extend(["--ro-bind", uv_python, uv_python,
                    "--ro-bind-try", f"{wsl_home}/.cache/evalplus", "/tmp/evalplus"])
    else:
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
            cmd.extend(["--setenv", key, "1"])
    if wsl_runner is not None:
        cmd.extend(["--ro-bind", wsl_runner, "/opt/runner.py"])
    if wsl_samples is not None:
        cmd.extend(["--ro-bind", wsl_samples, "/input/samples.jsonl"])
    return cmd


def _verifier_venv(wsl_home: str, toolchain: str | None) -> str:
    if toolchain is None:
        return f"{wsl_home}/.evalplus-venv"
    if toolchain not in PACKAGE_TOOLCHAINS:
        raise ValueError(f"Unknown Bubblewrap verifier toolchain: {toolchain!r}")
    return f"{wsl_home}/.ncm-verifiers/{toolchain}"


def run_containment_self_test(
    wsl_distro: str = "Ubuntu",
    wsl_home: str = "/home/jmc53",
    toolchain: str | None = None,
) -> Dict[str, Any]:
    """Empirically verify all 5 OS-level containment boundaries inside bwrap."""
    runner_path = (BENCH_DIR / "wsl_official_evalplus_runner.py").resolve()
    package = toolchain or "evalplus"
    probe_code = "\n".join([
        "import json, os, socket, sys, platform",
        "from importlib.metadata import version",
        f"home, package = {wsl_home!r}, {package!r}",
        "res = {'python_version': platform.python_version(), f'{package}_version': version(package)}",
        "res['host_c_blocked'] = not os.path.exists('/mnt/c')",
        "res['host_home_blocked'] = all(not os.path.exists(os.path.join(home, name)) for name in ('.bashrc', '.ssh'))",
        "try:",
        "    socket.create_connection(('1.1.1.1', 443), timeout=1.0)",
        "    res['network_blocked'] = False",
        "except OSError as e:",
        "    res['network_blocked'] = True",
        "    res['network_error'] = f'{type(e).__name__}:{e}'",
        "try:",
        "    open('/opt/runner.py', 'a').write('x')",
        "    res['readonly_binds_enforced'] = False",
        "except OSError as e:",
        "    res['readonly_binds_enforced'] = True",
        "    res['readonly_error'] = f'{type(e).__name__}:{e}'",
        "allowed_env = {'PATH', 'HOME', 'XDG_CACHE_HOME', 'PYTHONDONTWRITEBYTECODE', 'PWD', 'LC_CTYPE'}",
        f"if {bool(toolchain)!r}:",
        "    allowed_env.update({'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'})",
        "    res['isolated_package_env'] = not os.path.exists(os.path.join(home, '.evalplus-venv'))",
        "    res['package_env_readonly'] = bool(os.statvfs(sys.prefix).f_flag & os.ST_RDONLY)",
        "env_keys = sorted(os.environ.keys())",
        "res['env_keys'] = env_keys",
        "res['env_cleared'] = set(env_keys).issubset(allowed_env)",
        "res['all_boundaries_enforced'] = bool(res['host_c_blocked'] and res['host_home_blocked'] and res['network_blocked'] and res['readonly_binds_enforced'] and res['env_cleared'])",
        "print(json.dumps(res))",
    ])
    bwrap_cmd = _bwrap_base_cmd(wsl_runner=_to_wsl_path(runner_path), wsl_home=wsl_home, toolchain=toolchain)
    bwrap_cmd.extend([f"{_verifier_venv(wsl_home, toolchain)}/bin/python", "-B", "-c", probe_code])
    proc = subprocess.run(
        ["wsl", "-d", wsl_distro, "--", *bwrap_cmd],
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"bwrap self-test failed (rc={proc.returncode}): {proc.stderr[-500:] or proc.stdout[-500:]}")
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not out_lines:
        raise RuntimeError(f"No JSON from bwrap self-test: {proc.stdout}")
    report = json.loads(out_lines[-1])
    report["containment_runtime"] = "wsl_ubuntu_bwrap_unshare_all_clearenv"
    report["flags"] = ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "--tmpfs /tmp", "no /mnt/c", "no /home"]
    report["wrapper_sha256"] = compute_file_sha256(Path(__file__))
    return report


def verify_python_candidate_bwrap(
    code: str,
    unit_tests: List[str],
    *,
    wsl_distro: str = "Ubuntu",
    wsl_home: str = "/home/jmc53",
    timeout_s: float = 10.0,
    toolchain: str | None = None,
) -> Dict[str, Any]:
    """Run candidate and assertions in Bubblewrap with prelude and separate Python globals."""
    from runtime.engine.verifiers import _sandbox_prelude_for

    prelude, eff_timeout = _sandbox_prelude_for([code, *list(unit_tests)], timeout_s)
    worker = (
        "import ast, json, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "prelude, code, tests = p['prelude'], p['code'], p['tests']\n"
        "try:\n"
        "    ast.parse(code)\n"
        "except SyntaxError as e:\n"
        "    print(json.dumps({'ast_valid': False, 'tests_passed': False, 'error': f'SyntaxError: {e}'}))\n"
        "    sys.exit(0)\n"
        "try:\n"
        "    candidate_globals = {}\n"
        "    if prelude:\n"
        "        exec(prelude, candidate_globals)\n"
        "    exec(code, candidate_globals)\n"
        "    fixture_globals = candidate_globals.copy()\n"
        "    for t in tests:\n"
        "        exec(t, fixture_globals)\n"
        "    print(json.dumps({'ast_valid': True, 'tests_passed': True, 'error': None}))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'ast_valid': True, 'tests_passed': False, 'error': f'{type(e).__name__}: {e}'}))\n"
    )
    bwrap_cmd = _bwrap_base_cmd(wsl_home=wsl_home, toolchain=toolchain)
    bwrap_cmd.extend([f"{_verifier_venv(wsl_home, toolchain)}/bin/python", "-B", "-c", worker])
    try:
        proc = subprocess.run(
            ["wsl", "-d", wsl_distro, "--", *bwrap_cmd],
            input=json.dumps({"prelude": prelude, "code": code, "tests": list(unit_tests)}),
            capture_output=True,
            text=True,
            timeout=eff_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ast_valid": True, "tests_passed": False, "error": f"bwrap_timeout_{timeout_s}s", "containment": "bwrap_clearenv"}
    out_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip().startswith("{")]
    if proc.returncode != 0 or not out_lines:
        return {
            "ast_valid": False,
            "tests_passed": False,
            "error": f"bwrap_rc_{proc.returncode}:{(proc.stderr or '')[:160]}",
            "containment": "bwrap_clearenv",
        }
    res = json.loads(out_lines[-1])
    res["containment"] = "bwrap_clearenv"
    return res


def grade_samples_sandboxed_bwrap(
    *,
    dataset: str,
    samples_jsonl: Path | str,
    wsl_distro: str = "Ubuntu",
    wsl_home: str = "/home/jmc53",
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    """Grade exported `samples.jsonl` using official Linux EvalPlus INSIDE a hardened bwrap container."""
    samples_path = Path(samples_jsonl).resolve()
    runner_path = (BENCH_DIR / "wsl_official_evalplus_runner.py").resolve()
    bwrap_cmd = _bwrap_base_cmd(
        wsl_runner=_to_wsl_path(runner_path),
        wsl_samples=_to_wsl_path(samples_path),
        wsl_home=wsl_home,
    )
    bwrap_cmd.extend([f"{wsl_home}/.evalplus-venv/bin/python", "-B", "/opt/runner.py", dataset, "/input/samples.jsonl"])
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["wsl", "-d", wsl_distro, "--", *bwrap_cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        raise RuntimeError(f"Sandboxed bwrap EvalPlus failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}")
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not out_lines:
        raise RuntimeError(f"No JSON from sandboxed bwrap EvalPlus: {proc.stdout[-400:]}")
    result = json.loads(out_lines[-1])
    result["evaluator"] = "official_evalplus_linux_wsl_bwrap_sandboxed"
    result["containment"] = "bwrap --unshare-all --die-with-parent --new-session (no /mnt/c, no /home, no network, ro-bind)"
    result["samples_sha256"] = compute_file_sha256(samples_path)
    result["wsl_runner_sha256"] = compute_file_sha256(runner_path)
    result["sandbox_wrapper_sha256"] = compute_file_sha256(Path(__file__))
    result["grading_wall_s"] = elapsed_s
    return result


def grade_openai_infilling_sandboxed_bwrap(
    *,
    problems_wsl_gz: str,
    completions_jsonl: Path | str,
    wsl_distro: str = "Ubuntu",
    wsl_home: str = "/home/jmc53",
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    """Grade raw middle-only OpenAI HumanEval Infilling completions inside `bwrap --unshare-all --clearenv`."""
    comp_path = Path(completions_jsonl).resolve()
    runner_path = (BENCH_DIR / "wsl_openai_infilling_runner.py").resolve()
    bwrap_cmd = _bwrap_base_cmd(
        wsl_runner=_to_wsl_path(runner_path),
        wsl_samples=_to_wsl_path(comp_path),
        wsl_home=wsl_home,
    )
    bwrap_cmd.extend([
        "--ro-bind", problems_wsl_gz, "/input/problems.jsonl.gz",
        f"{wsl_home}/.evalplus-venv/bin/python", "-B", "/opt/runner.py",
        "/input/problems.jsonl.gz", "/input/samples.jsonl",
    ])
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["wsl", "-d", wsl_distro, "--", *bwrap_cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        raise RuntimeError(f"Sandboxed bwrap OpenAI infilling failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}")
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not out_lines:
        raise RuntimeError(f"No JSON from sandboxed bwrap OpenAI infilling: {proc.stdout[-400:]}")
    result = json.loads(out_lines[-1])
    result["containment"] = "bwrap --unshare-all --die-with-parent --new-session --clearenv (no /mnt/c, no /home, no network, ro-bind)"
    result["completions_sha256"] = compute_file_sha256(comp_path)
    result["infilling_runner_sha256"] = compute_file_sha256(runner_path)
    result["sandbox_wrapper_sha256"] = compute_file_sha256(Path(__file__))
    result["grading_wall_s"] = elapsed_s
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Hardened bwrap EvalPlus Containment Self-Test & Grader.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dataset", choices=("humaneval", "mbpp"), default=None)
    parser.add_argument("--samples", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.self_test:
        res = run_containment_self_test()
    elif args.dataset and args.samples:
        res = grade_samples_sandboxed_bwrap(dataset=args.dataset, samples_jsonl=args.samples)
    else:
        parser.error("Pass --self-test or both --dataset and --samples.")

    rendered = json.dumps(res, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
