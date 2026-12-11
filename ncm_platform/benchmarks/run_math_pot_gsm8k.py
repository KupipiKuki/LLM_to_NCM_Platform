r"""
Tier 3 Evaluator (`v2.4.0`): `math_pot` Program-of-Thought GSM8K Evaluation with PoT@K Majority Voting.
Evaluates the 12th specialist (`math_pot`) on the exact first `--limit 50` `openai/gsm8k` test problems
by framing each word problem as `def solve():\n    \"\"\"<question>\"\"\"\n`, collecting K candidates
(1 greedy PoT@1 + K-1 sampled), executing all AST-safe solutions inside an isolated `python -I` worker,
and selecting the modal finite answer via `collections.Counter`. Strictly 0-shot, zero test leakage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from datasets import load_dataset
import httpx

from runtime.engine.verifiers import STDLIB_SANDBOX_PRELUDE, check_python_ast_safety


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"


def _parse_gsm_answer(ans_str: str) -> float:
    m = re.findall(r"####\s*([^\n]+)", ans_str)
    val = m[-1] if m else ans_str.strip().splitlines()[-1]
    return float(val.strip().replace(",", "").lstrip("$"))


def _execute_pot_batch(codes: List[str], timeout_sec: float = 4.0) -> List[Optional[float]]:
    """Executes AST-safe `def solve():` candidates in a single isolated `python -I` subprocess."""
    valid_idx = [i for i, c in enumerate(codes) if check_python_ast_safety(c)[0]]
    out: List[Optional[float]] = [None] * len(codes)
    if not valid_idx:
        return out

    valid_codes = [codes[i] for i in valid_idx]
    worker = (
        "import contextlib, io, json, math, sys\n"
        f"_BASE_NS = {{}}\nexec({STDLIB_SANDBOX_PRELUDE!r}, _BASE_NS)\n"
        "_codes = json.loads(sys.stdin.read())\n"
        "_res = []\n"
        "for _c in _codes:\n"
        "    _ns = dict(_BASE_NS)\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
        "            exec(_c, _ns)\n"
        "            _v = float(_ns['solve']())\n"
        "        _res.append(round(_v, 6) if math.isfinite(_v) else None)\n"
        "    except Exception:\n"
        "        _res.append(None)\n"
        "sys.stdout.write(json.dumps(_res))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", worker],
            input=json.dumps(valid_codes),
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            vals = json.loads(proc.stdout.strip())
            for idx, val in zip(valid_idx, vals):
                if isinstance(val, (int, float)):
                    out[idx] = float(val)
    except Exception:
        pass
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate math_pot Program-of-Thought PoT@K on GSM8K test.")
    parser.add_argument("--daemon-url", default="http://127.0.0.1:8765")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.45)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{args.limit}]")
    headers = {"X-NCM-No-Log": "1"}
    is_local = any(h in args.daemon_url for h in ("127.0.0.1", "localhost", "::1"))

    greedy_ast_ok = 0
    greedy_passed = 0
    majority_passed = 0
    any_valid_pass = 0
    latencies: List[float] = []

    with httpx.Client(base_url=args.daemon_url, timeout=120.0, trust_env=not is_local) as client:
        health = client.get("/health", headers=headers).json()
        for row in ds:
            q_doc = row["question"].strip().replace('"""', "'''")
            expected_num = _parse_gsm_answer(row["answer"])
            prompt = f'def solve():\n    """{q_doc}"""\n'

            t0 = time.perf_counter()
            r0 = client.post(
                "/v1/completions",
                headers=headers,
                json={"model": "ncm-math_pot", "prompt": prompt, "max_tokens": args.max_tokens, "temperature": 0.0},
            )
            r0.raise_for_status()
            codes = [prompt + r0.json()["choices"][0]["text"]]

            if args.num_samples > 1:
                rk = client.post(
                    "/v1/completions",
                    headers=headers,
                    json={
                        "model": "ncm-math_pot",
                        "prompt": prompt,
                        "max_tokens": args.max_tokens,
                        "temperature": args.temperature,
                        "n": args.num_samples - 1,
                    },
                )
                rk.raise_for_status()
                codes.extend(prompt + ch["text"] for ch in rk.json()["choices"])

            latencies.append((time.perf_counter() - t0) * 1000.0)
            if check_python_ast_safety(codes[0])[0]:
                greedy_ast_ok += 1

            vals = _execute_pot_batch(codes)
            if vals[0] is not None and abs(vals[0] - expected_num) < 1e-4:
                greedy_passed += 1

            finite_vals = [v for v in vals if v is not None]
            if finite_vals:
                modal_val, _ = Counter(finite_vals).most_common(1)[0]
                if abs(modal_val - expected_num) < 1e-4:
                    majority_passed += 1
                if any(abs(v - expected_num) < 1e-4 for v in finite_vals):
                    any_valid_pass += 1

    n = len(ds)
    out: Dict[str, Any] = {
        "benchmark": f"gsm8k_math_pot_0shot_k{args.num_samples}",
        "model": "ncm-math_pot",
        "memory_gb": health.get("memory_gb"),
        "tasks": n,
        "num_samples": args.num_samples,
        "ast_valid": greedy_ast_ok,
        "ast_rate_pct": round(100.0 * greedy_ast_ok / max(1, n), 2),
        "greedy_passed": greedy_passed,
        "greedy_pot_exact_match_pct": round(100.0 * greedy_passed / max(1, n), 2),
        "passed": majority_passed,
        "pot_majority_exact_match_pct": round(100.0 * majority_passed / max(1, n), 2),
        "exact_match_pct": round(100.0 * majority_passed / max(1, n), 2),
        "oracle_pass_at_k_pct": round(100.0 * any_valid_pass / max(1, n), 2),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (RESULTS_DIR / "tier3_math_pot_gsm8k.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
