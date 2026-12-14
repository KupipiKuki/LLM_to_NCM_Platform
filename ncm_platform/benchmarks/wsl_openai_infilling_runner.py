"""Published OpenAI HumanEval Infilling Protocol Evaluator (executed inside `bwrap --unshare-all --clearenv`).

Consumes:
  1. Pinned OpenAI infilling dataset (`/input/problems.jsonl.gz`, e.g., `HumanEval-SingleLineInfilling.jsonl.gz`).
  2. Raw middle-only completions JSONL (`/input/completions.jsonl`) keyed by original OpenAI infill `task_id`
     with fields `{"task_id": "SingleLineInfilling/HumanEval/0/L1", "completion": "<raw middle>"}`.

Evaluates each completion using the published OpenAI HumanEval Infilling protocol:
  `check_program = problem["prompt"] + completion + problem["suffix"] + "\n" + problem["test"] + f"\ncheck({problem['entry_point']})"`
inside a per-case forked child process with POSIX `SIGALRM` timeout and `resource.setrlimit` memory cap,
recording separate `ast_valid`, `passed`, `status`, and `error` per original infill task_id.
"""

from __future__ import annotations

import ast
import gzip
import json
import multiprocessing
from pathlib import Path
import resource
import signal
import sys
from typing import Any, Dict, List


def _exec_check_child(program: str, timeout_s: float, result_q: multiprocessing.Queue) -> None:
    def _on_alarm(_signum, _frame):
        raise TimeoutError(f"timeout_{timeout_s}s")

    try:
        # Cap virtual address space to 2 GiB per candidate process
        limit_bytes = 2 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception:
        pass
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        ns: Dict[str, Any] = {}
        exec(program, ns)  # noqa: S102
        result_q.put(("pass", None))
    except TimeoutError as exc:
        result_q.put(("timeout", str(exc)))
    except Exception as exc:
        result_q.put(("fail", f"{type(exc).__name__}: {exc}"[:200]))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: wsl_openai_infilling_runner.py <problems.jsonl.gz> <completions.jsonl>", file=sys.stderr)
        return 2
    problems_path = Path(sys.argv[1])
    completions_path = Path(sys.argv[2])

    problems: Dict[str, Dict[str, Any]] = {}
    with gzip.open(problems_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                problems[str(row["task_id"])] = row

    completions: List[Dict[str, Any]] = [
        json.loads(line)
        for line in completions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    per_case: List[Dict[str, Any]] = []
    passed = 0
    ast_valid_count = 0
    timeout_count = 0

    for item in completions:
        tid = str(item["task_id"])
        mid = str(item["completion"])
        prob = problems[tid]
        reconstructed = prob["prompt"] + mid + prob["suffix"]
        try:
            ast.parse(reconstructed)
            ast_ok = True
            ast_valid_count += 1
        except SyntaxError as exc:
            ast_ok = False
            per_case.append({
                "task_id": tid,
                "ast_valid": False,
                "passed": False,
                "status": "syntax_error",
                "error": f"SyntaxError: {exc}"[:200],
            })
            continue

        check_program = reconstructed + "\n" + prob["test"] + f"\ncheck({prob['entry_point']})\n"
        q: multiprocessing.Queue = multiprocessing.Queue()
        p = multiprocessing.Process(target=_exec_check_child, args=(check_program, 5.0, q))
        p.start()
        p.join(timeout=6.0)
        if p.is_alive():
            p.kill()
            p.join()
            status, err = "timeout", "process_timeout_6s"
        elif not q.empty():
            status, err = q.get_nowait()
        else:
            status, err = "fail", f"child_exit_rc_{p.exitcode}"

        ok = (status == "pass")
        if ok:
            passed += 1
        if status == "timeout":
            timeout_count += 1
        per_case.append({
            "task_id": tid,
            "ast_valid": ast_ok,
            "passed": ok,
            "status": status,
            "error": err,
        })

    n = len(completions)
    print(json.dumps({
        "evaluator": "published_openai_humaneval_infilling_protocol_bwrap_clearenv",
        "protocol": "prompt + raw_middle_completion + suffix + official_test + check(entry_point)",
        "total": n,
        "dataset_total_tasks": len(problems),
        "ast_valid_count": ast_valid_count,
        "ast_valid_pct": round(ast_valid_count / max(1, n) * 100.0, 2),
        "passed": passed,
        "pass_pct": round(passed / max(1, n) * 100.0, 2),
        "timeout_count": timeout_count,
        "per_case": per_case,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
