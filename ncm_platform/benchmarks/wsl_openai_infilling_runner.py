"""Published OpenAI HumanEval Infilling Protocol Evaluator (executed inside `bwrap --unshare-all --clearenv`).

Security-hardened result transport:
  - Uses a bounded non-executable JSON pipe (`os.pipe()` + `json.dumps`/`json.loads`, max 4096 bytes)
    between the child execution process and parent evaluator — ZERO `pickle` or `multiprocessing.Queue`!
  - Reports both unconstrained functional pass AND matched single-line-constrained pass (`<= 1` nonblank line).
"""

from __future__ import annotations

import ast
import gzip
import json
import os
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import signal
import sys
from typing import Any, Dict, List


def _exec_check_child(program: str, timeout_s: float, write_fd: int) -> None:
    def _on_alarm(_signum, _frame):
        raise TimeoutError(f"timeout_{timeout_s}s")

    try:
        limit_bytes = 2 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception:
        pass
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    status = "fail"
    err = None
    try:
        ns: Dict[str, Any] = {}
        exec(program, ns)  # noqa: S102
        status = "pass"
    except TimeoutError as exc:
        status = "timeout"
        err = str(exc)[:200]
    except Exception as exc:
        status = "fail"
        err = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        payload = json.dumps({"status": status, "error": err}, ensure_ascii=True).encode("utf-8")[:2048]
        try:
            os.write(write_fd, payload)
        finally:
            os.close(write_fd)


def _parse_and_validate_child_payload(raw: bytes, deadline_rc: Any) -> tuple[str, str | None]:
    """Validate bounded non-executable JSON pipe payload shape before accepting."""
    if not raw:
        return "fail", f"empty_pipe_status_{deadline_rc}"
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception as exc:
        return "fail", f"json_decode_error:{exc}"
    if not isinstance(obj, dict):
        return "fail", f"invalid_payload_type:{type(obj).__name__}"
    status = obj.get("status")
    if not isinstance(status, str) or status not in ("pass", "fail", "timeout"):
        return "fail", f"invalid_status_value:{status!r}"
    err = obj.get("error")
    if err is not None and not isinstance(err, str):
        err = str(err)[:200]
    return status, err


def _run_in_forked_child(program: str, timeout_s: float = 5.0) -> tuple[str, str | None]:
    import select
    import time

    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        _exec_check_child(program, timeout_s, w_fd)
        os._exit(0)
    os.close(w_fd)
    deadline_rc = None
    chunks: List[bytes] = []
    total_bytes = 0
    try:
        # Wait with bounded wall-clock timeout covering BOTH process exit and pipe read
        deadline = time.monotonic() + timeout_s + 1.5
        while True:
            wpid, wstatus = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                deadline_rc = wstatus
                break
            if time.monotonic() >= deadline:
                try:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                except OSError:
                    pass
                return "timeout", f"process_timeout_{timeout_s + 1.5}s"
            time.sleep(0.01)

        while total_bytes < 4096:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", f"pipe_read_timeout_{timeout_s + 1.5}s"
            ready, _, _ = select.select([r_fd], [], [], remaining)
            if not ready:
                return "timeout", f"pipe_read_timeout_{timeout_s + 1.5}s"
            part = os.read(r_fd, 4096 - total_bytes)
            if not part:
                break
            chunks.append(part)
            total_bytes += len(part)
    finally:
        os.close(r_fd)

    return _parse_and_validate_child_payload(b"".join(chunks), deadline_rc)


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
    single_line_count = 0
    single_line_passed = 0
    ast_valid_count = 0
    timeout_count = 0

    for item in completions:
        tid = str(item["task_id"])
        mid = str(item["completion"])
        nonblank_lines = [ln for ln in mid.splitlines() if ln.strip()]
        is_single_line = len(nonblank_lines) <= 1
        if is_single_line:
            single_line_count += 1
        prob = problems[tid]
        reconstructed = prob["prompt"] + mid + prob["suffix"]
        try:
            ast.parse(reconstructed)
            ast_ok = True
            ast_valid_count += 1
        except SyntaxError as exc:
            per_case.append({
                "task_id": tid,
                "nonblank_lines": len(nonblank_lines),
                "is_single_line": is_single_line,
                "ast_valid": False,
                "passed": False,
                "status": "syntax_error",
                "error": f"SyntaxError: {exc}"[:200],
            })
            continue

        check_program = reconstructed + "\n" + prob["test"] + f"\ncheck({prob['entry_point']})\n"
        status, err = _run_in_forked_child(check_program, timeout_s=5.0)
        ok = (status == "pass")
        if ok:
            passed += 1
            if is_single_line:
                single_line_passed += 1
        if status == "timeout":
            timeout_count += 1
        per_case.append({
            "task_id": tid,
            "nonblank_lines": len(nonblank_lines),
            "is_single_line": is_single_line,
            "ast_valid": ast_ok,
            "passed": ok,
            "status": status,
            "error": err,
        })

    n = len(completions)
    print(json.dumps({
        "evaluator": "published_openai_humaneval_infilling_protocol_bwrap_json_pipe",
        "result_transport": "os.pipe_bounded_json_4096b_no_pickle",
        "protocol": "prompt + raw_middle_completion + suffix + official_test + check(entry_point)",
        "total": n,
        "dataset_total_tasks": len(problems),
        "ast_valid_count": ast_valid_count,
        "ast_valid_pct": round(ast_valid_count / max(1, n) * 100.0, 2),
        "single_line_count": single_line_count,
        "single_line_pct": round(single_line_count / max(1, n) * 100.0, 2),
        "passed": passed,
        "pass_pct": round(passed / max(1, n) * 100.0, 2),
        "single_line_passed": single_line_passed,
        "single_line_pass_pct": round(single_line_passed / max(1, n) * 100.0, 2),
        "timeout_count": timeout_count,
        "per_case": per_case,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
