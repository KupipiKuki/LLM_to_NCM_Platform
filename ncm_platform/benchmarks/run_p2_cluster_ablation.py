"""P2 specialist-group / routing ablation harness (Stage 1).

Pairs the same project traces across three group configurations and two routing
strategies, then applies the ``benchmark_protocol.md`` Section 3 thresholds:

* a configuration is only declared necessary when it adds ``>=5`` percentage
  points of blind project success **or** saves ``>=15%`` measured
  reviewer/rework time, and the paired bootstrap 95% CI excludes zero.

``--mock-mode`` produces deterministic, paired synthetic traces so the whole
pipeline can be verified offline without live GPU endpoints.  Live mode drives a
real Architect endpoint plus the NCM ``/v1/ncm/orchestrate`` API against a small
pool of deterministic Python coding tasks, grading each configuration with
hidden ``assert`` unit tests executed in a bounded subprocess.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from run_p2_architect_qualification import (  # noqa: E402
    DEFAULT_HF_CACHE,
    DEFAULT_LLAMA_EXE,
    DEFAULT_LLAMA_ROUTER_URL,
    DEFAULT_NCM_URL,
    LlamaServer,
    _parse_json_output,
    _urlopen,
    infer_chat,
    paired_family_bootstrap_ci,
    resolve_models,
    sample_gpu_memory,
    unload_router_models,
)

STYLES = ("api_service_project", "cli_data_pipeline_project")
CONFIGS = ("architect_only", "three_group", "four_group")

# Synthetic model parameters (deterministic, used only in --mock-mode).
CONFIG_P = {"architect_only": 0.58, "three_group": 0.80, "four_group": 0.82}
CONFIG_EFFORT = {"architect_only": 100.0, "three_group": 68.0, "four_group": 64.0}
ROUTING_P = {"auto_router": 0.72, "oracle_routed": 0.90}

# Modeled manual rework/review cost when an attempt fails (seconds).
REWORK_PENALTY_S = 120.0
_GRADE_MODULE = "candidate_module"
_GRADE_TIMEOUT_S = 10


# ---------------------------------------------------------------------------
# Deterministic live coding tasks
# ---------------------------------------------------------------------------


def _task(
    task_id: str,
    style: str,
    expert: str,
    goal: str,
    solution: str,
    hidden_tests: str,
) -> dict[str, Any]:
    goal_with_id = f"[{task_id}] {goal}"
    return {
        "task_id": task_id,
        "style": style,
        "expert": expert,
        "goal": goal_with_id,
        "solution": solution,
        "hidden_tests": hidden_tests,
        "architect_prompt": (
            "Write a single self-contained Python module using only the standard "
            "library that satisfies this specification. Return ONLY Python source "
            "code with no explanations.\n\nSpecification: " + goal_with_id
        ),
        "prep_prompt": (
            "PREPARE_DAG: Decompose this delivery task into a JSON DAG object with key "
            "'steps' (a list of {id, expert, depends_on, subtask}). Return ONLY the JSON "
            "object.\n\nTask: " + goal_with_id
        ),
    }


TASK_POOL: dict[str, list[dict[str, Any]]] = {
    "api_service_project": [
        _task(
            "api_slugify",
            "api_service_project",
            "regex_parsing",
            "Implement `def slugify(text):` that lowercases the input, replaces each run "
            "of non-alphanumeric characters with a single hyphen, and strips leading and "
            "trailing hyphens.",
            (
                "import re\n\n"
                "def slugify(text):\n"
                "    cleaned = re.sub(r\"[^a-z0-9]+\", \"-\", (text or \"\").lower())\n"
                "    return cleaned.strip(\"-\")\n"
            ),
            (
                "assert candidate_module.slugify('Hello, World!') == 'hello-world'\n"
                "assert candidate_module.slugify('  Multiple   Spaces  ') == 'multiple-spaces'\n"
                "assert candidate_module.slugify('--Already--Hyphen--') == 'already-hyphen'\n"
                "assert candidate_module.slugify('') == ''\n"
            ),
        ),
        _task(
            "api_paginate",
            "api_service_project",
            "core",
            "Implement `def paginate(items, page, size):` returning the 1-based page slice "
            "as a list; raise ValueError when page < 1 or size < 1.",
            (
                "def paginate(items, page, size):\n"
                "    if page < 1 or size < 1:\n"
                "        raise ValueError('page and size must be >= 1')\n"
                "    start = (page - 1) * size\n"
                "    return list(items[start:start + size])\n"
            ),
            (
                "assert candidate_module.paginate(list(range(10)), 1, 3) == [0, 1, 2]\n"
                "assert candidate_module.paginate(list(range(10)), 4, 3) == [9]\n"
                "assert candidate_module.paginate([], 1, 5) == []\n"
                "try:\n"
                "    candidate_module.paginate([1], 0, 1)\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('expected ValueError')\n"
            ),
        ),
        _task(
            "api_safe_int",
            "api_service_project",
            "core",
            "Implement `def safe_int(value, default):` converting value with int(), "
            "returning default when conversion raises (TypeError or ValueError).",
            (
                "def safe_int(value, default):\n"
                "    try:\n"
                "        return int(value)\n"
                "    except (TypeError, ValueError):\n"
                "        return default\n"
            ),
            (
                "assert candidate_module.safe_int('42', 0) == 42\n"
                "assert candidate_module.safe_int('x', -1) == -1\n"
                "assert candidate_module.safe_int(None, 7) == 7\n"
                "assert candidate_module.safe_int(3.9, 0) == 3\n"
            ),
        ),
    ],
    "cli_data_pipeline_project": [
        _task(
            "cli_parse_kv",
            "cli_data_pipeline_project",
            "structured_data_extract",
            "Implement `def parse_kv(line):` parsing a ';'-separated list of 'key=value' "
            "segments into a dict of stripped string keys to int values, ignoring empty "
            "segments.",
            (
                "def parse_kv(line):\n"
                "    result = {}\n"
                "    for segment in (line or '').split(';'):\n"
                "        segment = segment.strip()\n"
                "        if not segment:\n"
                "            continue\n"
                "        key, _, value = segment.partition('=')\n"
                "        result[key.strip()] = int(value.strip())\n"
                "    return result\n"
            ),
            (
                "assert candidate_module.parse_kv('a=1;b=2') == {'a': 1, 'b': 2}\n"
                "assert candidate_module.parse_kv(' a = 3 ; ; b=4 ') == {'a': 3, 'b': 4}\n"
                "assert candidate_module.parse_kv('') == {}\n"
            ),
        ),
        _task(
            "cli_summarize_rows",
            "cli_data_pipeline_project",
            "data",
            "Implement `def summarize_rows(rows):` returning a dict with keys count, total "
            "and mean for the numeric rows; an empty input yields count 0, total 0 and "
            "mean 0.0.",
            (
                "def summarize_rows(rows):\n"
                "    values = list(rows or [])\n"
                "    if not values:\n"
                "        return {'count': 0, 'total': 0, 'mean': 0.0}\n"
                "    total = sum(values)\n"
                "    return {'count': len(values), 'total': total, 'mean': total / len(values)}\n"
            ),
            (
                "assert candidate_module.summarize_rows([1, 2, 3]) == "
                "{'count': 3, 'total': 6, 'mean': 2.0}\n"
                "assert candidate_module.summarize_rows([]) == "
                "{'count': 0, 'total': 0, 'mean': 0.0}\n"
                "assert candidate_module.summarize_rows([5])['mean'] == 5.0\n"
            ),
        ),
        _task(
            "cli_chunk_list",
            "cli_data_pipeline_project",
            "core",
            "Implement `def chunk_list(items, size):` splitting items into consecutive lists "
            "of length size; raise ValueError when size < 1.",
            (
                "def chunk_list(items, size):\n"
                "    if size < 1:\n"
                "        raise ValueError('size must be >= 1')\n"
                "    items = list(items)\n"
                "    return [items[i:i + size] for i in range(0, len(items), size)]\n"
            ),
            (
                "assert candidate_module.chunk_list([1, 2, 3, 4, 5], 2) == "
                "[[1, 2], [3, 4], [5]]\n"
                "assert candidate_module.chunk_list([], 3) == []\n"
                "try:\n"
                "    candidate_module.chunk_list([1], 0)\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('expected ValueError')\n"
            ),
        ),
    ],
}


def _tasks_for(styles: Iterable[str], per_style: int) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for style in styles:
        pool = TASK_POOL[style]
        for index in range(per_style):
            task = dict(pool[index % len(pool)])
            task["index"] = index
            tasks.append(task)
    return tasks


# ---------------------------------------------------------------------------
# Mock-mode synthetic project construction (deterministic)
# ---------------------------------------------------------------------------


def _build_projects(styles: Iterable[str], per_style: int, seed: int) -> list[dict[str, Any]]:
    projects = []
    for style_index, style in enumerate(styles):
        for index in range(per_style):
            rng = random.Random((seed * 100003) + style_index * 1009 + index)
            u_success = rng.random()
            u_extra_three = rng.random()
            u_extra_four = rng.random()
            u_effort_arch = rng.random()
            u_effort_three = rng.random()
            u_effort_four = rng.random()
            u_routing = rng.random()

            success_arch = u_success < CONFIG_P["architect_only"]
            # three_group is a monotone superset of architect-only.
            success_three = success_arch or (u_extra_three < (CONFIG_P["three_group"] - CONFIG_P["architect_only"]))
            success_four = success_three or (u_extra_four < (CONFIG_P["four_group"] - CONFIG_P["three_group"]))
            success = {
                "architect_only": bool(success_arch),
                "three_group": bool(success_three),
                "four_group": bool(success_four),
            }
            effort = {
                "architect_only": round(CONFIG_EFFORT["architect_only"] * (0.9 + 0.2 * u_effort_arch), 4),
                "three_group": round(CONFIG_EFFORT["three_group"] * (0.9 + 0.2 * u_effort_three), 4),
                "four_group": round(CONFIG_EFFORT["four_group"] * (0.9 + 0.2 * u_effort_four), 4),
            }
            oracle_success = u_routing < ROUTING_P["oracle_routed"]
            auto_success = oracle_success and (u_routing < ROUTING_P["auto_router"])
            if auto_success:
                failure_attribution = None
            elif oracle_success:
                failure_attribution = "routing_error"
            else:
                failure_attribution = "execution_error"
            projects.append(
                {
                    "style": style,
                    "index": index,
                    "success": success,
                    "effort": effort,
                    "routing": {
                        "auto_router": bool(auto_success),
                        "oracle_routed": bool(oracle_success),
                        "failure_attribution": failure_attribution,
                    },
                }
            )
    return projects


# ---------------------------------------------------------------------------
# Live execution helpers
# ---------------------------------------------------------------------------


def _extract_python_code(text: str) -> str:
    text = (text or "").strip()
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text


def _grade_python(
    source: str,
    hidden_tests: str,
    *,
    module_name: str = _GRADE_MODULE,
    timeout: int = _GRADE_TIMEOUT_S,
) -> tuple[bool, str]:
    """Execute hidden ``assert`` tests in a bounded subprocess (temp dir only)."""

    if not isinstance(source, str) or not source.strip():
        return False, "empty source"
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f"{module_name}.py").write_text(source, encoding="utf-8")
        runner = (
            "import sys\n"
            f"sys.path.insert(0, {tmp!r})\n"
            f"import {module_name}\n"
            + hidden_tests
            + "\nprint('PASS')\n"
        )
        try:
            completed = subprocess.run(
                [sys.executable, "-c", runner],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if completed.returncode == 0 and "PASS" in (completed.stdout or ""):
        return True, ""
    detail = (completed.stderr or completed.stdout or "").strip()
    return False, detail[:500]


def _run_architect(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int,
    timeout_s: float,
    seed: int = 0,
) -> dict[str, Any]:
    return infer_chat(
        base_url,
        prompt,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        seed=seed,
        json_object=False,
        system_prompt=None,
    )


def _post_orchestrate(ncm_url: str, payload: Mapping[str, Any], *, timeout_s: float) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{ncm_url.rstrip('/')}/v1/ncm/orchestrate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-NCM-No-Log": "1"},
        method="POST",
    )
    with _urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - localhost only
        return json.loads(response.read().decode("utf-8"))


def _collect_step_code(outcome: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for step in outcome.get("step_results") or []:
        if not isinstance(step, Mapping):
            continue
        if step.get("status", "passed") != "passed":
            continue
        code = str(step.get("code") or "").strip()
        if code:
            parts.append(code)
    return "\n\n".join(parts)


def _review_ok(outcome: Mapping[str, Any]) -> bool:
    review = outcome.get("final_review")
    verdict = outcome.get("review_verdict")
    if not verdict and isinstance(review, Mapping):
        verdict = review.get("verdict")
    if not verdict:
        return True
    return str(verdict).upper() == "PASS"


def _default_oracle_steps(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"id": "s1", "expert": task["expert"], "depends_on": [], "subtask": task["goal"]},
        {
            "id": "s2",
            "expert": "unit_test_synth",
            "depends_on": ["s1"],
            "subtask": "Write pytest-style tests for: " + task["goal"],
        },
    ]


def _parse_plan_steps(text: str) -> Optional[list[dict[str, Any]]]:
    parsed = _parse_json_output(text)
    steps = parsed.get("steps") if isinstance(parsed, dict) else None
    if not isinstance(steps, list) or not steps:
        return None
    for step in steps:
        if not isinstance(step, dict):
            return None
        if not step.get("id") or not step.get("expert"):
            return None
    return steps


def _effort(wall_s: float, ok: bool) -> float:
    total = max(float(wall_s), 0.0) + (0.0 if ok else REWORK_PENALTY_S)
    return round(max(total, 1e-6), 4)


def _execute_live_project(
    task: Mapping[str, Any],
    *,
    architect_url: str,
    ncm_url: str,
    max_tokens: int,
    timeout_s: float,
    seed: int = 0,
) -> dict[str, Any]:
    goal = task["goal"]
    hidden = task["hidden_tests"]

    # architect_only: raw Architect code generation graded by hidden asserts.
    started = time.perf_counter()
    arch = _run_architect(
        architect_url, task["architect_prompt"], max_tokens=max_tokens,
        timeout_s=timeout_s, seed=seed,
    )
    arch_ok, _ = _grade_python(_extract_python_code(arch.get("content", "")), hidden)
    arch_wall = time.perf_counter() - started
    arch_rework = 0 if arch_ok else 1

    # three_group: single-step delivery request + final review.
    started = time.perf_counter()
    three_steps = [{"id": "s1", "expert": task["expert"], "depends_on": [], "subtask": goal}]
    three_outcome = _post_orchestrate(
        ncm_url,
        {"goal": goal, "override_steps": three_steps, "run_final_review": True},
        timeout_s=timeout_s,
    )
    three_ok, _ = _grade_python(_collect_step_code(three_outcome), hidden)
    three_ok = three_ok and _review_ok(three_outcome)
    three_wall = time.perf_counter() - started
    three_rework = 0 if three_ok else 1

    # four_group: Architect preparation decomposes a multi-step DAG, then delivery.
    started = time.perf_counter()
    prep = _run_architect(
        architect_url, task["prep_prompt"], max_tokens=max_tokens,
        timeout_s=timeout_s, seed=seed,
    )
    oracle_steps = _parse_plan_steps(prep.get("content", "")) or _default_oracle_steps(task)
    four_outcome = _post_orchestrate(
        ncm_url,
        {"goal": goal, "override_steps": oracle_steps, "run_final_review": True},
        timeout_s=timeout_s,
    )
    four_ok, _ = _grade_python(_collect_step_code(four_outcome), hidden)
    four_ok = four_ok and _review_ok(four_outcome)
    four_wall = time.perf_counter() - started
    four_rework = 0 if four_ok else 1

    # auto_router vs oracle_routed, attributing failures to routing or execution.
    auto_outcome = _post_orchestrate(
        ncm_url,
        {"goal": goal, "override_steps": None, "run_final_review": True},
        timeout_s=timeout_s,
    )
    auto_ok, _ = _grade_python(_collect_step_code(auto_outcome), hidden)
    auto_ok = auto_ok and _review_ok(auto_outcome)

    oracle_outcome = _post_orchestrate(
        ncm_url,
        {"goal": goal, "override_steps": _default_oracle_steps(task), "run_final_review": True},
        timeout_s=timeout_s,
    )
    oracle_ok, _ = _grade_python(_collect_step_code(oracle_outcome), hidden)
    oracle_ok = oracle_ok and _review_ok(oracle_outcome)

    if auto_ok:
        failure_attribution = None
    elif oracle_ok:
        failure_attribution = "routing_error"
    else:
        failure_attribution = "execution_error"

    gpu = sample_gpu_memory()
    return {
        "style": task["style"],
        "index": task["index"],
        "task_id": task["task_id"],
        "success": {
            "architect_only": bool(arch_ok),
            "three_group": bool(three_ok),
            "four_group": bool(four_ok),
        },
        "effort": {
            "architect_only": _effort(arch_wall, arch_ok),
            "three_group": _effort(three_wall, three_ok),
            "four_group": _effort(four_wall, four_ok),
        },
        "routing": {
            "auto_router": bool(auto_ok),
            "oracle_routed": bool(oracle_ok),
            "failure_attribution": failure_attribution,
        },
        "rework": {
            "architect_only": arch_rework,
            "three_group": three_rework,
            "four_group": four_rework,
        },
        "gpu_used_mib": int(gpu["used_mib"]) if gpu else 0,
        "gpu_total_mib": int(gpu["total_mib"]) if gpu else 0,
    }


def _architect_serves_model(architect_url: str, *, timeout: float = 2.0) -> bool:
    try:
        request = urllib.request.Request(
            f"{architect_url.rstrip('/')}/v1/models", method="GET"
        )
        with _urlopen(request, timeout=timeout) as response:  # noqa: S310
            listing = json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - unreachable endpoint means "not serving"
        return False
    data = listing.get("data") if isinstance(listing, dict) else None
    if not isinstance(data, list) or not data:
        return False
    # A router such as ``llama.exe`` lists every cached model, including ones it
    # has not loaded.  Only an entry without a ``status`` block (single-model
    # server / test stub) or one explicitly marked ``loaded`` truly serves it.
    for entry in data:
        status = entry.get("status") if isinstance(entry, dict) else None
        if not isinstance(status, dict):
            return True
        if status.get("value") == "loaded":
            return True
    return False


@contextlib.contextmanager
def _architect_endpoint(
    architect_url: str,
    model_id: Optional[str],
    *,
    llama_exe: str,
    hf_cache_dir: "str | Path",
    llama_router_url: str,
    ctx_size: int,
    cache_type_k: str,
    cache_type_v: str,
    parallel: int,
) -> Iterator[tuple[str, Optional[dict[str, Any]]]]:
    """Yield a live Architect base URL, launching a dedicated server if needed."""

    same_as_router = architect_url.rstrip("/") == llama_router_url.rstrip("/")
    if model_id and (same_as_router or not _architect_serves_model(architect_url)):
        # Never reuse the multi-model router directly: it needs a ``model`` field
        # we do not send, and it lists cached-but-unloaded models as available.
        unload_router_models(llama_router_url)
        record = resolve_models([model_id], hf_cache_dir)[0]
        if record.get("gguf_path") is None:
            raise RuntimeError(f"could not resolve GGUF for model {model_id!r}")
        with LlamaServer(
            llama_exe,
            record["gguf_path"],
            ctx_size=ctx_size,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            parallel=parallel,
        ) as server:
            yield server.base_url, record
    else:
        yield architect_url, None


# ---------------------------------------------------------------------------
# Comparison / reporting
# ---------------------------------------------------------------------------


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _compare(
    projects: list[dict[str, Any]],
    baseline: str,
    candidate: str,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    lift_pairs = [
        (project["style"], float(project["success"][candidate]) - float(project["success"][baseline]))
        for project in projects
    ]
    savings_pairs = []
    for project in projects:
        base_effort = project["effort"][baseline]
        if base_effort:
            savings = 100.0 * (base_effort - project["effort"][candidate]) / base_effort
        else:
            savings = 0.0
        savings_pairs.append((project["style"], savings))
    lift_ci = paired_family_bootstrap_ci(lift_pairs, n_boot=n_boot, seed=seed)
    savings_ci = paired_family_bootstrap_ci(savings_pairs, n_boot=n_boot, seed=seed + 1)
    success_lift_pp = round(100.0 * _mean(d for _, d in lift_pairs), 2)
    rework_savings_pct = round(_mean(d for _, d in savings_pairs), 2)
    lift_supported = success_lift_pp >= 5.0 and lift_ci["ci_low"] > 0
    savings_supported = rework_savings_pct >= 15.0 and savings_ci["ci_low"] > 0
    keep_separate = bool(lift_supported or savings_supported)
    if keep_separate:
        reasons = []
        if lift_supported:
            reasons.append(f">=5pp success lift with CI>0 (+{success_lift_pp}pp)")
        if savings_supported:
            reasons.append(f">=15% rework savings with CI>0 ({rework_savings_pct}%)")
        reason = "; ".join(reasons)
    else:
        reason = "neither >=5pp lift nor >=15% savings is supported by a positive CI"
    return {
        "baseline": baseline,
        "candidate": candidate,
        "success_lift_pp": success_lift_pp,
        "lift_ci": lift_ci,
        "rework_savings_pct": rework_savings_pct,
        "savings_ci": savings_ci,
        "keep_separate": keep_separate,
        "reason": reason,
    }


def _routing_report(projects: list[dict[str, Any]]) -> dict[str, Any]:
    auto_success = [p["routing"]["auto_router"] for p in projects]
    oracle_success = [p["routing"]["oracle_routed"] for p in projects]
    auto_failures = [p for p in projects if not p["routing"]["auto_router"]]
    routing_errors = [p for p in auto_failures if p["routing"]["failure_attribution"] == "routing_error"]
    execution_errors = [p for p in auto_failures if p["routing"]["failure_attribution"] == "execution_error"]
    return {
        "auto_router": {
            "success_rate": round(100.0 * _mean(float(x) for x in auto_success), 2),
            "failures": len(auto_failures),
        },
        "oracle_routed": {
            "success_rate": round(100.0 * _mean(float(x) for x in oracle_success), 2),
            "failures": sum(1 for x in oracle_success if not x),
        },
        "attribution": {
            "routing_errors": len(routing_errors),
            "execution_errors": len(execution_errors),
            "routing_error_rate": round(
                100.0 * len(routing_errors) / len(auto_failures), 2
            )
            if auto_failures
            else 0.0,
            "execution_error_rate": round(
                100.0 * len(execution_errors) / len(auto_failures), 2
            )
            if auto_failures
            else 0.0,
        },
        "oracle_success_lift_pp": round(
            100.0 * (_mean(float(x) for x in oracle_success) - _mean(float(x) for x in auto_success)),
            2,
        ),
    }


def run_ablation(
    *,
    styles: Iterable[str] = STYLES,
    projects_per_style: int = 30,
    seed: int = 7,
    mock_mode: bool = True,
    ncm_url: str = DEFAULT_NCM_URL,
    architect_url: str = "http://127.0.0.1:9931",
    llama_exe: str = DEFAULT_LLAMA_EXE,
    hf_cache_dir: "str | Path" = DEFAULT_HF_CACHE,
    llama_router_url: str = DEFAULT_LLAMA_ROUTER_URL,
    model_id: Optional[str] = None,
    ctx_size: int = 8192,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    parallel: int = 1,
) -> dict[str, Any]:
    styles = list(styles)
    projects_per_style = int(projects_per_style)
    gpu_peak_mib = 0
    gpu_total_mib = 0

    if mock_mode:
        projects = _build_projects(styles, projects_per_style, seed)
    else:
        tasks = _tasks_for(styles, projects_per_style)
        projects = []
        with _architect_endpoint(
            architect_url,
            model_id,
            llama_exe=llama_exe,
            hf_cache_dir=hf_cache_dir,
            llama_router_url=llama_router_url,
            ctx_size=ctx_size,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            parallel=parallel,
        ) as (arch_base, _record):
            for task in tasks:
                print(
                    f"[p2-ablation] {task['style']}#{task['index']} {task['task_id']}",
                    flush=True,
                )
                project = _execute_live_project(
                    task,
                    architect_url=arch_base,
                    ncm_url=ncm_url,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                    seed=seed,
                )
                gpu_peak_mib = max(gpu_peak_mib, int(project.get("gpu_used_mib", 0)))
                gpu_total_mib = int(project.get("gpu_total_mib", 0)) or gpu_total_mib
                projects.append(project)

    per_config = {}
    for config in CONFIGS:
        successes = [p["success"][config] for p in projects]
        per_config[config] = {
            "success_rate": round(100.0 * _mean(float(x) for x in successes), 2),
            "reviewer_effort_total": round(sum(p["effort"][config] for p in projects), 2),
            "projects": len(projects),
        }
    three_vs_arch = _compare(projects, "architect_only", "three_group", seed=seed)
    four_vs_three = _compare(projects, "three_group", "four_group", seed=seed)
    routing = _routing_report(projects)
    recommendation = {
        "preparation_group_necessary": three_vs_arch["keep_separate"],
        "five_group_necessary": four_vs_three["keep_separate"],
        "routing_error_dominant": routing["attribution"]["routing_error_rate"]
        > routing["attribution"]["execution_error_rate"],
        "summary": (
            "Keep independent preparation when supported by the paired CI; otherwise combine "
            "delivery queues while preserving independent QC and audit."
        ),
    }
    report = {
        "styles": styles,
        "configs": list(CONFIGS),
        "projects_per_style": projects_per_style,
        "seed": seed,
        "mock_mode": mock_mode,
        "endpoints": {"ncm_url": ncm_url, "architect_url": architect_url},
        "per_config": per_config,
        "comparisons": {
            "three_group_vs_architect_only": three_vs_arch,
            "four_group_vs_three_group": four_vs_three,
        },
        "routing": routing,
        "recommendation": recommendation,
    }
    if not mock_mode:
        report["gpu_peak_mib"] = int(gpu_peak_mib)
        report["gpu_total_mib"] = int(gpu_total_mib)
        report["gpu_occupancy_pct"] = (
            round(gpu_peak_mib / gpu_total_mib * 100.0, 2) if gpu_total_mib else 0.0
        )
        report["architect_model"] = model_id
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P2 specialist-group / routing ablation harness")
    parser.add_argument("--styles", nargs="+", default=list(STYLES), choices=list(STYLES))
    parser.add_argument("--projects-per-style", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ncm-url", default=DEFAULT_NCM_URL)
    parser.add_argument("--architect-url", default="http://127.0.0.1:9931")
    parser.add_argument("--llama-exe", default=DEFAULT_LLAMA_EXE)
    parser.add_argument("--hf-cache-dir", default=str(DEFAULT_HF_CACHE))
    parser.add_argument("--llama-router-url", default=DEFAULT_LLAMA_ROUTER_URL)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--cache-type-k", default="q8_0")
    parser.add_argument("--cache-type-v", default="q8_0")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--out", default=None)
    parser.add_argument("--mock-mode", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    projects_per_style = args.projects_per_style
    if projects_per_style is None:
        projects_per_style = 30
    report = run_ablation(
        styles=args.styles,
        projects_per_style=projects_per_style,
        seed=args.seed,
        mock_mode=args.mock_mode,
        ncm_url=args.ncm_url,
        architect_url=args.architect_url,
        llama_exe=args.llama_exe,
        hf_cache_dir=args.hf_cache_dir,
        llama_router_url=args.llama_router_url,
        model_id=args.model_id,
        ctx_size=args.ctx_size,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        cache_type_k=args.cache_type_k,
        cache_type_v=args.cache_type_v,
        parallel=args.parallel,
    )
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded + "\n", encoding="utf-8", newline="\n")
    else:
        print(encoded)
    summary = {
        "three_group_keep_separate": report["comparisons"]["three_group_vs_architect_only"]["keep_separate"],
        "four_group_keep_separate": report["comparisons"]["four_group_vs_three_group"]["keep_separate"],
        "routing_error_rate": report["routing"]["attribution"]["routing_error_rate"],
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())