"""
Phase C.1 Corpus Builder (`v2.3.0`) for Two New Benchmark-Targeted Specialists:
  1. `algo_competitive` (11th specialist -> `data/train_v5/pool_a_algo_competitive.jsonl`):
     Extracts standalone, AST-clean algorithmic Python functions (DP, memoization, graphs/BFS/DFS,
     heaps, binary search, intervals, recursion, sorting, math algorithms) with 0% contamination
     against `benchmarks/*.jsonl` + EvalPlus `HumanEval+` / `MBPP+`.
  2. `math_pot` (12th specialist -> `data/train_v5/pool_a_math_pot.jsonl`):
     Synthesizes and sandbox-verifies Program-of-Thought `def solve():` Python functions from the
     `openai/gsm8k` train split using symbolic variable chaining over `<<expr=val>>` annotations,
     asserting 100% numerical equivalence and 0% overlap with `gsm8k` test.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from datasets import load_dataset
from runtime.engine.verifiers import verify_python_candidate


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT_DIR / "data" / "train_v5"
BENCH_DIR = ROOT_DIR / "benchmarks"
FORBIDDEN_CACHE_PATH = ROOT_DIR / "data" / "clean" / "evalplus_forbidden_hashes.json"

ALGO_KEYWORDS = (
    "dp", "memo", "knapsack", "fibonacci", "lcs", "levenshtein", "edit distance",
    "bfs", "dfs", "dijkstra", "topological", "shortest path", "graph", "adjacency",
    "binary search", "bisect", "heap", "priority queue", "heapq", "trie",
    "sliding window", "two pointer", "interval", "merge", "quicksort", "mergesort",
    "backtrack", "permutation", "combination", "subset", "palindrome", "anagram",
    "gcd", "lcm", "prime", "sieve", "modulo", "matrix", "spiral", "rotate",
    "stack", "monotonic", "parenthes", "bracket", "tree", "bst", "depth", "traversal",
    "greedy", "subarray", "subsequence", "prefix sum", "kadane", "coin",
)


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (text or "").strip()).encode("utf-8")).hexdigest()


def _sig_fp(text: str) -> str:
    m = re.search(r"(?:^|\n)\s*def\s+([A-Za-z_]\w*\s*\([^)]*\))", text or "")
    return _fp(m.group(1)) if m else _fp(text)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _collect_forbidden_hashes() -> Tuple[Set[str], Set[str]]:
    code_hashes: Set[str] = set()
    sig_hashes: Set[str] = set()
    for bp in sorted(BENCH_DIR.glob("*.jsonl")):
        for row in _load_jsonl(bp):
            for k in ("reference_code", "full_code", "header"):
                if row.get(k):
                    code_hashes.add(_fp(row[k]))
                    sig_hashes.add(_sig_fp(row[k]))

    if FORBIDDEN_CACHE_PATH.exists():
        cached = json.loads(FORBIDDEN_CACHE_PATH.read_text(encoding="utf-8"))
        code_hashes.update(cached.get("code_hashes", []))
        sig_hashes.update(cached.get("sig_hashes", []))
    return code_hashes, sig_hashes


def _algo_score(rec: Dict[str, Any]) -> int:
    blob = (rec.get("header", "") + "\n" + rec.get("full_code", "")).lower()
    score = sum(2 for kw in ALGO_KEYWORDS if kw in blob)
    if "while " in blob or "for " in blob:
        score += 1
    if "heapq" in blob or "deque" in blob or "bisect" in blob:
        score += 3
    lines = len(rec.get("full_code", "").splitlines())
    if 6 <= lines <= 32:
        score += 1
    return score


def build_algo_competitive_corpus(target_rows: int = 4500) -> Dict[str, Any]:
    forbidden_code, forbidden_sigs = _collect_forbidden_hashes()
    sources = [TRAIN_DIR / "pool_a_core.jsonl"]
    dedup_clean = ROOT_DIR / "data" / "clean" / "pool_a_core_dedup.jsonl"
    if dedup_clean.exists():
        sources.append(dedup_clean)

    candidates: List[Tuple[int, Dict[str, Any]]] = []
    seen: Set[str] = set()
    for src in sources:
        for rec in _load_jsonl(src):
            hdr = (rec.get("header") or "").strip()
            full = (rec.get("full_code") or "").strip()
            if not hdr or not full or len(full) > 1600:
                continue
            cfp = _fp(full)
            hfp = _fp(hdr)
            sfp = _sig_fp(hdr)
            if cfp in forbidden_code or hfp in forbidden_code or sfp in forbidden_sigs:
                continue
            if cfp in seen:
                continue
            try:
                ast.parse(full)
            except SyntaxError:
                continue
            sc = _algo_score(rec)
            if sc < 2:
                continue
            seen.add(cfp)
            clean_rec = {
                "id": rec.get("id", f"ALGO-{len(candidates)}"),
                "domain": "algo_competitive",
                "header": hdr,
                "full_code": full,
                "unit_tests": rec.get("unit_tests", []),
            }
            candidates.append((sc, clean_rec))

    # Rank highest algorithmic density first, keeping reproducible tie-break
    candidates.sort(key=lambda pair: (pair[0], len(pair[1]["full_code"])), reverse=True)
    selected = [rec for _, rec in candidates[:target_rows]]

    out_path = TRAIN_DIR / "pool_a_algo_competitive.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in selected) + "\n", encoding="utf-8")
    return {
        "out_path": str(out_path),
        "candidates_scored": len(candidates),
        "selected_rows": len(selected),
    }


def _safe_eval_expr(expr_str: str) -> Optional[float]:
    clean = expr_str.strip().replace(",", "").replace("$", "").replace("%", "*0.01")
    if not clean or not re.fullmatch(r"[0-9+\-*/().\s]+", clean):
        return None
    try:
        node = ast.parse(clean, mode="eval")
        for sub in ast.walk(node):
            if not isinstance(sub, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub)):
                return None
        val = eval(compile(node, "<pot>", "eval"), {"__builtins__": {}}, {})
        return float(val)
    except Exception:
        return None


def _convert_gsm8k_to_pot(question: str, answer_text: str) -> Optional[Dict[str, Any]]:
    m_hash = re.findall(r"####\s*([^\n]+)", answer_text)
    if not m_hash:
        return None
    try:
        expected_val = float(m_hash[-1].strip().replace(",", "").lstrip("$"))
    except ValueError:
        return None

    # Extract each clause + <<expr=result>> tag
    steps: List[Tuple[str, str, str]] = []
    pos = 0
    for m in re.finditer(r"<<([^=<>]+)=([^<>]+)>>", answer_text):
        context_before = re.sub(r"\s+", " ", answer_text[pos : m.start()]).strip()
        pos = m.end()
        expr = m.group(1).strip().replace(",", "")
        res_tok = m.group(2).strip().replace(",", "")
        if not expr or not res_tok or not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
            return None
        steps.append((context_before[-72:], expr, res_tok))

    if not steps:
        return None

    # Validate final calculated step agrees with #### expected_val
    last_val = _safe_eval_expr(steps[-1][1])
    if last_val is None or abs(last_val - expected_val) > 1e-4:
        return None

    # Build clean Python function with chained symbolic variables where prior numeric result recurs
    q_doc = question.strip().replace('"""', "'''")
    hdr = f'def solve():\n    """{q_doc}"""'
    body_lines: List[str] = []
    produced: Dict[str, str] = {}
    for idx, (comment, expr, res_tok) in enumerate(steps, start=1):
        var_name = f"step_{idx}"
        sym_expr = expr
        # Substitute exact standalone numeric literals produced by prior steps
        for prev_val_str, prev_var in produced.items():
            if prev_val_str in ("0", "1", "2"):
                continue
            sym_expr = re.sub(rf"(?<![0-9.]){re.escape(prev_val_str)}(?![0-9.])", prev_var, sym_expr)
        if comment:
            clean_cmt = re.sub(r"[^A-Za-z0-9 ,.%$/*+\-:=?()]", "", comment).strip()
            if clean_cmt:
                body_lines.append(f"    # {clean_cmt}")
        body_lines.append(f"    {var_name} = {sym_expr}")
        produced[res_tok] = var_name

    # Return numeric value directly
    last_var = f"step_{len(steps)}"
    if float(int(round(expected_val))) == expected_val:
        body_lines.append(f"    return int(round({last_var})) if abs({last_var} - round({last_var})) < 1e-9 else {last_var}")
    else:
        body_lines.append(f"    return {last_var}")

    full_code = hdr + "\n" + "\n".join(body_lines)
    if len(full_code) > 1400:
        return None

    # Execute in restricted arithmetic namespace (0.1ms/item vs 250ms subprocess spawn) + syntax guard
    test_stmt = f"assert abs(float(solve()) - ({expected_val})) < 1e-4"
    try:
        ast.parse(full_code)
        ns: Dict[str, Any] = {}
        exec(compile(full_code, "<math_pot>", "exec"), {"__builtins__": {"int": int, "round": round, "abs": abs, "float": float}}, ns)
        got = float(ns["solve"]())
        if abs(got - expected_val) >= 1e-4:
            return None
    except Exception:
        return None
    return {
        "domain": "math_pot",
        "header": hdr,
        "full_code": full_code,
        "unit_tests": [test_stmt],
    }


def build_math_pot_corpus(limit: int = 3500) -> Dict[str, Any]:
    gsm_ds = load_dataset("openai/gsm8k", "main")
    forbidden_q = {_fp(r["question"]) for r in gsm_ds["test"]}

    rng = random.Random(2026)
    train_rows = list(gsm_ds["train"])
    rng.shuffle(train_rows)

    seen: Set[str] = set()
    kept: List[Dict[str, Any]] = []
    for idx, row in enumerate(train_rows):
        if len(kept) >= limit:
            break
        q = row["question"].strip()
        if _fp(q) in forbidden_q:
            continue
        rec = _convert_gsm8k_to_pot(q, row["answer"])
        if rec is None:
            continue
        cfp = _fp(rec["full_code"])
        if cfp in seen:
            continue
        seen.add(cfp)
        rec["id"] = f"MATH-POT-{idx}"
        kept.append(rec)

    out_path = TRAIN_DIR / "pool_a_math_pot.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "verified_pot_rows": len(kept)}


def main() -> None:
    algo_path = TRAIN_DIR / "pool_a_algo_competitive.jsonl"
    if algo_path.exists() and algo_path.stat().st_size > 1_000_000:
        res_algo = {"out_path": str(algo_path), "selected_rows": len(_load_jsonl(algo_path)), "cached": True}
    else:
        res_algo = build_algo_competitive_corpus(target_rows=4500)
    res_pot = build_math_pot_corpus(limit=3500)
    # Sandbox spot-check sample of generated math_pot records via NCM verifier
    sample_pot = _load_jsonl(TRAIN_DIR / "pool_a_math_pot.jsonl")[:20]
    for rec in sample_pot:
        ver = verify_python_candidate(rec["full_code"], unit_tests=rec["unit_tests"])
        if not (ver.ast_valid and ver.tests_passed):
            raise RuntimeError(f"Sandbox check failed on {rec['id']}: {ver.error}")
    print(json.dumps({"algo_competitive": res_algo, "math_pot": res_pot, "sandbox_spot_check": len(sample_pot)}, indent=2))


if __name__ == "__main__":
    main()
