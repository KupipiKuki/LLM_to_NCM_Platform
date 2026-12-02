"""
Phase 3 Corpus Builder (`v2.4.0`) for Controlled 1-by-1 Candidate Specialists:
  1. `edge_test_synthesizer` (#13): Executes clean train functions on boundary/normal inputs in an isolated
     worker to synthesize `(header + "\n    # Edge-case assertions:" -> assert ...)` supervision pairs.
  2. `string_regex_parser` (#14): Regex, string manipulation, palindrome, and delimiter/token parsing kernels.
  3. `number_combinatorics` (#15): Primes/sieves, GCD/LCM, modular arithmetic, combinatorics, and geometry.
  4. `stem_mcq_cot` (#16): AI2 ARC-Easy/Challenge train MCQs with `Reasoning:` -> concise elimination + `Answer: <A-D>`.
All outputs enforce 0% leakage against `benchmarks/*.jsonl` + `evalplus_forbidden_hashes.json` and <= 512 tokens.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset
from tokenizers import Tokenizer

from data_pipeline.slicers_py_gd import REPO_COUPLED_TOKENS, count_unbound_symbols_in_code
from runtime.engine.verifiers import check_python_ast_safety


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT_DIR / "data" / "train_v5"
CLEAN_DIR = ROOT_DIR / "data" / "clean"
BENCH_DIR = ROOT_DIR / "benchmarks"
FORBIDDEN_CACHE_PATH = CLEAN_DIR / "evalplus_forbidden_hashes.json"
TOKENIZER_PATH = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "base" / "tokenizer.json"

STRING_REGEX_RE = re.compile(
    r"\bre\.|regex|substring|palindrome|vowel|consonant|camel|snake|trim|strip|split|token|parse|csv|json|anagram|bracket|parenthes|char|uppercase|lowercase"
)
NUM_COMB_RE = re.compile(
    r"prime|sieve|divisor|factor|gcd|lcm|factorial|fibonacci|catalan|modulo|modular|comb|permut|polygon|cone|cylinder|sphere|triangle|fraction|harmonic|binomial|digit_sum"
)


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (text or "").strip()).encode("utf-8")).hexdigest()


def _sig_fp(text: str) -> str:
    m = re.search(r"(?:^|\n)\s*def\s+([A-Za-z_]\w*\s*\([^)]*\))", text or "")
    return _fp(m.group(1)) if m else _fp(text)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _collect_forbidden() -> Tuple[Set[str], Set[str]]:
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


def _base_clean_python_pool(forbidden_code: Set[str], forbidden_sigs: Set[str]) -> List[Dict[str, Any]]:
    sources = [TRAIN_DIR / "pool_a_core.jsonl", CLEAN_DIR / "pool_a_core_dedup.jsonl"]
    seen: Set[str] = set()
    pool: List[Dict[str, Any]] = []
    for src in sources:
        if not src.exists():
            continue
        for rec in _load_jsonl(src):
            hdr = rec.get("header", "")
            full = rec.get("full_code", "")
            if not full.startswith(hdr) or not hdr.strip():
                continue
            body = full[len(hdr) :].lower()
            if any(bad in body for bad in REPO_COUPLED_TOKENS):
                continue
            if not any(m in hdr for m in ('"""', "'''")) or '..."""' in hdr or "...'''" in hdr:
                continue
            if count_unbound_symbols_in_code(full) > 0:
                continue
            if not check_python_ast_safety(full)[0]:
                continue
            if _fp(full) in forbidden_code or _fp(hdr) in forbidden_code or _sig_fp(full) in forbidden_sigs:
                continue
            fp = _fp(full)
            if fp in seen:
                continue
            seen.add(fp)
            pool.append(rec)
    return pool


def build_edge_test_synthesizer(
    pool: List[Dict[str, Any]],
    tok: Tokenizer,
    target_rows: int = 1800,
) -> Dict[str, Any]:
    # Filter simple 1-arg or 2-arg pure top-level Python functions for safe edge probing
    candidates: List[Tuple[str, str, str, int]] = []
    for rec in pool:
        full = rec["full_code"]
        hdr = rec["header"]
        try:
            tree = ast.parse(full)
        except SyntaxError:
            continue
        fdefs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(fdefs) != 1:
            continue
        fn = fdefs[0]
        if fn.args.vararg or fn.args.kwarg or not (1 <= len(fn.args.args) <= 2):
            continue
        if any(isinstance(n, ast.While) for n in ast.walk(fn)):
            continue
        candidates.append((rec.get("id", f"ETS-{len(candidates)}"), hdr, full, len(fn.args.args)))
        if len(candidates) >= target_rows * 2:
            break

    probe_worker = (
        "import contextlib, io, json, math, re, collections, itertools, sys\n"
        "items = json.loads(sys.stdin.read())\n"
        "PROBE_1 = [0, 1, -1, 5, '', 'aba', 'abc', [], [0], [1, -1, 2], [3, 1, 2]]\n"
        "PROBE_2 = [(0, 1), (3, 5), ('abc', 'a'), ([1, 2, 3], 2), ([], 0)]\n"
        "out = []\n"
        "for item in items:\n"
        "    ns = {'math': math, 're': re, 'collections': collections, 'itertools': itertools}\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
        "            exec(item['full'], ns)\n"
        "        fn = next((v for k, v in ns.items() if callable(v) and not k.startswith('_')), None)\n"
        "        if fn is None:\n"
        "            out.append(None)\n"
        "            continue\n"
        "        asserts = []\n"
        "        probes = PROBE_1 if item['nargs'] == 1 else PROBE_2\n"
        "        for p in probes:\n"
        "            try:\n"
        "                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
        "                    res = fn(p) if item['nargs'] == 1 else fn(p[0], p[1])\n"
        "                if isinstance(res, (bool, int, float, str, list, tuple, dict, set)) or res is None:\n"
        "                    r_str = repr(res)\n"
        "                    if len(r_str) <= 60:\n"
        "                        arg_str = repr(p) if item['nargs'] == 1 else f'{p[0]!r}, {p[1]!r}'\n"
        "                        line = f'    assert {fn.__name__}({arg_str}) == {r_str}'\n"
        "                        if line not in asserts:\n"
        "                            asserts.append(line)\n"
        "                if len(asserts) >= 4:\n"
        "                    break\n"
        "            except Exception:\n"
        "                continue\n"
        "        out.append(asserts if len(asserts) >= 2 else None)\n"
        "    except Exception:\n"
        "        out.append(None)\n"
        "sys.stdout.write(json.dumps(out))\n"
    )

    rows: List[Dict[str, Any]] = []
    batch_sz = 100
    for i in range(0, len(candidates), batch_sz):
        if len(rows) >= target_rows:
            break
        chunk = candidates[i : i + batch_sz]
        payload = [{"full": full, "nargs": nargs} for _, _, full, nargs in chunk]
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", probe_worker],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=5.0,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                continue
            parsed = json.loads(proc.stdout.strip())
        except Exception:
            continue

        for (cid, hdr, _, _), asserts in zip(chunk, parsed):
            if not asserts:
                continue
            new_hdr = hdr.rstrip() + "\n    # Edge-case assertions:"
            full_code = new_hdr + "\n" + "\n".join(asserts)
            if len(tok.encode(full_code).ids) + 1 <= 512:
                rows.append(
                    {
                        "id": f"ETS-{cid}",
                        "domain": "edge_test_synthesizer",
                        "header": new_hdr,
                        "full_code": full_code,
                        "unit_tests": [],
                    }
                )
            if len(rows) >= target_rows:
                break

    out_path = TRAIN_DIR / "pool_a_edge_test_synthesizer.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "rows": len(rows)}


def _build_filtered_subset(
    pool: List[Dict[str, Any]],
    tok: Tokenizer,
    domain: str,
    pattern: re.Pattern,
    out_name: str,
    target_rows: int,
) -> Dict[str, Any]:
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for rec in pool:
        blob = (rec["header"] + "\n" + rec["full_code"]).lower()
        hits = len(pattern.findall(blob))
        if hits == 0:
            continue
        if len(tok.encode(rec["full_code"]).ids) + 1 > 512:
            continue
        scored.append((hits, rec))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected = [
        {
            "id": r.get("id", f"{domain}-{idx}"),
            "domain": domain,
            "header": r["header"],
            "full_code": r["full_code"],
            "unit_tests": r.get("unit_tests", []),
        }
        for idx, (_, r) in enumerate(scored[:target_rows])
    ]
    out_path = TRAIN_DIR / out_name
    out_path.write_text("\n".join(json.dumps(r) for r in selected) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "rows": len(selected)}


def build_stem_mcq_cot(tok: Tokenizer, forbidden_code: Set[str], target_rows: int = 2500) -> Dict[str, Any]:
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy")
    arc_c = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    local_forbidden = set(forbidden_code)
    for ds in (arc_e, arc_c):
        for split in ("test", "validation"):
            for row in ds[split]:
                local_forbidden.add(_fp(row["question"]))

    arc_pool = list(arc_e["train"]) + list(arc_c["train"])
    random.Random(2027).shuffle(arc_pool)
    label_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for idx, row in enumerate(arc_pool):
        if len(rows) >= target_rows:
            break
        choices = row["choices"]
        labels = [label_map.get(str(lbl), str(lbl)) for lbl in choices["label"]]
        texts = choices["text"]
        if len(labels) < 2 or not all(l in ("A", "B", "C", "D") for l in labels):
            continue
        ans_key = label_map.get(str(row["answerKey"]), str(row["answerKey"])).strip()
        if ans_key not in labels:
            continue
        q = row["question"].strip()
        if _fp(q) in local_forbidden:
            continue
        ans_text = texts[labels.index(ans_key)].strip()
        opt_lines = "\n".join(f"{l}. {t.strip()}" for l, t in zip(labels, texts))
        hdr = f"Question: {q}\n{opt_lines}\nReasoning:"
        full_code = f"{hdr}\nSelect option {ans_key} ({ans_text}) as the best scientific match.\nAnswer: {ans_key}"
        fp = _fp(full_code)
        if fp in seen or _fp(hdr) in local_forbidden or len(tok.encode(full_code).ids) + 1 > 512:
            continue
        seen.add(fp)
        rows.append(
            {
                "id": f"STEM-MCQ-{idx}",
                "domain": "stem_mcq_cot",
                "header": hdr,
                "full_code": full_code,
                "unit_tests": [f"expected:{ans_key}"],
            }
        )

    out_path = TRAIN_DIR / "pool_a_stem_mcq_cot.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "rows": len(rows)}


def main() -> None:
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    forbidden_code, forbidden_sigs = _collect_forbidden()
    pool = _base_clean_python_pool(forbidden_code, forbidden_sigs)
    summary = {
        "edge_test_synthesizer": build_edge_test_synthesizer(pool, tok, target_rows=1800),
        "string_regex_parser": _build_filtered_subset(
            pool, tok, "string_regex_parser", STRING_REGEX_RE, "pool_a_string_regex_parser.jsonl", 2800
        ),
        "number_combinatorics": _build_filtered_subset(
            pool, tok, "number_combinatorics", NUM_COMB_RE, "pool_a_number_combinatorics.jsonl", 2400
        ),
        "stem_mcq_cot": build_stem_mcq_cot(tok, forbidden_code, target_rows=2500),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
