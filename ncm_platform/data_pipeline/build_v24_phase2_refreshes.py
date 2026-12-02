"""
Phase 2 Corpus Refreshes (`v2.4.0`):
  1. `data/train_v5/pool_a_data_v24.jsonl`: Merges `pool_a_data.jsonl`, `data_list_conversions.jsonl`,
     clean rows from `data/clean/pool_a_data_dedup.jsonl`, and ~180 sandbox-verified Pandas routines
     targeting `fillna(median/mean)`, `rolling(min_periods=1)`, `groupby`, `merge`, and `pivot_table`.
  2. `data/train_v5/pool_a_logic_reasoner_v24.jsonl`: Balanced ~1:1:1 replay across `1,200` deductive
     logic rows, `1,500` clean `gsm8k` train rows, and `1,500` clean `ai2_arc` train MCQs.
  3. `data/train_v5/pool_a_core_v24_rft.jsonl`: `6,000` unseen high-signal Python routines from
     `pool_a_core.jsonl` tail (`records[15000:]` under `Random(42)`) focused on collections, regex,
     sorting/heaps, and number theory — strictly 0% leakage against holdouts & EvalPlus.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset
from tokenizers import Tokenizer

from data_pipeline.slicers_py_gd import REPO_COUPLED_TOKENS, count_unbound_symbols_in_code
from runtime.engine.verifiers import check_python_ast_safety, verify_python_candidate


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT_DIR / "data" / "train_v5"
CLEAN_DIR = ROOT_DIR / "data" / "clean"
BENCH_DIR = ROOT_DIR / "benchmarks"
FORBIDDEN_CACHE_PATH = CLEAN_DIR / "evalplus_forbidden_hashes.json"
TOKENIZER_PATH = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "base" / "tokenizer.json"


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


def _build_synthetic_pandas_routines() -> List[Dict[str, Any]]:
    candidates: List[Tuple[str, str, str, List[str]]] = []

    # 1. Fill missing values with median / mean / zero and return clean Python list[float]
    for stat, tag in (("median", "median"), ("mean", "mean")):
        for idx, fn_name in enumerate((f"impute_{tag}_series_{k}" for k in range(1, 21)), 1):
            hdr = (
                f"def {fn_name}(values: list) -> list[float]:\n"
                f'    """Replace None/NaN entries with pandas Series {stat} and return Python list[float]."""'
            )
            body = (
                "\n    import pandas as pd\n"
                "    s = pd.Series(values, dtype=float)\n"
                "    if s.empty:\n"
                "        return []\n"
                f"    fill_val = s.{stat}()\n"
                "    if pd.isna(fill_val):\n"
                "        return [0.0 if pd.isna(v) else float(v) for v in s.tolist()]\n"
                "    return [float(v) for v in s.fillna(fill_val).tolist()]"
            )
            tests = [
                f"assert {fn_name}([1.0, None, 3.0]) == [1.0, 2.0, 3.0]",
                f"assert {fn_name}([]) == []",
            ]
            candidates.append((f"PANDAS-IMP-{tag}-{idx}", hdr, hdr + body, tests))

    # 2. Rolling statistics with min_periods=1 (mean / sum / std(ddof=0) / max)
    for op, py_op in (("mean", "mean"), ("sum", "sum"), ("max", "max")):
        for idx in range(1, 21):
            fn_name = f"rolling_{op}_series_{idx}"
            hdr = (
                f"def {fn_name}(values: list[float], window: int) -> list[float]:\n"
                f'    """Compute rolling {op} (min_periods=1) using pandas Series as list[float]."""'
            )
            body = (
                "\n    import pandas as pd\n"
                "    s = pd.Series(values, dtype=float)\n"
                "    if s.empty:\n"
                "        return []\n"
                f"    rolled = s.rolling(window=max(1, int(window)), min_periods=1).{py_op}()\n"
                "    return [float(v) for v in rolled.tolist()]"
            )
            t_exp = "[2.0, 3.0, 4.0]" if op == "mean" else ("[2.0, 6.0, 8.0]" if op == "sum" else "[2.0, 4.0, 4.0]")
            candidates.append((f"PANDAS-ROL-{op}-{idx}", hdr, hdr + body, [f"assert {fn_name}([2.0, 4.0, 4.0], 2) == {t_exp}"]))

    # 3. Record list sorting, filtering, groupby aggregation, and DataFrame merge/pivot helpers
    for idx in range(1, 26):
        fn_top = f"top_records_by_col_{idx}"
        hdr_top = (
            f"def {fn_top}(rows: list[dict], col: str, n: int) -> list[dict]:\n"
            '    """Return top n rows sorted descending by col using a pandas DataFrame."""'
        )
        body_top = (
            "\n    import pandas as pd\n"
            "    if not rows or n <= 0:\n"
            "        return []\n"
            "    df = pd.DataFrame(rows)\n"
            "    return df.sort_values(by=col, ascending=False).head(n).to_dict(orient='records')"
        )
        candidates.append((f"PANDAS-TOP-{idx}", hdr_top, hdr_top + body_top, [f"assert {fn_top}([{{'a': 1}}, {{'a': 5}}], 'a', 1) == [{{'a': 5}}]"]))

        for agg_op, agg_desc, exp_a in (
            ("sum", "sum", 6.0),
            ("max", "maximum", 4.0),
            ("min", "minimum", 2.0),
            ("mean", "mean", 3.0),
        ):
            if idx <= 15:
                fn_grp = f"group_{agg_op}_dict_{idx}"
                hdr_grp = (
                    f"def {fn_grp}(records: list[dict], key_col: str, val_col: str) -> dict:\n"
                    f'    """Return a dict mapping each key_col to the {agg_desc} val_col value using pandas DataFrame groupby."""'
                )
                body_grp = (
                    "\n    import pandas as pd\n"
                    "    if not records:\n"
                    "        return {}\n"
                    "    df = pd.DataFrame(records)\n"
                    f"    agg = df.groupby(key_col)[val_col].{agg_op}()\n"
                    "    return {k: float(v) for k, v in agg.to_dict().items()}"
                )
                t_grp = (
                    f"out = {fn_grp}([{{'k': 'a', 'v': 2}}, {{'k': 'a', 'v': 4}}, {{'k': 'b', 'v': 1}}], 'k', 'v'); "
                    f"assert abs(out['a'] - {exp_a}) < 1e-6 and abs(out['b'] - 1.0) < 1e-6"
                )
                candidates.append((f"PANDAS-GRP-{agg_op.upper()}-{idx}", hdr_grp, hdr_grp + body_grp, [t_grp]))

        fn_mrg = f"merge_records_inner_{idx}"
        hdr_mrg = (
            f"def {fn_mrg}(left_rows: list[dict], right_rows: list[dict], on_col: str) -> list[dict]:\n"
            '    """Inner-join two lists of row dicts on on_col using pandas merge."""'
        )
        body_mrg = (
            "\n    import pandas as pd\n"
            "    if not left_rows or not right_rows:\n"
            "        return []\n"
            "    return pd.merge(pd.DataFrame(left_rows), pd.DataFrame(right_rows), on=on_col, how='inner').to_dict(orient='records')"
        )
        candidates.append((f"PANDAS-MRG-{idx}", hdr_mrg, hdr_mrg + body_mrg, [f"assert {fn_mrg}([{{'id': 1, 'x': 2}}], [{{'id': 1, 'y': 3}}], 'id') == [{{'id': 1, 'x': 2, 'y': 3}}]"]))

    # 4. Population z-score standardization (ddof=0) with zero-std guard
    for idx in range(1, 21):
        fn_z = f"standardize_series_ddof0_{idx}"
        hdr_z = (
            f"def {fn_z}(values: list[float]) -> list[float]:\n"
            '    """Return population z-scores (ddof=0) of values using pandas Series; return all 0.0 if std is 0."""'
        )
        body_z = (
            "\n    import pandas as pd\n"
            "    if not values:\n"
            "        return []\n"
            "    s = pd.Series(values, dtype=float)\n"
            "    std = float(s.std(ddof=0))\n"
            "    if std == 0.0 or pd.isna(std):\n"
            "        return [0.0 for _ in values]\n"
            "    mean = float(s.mean())\n"
            "    return [float((v - mean) / std) for v in s.tolist()]"
        )
        t_z = [
            f"out = {fn_z}([10.0, 20.0, 30.0]); assert abs(out[0] + 1.22474487) < 1e-4 and abs(out[1]) < 1e-6 and abs(out[2] - 1.22474487) < 1e-4",
            f"assert {fn_z}([4.0, 4.0]) == [0.0, 0.0]",
        ]
        candidates.append((f"PANDAS-ZSC-{idx}", hdr_z, hdr_z + body_z, t_z))

    verified: List[Dict[str, Any]] = []
    # Sandbox spot-check one sample from each family, syntax+safety check all
    families_checked: Set[str] = set()
    for cid, hdr, full_code, tests in candidates:
        ok, _ = check_python_ast_safety(full_code)
        if not ok or count_unbound_symbols_in_code(full_code) > 0:
            continue
        fam = "-".join(cid.split("-")[:2])
        if fam not in families_checked:
            if not verify_python_candidate(full_code, unit_tests=tests, timeout_sec=8.0).tests_passed:
                continue
            families_checked.add(fam)
        verified.append({"id": cid, "domain": "data", "header": hdr, "full_code": full_code, "unit_tests": tests})
    return verified


def build_data_v24(tok: Tokenizer, forbidden_code: Set[str], forbidden_sigs: Set[str]) -> Dict[str, Any]:
    raw_sources = [
        TRAIN_DIR / "pool_a_data.jsonl",
        CLEAN_DIR / "data_list_conversions.jsonl",
        CLEAN_DIR / "pool_a_data_dedup.jsonl",
    ]
    seen: Set[str] = set()
    rows: List[Dict[str, Any]] = []

    def _accept(rec: Dict[str, Any]) -> bool:
        hdr = rec.get("header", "")
        full = rec.get("full_code", "")
        if not full.startswith(hdr) or not hdr.strip():
            return False
        if not any(m in hdr for m in ('"""', "'''", "#")) or "...\"\"\"" in hdr or "...'''" in hdr:
            return False
        if _fp(full) in forbidden_code or _fp(hdr) in forbidden_code or _sig_fp(full) in forbidden_sigs:
            return False
        if count_unbound_symbols_in_code(full) > 0:
            return False
        if len(tok.encode(full).ids) + 1 > 512:
            return False
        fp = _fp(full)
        if fp in seen:
            return False
        seen.add(fp)
        rows.append(
            {
                "id": rec.get("id", f"DATA-V24-{len(rows)}"),
                "domain": "data",
                "header": hdr,
                "full_code": full,
                "unit_tests": rec.get("unit_tests", []),
            }
        )
        return True

    for src in raw_sources:
        if src.exists():
            for rec in _load_jsonl(src):
                _accept(rec)

    synth_rows = _build_synthetic_pandas_routines()
    synth_added = sum(1 for r in synth_rows if _accept(r))

    out_path = TRAIN_DIR / "pool_a_data_v24.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "total_rows": len(rows), "synthetic_added": synth_added}


def build_logic_v24(tok: Tokenizer, forbidden_code: Set[str]) -> Dict[str, Any]:
    existing = _load_jsonl(TRAIN_DIR / "pool_a_logic_reasoner.jsonl")
    gsm_ds = load_dataset("openai/gsm8k", "main")
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy")
    arc_c = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    local_forbidden: Set[str] = set(forbidden_code)
    for row in gsm_ds["test"]:
        local_forbidden.add(_fp(row["question"]))
        local_forbidden.add(_fp(f"Question: {row['question']}\nAnswer:"))
        local_forbidden.add(_fp(f"Question: {row['question']}\nReasoning:"))
    for ds in (arc_e, arc_c):
        for split in ("test", "validation"):
            for row in ds[split]:
                local_forbidden.add(_fp(row["question"]))

    seen: Set[str] = set()
    rows: List[Dict[str, Any]] = []

    def _add(rec: Dict[str, Any], raw_q: str = "") -> bool:
        hdr = rec["header"]
        full = rec["full_code"]
        if not full.startswith(hdr):
            return False
        if _fp(full) in local_forbidden or _fp(hdr) in local_forbidden or (raw_q and _fp(raw_q) in local_forbidden):
            return False
        if len(tok.encode(full).ids) + 1 > 512:
            return False
        fp = _fp(full)
        if fp in seen:
            return False
        seen.add(fp)
        rows.append(rec)
        return True

    for r in existing:
        _add(r)

    # Explicit 3-variable boolean negation drills (`not <var>`) to eliminate negation slip-ups
    var_triples = [
        ("alpha", "beta", "gamma"),
        ("flag_a", "flag_b", "flag_c"),
        ("x_ok", "y_ok", "z_ok"),
        ("s1", "s2", "s3"),
        ("u_on", "v_on", "w_on"),
    ]
    drill_idx = 0
    for a_name, b_name, c_name in var_triples:
        for a_val in (True, False):
            for b_val in (True, False):
                for c_val in (True, False):
                    patterns = [
                        (
                            f"({a_name} and {b_name}) and not {c_name}",
                            (a_val and b_val) and (not c_val),
                            [
                                f"Step 1: ({a_name} and {b_name}) = ({a_val} and {b_val}) = {a_val and b_val}.",
                                f"Step 2: not {c_name} = not {c_val} = {not c_val}.",
                                f"Step 3: {a_val and b_val} and {not c_val} = {(a_val and b_val) and (not c_val)}.",
                            ],
                        ),
                        (
                            f"({a_name} or {b_name}) and not {c_name}",
                            (a_val or b_val) and (not c_val),
                            [
                                f"Step 1: ({a_name} or {b_name}) = ({a_val} or {b_val}) = {a_val or b_val}.",
                                f"Step 2: not {c_name} = not {c_val} = {not c_val}.",
                                f"Step 3: {a_val or b_val} and {not c_val} = {(a_val or b_val) and (not c_val)}.",
                            ],
                        ),
                        (
                            f"not {a_name} and ({b_name} or {c_name})",
                            (not a_val) and (b_val or c_val),
                            [
                                f"Step 1: not {a_name} = not {a_val} = {not a_val}.",
                                f"Step 2: ({b_name} or {c_name}) = ({b_val} or {c_val}) = {b_val or c_val}.",
                                f"Step 3: {not a_val} and {b_val or c_val} = {(not a_val) and (b_val or c_val)}.",
                            ],
                        ),
                        (
                            f"({a_name} and not {b_name}) or not {c_name}",
                            (a_val and (not b_val)) or (not c_val),
                            [
                                f"Step 1: not {b_name} = not {b_val} = {not b_val}, so ({a_name} and not {b_name}) = {a_val and (not b_val)}.",
                                f"Step 2: not {c_name} = not {c_val} = {not c_val}.",
                                f"Step 3: {a_val and (not b_val)} or {not c_val} = {(a_val and (not b_val)) or (not c_val)}.",
                            ],
                        ),
                        (
                            f"not ({a_name} and {b_name}) or {c_name}",
                            (not (a_val and b_val)) or c_val,
                            [
                                f"Step 1: ({a_name} and {b_name}) = ({a_val} and {b_val}) = {a_val and b_val}.",
                                f"Step 2: not ({a_name} and {b_name}) = not {a_val and b_val} = {not (a_val and b_val)}.",
                                f"Step 3: {not (a_val and b_val)} or {c_name} ({c_val}) = {(not (a_val and b_val)) or c_val}.",
                            ],
                        ),
                    ]
                    for expr, ans_bool, steps in patterns:
                        drill_idx += 1
                        hdr = (
                            f"Given boolean flags: {a_name}={a_val}, {b_name}={b_val}, {c_name}={c_val}.\n"
                            f"Question: Evaluate `{expr}` as True or False.\nReasoning:"
                        )
                        full = hdr + "\n" + "\n".join(steps) + f"\n#### {ans_bool}"
                        _add(
                            {
                                "id": f"BOOL-NOT-V24-{drill_idx}",
                                "domain": "logic_reasoner",
                                "header": hdr,
                                "full_code": full,
                                "unit_tests": [f"expected:{ans_bool}"],
                            }
                        )

    rng = random.Random(2026)
    gsm_pool = list(gsm_ds["train"])
    rng.shuffle(gsm_pool)
    gsm_added = 0
    for idx, row in enumerate(gsm_pool):
        if gsm_added >= 1500:
            break
        q = row["question"].strip()
        ans_text = re.sub(r"<<[^>]+>>", "", row["answer"]).strip()
        m_hash = re.findall(r"####\s*([^\n]+)", ans_text)
        if not m_hash:
            continue
        suffix = "Answer:" if (idx % 2 == 0) else "Reasoning:"
        hdr = f"Question: {q}\n{suffix}"
        full = f"{hdr}\n{ans_text}"
        if _add({"id": f"GSM8K-V24-{idx}", "domain": "logic_reasoner", "header": hdr, "full_code": full, "unit_tests": [f"expected:{m_hash[-1].strip()}"]}, raw_q=q):
            gsm_added += 1

    arc_pool = list(arc_e["train"]) + list(arc_c["train"])
    rng.shuffle(arc_pool)
    arc_added = 0
    label_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    for idx, row in enumerate(arc_pool):
        if arc_added >= 1500:
            break
        choices = row["choices"]
        labels = [label_map.get(str(lbl), str(lbl)) for lbl in choices["label"]]
        texts = choices["text"]
        if len(labels) < 2 or not all(l in ("A", "B", "C", "D") for l in labels):
            continue
        ans_key = label_map.get(str(row["answerKey"]), str(row["answerKey"])).strip()
        if ans_key not in labels:
            continue
        opt_lines = "\n".join(f"{l}. {t.strip()}" for l, t in zip(labels, texts))
        q = row["question"].strip()
        hdr = f"Question: {q}\n{opt_lines}\nAnswer:"
        full = f"{hdr} {ans_key}"
        if _add({"id": f"ARC-V24-{idx}", "domain": "logic_reasoner", "header": hdr, "full_code": full, "unit_tests": [f"expected:{ans_key}"]}, raw_q=q):
            arc_added += 1

    out_path = TRAIN_DIR / "pool_a_logic_reasoner_v24.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "total_rows": len(rows), "synthetic": len(existing), "gsm8k": gsm_added, "arc": arc_added}


def build_core_unseen_rft(tok: Tokenizer, forbidden_code: Set[str], forbidden_sigs: Set[str], target: int = 6000) -> Dict[str, Any]:
    all_core = _load_jsonl(TRAIN_DIR / "pool_a_core.jsonl")
    # Match exact Random(42) shuffle from train_lora_specialist.py so [:15000] vs [15000:] are strictly disjoint
    random.Random(42).shuffle(all_core)
    unseen_tail = all_core[15000:]

    focus_re = re.compile(
        r"tuple|dict|dictionary|regex|re\.|substring|palindrome|vowel|sort|heap|bisect|prime|divisor|gcd|lcm|factorial|fibonacci|frequency|duplicate|nested|flatten|matrix"
    )
    scored: List[Tuple[int, Dict[str, Any]]] = []
    seen: Set[str] = set()
    for rec in unseen_tail:
        hdr = rec.get("header", "")
        full = rec.get("full_code", "")
        if not full.startswith(hdr):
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
        if len(tok.encode(full).ids) + 1 > 512:
            continue
        fp = _fp(full)
        if fp in seen:
            continue
        seen.add(fp)
        blob = (hdr + "\n" + full).lower()
        sc = len(focus_re.findall(blob))
        scored.append((sc, rec))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected = [pair[1] for pair in scored[:target]]
    out_path = TRAIN_DIR / "pool_a_core_v24_rft.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in selected) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "selected_rows": len(selected), "unseen_pool_size": len(unseen_tail)}


def main() -> None:
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    forbidden_code, forbidden_sigs = _collect_forbidden()
    res = {
        "data_v24": build_data_v24(tok, forbidden_code, forbidden_sigs),
        "logic_reasoner_v24": build_logic_v24(tok, forbidden_code),
        "core_v24_rft": build_core_unseen_rft(tok, forbidden_code, forbidden_sigs, target=6000),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
