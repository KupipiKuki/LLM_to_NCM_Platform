"""
Phase B Corpus Builder (`v2.3.0`):
1. Expands `logic_reasoner` (`data/train_v5/pool_a_logic_reasoner_v23.jsonl`):
   - Retains the 1,200 curated balanced SYL/MATH/BOOL/ORD/MCQ rows.
   - Adds 4,000 verified GSM8K train rows (split 50/50 between `Answer:` and `Reasoning:` suffixes)
     and 1,500 AI2 ARC-Easy/Challenge train rows (`A./B./C./D.` MC formatting).
   - Strictly enforces 0% normalized hash overlap with `gsm8k` test, `ai2_arc` test, and `eval_logic_reasoner.jsonl`.
2. Refreshes `scimath` (`data/train_v5/pool_a_scimath_v23.jsonl`):
   - Migrates legacy `np.trapz(` -> `np.trapezoid(` across existing `pool_a_scimath.jsonl` rows.
   - Generates parametric, sandbox-verified NumPy 2.x / SciPy / linear-algebra / integration / DSP routines
     checked strictly for zero benchmark leakage against `benchmarks/*.jsonl`.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Set

from datasets import load_dataset
from runtime.engine.verifiers import verify_python_candidate


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT_DIR / "data" / "train_v5"
BENCH_DIR = ROOT_DIR / "benchmarks"


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (text or "").strip()).encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_logic_reasoner_v23() -> Dict[str, Any]:
    existing = _load_jsonl(TRAIN_DIR / "pool_a_logic_reasoner.jsonl")
    eval_logic = _load_jsonl(BENCH_DIR / "eval_logic_reasoner.jsonl")

    gsm_ds = load_dataset("openai/gsm8k", "main")
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy")
    arc_c = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    # Build strict holdout hash guard across ALL eval targets
    forbidden: Set[str] = set()
    for row in eval_logic:
        for k in ("header", "full_code", "reference_code"):
            if row.get(k):
                forbidden.add(_fp(row[k]))
    for row in gsm_ds["test"]:
        forbidden.add(_fp(row["question"]))
        forbidden.add(_fp(f"Question: {row['question']}\nAnswer:"))
        forbidden.add(_fp(f"Question: {row['question']}\nReasoning:"))
    for ds in (arc_e, arc_c):
        for split in ("test", "validation"):
            for row in ds[split]:
                forbidden.add(_fp(row["question"]))

    seen: Set[str] = set()
    merged: List[Dict[str, Any]] = []

    def _add_record(rec: Dict[str, Any]) -> bool:
        h_fp = _fp(rec["header"])
        f_fp = _fp(rec["full_code"])
        q_fp = _fp(rec.get("_raw_q", "")) if rec.get("_raw_q") else h_fp
        if h_fp in forbidden or f_fp in forbidden or q_fp in forbidden:
            return False
        if f_fp in seen:
            return False
        rec_clean = {k: v for k, v in rec.items() if not k.startswith("_")}
        seen.add(f_fp)
        merged.append(rec_clean)
        return True

    for r in existing:
        _add_record(r)

    # Add up to 4,000 clean GSM8K train rows (clean <<calc>> annotations for crisp natural reasoning)
    rng = random.Random(2026)
    gsm_rows = list(gsm_ds["train"])
    rng.shuffle(gsm_rows)
    gsm_added = 0
    for idx, row in enumerate(gsm_rows):
        if gsm_added >= 4000:
            break
        q = row["question"].strip()
        ans_text = re.sub(r"<<[^>]+>>", "", row["answer"]).strip()
        m_hash = re.findall(r"####\s*([^\n]+)", ans_text)
        if not m_hash:
            continue
        final_ans = m_hash[-1].strip()
        # Alternate Answer: (lm-eval format) and Reasoning: (native NCM format)
        suffix = "Answer:" if (idx % 2 == 0) else "Reasoning:"
        hdr = f"Question: {q}\n{suffix}"
        full = f"{hdr}\n{ans_text}"
        if len(full) > 1400:
            continue
        ok = _add_record(
            {
                "id": f"GSM8K-TR-{idx}",
                "domain": "logic_reasoner",
                "header": hdr,
                "full_code": full,
                "unit_tests": [f"expected:{final_ans}"],
                "_raw_q": q,
            }
        )
        if ok:
            gsm_added += 1

    # Add up to 1,500 ARC-Easy/Challenge train rows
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
        if len(full) > 1200:
            continue
        ok = _add_record(
            {
                "id": f"ARC-TR-{idx}",
                "domain": "logic_reasoner",
                "header": hdr,
                "full_code": full,
                "unit_tests": [f"expected:{ans_key}"],
                "_raw_q": q,
            }
        )
        if ok:
            arc_added += 1

    out_path = TRAIN_DIR / "pool_a_logic_reasoner_v23.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in merged) + "\n", encoding="utf-8")
    return {
        "out_path": str(out_path),
        "total_rows": len(merged),
        "synthetic_retained": len(existing),
        "gsm8k_train_added": gsm_added,
        "arc_train_added": arc_added,
    }


def build_scimath_v23() -> Dict[str, Any]:
    existing = _load_jsonl(TRAIN_DIR / "pool_a_scimath.jsonl")
    forbidden: Set[str] = set()
    for bp in sorted(BENCH_DIR.glob("*.jsonl")):
        for row in _load_jsonl(bp):
            for k in ("header", "full_code", "reference_code"):
                if row.get(k):
                    forbidden.add(_fp(row[k]))

    seen: Set[str] = set()
    out_rows: List[Dict[str, Any]] = []
    migrated_trapz = 0
    for rec in existing:
        full = rec["full_code"]
        if "np.trapz(" in full:
            full = full.replace("np.trapz(", "np.trapezoid(")
            rec["full_code"] = full
            migrated_trapz += 1
        fp = _fp(full)
        if fp not in forbidden and _fp(rec["header"]) not in forbidden and fp not in seen:
            seen.add(fp)
            out_rows.append(rec)

    # Parametric NumPy 2.x / SciPy engineering & numerical templates verified in Python sandbox
    templates: List[Dict[str, Any]] = []
    for idx, dt_scale in enumerate([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 5.0, 8.0, 10.0, 12.0], start=1):
        fn_name = f"integrate_trapezoid_scaled_{idx}"
        hdr = (
            f"def {fn_name}(y_vals: list[float], dx: float = {dt_scale}) -> float:\n"
            '    """Integrate uniformly spaced y_vals with NumPy 2.x np.trapezoid and step dx."""'
        )
        full = (
            f"{hdr}\n"
            "    import numpy as np\n"
            "    arr = np.asarray(y_vals, dtype=float)\n"
            "    if arr.size < 2:\n"
            "        return 0.0\n"
            "    return float(np.trapezoid(arr, dx=dx))"
        )
        tests = [f"assert abs({fn_name}([0.0, 2.0, 4.0], {dt_scale}) - {4.0 * dt_scale}) < 1e-6"]
        templates.append({"id": f"SCIMATH-V23-TRAP-{idx}", "domain": "scimath", "header": hdr, "full_code": full, "unit_tests": tests})

    for idx, p_order in enumerate([1, 2, 3, 4], start=1):
        fn_name = f"fit_poly_eval_deg{p_order}"
        hdr = (
            f"def {fn_name}(xs: list[float], ys: list[float], x_query: float) -> float:\n"
            f'    """Fit degree-{p_order} polynomial with numpy.polyfit and evaluate at x_query via numpy.polyval."""'
        )
        full = (
            f"{hdr}\n"
            "    import numpy as np\n"
            f"    coeffs = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), {p_order})\n"
            "    return float(np.polyval(coeffs, float(x_query)))"
        )
        xs = [float(k) for k in range(p_order + 2)]
        ys = [x ** p_order for x in xs]
        tests = [f"assert abs({fn_name}({xs}, {ys}, 2.0) - {2.0 ** p_order}) < 1e-4"]
        templates.append({"id": f"SCIMATH-V23-POLY-{idx}", "domain": "scimath", "header": hdr, "full_code": full, "unit_tests": tests})

    static_verified_bank = [
        (
            "SCIMATH-V23-RMS",
            "def signal_rms(samples: list[float]) -> float:\n    \"\"\"Return root-mean-square amplitude of numeric samples using numpy.\"\"\"",
            "    import numpy as np\n    arr = np.asarray(samples, dtype=float)\n    return 0.0 if arr.size == 0 else float(np.sqrt(np.mean(arr ** 2)))",
            ["assert abs(signal_rms([3.0, -3.0, 3.0, -3.0]) - 3.0) < 1e-6"],
        ),
        (
            "SCIMATH-V23-COS",
            "def vector_cosine_similarity(a: list[float], b: list[float]) -> float:\n    \"\"\"Compute cosine similarity between two equal-length vectors using numpy.linalg.norm.\"\"\"",
            "    import numpy as np\n    va = np.asarray(a, dtype=float)\n    vb = np.asarray(b, dtype=float)\n    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))\n    return 0.0 if denom == 0.0 else float(np.dot(va, vb) / denom)",
            ["assert abs(vector_cosine_similarity([1.0, 0.0], [1.0, 1.0]) - (1.0 / (2.0 ** 0.5))) < 1e-6"],
        ),
        (
            "SCIMATH-V23-EIG",
            "def dominant_eigenvalue(matrix: list[list[float]]) -> float:\n    \"\"\"Return largest eigenvalue magnitude of a square matrix using numpy.linalg.eigvals.\"\"\"",
            "    import numpy as np\n    eigs = np.linalg.eigvals(np.asarray(matrix, dtype=float))\n    return float(np.max(np.abs(eigs)))",
            ["assert abs(dominant_eigenvalue([[4.0, 0.0], [0.0, 1.0]]) - 4.0) < 1e-6"],
        ),
        (
            "SCIMATH-V23-DET",
            "def matrix_condition_number(matrix: list[list[float]]) -> float:\n    \"\"\"Compute L2 condition number of a square matrix via numpy.linalg.cond.\"\"\"",
            "    import numpy as np\n    return float(np.linalg.cond(np.asarray(matrix, dtype=float)))",
            ["assert abs(matrix_condition_number([[2.0, 0.0], [0.0, 1.0]]) - 2.0) < 1e-6"],
        ),
        (
            "SCIMATH-V23-FFT",
            "def dominant_fft_magnitude(signal: list[float]) -> float:\n    \"\"\"Compute maximum FFT spectrum magnitude using numpy.fft.rfft.\"\"\"",
            "    import numpy as np\n    spec = np.abs(np.fft.rfft(np.asarray(signal, dtype=float)))\n    return 0.0 if spec.size == 0 else float(np.max(spec))",
            ["assert abs(dominant_fft_magnitude([1.0, 1.0, 1.0, 1.0]) - 4.0) < 1e-6"],
        ),
        (
            "SCIMATH-V23-LSTSQ",
            "def linear_least_squares(X: list[list[float]], y: list[float]) -> list[float]:\n    \"\"\"Solve min ||X w - y||_2 via numpy.linalg.lstsq and return weights as list[float].\"\"\"",
            "    import numpy as np\n    w, _, _, _ = np.linalg.lstsq(np.asarray(X, dtype=float), np.asarray(y, dtype=float), rcond=None)\n    return [float(v) for v in w]",
            ["w = linear_least_squares([[1.0, 0.0], [0.0, 1.0]], [3.0, 5.0]); assert abs(w[0] - 3.0) < 1e-6 and abs(w[1] - 5.0) < 1e-6"],
        ),
        (
            "SCIMATH-V23-GRAD",
            "def discrete_derivative(y: list[float], dx: float = 1.0) -> list[float]:\n    \"\"\"Compute second-order central differences of y with spacing dx using numpy.gradient.\"\"\"",
            "    import numpy as np\n    return [float(v) for v in np.gradient(np.asarray(y, dtype=float), dx)]",
            ["g = discrete_derivative([0.0, 2.0, 4.0], 1.0); assert abs(g[1] - 2.0) < 1e-6"],
        ),
        (
            "SCIMATH-V23-SVD",
            "def singular_values_list(matrix: list[list[float]]) -> list[float]:\n    \"\"\"Compute descending singular values of matrix using numpy.linalg.svd.\"\"\"",
            "    import numpy as np\n    sv = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)\n    return [float(v) for v in sv]",
            ["sv = singular_values_list([[3.0, 0.0], [0.0, 1.0]]); assert abs(sv[0] - 3.0) < 1e-6 and abs(sv[1] - 1.0) < 1e-6"],
        ),
    ]
    for tid, hdr, body, tests in static_verified_bank:
        templates.append({"id": tid, "domain": "scimath", "header": hdr, "full_code": f"{hdr}\n{body}", "unit_tests": tests})

    added = 0
    for rec in templates:
        ver = verify_python_candidate(rec["full_code"], unit_tests=rec["unit_tests"])
        if not (ver.ast_valid and ver.tests_passed):
            raise RuntimeError(f"Curated scimath row {rec['id']} failed sandbox verification: {ver.error}")
        fp = _fp(rec["full_code"])
        if fp not in forbidden and _fp(rec["header"]) not in forbidden and fp not in seen:
            seen.add(fp)
            out_rows.append(rec)
            added += 1

    out_path = TRAIN_DIR / "pool_a_scimath_v23.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")
    return {
        "out_path": str(out_path),
        "total_rows": len(out_rows),
        "migrated_trapz": migrated_trapz,
        "verified_new_rows": added,
    }


def main() -> None:
    res_logic = build_logic_reasoner_v23()
    res_sci = build_scimath_v23()
    print(json.dumps({"logic_reasoner_v23": res_logic, "scimath_v23": res_sci}, indent=2))


if __name__ == "__main__":
    main()
