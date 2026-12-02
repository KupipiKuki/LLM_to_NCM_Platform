"""
Deterministic Augmentation Generator for `data` Specialist (`R10-03`):
Generates clean, standalone Python functions converting `list[dict] -> pd.DataFrame`
and `list[float] -> pd.Series` (`.median()`, `.std(ddof=0)`, `.mean()`, `.fillna()`, `.rolling()`,
grouping, and record conversion), validates every candidate through `verify_python_candidate`,
and deduplicates/filters against all `benchmarks/*.jsonl` to guarantee 0% benchmark leakage.
"""
import json
from pathlib import Path
from typing import Dict, List

from data_pipeline.dedup_and_validate import dedup_and_validate_jsonl
from runtime.engine.verifiers import verify_python_candidate


def _build_candidates() -> List[Dict]:
    records: List[Dict] = []

    # 1. Series summary scalar variants (median, mean, std, sum, min, max, var)
    for fn_prefix, stat_expr, desc_word in (
        ("series_median_value", "float(s.median())", "median"),
        ("series_mean_value", "float(s.mean())", "arithmetic mean"),
        ("series_pop_std", "float(s.std(ddof=0))", "population standard deviation (ddof=0)"),
        ("series_sample_std", "float(s.std(ddof=1))", "sample standard deviation (ddof=1)"),
        ("series_total_sum", "float(s.sum())", "sum"),
        ("series_iqr_span", "float(s.quantile(0.75) - s.quantile(0.25))", "interquartile range (Q3 - Q1)"),
    ):
        for var_name in ("nums", "samples", "metrics", "readings"):
            fname = f"{fn_prefix}_{var_name}"
            hdr = (
                f"def {fname}({var_name}: list[float]) -> float:\n"
                f'    """Convert {var_name} to a pandas Series, drop missing entries, and compute the {desc_word}."""'
            )
            code = (
                f"{hdr}\n"
                f"    s = pd.Series({var_name}, dtype=float).dropna()\n"
                f"    if s.empty:\n"
                f"        return 0.0\n"
                f"    return {stat_expr}"
            )
            tests = [f"assert isinstance({fname}([1.0, 2.0, 3.0]), float)"]
            records.append({"domain": "data", "header": hdr, "full_code": code, "unit_tests": tests})

    # 2. Missing value imputation onto pd.Series -> Python list[float]
    for strategy, fill_expr, desc in (
        ("median", "s.median()", "pandas Series median"),
        ("mean", "s.mean()", "pandas Series mean"),
        ("zero", "0.0", "0.0"),
        ("min", "s.min()", "pandas Series minimum"),
        ("max", "s.max()", "pandas Series maximum"),
    ):
        for arg in ("arr", "seq", "series_vals", "col_data"):
            fname = f"impute_{strategy}_{arg}"
            hdr = (
                f"def {fname}({arg}: list) -> list[float]:\n"
                f'    """Convert {arg} to a float pandas Series and fill None/NaN entries with the {desc}, returning list[float]."""'
            )
            code = (
                f"{hdr}\n"
                f"    s = pd.Series({arg}, dtype=float)\n"
                f"    val = {fill_expr}\n"
                f"    if pd.isna(val):\n"
                f"        val = 0.0\n"
                f"    return s.fillna(float(val)).tolist()"
            )
            tests = [f"res = {fname}([2.0, None, 6.0]); assert len(res) == 3 and all(isinstance(v, float) for v in res)"]
            records.append({"domain": "data", "header": hdr, "full_code": code, "unit_tests": tests})

    # 3. Standardization / normalization over pd.Series -> list[float]
    for kind in ("pop_zscore", "minmax_scale", "center_mean", "pct_of_total"):
        for arg in ("xs", "series_in", "observations", "scores"):
            fname = f"transform_{kind}_{arg}"
            if kind == "pop_zscore":
                hdr = f'def {fname}({arg}: list[float]) -> list[float]:\n    """Convert {arg} into a pandas Series and return population z-scores (ddof=0) as list[float]; return zeros if std == 0."""'
                body = (
                    f"    s = pd.Series({arg}, dtype=float)\n"
                    f"    sd = float(s.std(ddof=0)) if len(s) else 0.0\n"
                    f"    if sd == 0.0 or pd.isna(sd):\n"
                    f"        return [0.0] * len(s)\n"
                    f"    return ((s - float(s.mean())) / sd).tolist()"
                )
            elif kind == "minmax_scale":
                hdr = f'def {fname}({arg}: list[float]) -> list[float]:\n    """Min-max normalize numeric {arg} into [0.0, 1.0] via a pandas Series, returning list[float]."""'
                body = (
                    f"    s = pd.Series({arg}, dtype=float)\n"
                    f"    if s.empty:\n"
                    f"        return []\n"
                    f"    span = float(s.max() - s.min())\n"
                    f"    if span == 0.0:\n"
                    f"        return [0.0] * len(s)\n"
                    f"    return ((s - float(s.min())) / span).tolist()"
                )
            elif kind == "center_mean":
                hdr = f'def {fname}({arg}: list[float]) -> list[float]:\n    """Subtract the pandas Series mean from each element of {arg} and return list[float]."""'
                body = (
                    f"    s = pd.Series({arg}, dtype=float)\n"
                    f"    if s.empty:\n"
                    f"        return []\n"
                    f"    return (s - float(s.mean())).tolist()"
                )
            else:
                hdr = f'def {fname}({arg}: list[float]) -> list[float]:\n    """Normalize {arg} using pandas Series so values sum to 1.0 (or zeros if sum is 0)."""'
                body = (
                    f"    s = pd.Series({arg}, dtype=float)\n"
                    f"    tot = float(s.sum()) if len(s) else 0.0\n"
                    f"    if tot == 0.0:\n"
                    f"        return [0.0] * len(s)\n"
                    f"    return (s / tot).tolist()"
                )
            records.append(
                {
                    "domain": "data",
                    "header": hdr,
                    "full_code": f"{hdr}\n{body}",
                    "unit_tests": [f"res = {fname}([10.0, 20.0, 30.0]); assert len(res) == 3"],
                }
            )

    # 4. Rolling window conversions over pd.Series -> list[float]
    for op, expr, desc in (
        ("mean", "mean()", "rolling average"),
        ("sum", "sum()", "rolling sum"),
        ("max", "max()", "rolling maximum"),
        ("min", "min()", "rolling minimum"),
    ):
        for w in (2, 3, 4):
            fname = f"window_{op}_w{w}"
            hdr = (
                f"def {fname}(series_vals: list[float], win: int = {w}) -> list[float]:\n"
                f'    """Compute {desc} of window size win (min_periods=1) using pandas Series and return list[float]."""'
            )
            code = (
                f"{hdr}\n"
                f"    s = pd.Series(series_vals, dtype=float)\n"
                f"    return [float(v) for v in s.rolling(window=max(1, win), min_periods=1).{expr}.tolist()]"
            )
            records.append(
                {
                    "domain": "data",
                    "header": hdr,
                    "full_code": code,
                    "unit_tests": [f"assert len({fname}([1.0, 2.0, 3.0, 4.0])) == 4"],
                }
            )

    # 5. list[dict] -> pd.DataFrame aggregations, filters & sorting -> dict or list[dict]
    for agg_op, pd_call, desc in (
        ("sum", "sum()", "sum"),
        ("mean", "mean()", "mean"),
        ("max", "max()", "maximum"),
        ("min", "min()", "minimum"),
        ("median", "median()", "median"),
    ):
        for suffix in ("by_group", "per_bucket", "by_cat"):
            fname = f"df_group_{agg_op}_{suffix}"
            hdr = (
                f"def {fname}(rows: list[dict], group_col: str, target_col: str) -> dict:\n"
                f'    """Build a pandas DataFrame from rows and return dict mapping group_col to {desc} of target_col."""'
            )
            code = (
                f"{hdr}\n"
                f"    df = pd.DataFrame(rows)\n"
                f"    if df.empty:\n"
                f"        return {{}}\n"
                f"    grouped = df.groupby(group_col)[target_col].{pd_call}\n"
                f"    return {{k: float(v) for k, v in grouped.to_dict().items()}}"
            )
            tests = [
                f"out = {fname}([{{'g': 'x', 'y': 2}}, {{'g': 'x', 'y': 6}}, {{'g': 'z', 'y': 5}}], 'g', 'y'); assert out['z'] == 5.0"
            ]
            records.append({"domain": "data", "header": hdr, "full_code": code, "unit_tests": tests})

    for comp_op, sym, desc in (
        ("ge", ">=", "greater than or equal to"),
        ("lt", "<", "strictly less than"),
        ("eq", "==", "equal to"),
        ("ne", "!=", "not equal to"),
    ):
        for arg in ("items", "entries", "table_rows"):
            fname = f"df_select_{comp_op}_{arg}"
            hdr = (
                f"def {fname}({arg}: list[dict], field: str, bound: float) -> list[dict]:\n"
                f'    """Filter {arg} via pandas DataFrame keeping rows where field is {desc} bound, returning list[dict]."""'
            )
            code = (
                f"{hdr}\n"
                f"    df = pd.DataFrame({arg})\n"
                f"    if df.empty:\n"
                f"        return []\n"
                f"    filtered = df[df[field] {sym} bound]\n"
                f"    return filtered.to_dict(orient='records')"
            )
            tests = [
                f"res = {fname}([{{'k': 1, 'v': 4.0}}, {{'k': 2, 'v': 9.0}}], 'v', 4.0); assert isinstance(res, list)"
            ]
            records.append({"domain": "data", "header": hdr, "full_code": code, "unit_tests": tests})

    for asc, order_word in ((False, "descending"), (True, "ascending")):
        for arg in ("dataset", "batch_rows", "records_in"):
            fname = f"df_take_k_{order_word}_{arg}"
            hdr = (
                f"def {fname}({arg}: list[dict], sort_col: str, k: int) -> list[dict]:\n"
                f'    """Use a pandas DataFrame to sort {arg} in {order_word} order by sort_col and return top k records as list[dict]."""'
            )
            code = (
                f"{hdr}\n"
                f"    df = pd.DataFrame({arg})\n"
                f"    if df.empty or k <= 0:\n"
                f"        return []\n"
                f"    return df.sort_values(by=sort_col, ascending={asc}).head(k).to_dict(orient='records')"
            )
            tests = [
                f"res = {fname}([{{'id': 1, 's': 5}}, {{'id': 2, 's': 15}}], 's', 1); assert len(res) == 1"
            ]
            records.append({"domain": "data", "header": hdr, "full_code": code, "unit_tests": tests})

    return records


def generate_and_verify(output_jsonl: Path, bench_dir: Path) -> Dict:
    raw_path = output_jsonl.with_suffix(".raw.jsonl")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    kept: List[Dict] = []
    for rec in _build_candidates():
        ver = verify_python_candidate(rec["full_code"], unit_tests=rec["unit_tests"], timeout_sec=6.0)
        if ver.ast_valid and ver.tests_passed:
            kept.append(rec)

    raw_path.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")
    benchmarks = sorted(bench_dir.glob("*.jsonl"))
    dedup_stats = dedup_and_validate_jsonl(
        input_files=[raw_path],
        output_jsonl=output_jsonl,
        held_out_benchmarks=benchmarks,
    )
    raw_path.unlink(missing_ok=True)
    return {"verified": len(kept), **dedup_stats}


def main() -> None:
    stats = generate_and_verify(Path("data/clean/data_list_conversions.jsonl"), Path("benchmarks"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
