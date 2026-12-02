"""
Phase 1 Corpus Ingester & Domain Classifier (Pool A & Pool B):
Supports two ingestion modes:
1. Local Directory Ingestion (`--source-dir`): Walks a local repo/folder of `.py`, `.gd`,
   `.html`, `.js`, `.java`, or `.m` files, slices standalone functions/components, and
   auto-classifies Python functions into `core`, `data`, `scimath`, or `grid` by imports/symbols.
2. Hugging Face Streaming Ingestion (`--hf-dataset`): Streams open-source code corpora
   (e.g. `mbpp`, `bigcode/the-stack-smol`, `bigcode/starcoderdata`, `ise-uiuc/Magicoder-OSS-Instruct-75K`)
   into sliced NCM `.jsonl` buckets, automatically routing `MBPP` test splits into `benchmarks/`
   to prevent training/eval leakage.
"""
import argparse
import ast
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from data_pipeline.slicers_multilang import slice_by_extension
from data_pipeline.slicers_py_gd import slice_python_functions


DOMAIN_KEYWORDS = {
    "grid": ("pandapower", "pypsa", "y_bus", "ybus", "per_unit", "power_flow", "admittance", "bus_idx", "phasor"),
    "data": ("pandas", "pd.", "DataFrame", "Series", "polars", "pl.", "groupby", "resample", "pivot_table"),
    "scimath": ("numpy", "np.", "scipy", "sympy", "linalg", "odeint", "solve_ivp", "fft", "minimize", "quad"),
}


def classify_python_domain(code: str, default_domain: str = "core") -> str:
    lowered = code.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(kw.lower() in lowered for kw in keywords):
            return domain
    return default_domain


def ingest_local_directory(
    source_dir: Path,
    output_dir: Path,
    max_files: int = 5000,
) -> Dict[str, int]:
    """
    Walks `source_dir`, slices supported source files, and writes domain-bucketed
    `<domain>_raw.jsonl` files into `output_dir`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets: Dict[str, List[Dict]] = {}
    scanned = 0

    supported_exts = {".py", ".gd", ".html", ".htm", ".js", ".mjs", ".java", ".m"}
    skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist"}

    for path in sorted(source_dir.rglob("*")):
        if scanned >= max_files:
            break
        if path.is_dir() or path.suffix.lower() not in supported_exts:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        scanned += 1
        recs = slice_by_extension(str(path), text)
        for rec in recs:
            dom = rec["domain"]
            if path.suffix.lower() == ".py":
                dom = classify_python_domain(rec["full_code"], default_domain="core")
                rec["domain"] = dom
            rec["source"] = str(path.name)
            buckets.setdefault(dom, []).append(rec)

    counts: Dict[str, int] = {}
    for dom, items in buckets.items():
        out_path = output_dir / f"{dom}_raw.jsonl"
        with open(out_path, "a", encoding="utf-8") as fout:
            for item in items:
                fout.write(json.dumps(item) + "\n")
        counts[dom] = len(items)

    print(f"Local Ingestion complete ({scanned} files scanned): {counts}")
    return counts


def ingest_hf_mbpp(
    train_out: Path,
    benchmark_out: Path,
) -> Dict[str, int]:
    """
    Ingests Google MBPP (`mbpp`, `sanitized` config) via `datasets`:
    - `train` + `validation` + `prompt` splits -> `train_out` (with `unit_tests`).
    - `test` split -> `benchmark_out` (held-out Stop Gate 3/5 evaluation suite).
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `datasets` library is not installed. Run `pip install datasets` in your venv."
        ) from exc

    ds = load_dataset("google-research-datasets/mbpp", "sanitized")
    train_out.parent.mkdir(parents=True, exist_ok=True)
    benchmark_out.parent.mkdir(parents=True, exist_ok=True)

    counts = {"train_written": 0, "benchmark_written": 0}

    def _to_record(row: Dict, standalone_only: bool = False) -> Optional[Dict]:
        code = (row.get("code") or "").strip()
        tests = list(row.get("test_list") or [])
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        top_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(top_defs) != 1:
            return None
        fn_name = top_defs[0].name
        if tests and not any(fn_name in t for t in tests):
            return None

        prompt_doc = (row.get("prompt") or row.get("text") or "").strip() or None
        sliced = slice_python_functions(
            code, domain="core", min_lines=2, standalone_only=standalone_only, fallback_docstring=prompt_doc
        )
        if not sliced:
            return None
        rec = sliced[0]
        rec["domain"] = classify_python_domain(rec["full_code"], default_domain="core")
        rec["unit_tests"] = tests
        rec["id"] = f"MBPP-{row.get('task_id', 'x')}"
        rec["reference_code"] = rec["full_code"]
        return rec

    with open(train_out, "w", encoding="utf-8") as ftrain:
        for split in ("train", "validation", "prompt"):
            if split not in ds:
                continue
            for row in ds[split]:
                rec = _to_record(row, standalone_only=True)
                if rec:
                    ftrain.write(json.dumps(rec) + "\n")
                    counts["train_written"] += 1

    with open(benchmark_out, "w", encoding="utf-8") as fbench:
        if "test" in ds:
            for row in ds["test"]:
                rec = _to_record(row, standalone_only=False)
                if rec:
                    fbench.write(json.dumps(rec) + "\n")
                    counts["benchmark_written"] += 1

    print(f"MBPP Ingestion complete: {counts}")
    return counts


def ingest_hf_code_stream(
    dataset_name: str,
    data_dir: Optional[str],
    split: str,
    file_ext: str,
    output_dir: Path,
    max_records: int = 3000,
    content_field: str = "content",
    skip_rows: int = 0,
) -> Dict[str, int]:
    """
    Streams code files from a Hugging Face dataset (e.g. `bigcode/the-stack-smol` with
    `--data-dir data/python` or `bigcode/starcoderdata`) and slices standalone functions
    into domain-bucketed `<domain>_raw.jsonl` files.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `datasets` library is not installed. Run `pip install datasets` in your venv."
        ) from exc

    kwargs = {"split": split, "streaming": True}
    if data_dir:
        kwargs["data_dir"] = data_dir
    stream: Iterable[Dict] = load_dataset(dataset_name, **kwargs)

    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    total = 0

    handles: Dict[str, object] = {}
    try:
        for row_idx, row in enumerate(stream):
            if row_idx < skip_rows:
                continue
            if total >= max_records:
                break
            code = row.get(content_field) or row.get("code") or ""
            if not code.strip():
                continue
            recs = slice_by_extension(f"sample{file_ext}", code)
            for rec in recs:
                if total >= max_records:
                    break
                dom = rec["domain"]
                if file_ext == ".py":
                    dom = classify_python_domain(rec["full_code"], default_domain="core")
                    rec["domain"] = dom
                if dom not in handles:
                    handles[dom] = open(output_dir / f"{dom}_raw.jsonl", "a", encoding="utf-8")
                handles[dom].write(json.dumps(rec) + "\n")
                counts[dom] = counts.get(dom, 0) + 1
                total += 1
    finally:
        for h in handles.values():
            h.close()

    print(f"HF Stream Ingestion [{dataset_name}] complete ({total} records): {counts}")
    return counts


def ingest_hf_instruct_python(
    dataset_name: str,
    output_dir: Path,
    max_records: int = 15000,
    code_field: str = "output",
    prompt_field: str = "instruction",
    standalone_only: bool = True,
) -> Dict[str, int]:
    """
    Ingests instruction-tuned standalone Python datasets (e.g.,
    `iamtarun/python_code_instructions_18k_alpaca`, `ise-uiuc/Magicoder-OSS-Instruct-75K`,
    `nickrosh/Evol-Instruct-Code-80k-v1`), extracting fenced or raw Python code and slicing
    strictly standalone return-value functions with injected docstrings.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install `datasets` in your venv first.") from exc

    ds = load_dataset(dataset_name, split="train", streaming=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    total = 0
    fence_re = re.compile(r"```(?:python)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)

    handles: Dict[str, object] = {}
    try:
        for row in ds:
            if total >= max_records:
                break
            raw = row.get(code_field) or row.get("solution") or row.get("output") or row.get("code") or ""
            if not isinstance(raw, str) or "def " not in raw:
                continue
            instr_base = (
                row.get(prompt_field)
                or row.get("problem")
                or row.get("instruction")
                or row.get("prompt")
                or ""
            ).strip()
            extra_input = (row.get("input") or "").strip() if isinstance(row.get("input"), str) else ""
            if extra_input and extra_input not in instr_base:
                instr_doc = f"{instr_base} Input: {extra_input}".strip()
            else:
                instr_doc = instr_base or None
            blocks = fence_re.findall(raw) or [raw]
            for blk in blocks:
                recs = slice_python_functions(
                    blk, domain="core", standalone_only=standalone_only, fallback_docstring=instr_doc
                )
                for rec in recs:
                    if total >= max_records:
                        break
                    dom = classify_python_domain(rec["full_code"], default_domain="core")
                    rec["domain"] = dom
                    rec["source"] = dataset_name
                    if dom not in handles:
                        handles[dom] = open(output_dir / f"{dom}_standalone.jsonl", "a", encoding="utf-8")
                    handles[dom].write(json.dumps(rec) + "\n")
                    counts[dom] = counts.get(dom, 0) + 1
                    total += 1
    finally:
        for h in handles.values():
            h.close()

    print(f"HF Instruct Python Ingestion [{dataset_name}] complete ({total} standalone records): {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Ingest local or Hugging Face code corpora into NCM .jsonl buckets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_local = sub.add_parser("local", help="Slice a local directory of source files")
    p_local.add_argument("--source-dir", type=str, required=True)
    p_local.add_argument("--out-dir", type=str, default="data/raw")
    p_local.add_argument("--max-files", type=int, default=5000)

    p_mbpp = sub.add_parser("mbpp", help="Download and split MBPP into train + held-out benchmark")
    p_mbpp.add_argument("--train-out", type=str, default="data/raw/mbpp_train.jsonl")
    p_mbpp.add_argument("--benchmark-out", type=str, default="benchmarks/mbpp_test_holdout.jsonl")

    p_hf = sub.add_parser("hf-stream", help="Stream and slice a Hugging Face code dataset")
    p_hf.add_argument("--dataset", type=str, required=True, help="e.g. bigcode/the-stack-smol")
    p_hf.add_argument("--data-dir", type=str, default=None, help="e.g. data/python")
    p_hf.add_argument("--split", type=str, default="train")
    p_hf.add_argument("--ext", type=str, default=".py", help="Source extension (.py, .gd, .html, .js, .java, .m)")
    p_hf.add_argument("--out-dir", type=str, default="data/raw")
    p_hf.add_argument("--max-records", type=int, default=3000)
    p_hf.add_argument("--content-field", type=str, default="content")
    p_hf.add_argument("--skip", type=int, default=0, help="Number of initial HF rows to skip")

    p_inst = sub.add_parser("hf-instruct", help="Stream standalone Python functions from HF instruct datasets")
    p_inst.add_argument("--dataset", type=str, default="iamtarun/python_code_instructions_18k_alpaca")
    p_inst.add_argument("--code-field", type=str, default="output")
    p_inst.add_argument("--prompt-field", type=str, default="instruction")
    p_inst.add_argument("--out-dir", type=str, default="data/clean_standalone")
    p_inst.add_argument("--max-records", type=int, default=15000)

    args = parser.parse_args()
    if args.cmd == "local":
        ingest_local_directory(Path(args.source_dir), Path(args.out_dir), max_files=args.max_files)
    elif args.cmd == "mbpp":
        ingest_hf_mbpp(Path(args.train_out), Path(args.benchmark_out))
    elif args.cmd == "hf-stream":
        ingest_hf_code_stream(
            dataset_name=args.dataset,
            data_dir=args.data_dir,
            split=args.split,
            file_ext=args.ext,
            output_dir=Path(args.out_dir),
            max_records=args.max_records,
            content_field=args.content_field,
            skip_rows=args.skip,
        )
    elif args.cmd == "hf-instruct":
        ingest_hf_instruct_python(
            dataset_name=args.dataset,
            output_dir=Path(args.out_dir),
            max_records=args.max_records,
            code_field=args.code_field,
            prompt_field=args.prompt_field,
            standalone_only=True,
        )


if __name__ == "__main__":
    main()
