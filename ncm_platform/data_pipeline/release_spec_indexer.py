"""
Release Spec Indexer:
Introspects installed Python libraries or structured JSON skill reference docs
to build an up-to-date allow-list of public symbols, signatures, and doc summaries.
"""
import argparse
import importlib
import inspect
import json
import re
from pathlib import Path
from typing import Dict, List


def snapshot_installed_library(module_name: str, include_submodules: bool = False) -> Dict:
    mod = importlib.import_module(module_name)
    version = getattr(mod, "__version__", "unknown")
    public_symbols: Dict[str, Dict[str, str]] = {}

    def _scan_module(target_mod, prefix: str = ""):
        for name, obj in inspect.getmembers(target_mod):
            if name.startswith("_"):
                continue
            qual_name = f"{prefix}{name}" if prefix else name
            try:
                sig = str(inspect.signature(obj)) if callable(obj) else type(obj).__name__
                doc_lines = (inspect.getdoc(obj) or "").splitlines()[:2]
                public_symbols[qual_name] = {
                    "signature": sig,
                    "summary": " ".join(doc_lines).strip(),
                }
            except (ValueError, TypeError):
                public_symbols[qual_name] = {
                    "signature": "builtin/property",
                    "summary": "",
                }

    _scan_module(mod)

    if include_submodules and hasattr(mod, "__all__"):
        for sub_name in mod.__all__:
            try:
                sub_mod = importlib.import_module(f"{module_name}.{sub_name}")
                _scan_module(sub_mod, prefix=f"{sub_name}.")
            except Exception:
                continue

    return {
        "module": module_name,
        "installed_version": version,
        "symbol_count": len(public_symbols),
        "symbols": public_symbols,
    }


def snapshot_skill_json_docs(skill_dir_or_files: List[Path], domain_label: str = "custom_skill") -> Dict:
    symbols = set()
    token_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
    scanned_files = []

    for p in skill_dir_or_files:
        if p.is_dir():
            json_files = sorted(p.rglob("*.json"))
        elif p.suffix == ".json":
            json_files = [p]
        else:
            json_files = []

        for jf in json_files:
            content = jf.read_text(encoding="utf-8", errors="replace")
            for match in token_re.findall(content):
                symbols.add(match)
            scanned_files.append(jf.name)

    return {
        "module": domain_label,
        "installed_version": "skill_json_reference",
        "source_files": scanned_files,
        "symbol_count": len(symbols),
        "symbols": {s: {"signature": "reference_symbol", "summary": ""} for s in sorted(symbols)},
    }


def main():
    parser = argparse.ArgumentParser(description="Build a current release spec JSON manifest.")
    parser.add_argument("--module", type=str, help="Installed Python module name (e.g., pandas, numpy, scipy)")
    parser.add_argument("--skill-dir", type=str, help="Directory containing JSON skill reference docs")
    parser.add_argument("--submodules", action="store_true", help="Also scan __all__ submodules")
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    args = parser.parse_args()

    if args.module:
        spec = snapshot_installed_library(args.module, include_submodules=args.submodules)
    elif args.skill_dir:
        spec = snapshot_skill_json_docs([Path(args.skill_dir)], domain_label=Path(args.skill_dir).name)
    else:
        raise ValueError("Provide either --module or --skill-dir")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote release spec for '{spec['module']}' ({spec['symbol_count']} symbols) -> {out_path}")


if __name__ == "__main__":
    main()
