"""
Phase 1 Orchestrator for Pool A (`core`, `data`, `scimath`, `grid`, `godot_4_7`):
1. Indexes installed Python release specs (`release_spec_indexer.py`).
2. Checks if local `llama.cpp` server (`http://127.0.0.1:8080/v1`) is reachable.
3. Optionally runs synthetic expansion (`synthetic_expander.py`) and freshness audit (`audit_and_revise.py`).
4. Runs deduplication & benchmark leakage validation (`dedup_and_validate.py`) across `data/raw` & `data/clean`.
5. Prints a Stop Gate 1 Readiness Report comparing each Pool A specialist bucket against the 1,500-record floor.
"""
import argparse
import importlib
import json
from pathlib import Path
import urllib.request
from typing import Dict, List

from data_pipeline.audit_and_revise import audit_only_jsonl, audit_record_by_domain
from data_pipeline.dedup_and_validate import dedup_and_validate_jsonl
from data_pipeline.release_spec_indexer import snapshot_installed_library
from data_pipeline.synthetic_expander import expand_specialist_dataset


POOL_A_SPECIALISTS = [
    ("core", "ncm-py-core", "python", 1500),
    ("data", "ncm-py-data", "python", 1500),
    ("scimath", "ncm-py-scimath", "python", 1500),
    ("grid", "ncm-py-grid", "python", 1500),
    ("godot_4_7", "ncm-godot-4_7", "godot_4_7", 1500),
]

POOL_A_MODULES = ["json", "math", "statistics", "numpy", "scipy", "pandas", "sympy", "pandapower"]
DOMAIN_DEPRECATED = {
    "core": {"iteritems", "np.bool", "np.int", "np.float", "np.object"},
    "data": {"df.append", "iteritems", "np.bool", "np.int", "np.float", "np.object"},
    "scimath": {"iteritems", "np.bool", "np.int", "np.float", "np.object"},
    "grid": {"df.append", "iteritems", "np.bool", "np.int", "np.float", "np.object"},
    "godot_4_7": set(),
}


def check_llama_cpp_health(base_url: str) -> bool:
    url = f"{base_url.rstrip('/')}/models"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=2.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def build_pool_a_release_specs(specs_dir: Path) -> Dict[str, str]:
    specs_dir.mkdir(parents=True, exist_ok=True)
    indexed: Dict[str, str] = {}
    for mod_name in POOL_A_MODULES:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            indexed[mod_name] = "not_installed"
            continue
        spec = snapshot_installed_library(mod_name)
        out_path = specs_dir / f"release_spec_{mod_name}.json"
        out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        indexed[mod_name] = f"v{spec['installed_version']} ({spec['symbol_count']} symbols)"
    return indexed


def run_phase1_pool_a(
    root_dir: Path,
    llama_url: str = "http://127.0.0.1:9931/v1",
    model: str = "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF:Q4_K_M",
    synth_batches: int = 0,
) -> Dict:
    specs_dir = root_dir / "data" / "specs"
    raw_dir = root_dir / "data" / "raw"
    clean_dir = root_dir / "data" / "clean"
    train_dir = root_dir / "data" / "train"
    bench_dir = root_dir / "benchmarks"
    prompts_path = root_dir / "prompts" / "pool_a_expansion_prompts.json"

    for d in (specs_dir, raw_dir, clean_dir, train_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=== [Phase 1.1] Indexing Installed Python Release Specs ===")
    spec_summary = build_pool_a_release_specs(specs_dir)
    for mod, info in spec_summary.items():
        print(f"  - {mod:12s}: {info}")

    llama_live = check_llama_cpp_health(llama_url)
    print(f"\n=== [Phase 1.2] Local llama.cpp Server ({llama_url}) ===")
    print(f"  Status: {'ONLINE' if llama_live else 'OFFLINE (skipping LLM expansion/revision)'}")

    if llama_live and synth_batches > 0:
        print(f"\n=== [Phase 1.3] Running Synthetic Expansion ({synth_batches} batches/specialist) ===")
        for dom, spec_name, _, _ in POOL_A_SPECIALISTS:
            expand_specialist_dataset(
                prompts_json=prompts_path,
                specialist=spec_name,
                output_jsonl=clean_dir / f"{dom}_synth.jsonl",
                batches=synth_batches,
                model=model,
                base_url=llama_url,
            )

    held_out = sorted(bench_dir.glob("*.jsonl"))
    print(f"\n=== [Phase 1.4] Auditing, Deduplicating & Checking Stop Gate 1 Readiness ===")
    readiness: Dict[str, Dict] = {}
    all_ready = True

    for dom, _, audit_dom, target_min in POOL_A_SPECIALISTS:
        candidates: List[Path] = []
        for folder in (raw_dir, clean_dir):
            candidates.extend(
                p for p in sorted(folder.glob(f"*{dom}*.jsonl")) if not p.name.endswith("_dedup.jsonl")
            )
        if dom == "core" and (raw_dir / "mbpp_train.jsonl").exists():
            candidates.append(raw_dir / "mbpp_train.jsonl")

        out_train = train_dir / f"pool_a_{dom}.jsonl"
        if not candidates:
            readiness[dom] = {"records": 0, "target": target_min, "ready": False, "fresh_ratio": 0.0}
            all_ready = False
            continue

        dedup_tmp = clean_dir / f"pool_a_{dom}_dedup.jsonl"
        stale_out = root_dir / "data" / "stale" / f"pool_a_{dom}_stale.jsonl"
        stale_out.parent.mkdir(parents=True, exist_ok=True)

        dedup_and_validate_jsonl(
            input_files=candidates,
            output_jsonl=dedup_tmp,
            held_out_benchmarks=held_out,
        )

        dep_set = DOMAIN_DEPRECATED.get(dom, set())
        fresh_count = 0
        stale_count = 0
        with (
            open(dedup_tmp, "r", encoding="utf-8") as fin,
            open(out_train, "w", encoding="utf-8") as ftrain,
            open(stale_out, "w", encoding="utf-8") as fstale,
        ):
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                st, rsn = audit_record_by_domain(
                    rec,
                    domain=audit_dom,
                    deprecated_symbols=dep_set,
                    run_strict_deprecation_check=(audit_dom == "python"),
                )
                if st == "FRESH":
                    ftrain.write(json.dumps(rec) + "\n")
                    fresh_count += 1
                else:
                    rec["audit_status"] = st
                    rec["audit_reasons"] = rsn
                    fstale.write(json.dumps(rec) + "\n")
                    stale_count += 1

        total_seen = fresh_count + stale_count
        fresh_ratio = fresh_count / max(1, total_seen)
        ready = fresh_count >= target_min
        if not ready:
            all_ready = False
        readiness[dom] = {
            "records": fresh_count,
            "stale": stale_count,
            "target": target_min,
            "fresh_ratio": round(fresh_ratio, 4),
            "ready": ready,
        }

    print("\n=== STOP GATE 1 READINESS REPORT (POOL A) ===")
    for dom, info in readiness.items():
        flag = "READY" if info["ready"] else "NEEDS DATA"
        print(
            f"  {dom:10s} | {info['records']:5d} / {info['target']} fresh "
            f"(stale={info.get('stale', 0):3d}, clean={info['fresh_ratio']*100:5.1f}%) | [{flag}]"
        )

    return {"specs": spec_summary, "llama_online": llama_live, "readiness": readiness, "stop_gate_1_passed": all_ready}


def main():
    parser = argparse.ArgumentParser(description="Run Pool A Phase 1 dataset readiness pipeline.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--llama-url", type=str, default="http://127.0.0.1:9931/v1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct-GGUF:Q4_K_M")
    parser.add_argument("--synth-batches", type=int, default=0, help="Synthetic batches per specialist when llama.cpp is online")
    args = parser.parse_args()

    run_phase1_pool_a(
        root_dir=Path(args.root).resolve(),
        llama_url=args.llama_url,
        model=args.model,
        synth_batches=args.synth_batches,
    )


if __name__ == "__main__":
    main()
