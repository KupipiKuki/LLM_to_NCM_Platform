"""
Held-Out Benchmark Evaluator (Stop Gates 3 & 5):
Evaluates a registered NCM specialist on a benchmark `.jsonl` suite using Greedy (T=0.0)
and Best-of-N (T=0.6) sandbox selection, reporting syntax rate, Pass@1, median latency, and VRAM.
"""
import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.loader import NCMModelRegistry


def evaluate_specialist_benchmark(
    registry_path: Path,
    expert_name: str,
    benchmark_jsonl: Path,
    num_candidates: int = 4,
    temperature: float = 0.6,
    device: str = "auto",
) -> Dict:
    reg = NCMModelRegistry(str(registry_path), device=None if device == "auto" else device)
    reg.load_all(skip_missing_experts=True)
    engine = NCMInferenceEngine(reg)

    tasks = [json.loads(l) for l in benchmark_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ast_passes = 0
    test_passes = 0
    latencies: List[float] = []

    for task in tasks:
        cond = engine.pack_header_condition(expert_name, task["header"], num_candidates=num_candidates)
        res = engine.generate_candidates(
            expert_name=expert_name,
            cond_tokens=cond,
            unit_tests=task.get("unit_tests"),
            required_selectors=task.get("required_selectors"),
            temperature=temperature,
        )
        if res.ast_valid:
            ast_passes += 1
        if res.ast_valid and res.tests_passed:
            test_passes += 1
        latencies.append(res.latency_ms)

    n = max(1, len(tasks))
    report = {
        "expert": expert_name,
        "tasks": len(tasks),
        "num_candidates": num_candidates,
        "temperature": temperature,
        "syntax_valid_rate": round(ast_passes / n, 4),
        "pass_at_1": round(test_passes / n, 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "memory_gb": round(reg.get_memory_footprint_gb(), 4),
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate an NCM specialist on held-out benchmarks.")
    parser.add_argument("--registry", type=str, default="config/registry.json")
    parser.add_argument("--expert", type=str, required=True)
    parser.add_argument("--benchmark", type=str, required=True)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    evaluate_specialist_benchmark(
        registry_path=Path(args.registry),
        expert_name=args.expert,
        benchmark_jsonl=Path(args.benchmark),
        num_candidates=args.num_candidates,
        temperature=args.temperature,
        device=args.device,
    )


if __name__ == "__main__":
    main()
