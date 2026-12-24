"""Exercise verified Grid lesson retrieval on independent development fixtures."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from fastapi.testclient import TestClient

from runtime.engine.verifiers import verify_python_candidate
from runtime.server.api import create_app
from runtime.telemetry.grid_recovery import lesson_provenance


SOURCE_FAMILY = "development:phase-sensor-envelope"
FRESH_FAMILY = "development:relay-residual-scale"
SOURCE_PREFIX = (
    'def phase_sensor_peak(samples):\n'
    '    """Return the greatest magnitude of the complex phase sensor readings as a float."""\n'
    '    readings = [complex(value) for value in samples]\n'
)
SOURCE_SUFFIX = "    return float(peak)\n"
SOURCE_TESTS = [
    "assert phase_sensor_peak([3+4j, -8j, 1]) == 8.0",
    "assert phase_sensor_peak([]) == 0.0",
]
FRESH_PREFIX = (
    'def relay_residual_peak_amps(sampled_ka):\n'
    '    """Return the peak magnitude of residual-current phasors in amperes as a float."""\n'
    '    readings = [complex(value) for value in sampled_ka]\n'
)
DOCUMENTED_PREFIX = (
    'def relay_residual_peak_amps(sampled_ka: list[complex]) -> float:\n'
    '    """Receive a list of complex residual-current phasors in kiloamperes.\n'
    '    Set peak to the largest individual phasor magnitude in kiloamperes.\n'
    '    An empty list has peak 0.0. The return value is a float in amperes.\n'
    '    """\n'
    '    readings = [complex(value) for value in sampled_ka]\n'
)
BUILTIN_DOCS_PREFIX = DOCUMENTED_PREFIX.replace(
    '    """\n    readings',
    '    Python abs takes one value. With a complex value it gives the magnitude.\n'
    '    Python max accepts a default value for an empty iterable.\n'
    '    """\n    readings',
)
FRESH_SUFFIX = "    return float(peak * 1000.0)\n"
FRESH_TESTS = [
    "assert abs(relay_residual_peak_amps([0.03+0.04j, -0.08j, 0.01]) - 80.0) < 1e-9",
    "assert relay_residual_peak_amps([]) == 0.0",
    "assert relay_residual_peak_amps([3j]) == 3000.0",
]
BROKEN = "    peak = max(readings, default=0.0)\n"
REPAIRED = "    peak = max((abs(value) for value in readings), default=0.0)\n"


def grade(code, unit_tests, **_):
    return verify_python_candidate(code, unit_tests, timeout_sec=12.0)


def verified_reference(pkg):
    manifest = pkg / "qaqc/reports/v321_artifact_manifest.json"
    path = pkg / "scripts/verify_artifacts_manifest.py"
    spec = importlib.util.spec_from_file_location("verify_grid_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.verify_manifest(manifest, root_dir=pkg)
    if not result["ok"] or result["checked_artifacts"] != 58:
        raise ValueError(f"Reference artifact verification failed: {result}")
    registry = json.loads((pkg / "config/registry_v32_15b_27experts.json").read_bytes())
    for pool in registry["pools"].values():
        pool["base_model"] = str((pkg / pool["base_model"]).resolve(strict=True))
    for expert in registry["experts"].values():
        expert["adapter_path"] = str((pkg / expert["adapter_path"]).resolve(strict=True))
    return registry, result["checked_artifacts"]


def run(reference_root, db, compare_contracts=False):
    registry, checked = verified_reference(reference_root / "ncm_platform")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        NCM_BENCHMARK_MODE="1", NCM_GRID_LESSONS_DB=str(db),
    )
    fresh_broken = grade(FRESH_PREFIX + BROKEN + FRESH_SUFFIX, FRESH_TESTS)
    fresh_control = grade(FRESH_PREFIX + REPAIRED + FRESH_SUFFIX, FRESH_TESTS)
    source_broken = grade(SOURCE_PREFIX + BROKEN + SOURCE_SUFFIX, SOURCE_TESTS)
    if fresh_broken.tests_passed or not fresh_control.tests_passed:
        raise ValueError("Fresh development fixture did not distinguish the repair")

    with tempfile.TemporaryDirectory(prefix="ncm-grid-lesson-dev-") as scratch:
        work = Path(scratch)
        registry_path = work / "registry.json"
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        app = create_app(registry_path=str(registry_path), knowledge_db_path=str(work / "serving.db"))
        with TestClient(app) as client:
            health = client.get("/health").json()
            if not health["ready"] or health["device"] != "cuda" or len(health["loaded_experts"]) != 27:
                raise ValueError(f"Expected the 27-expert GPU reference: {health}")
            state = app.state.grid_lesson_recovery
            provenance = lesson_provenance(app.state.registry, "grid")
            if not provenance:
                raise ValueError("Cannot identify the running Grid adapter")
            lesson = state.store.record_verified_repair(
                domain="grid", family_id=SOURCE_FAMILY,
                before_code=SOURCE_PREFIX + BROKEN + SOURCE_SUFFIX,
                after_code=SOURCE_PREFIX + REPAIRED + SOURCE_SUFFIX,
                unit_tests=SOURCE_TESTS, source_provenance=provenance, verifier_fn=grade,
            )
            if not lesson["accepted"]:
                raise ValueError(f"Lesson failed independent verification: {lesson}")
            state.store.freeze_family_splits(eval_families={FRESH_FAMILY}, eval_ratio=0.0)
            print(json.dumps({"recorded_lesson": lesson["lesson_id"]}), flush=True)

            def evaluate(expert, failure=None, family=FRESH_FAMILY, prefix=FRESH_PREFIX):
                req = {"expert": expert, "prefix_code": prefix, "suffix_code": FRESH_SUFFIX,
                       "unit_tests": FRESH_TESTS, "temperature": 0, "num_candidates": 1,
                       "enable_branching": False}
                if failure is not None:
                    req.update(lesson_failure=failure, lesson_family_id=family)
                start = perf_counter()
                response = client.post("/v1/ncm/infill", json=req)
                response.raise_for_status()
                data = response.json()
                code = data["code"]
                replay = grade(code, FRESH_TESTS)
                row = {
                    "expert": data["executed_expert"],
                    "passed": replay.ast_valid and replay.tests_passed,
                    "error": replay.error,
                    "prefix_suffix_preserved": code.startswith(prefix) and code.endswith(FRESH_SUFFIX),
                    "lesson_id": response.headers.get("X-NCM-Lesson-Id"),
                    "added_prompt_tokens": int(response.headers.get("X-NCM-Lesson-Tokens", 0)),
                    "request_and_verifier_ms": round((perf_counter() - start) * 1000, 2),
                }
                if compare_contracts:
                    row["generated_middle"] = (
                        code[len(prefix):-len(FRESH_SUFFIX)] if row["prefix_suffix_preserved"] else None
                    )
                    row["per_check"] = {
                        label: grade(code, [assertion]).tests_passed
                        for label, assertion in zip(("nonempty", "empty", "single"), FRESH_TESTS)
                    }
                print(json.dumps(row), flush=True)
                return row

            baseline = evaluate("grid")
            augmented = evaluate("grid", fresh_broken.error)
            core = evaluate("core", fresh_broken.error)
            assert baseline["lesson_id"] is None and core["lesson_id"] is None
            assert augmented["lesson_id"] == lesson["lesson_id"] and augmented["added_prompt_tokens"] > 0
            assert all(row["prefix_suffix_preserved"] for row in (baseline, augmented, core))
            comparisons = {}
            if compare_contracts:
                comparisons = {
                    "explicit_contract": evaluate("grid", prefix=DOCUMENTED_PREFIX),
                    "explicit_contract_and_lesson": evaluate("grid", fresh_broken.error, prefix=DOCUMENTED_PREFIX),
                    "explicit_contract_and_builtin_docs": evaluate("grid", prefix=BUILTIN_DOCS_PREFIX),
                }
                assert all(row["prefix_suffix_preserved"] for row in comparisons.values())
            return {
                "verified_artifacts": checked, "lesson_id": lesson["lesson_id"], "lesson_family": SOURCE_FAMILY,
                "lesson_source_failure": source_broken.error, "lesson_correction_verified": True,
                "fresh_family": FRESH_FAMILY, "fresh_control_verified": True,
                "baseline": baseline, "with_lesson": augmented, "core_scope_control": core,
                "contract_comparisons": comparisons,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare-contracts", action="store_true")
    args = parser.parse_args()
    reference = args.reference_root.resolve(strict=True)
    db, out = args.db.resolve(), args.out.resolve()
    if db.is_relative_to(reference) or out.is_relative_to(reference):
        parser.error("Keep the lesson database and report outside the reference worktree")
    if out.exists():
        parser.error("Report already exists")
    result = run(reference, db, compare_contracts=args.compare_contracts)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
