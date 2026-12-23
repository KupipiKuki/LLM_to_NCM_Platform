from copy import deepcopy
import hashlib
import json

import pytest

from data_pipeline.stage_skill_examples import stage_examples
from runtime.engine.verifiers import verify_python_candidate
from runtime.io_contract import VERSION, format_io_contract, validate_io_contract
from runtime.visual.intake import validate_intake_record
from training.dataset_collators import load_jsonl_records
from training.specialist_factory import promote_and_freeze_corpus


def example_contract():
    contract_phrase = "Accept a temperature in degC and return a scalar float in K."
    rejected = {"policy": "reject", "behavior": "Raise ValueError for nonfinite input"}
    not_applicable = {"policy": "not_applicable", "behavior": "A numeric scalar cannot be empty"}
    input_port = {
        "name": "degrees", "type": "float", "shape": "scalar", "units": "degC",
        "handling": {
            "missing": {"policy": "reject", "behavior": "Python raises TypeError for an omitted argument"},
            "empty": not_applicable, "none": {"policy": "reject", "behavior": "Raise TypeError"},
            "nan": rejected,
        },
    }
    output = {
        "name": "return", "type": "float", "shape": "scalar", "units": "K",
        "handling": {
            "missing": {"policy": "reject", "behavior": "A successful call must return a value"},
            "empty": not_applicable,
            "none": {"policy": "reject", "behavior": "A successful call returns a number"},
            "nan": {"policy": "reject", "behavior": "No successful result contains NaN"},
        },
    }
    checks = [{"target": "interface", "scenario": "normal", "test": "unit_conversion"}]
    for target in ("inputs.degrees", "outputs.return"):
        for scenario in ("type", "shape", "units", "missing", "none", "nan"):
            checks.append({"target": target, "scenario": scenario, "test": f"{target}.{scenario}"})
    return {
        "standard": VERSION, "interface": "kelvin", "prompt_contract": contract_phrase,
        "environment": {"runtime": "CPython 3.12", "dependencies": {}},
        "inputs": [input_port], "outputs": [output], "errors": "TypeError or ValueError",
        "verification": {
            "status": "passed", "verifier": "test fixture", "evidence": "test contract fixture",
            "checks": checks,
        },
    }


def test_missing_rules_and_verification_do_not_pass():
    contract = example_contract()
    assert "degC" in format_io_contract(contract)
    missing = deepcopy(contract)
    del missing["inputs"][0]["handling"]["none"]
    with pytest.raises(ValueError, match="must specify"):
        validate_io_contract(missing)
    missing = deepcopy(contract)
    missing["verification"]["checks"] = [
        check for check in missing["verification"]["checks"]
        if (check["target"], check["scenario"]) != ("inputs.degrees", "nan")
    ]
    with pytest.raises(ValueError, match=r"inputs.degrees.nan"):
        validate_io_contract(missing)


def test_new_skill_and_dataset_admission_preserve_contract(tmp_path):
    contract = example_contract()
    header = f'def kelvin(degrees):\n    """{contract["prompt_contract"]}"""'
    code = (
        header + "\n    from math import isfinite\n"
        "    if not isfinite(degrees):\n        raise ValueError('nonfinite temperature')\n"
        "    return float(degrees) + 273.15\n"
    )
    assert verify_python_candidate(code, [
        "assert type(kelvin(0)) is float and kelvin(0) == 273.15",
        "def reject(call, error):\n    try:\n        call()\n    except error:\n        return\n    raise AssertionError()",
        "reject(kelvin, TypeError)",
        "reject(lambda: kelvin(None), TypeError)",
        "reject(lambda: kelvin(float('nan')), ValueError)",
    ], timeout_sec=10).tests_passed
    blob = code.encode("utf-8")
    (tmp_path / "example.py").write_bytes(blob)
    selection = {
        "schema_version": 2, "repository": "contract-fixture", "revision": "a" * 40,
        "target_version": "CPython 3.12",
        "entries": [{
            "id": "kelvin", "path": "example.py", "sha256": hashlib.sha256(blob).hexdigest(),
            "use": "training_candidate", "domain": "scimath", "header": header,
            "lineage_group": "temperature", "rights_disposition": "fixture",
            "execution_status": "passed", "evidence_level": "test fixture",
            "io_contract": contract,
        }],
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    packet = tmp_path / "packet"
    assert stage_examples(selection_path, tmp_path, packet)["io_standard"] == VERSION
    row = json.loads((packet / "candidates.jsonl").read_text(encoding="utf-8"))
    assert row["io_contract"] == contract
    harvested = {**row, "source_dataset": "reviewed-dataset"}
    archived_path = tmp_path / "harvested.jsonl"
    archived_path.write_text(json.dumps(harvested) + "\n", encoding="utf-8")
    out = tmp_path / "frozen"
    manifest = promote_and_freeze_corpus(
        archived_path, [], [], out, allowed_harvester_sources={"reviewed-dataset"},
    )
    assert manifest["io_standard"] == VERSION and manifest["counts"]["train"] == 1
    assert load_jsonl_records([out / "train.jsonl"])[0]["io_contract"] == contract

    code_without_excerpt = "def kelvin(degrees):\n    return degrees + 273.15"
    invalid = [
        {**row, "io_contract": None},
        {**row, "header": "def kelvin(degrees):", "full_code": code_without_excerpt},
        {**row, "io_contract": {**contract, "verification": {**contract["verification"], "status": "planned"}}},
    ]
    failure = tmp_path / "rejected"
    with pytest.raises(ValueError, match="No training rows"):
        promote_and_freeze_corpus(None, invalid, [], failure)
    assert not (failure / "train.jsonl").exists()
    rejected = [json.loads(line) for line in (failure / "quarantine.jsonl").read_text().splitlines()]
    assert len(rejected) == 3 and all(row["reason"].startswith("io_contract:") for row in rejected)
    missing_contract = tmp_path / "legacy.jsonl"
    missing_contract.write_text(json.dumps(invalid[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="io_contract"):
        load_jsonl_records([missing_contract])
    assert len(load_jsonl_records([missing_contract], legacy_replay=True)) == 1


def test_visual_intake_requires_verified_contract_for_new_releases():
    asset = {
        "source_id": "fixture", "asset_id": "a", "source_revision": "v1", "creator": "test",
        "related_group_id": "grp", "rights_evidence": "owned", "permitted_uses": ["training"],
        "raw_sha256": "a" * 64, "normalized_sha256": "b" * 64,
        "transformation_lineage": [{"step": "fixture", "tool_version": "1"}], "split": "train",
        "modality_metadata": {"media_type": "image/png"}, "structural_verification_ok": True,
    }
    ok, reasons = validate_intake_record(asset)
    assert not ok and any("io_contract" in reason for reason in reasons)
    assert validate_intake_record(asset, legacy_replay=True)[0]
