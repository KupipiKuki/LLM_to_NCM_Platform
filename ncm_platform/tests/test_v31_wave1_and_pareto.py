from __future__ import annotations

import json
from pathlib import Path

import html5lib

from benchmarks.compare_models_pareto import RESULTS_DIR, build_pareto_report
from benchmarks.run_local_validation import build_arg_parser, profile_stage_plan
from benchmarks.run_stem_mcq_arc import format_arc_prompt
from training.train_v31_wave1_15b import build_v31_wave1_specs


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_v31_wave1_registries_schema_and_experts() -> None:
    v30_reg = json.loads((ROOT_DIR / "config" / "registry_v30_15b_25gb.json").read_text(encoding="utf-8"))
    v31_lean = json.loads((ROOT_DIR / "config" / "registry_v31_15b_16experts.json").read_text(encoding="utf-8"))
    v31_full = json.loads((ROOT_DIR / "config" / "registry_v31_15b_20experts.json").read_text(encoding="utf-8"))

    v30_names = set(v30_reg["experts"].keys())
    lean_names = set(v31_lean["experts"].keys())
    full_names = set(v31_full["experts"].keys())

    assert float(v31_lean["max_vram_gb"]) == 2.5
    assert float(v31_full["max_vram_gb"]) == 2.5
    assert v31_lean["runtime_version"] == "3.1.0-lean"
    assert v31_full["runtime_version"] == "3.1.0"

    assert len(lean_names) == 16
    assert lean_names - v30_names == {"shell_cli_ops", "devops_config_yaml"}

    wave1_all = {
        "shell_cli_ops",
        "devops_config_yaml",
        "security_sast_hardening",
        "structured_data_extract",
        "bugfix_diff_patch",
        "api_schema_contracts",
    }
    assert len(full_names) == 20
    assert full_names - v30_names == wave1_all

    for reg in (v31_lean, v31_full):
        pool = reg["pools"]["pool_coder_15b"]
        assert pool["quantization"] == "4bit"
        assert pool["adapter_dtype"] == "bfloat16"
        for name, meta in reg["experts"].items():
            assert meta["enabled"] is True
            assert meta["pool"] == "pool_coder_15b"
            assert meta["adapter_path"] == f"checkpoints/coder_15b_instruct/adapters/{name}"


def test_v31_wave1_trainer_specs_and_corpora_exist() -> None:
    specs = build_v31_wave1_specs(ROOT_DIR)
    names = [sp["expert"] for sp in specs]
    assert len(specs) == 6
    assert set(names) == {
        "shell_cli_ops",
        "devops_config_yaml",
        "security_sast_hardening",
        "structured_data_extract",
        "bugfix_diff_patch",
        "api_schema_contracts",
    }
    for sp in specs:
        assert sp["inputs"]
        if (ROOT_DIR / "data" / "train_v6").exists():
            for p in sp["inputs"]:
                assert p.exists(), f"Missing training dataset for {sp['expert']}: {p}"


def test_tier3_and_compare_v31_profiles_registered() -> None:
    assert "tier3_gsm8k_pot" in profile_stage_plan("tier3")
    assert "tier3_stem_mcq_arc" in profile_stage_plan("tier3")
    assert profile_stage_plan("compare_v31") == [
        "pytest",
        "eval_v300_14_experts",
        "eval_v310_lean_16_experts",
        "eval_v310_full_20_experts",
        "zero_pollution",
    ]

    parser = build_arg_parser()
    assert parser.parse_args(["--profile", "tier3"]).profile == "tier3"
    assert parser.parse_args(["--profile", "compare_v31"]).profile == "compare_v31"

    hdr, ans = format_arc_prompt(
        {
            "question": "Which planet is largest?",
            "choices": {"label": ["1", "2", "3", "4"], "text": ["Mars", "Venus", "Jupiter", "Mercury"]},
            "answerKey": "3",
        }
    )
    assert "C. Jupiter" in hdr
    assert hdr.endswith("Reasoning:")
    assert ans == "C"


def test_pareto_report_includes_v30_and_v25_anchor() -> None:
    rep = build_pareto_report(ROOT_DIR / "config" / "registry_v30_15b_25gb.json")
    model_ids = {row["model_id"]: row for row in rep["comparison_matrix"]}

    assert "NCM v3.0.0 (Ensemble Judge)" in model_ids
    assert "NCM v2.5.0 (0.5B Ensemble)" in model_ids
    assert rep["runtime_version"] == "3.0.0"
    assert rep["expert_count"] == 14
    html_text = (RESULTS_DIR / "pareto_model_comparison.html").read_text(encoding="utf-8")
    assert "NCM v3.0.0" in html_text
    html5lib.HTMLParser(strict=True).parse(html_text)


def test_full_include_tier3_flag_and_v31_pareto_report() -> None:
    parser = build_arg_parser()
    parsed = parser.parse_args(["--profile", "full", "--include-tier3"])
    assert parsed.profile == "full"
    assert parsed.include_tier3 is True

    stages = profile_stage_plan("full", include_tier3=True)
    for required in ("eval_60_new", "tier3_gsm8k_pot", "tier3_stem_mcq_arc", "pareto_report"):
        assert required in stages

    rep_v31 = build_pareto_report(ROOT_DIR / "config" / "registry_v31_15b_20experts.json")
    model_ids = {row["model_id"] for row in rep_v31["comparison_matrix"]}
    assert "NCM v3.1.0 (Ensemble Judge)" in model_ids
    assert "NCM v3.0.0 (1.5B 14-Exp Ensemble)" in model_ids
    assert "NCM v2.5.0 (0.5B Ensemble)" in model_ids
    assert rep_v31["runtime_version"] == "3.1.0"
    assert rep_v31["expert_count"] == 20
    assert (RESULTS_DIR / "v310_benchmark_and_pareto_report.json").exists()
