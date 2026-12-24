"""Regression tests for all 4 Sol pilot review findings."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

_NCM_ROOT = Path(__file__).resolve().parents[1]
if str(_NCM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NCM_ROOT))

from benchmarks.run_backbone_pilot_eval import (
    clustered_case_paired_test,
    evaluate_domain_blind,
    validate_blind_cases,
    verify_two_adapter_alternation_and_reload,
)
from benchmarks.run_gpt_oss_arm import attach_expert_mask_hooks
from benchmarks.run_qualification_api_soak import (
    SOAK_FIXTURES,
    assert_promoted_verifier_posture,
    evaluate_soak_gates,
)
from runtime.engine.hf_backbone_utils import (
    _NoMmapSafeOpen,
    _streaming_safetensors_load_if_needed,
)
from runtime.engine.loader import LatentPoolSpec, NCMModelRegistry
from runtime.engine.models import NCMConfig


def test_finding1_blind_eval_never_passes_hidden_tests_to_selection():
    """Hidden assertions must NEVER enter generate_candidates; they grade only the selected artifact."""
    seen_selection_tests = []

    class _FakeEngine:
        def pack_header_condition(self, domain, header, num_candidates=4):
            return SimpleNamespace(prompt_text=header, prefix_text=header, num_candidates=num_candidates)

        def generate_candidates(self, domain, cond, unit_tests=None, enable_branching=False, **kwargs):
            seen_selection_tests.append(list(unit_tests or []))
            # Return code that passes public test (x=2 -> 4) but FAILS hidden test (x=3 -> 9)
            code = "def sq(x: int) -> int:\n    return 4\n"
            return SimpleNamespace(
                code=code,
                ast_valid=True,
                tests_passed=True,
                error=None,
                candidate_index=0,
                executed_expert=domain,
            )

    cases = [{
        "id": "BLIND-001",
        "domain": "data",
        "header": "def sq(x: int) -> int:",
        "public_unit_tests": ["assert sq(2) == 4"],
        "hidden_unit_tests": ["assert sq(3) == 9"],
    }]

    res = evaluate_domain_blind(_FakeEngine(), "data", cases, num_candidates=4, seed=42, blind_post_selection=True)
    assert seen_selection_tests == [["assert sq(2) == 4"]]
    assert res["public_selection_pass"] == 1
    assert res["selected_hidden_pass"] == 0
    assert res["selection_mode"] == "public_only_post_selection_hidden_grade"


def test_finding2_loader_revision_and_tokenizer_flag_trigger_reload(tmp_path):
    """Same revision reuses backbone in-place; changed revision or fix_mistral_regex forces full reload."""
    reg_file = tmp_path / "reg.json"
    reg_file.write_text('{"pools": {}, "experts": {}}', encoding="utf-8")
    reg = NCMModelRegistry(str(reg_file), device="cpu")
    cfg = NCMConfig(domain_name="p", seq_len=512, vocab_size=100, scales=(2, 4), dim=64)
    reg.pools["p"] = LatentPoolSpec(
        pool_id="p",
        tokenizer=None,
        tokenizer_sha256="hf",
        vq_model=None,
        vq_sha256="hf",
        vq_config=cfg,
        backend="hf_lora",
        hf_model=object(),
        base_model_id="org/model",
        revision="rev_aaa",
        fix_mistral_regex=False,
        adapter_dtype="bfloat16",
        quantization="4bit",
    )

    same_cfg = {
        "p": {
            "backend": "hf_lora",
            "base_model": "org/model",
            "revision": "rev_aaa",
            "fix_mistral_regex": False,
            "adapter_dtype": "bfloat16",
            "quantization": "4bit",
            "seq_len": 512,
        }
    }
    assert reg._can_reload_hf_lora_in_place(same_cfg) is True

    changed_rev = {"p": {**same_cfg["p"], "revision": "rev_bbb"}}
    assert reg._can_reload_hf_lora_in_place(changed_rev) is False

    changed_tok = {"p": {**same_cfg["p"], "fix_mistral_regex": True}}
    assert reg._can_reload_hf_lora_in_place(changed_tok) is False


def test_finding3_reload_check_separates_identity_and_functional():
    """If post-reload regex fails, identity_ok is True but functional_ok and overall ok MUST be False."""
    fake_model = SimpleNamespace(peft_config={"regex_parsing": {}, "data": {}}, active_adapter="regex_parsing")
    fake_pool = SimpleNamespace(hf_model=fake_model)

    class _FakeRegistry:
        registry_path = Path("fake.json")
        pools = {"pilot_pool": fake_pool}
        reloaded = False

        def reload_from_path(self, _p):
            self.reloaded = True

    reg = _FakeRegistry()

    class _FakeEngine:
        def pack_header_condition(self, dom, hdr, num_candidates=1):
            return SimpleNamespace(dom=dom, hdr=hdr)

        def generate_candidates(self, dom, cond, unit_tests=None, temperature=0.0, enable_branching=False):
            # Pass pre-reload for both; fail post-reload for regex_parsing
            passed = not (reg.reloaded and dom == "regex_parsing")
            return SimpleNamespace(
                executed_expert=dom,
                ast_valid=True,
                tests_passed=passed,
            )

    rx_cases = [{"id": "RX-1", "header": "def r():", "unit_tests": ["assert True"]}]
    data_cases = [{"id": "DT-1", "header": "def d():", "unit_tests": ["assert True"]}]
    res = verify_two_adapter_alternation_and_reload(reg, _FakeEngine(), rx_cases, data_cases)

    assert res["identity_ok"] is True
    assert res["pre_reload_regex_passed"] is True
    assert res["pre_reload_data_passed"] is True
    assert res["post_reload_regex_passed"] is False
    assert res["functional_ok"] is False
    assert res["ok"] is False


def test_finding4_gpt_oss_router_mask_excludes_masked_experts():
    """Masked experts must be completely excluded from router_indices even when raw logits are highest."""
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter

    cfg = SimpleNamespace(num_experts_per_tok=4, num_local_experts=32, hidden_size=16)

    class _TinyWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = GptOssTopKRouter(cfg)
            with torch.no_grad():
                self.router.weight.zero_()
                self.router.bias.zero_()
                # Force experts 0, 1, 2, 3 to have overwhelming raw logits
                self.router.bias[0:4] = 100.0
                self.router.bias[4:8] = 10.0

    model = _TinyWrapper()
    x = torch.randn(5, 16)

    # Unmasked: experts 0..3 must be selected
    _, scores_before, idx_before = model.router(x)
    assert set(idx_before[0].tolist()) == {0, 1, 2, 3}

    # Masked: exclude 0, 1, 2, 3 -> dispatched indices MUST NOT contain any of {0, 1, 2, 3}
    hooks = attach_expert_mask_hooks(model, {"router": [0, 1, 2, 3]})
    try:
        logits_after, scores_after, idx_after = model.router(x)
        dispatched = set(idx_after.reshape(-1).tolist())
        assert dispatched.isdisjoint({0, 1, 2, 3}), f"Masked experts leaked into dispatch: {dispatched}"
        assert dispatched == {4, 5, 6, 7}
        assert torch.allclose(scores_after.sum(dim=-1), torch.ones(5), atol=1e-5)
        assert torch.isneginf(logits_after[:, 0:4]).all()
    finally:
        for h in hooks:
            h.remove()


def test_qualification_malformed_blind_case_fails_at_startup():
    """Blind mode must fail fast if any case lacks non-empty hidden_unit_tests (no silent fallback)."""
    malformed = [
        {
            "id": "BAD-001",
            "domain": "data",
            "header": "def f(x: int) -> int:",
            "public_unit_tests": ["assert f(1) == 1"],
            "hidden_unit_tests": [],
        }
    ]
    with pytest.raises(ValueError, match="BAD-001"):
        validate_blind_cases(malformed, "data")

    with pytest.raises(ValueError, match="BAD-001"):
        evaluate_domain_blind(MagicMock(), "data", malformed, blind_post_selection=True)


def test_qualification_clustered_case_paired_test_reproduces_sol_check():
    """2 unique discordant wins repeated across 3 seeds (=6 pooled wins) must yield case-level p=0.50."""
    def _mk_runs(extra_wins):
        runs = []
        for s in (42, 137, 271):
            rows = []
            for i in range(18):
                cid = f"RX-{i:02d}"
                passed = (i < 5) or (cid in extra_wins)
                rows.append({"id": cid, "selected_hidden_pass": passed})
            runs.append({"seed": s, "cases": rows})
        return runs

    ctrl_runs = _mk_runs(set())
    arm_runs = _mk_runs({"RX-05", "RX-06"})
    res = clustered_case_paired_test(arm_runs, ctrl_runs)
    assert res["n_unique_cases"] == 18
    assert res["case_wins"] == 2
    assert res["case_regressions"] == 0
    assert res["case_ties"] == 16
    assert res["sign_flip_p_value"] == 0.5
    assert abs(res["mean_delta_pp"] - round((2 / 18) * 100.0, 2)) < 1e-6


def test_soak_nommap_safe_open_matches_safetensors_bit_for_bit(tmp_path):
    """Streaming non-mmap safetensors reader must match safetensors.safe_open bit-for-bit."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    sf_path = tmp_path / "sample.safetensors"
    orig = {
        "w_bf16": torch.randn(4, 8, dtype=torch.bfloat16),
        "w_f32": torch.randn(3, 5, dtype=torch.float32),
        "scalar": torch.tensor(3.5, dtype=torch.bfloat16),
    }
    save_file(orig, str(sf_path), metadata={"format": "pt"})

    with safe_open(str(sf_path), framework="pt", device="cpu") as ref, _NoMmapSafeOpen(str(sf_path)) as custom:
        assert set(custom.keys()) == set(ref.keys())
        assert custom.metadata() == ref.metadata()
        for k in ref.keys():
            t_ref = ref.get_tensor(k)
            t_cus = custom.get_tensor(k)
            assert t_cus.dtype == t_ref.dtype
            assert t_cus.shape == t_ref.shape
            assert torch.equal(t_cus, t_ref)


def test_soak_startup_verifier_posture_fails_fast():
    """Soak must fail fast if bwrap_verify_enabled is False or benchmark_mode is True."""
    with pytest.raises(RuntimeError, match="bwrap_verify_enabled"):
        assert_promoted_verifier_posture({"runtime_posture": {"bwrap_verify_enabled": False, "benchmark_mode": False}})
    with pytest.raises(RuntimeError, match="benchmark_mode"):
        assert_promoted_verifier_posture({"runtime_posture": {"bwrap_verify_enabled": True, "benchmark_mode": True}})
    ok = assert_promoted_verifier_posture({"runtime_posture": {"bwrap_verify_enabled": True, "benchmark_mode": False}})
    assert ok["bwrap_verify_enabled"] is True and ok["benchmark_mode"] is False


def test_soak_gates_enforce_turn_counts_valid_telemetry_and_incumbent_retention():
    """Soak gate evaluator must reject incomplete turns, invalid telemetry, or non-incumbent recovery."""
    base_kwargs = dict(
        expected_soak_turns=16,
        turns=[{"route_correct": True} for _ in range(16)],
        telemetry={
            "n_samples": 100,
            "invalid_vram_samples": 0,
            "invalid_rss_samples": 0,
            "peak_device_vram_mib": 11000.0,
            "peak_combined_rss_mib": 6500.0,
        },
        posture={"bwrap_verify_enabled": True, "benchmark_mode": False},
        http_errors=0,
        p50_e2e_s=18.0,
        p95_e2e_s=32.0,
        reload_result={"http_status": 200, "registry_sha256_match": True, "vram_drift_mib": -2.0},
        pre_reload_det=[{"tests_passed": True} for _ in SOAK_FIXTURES],
        post_reload_det=[{"tests_passed": True} for _ in SOAK_FIXTURES],
        recovery_result={
            "http_status": 200,
            "selected_candidate": "incumbent",
            "tests_passed": True,
            "selected_passed_recovery_assertions": True,
        },
    )
    assert evaluate_soak_gates(**base_kwargs)["all_soak_gates_passed"] is True

    # Incomplete turn count must fail
    bad_turns = dict(base_kwargs, turns=[{"route_correct": True} for _ in range(15)])
    g1 = evaluate_soak_gates(**bad_turns)
    assert g1["complete_turn_count"] is False and g1["all_soak_gates_passed"] is False

    # Invalid telemetry must fail
    bad_tel = dict(base_kwargs, telemetry={**base_kwargs["telemetry"], "invalid_vram_samples": 1})
    g2 = evaluate_soak_gates(**bad_tel)
    assert g2["valid_memory_telemetry"] is False and g2["all_soak_gates_passed"] is False

    # Non-incumbent recovery selection must fail
    bad_rec = dict(base_kwargs, recovery_result={**base_kwargs["recovery_result"], "selected_candidate": "new_recovery_candidate"})
    g3 = evaluate_soak_gates(**bad_rec)
    assert g3["recovery_incumbent_retained"] is False and g3["all_soak_gates_passed"] is False


def test_soak_nommap_safe_open_rejects_truncated_tensor_read(tmp_path):
    """Truncated safetensors file must fail closed with EOFError instead of returning zero-filled buffer."""
    from safetensors.torch import save_file

    sf_path = tmp_path / "trunc.safetensors"
    save_file({"w": torch.ones(8, 8, dtype=torch.float32)}, str(sf_path))
    raw = sf_path.read_bytes()
    # Truncate the last 16 bytes of tensor payload
    sf_path.write_bytes(raw[:-16])

    with _NoMmapSafeOpen(str(sf_path)) as reader:
        with pytest.raises(EOFError, match="Truncated tensor read"):
            reader.get_tensor("w")


def test_soak_streaming_loader_serializes_concurrent_safe_open_patch(monkeypatch):
    """Concurrent calls to _streaming_safetensors_load_if_needed must serialize and restore safe_open cleanly."""
    import threading
    import time
    import transformers.modeling_utils as mu

    monkeypatch.setattr("runtime.engine.hf_backbone_utils.os.name", "nt")
    monkeypatch.setenv("NCM_DISABLE_SAFETENSORS_MMAP", "1")
    orig_safe_open = mu.safe_open
    active_inside = []
    overlap_detected = False

    def _worker():
        nonlocal overlap_detected
        with _streaming_safetensors_load_if_needed("4bit"):
            assert mu.safe_open is _NoMmapSafeOpen
            active_inside.append(1)
            if len(active_inside) > 1:
                overlap_detected = True
            time.sleep(0.05)
            active_inside.pop()

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert overlap_detected is False
    assert mu.safe_open is orig_safe_open
