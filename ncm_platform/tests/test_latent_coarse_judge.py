"""Focused Unit & Latency Tests for Track 2: LatentCoarseJudge & Pre-Sandbox Candidate Pruning."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runtime.engine.latent_coarse_judge import (  # noqa: E402
    calibrate_recall_first_threshold,
    dedupe_and_prune_before_sandbox,
    prune_candidates_recall_first,
)


def test_pre_sandbox_dedupe_and_syntax_pruning_zero_loss() -> None:
    cands = [
        "def f(x):\n    return x + 1\n",
        "def f(x):\n    return x + 1\n",     # exact byte-identical duplicate of 0
        "def f(x):\n    return [x + 1",      # SyntaxError
        "",                                  # empty
        "def f(x):\n    return x + 2\n",     # distinct valid candidate
    ]
    plan = dedupe_and_prune_before_sandbox(cands)
    assert plan.unique_valid_indices == [0, 4]
    assert plan.duplicate_to_canonical == {1: 0}
    assert set(plan.syntax_invalid_errors.keys()) == {2, 3}
    assert plan.pruned_count == 3
    assert plan.prune_ratio == 0.6


def test_pre_sandbox_dedupe_preserves_whitespace_sensitive_multiline_literals(monkeypatch) -> None:
    """Two functions differing only by trailing spaces inside a multiline string literal
    must NOT be deduplicated and must receive independent verification results."""
    import runtime.engine.verifiers as ver_mod

    cand_with_spaces = 'def render():\n    return """alpha  \nbeta"""\n'
    cand_no_spaces = 'def render():\n    return """alpha\nbeta"""\n'
    plan = dedupe_and_prune_before_sandbox([cand_with_spaces, cand_no_spaces])
    assert plan.unique_valid_indices == [0, 1]
    assert plan.duplicate_to_canonical == {}

    calls = []

    def fake_verify_single(code: str, unit_tests=None, timeout_sec: float = 2.0):
        calls.append(code)
        passed = "alpha  \nbeta" in code
        return ver_mod.VerificationResult(
            ast_valid=True,
            tests_passed=passed,
            error=None if passed else "AssertionError",
        )

    monkeypatch.setenv("NCM_BWRAP_VERIFY", "1")
    monkeypatch.setattr(ver_mod, "verify_python_candidate", fake_verify_single)

    out = ver_mod.verify_python_candidates_batch(
        [cand_with_spaces, cand_no_spaces],
        unit_tests=['assert render() == "alpha  \\nbeta"'],
    )
    assert len(calls) == 2
    assert out[0].tests_passed is True
    assert out[1].tests_passed is False


def test_recall_first_calibration_and_min_survivors_floor() -> None:
    # 10 failing trajectories (low scores 0.05..0.35) + 10 passing trajectories (high scores 0.65..0.95)
    probs = [0.05, 0.08, 0.12, 0.15, 0.18, 0.22, 0.25, 0.28, 0.31, 0.35] + [
        0.65, 0.70, 0.72, 0.75, 0.80, 0.82, 0.85, 0.88, 0.91, 0.95
    ]
    labels = [False] * 10 + [True] * 10
    cal = calibrate_recall_first_threshold(probs, labels, target_recall=0.98, min_prune_rate_gate=0.40)
    assert cal["recall"] >= 0.98
    assert cal["prune_rate"] >= 0.40
    assert cal["auroc"] == 1.0
    assert cal["stop_gate_2_passed"] is True

    # Normal pruning drops doomed candidates while keeping winners
    surv, pruned = prune_candidates_recall_first([0.1, 0.9, 0.2, 0.8], tau_prune=0.5, min_survivors=2)
    assert surv == [1, 3]
    assert pruned == [0, 2]

    # Hard safety floor: min_survivors=2 enforced even when all scores < tau_prune
    surv_floor, pruned_floor = prune_candidates_recall_first([0.05, 0.12, 0.09, 0.02], tau_prune=0.8, min_survivors=2)
    assert len(surv_floor) == 2
    assert surv_floor == [1, 2]
    assert pruned_floor == [0, 3]


def test_latent_coarse_judge_forward_param_budget_and_latency() -> None:
    torch = pytest.importorskip("torch")
    from runtime.engine.latent_coarse_judge import LatentCoarseJudge

    model = LatentCoarseJudge(d_model=256, nhead=4, num_layers=2, dim_feedforward=1024, num_experts=27)
    model.eval()
    n_params = model.parameter_count()
    # Plan budget: ~1.5M parameters (~5-7 MB FP32)
    assert 1_000_000 <= n_params <= 2_200_000

    z_l4 = torch.randn(4, 16, 256)
    cond = torch.randn(4, 256)
    ent = torch.randn(4, 2)
    with torch.inference_mode():
        # Warmup
        _ = model(z_l4, cond_emb=cond, level_entropy=ent)
        t0 = time.perf_counter()
        out = model(z_l4, cond_emb=cond, level_entropy=ent)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert out["pass_prob"].shape == (4,)
    assert out["ast_logit"].shape == (4,)
    assert out["router_logits"].shape == (4, 27)
    assert bool(((out["pass_prob"] >= 0.0) & (out["pass_prob"] <= 1.0)).all())
    assert elapsed_ms < 50.0  # fast CPU forward pass (<1ms on GPU)


def test_bwrap_batch_verifier_deduplicates_redundant_calls(monkeypatch) -> None:
    import runtime.engine.verifiers as ver_mod

    calls = []

    def fake_verify_single(code: str, unit_tests=None, timeout_sec: float = 2.0):
        calls.append(code)
        return ver_mod.VerificationResult(ast_valid=True, tests_passed=True, error=None)

    monkeypatch.setenv("NCM_BWRAP_VERIFY", "1")
    monkeypatch.setattr(ver_mod, "verify_python_candidate", fake_verify_single)

    cands = [
        "def f(x):\n    return x + 1\n",
        "def f(x):\n    return x + 1\n",
        "def f(x):\n    return x + 1\n",
        "def f(x):\n    return x + 2\n",
    ]
    out = ver_mod.verify_python_candidates_batch(cands, unit_tests=["assert f(1) == 2"])
    assert len(out) == 4
    assert all(r.ast_valid and r.tests_passed for r in out)
    # 4 candidates (3 byte-identical + 1 distinct) -> only 2 unique bwrap calls (50% fewer container spawns)
    assert len(calls) == 2


def test_train_calibrate_save_and_load_coarse_judge(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from runtime.engine.latent_coarse_judge import (
        load_calibrated_judge,
        save_calibrated_judge,
        train_and_calibrate_coarse_judge,
    )

    torch.manual_seed(7)
    # Separable synthetic coarse trajectories: passing (+1.5 mean) vs failing (-1.5 mean)
    n_train, n_cal = 160, 80
    y_train = torch.cat([torch.zeros(n_train // 2), torch.ones(n_train // 2)])
    y_cal = torch.cat([torch.zeros(n_cal // 2), torch.ones(n_cal // 2)])
    z_train = torch.randn(n_train, 16, 4) + (y_train[:, None, None] * 3.0 - 1.5)
    z_cal = torch.randn(n_cal, 16, 4) + (y_cal[:, None, None] * 3.0 - 1.5)
    ent_train = torch.randn(n_train, 2) + (1.0 - y_train[:, None]) * 2.0
    ent_cal = torch.randn(n_cal, 2) + (1.0 - y_cal[:, None]) * 2.0
    exp_train = torch.zeros(n_train, dtype=torch.long)

    model, cal = train_and_calibrate_coarse_judge(
        z_train=z_train,
        ent_train=ent_train,
        pass_train=y_train,
        ast_train=y_train,
        expert_train=exp_train,
        z_cal=z_cal,
        ent_cal=ent_cal,
        pass_cal=y_cal,
        epochs=15,
        target_recall=0.98,
    )
    assert cal["recall"] >= 0.98
    assert cal["prune_rate"] >= 0.40
    assert cal["stop_gate_2_passed"] is True

    ckpt_path = tmp_path / "latent_coarse_judge.pt"
    save_calibrated_judge(model, cal, ckpt_path)
    loaded, loaded_cal = load_calibrated_judge(ckpt_path)
    assert loaded_cal["tau_prune"] == cal["tau_prune"]
    with torch.inference_mode():
        p1 = model(z_cal[:4], level_entropy=ent_cal[:4])["pass_prob"]
        p2 = loaded(z_cal[:4], level_entropy=ent_cal[:4])["pass_prob"]
    assert torch.allclose(p1, p2, atol=1e-6)


def test_hf_step_coarse_features_handles_neg_inf_top_p_masking() -> None:
    torch = pytest.importorskip("torch")
    import math
    from runtime.engine.inference import NCMInferenceEngine

    # Simulate nucleus/top_p masking where filtered logits are -inf
    step0 = torch.tensor([[2.0, float("-inf"), float("-inf"), 0.5], [1.0, float("-inf"), float("-inf"), float("-inf")]])
    feats = NCMInferenceEngine._extract_hf_step_coarse_features([step0], batch_size=2, k_steps=4)
    assert len(feats) == 2
    for f in feats:
        for row in f["z_coarse"]:
            assert all(math.isfinite(x) for x in row)
        assert all(math.isfinite(x) for x in f["level_entropy"])
