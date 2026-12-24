from dataclasses import dataclass
import time
from types import SimpleNamespace

from runtime.engine.verifiers import VerificationResult
from runtime.telemetry.grid_recovery import GridLessonRecovery, lesson_provenance


@dataclass
class Packed:
    prompt_text: str
    prefix_text: str
    suffix_text: str
    is_infill: bool = True


def test_grid_recovery_preserves_contract_and_excludes_incompatible_lessons(tmp_path):
    recovery = GridLessonRecovery(tmp_path / "learning.db")
    recovery.packages = {"numpy": "2"}
    specialist = SimpleNamespace(adapter_digest="grid-adapter")
    pool = SimpleNamespace(
        backend="hf_lora", base_model_id="base", vq_config=SimpleNamespace(seq_len=512),
        hf_tokenizer=SimpleNamespace(encode=lambda text, **_: text.split()),
    )
    registry = SimpleNamespace(get_expert=lambda _: specialist, get_pool_for_expert=lambda _: pool)
    engine = SimpleNamespace(registry=registry)
    source = "def phase_peak(readings):\n"
    tests = ["assert phase_peak([3j]) == 3"]

    def verify(code, **_):
        return VerificationResult(True, "map(abs," in code, "TypeError: complex ordering")

    def record(domain, family, *, ttl=None, package="2"):
        added = recovery.store.record_verified_repair(
            domain=domain, family_id=family, before_code=source + "    return max(readings)\n",
            after_code=source + "    return max(map(abs, readings))\n", unit_tests=tests,
            ttl_seconds=ttl, created_ts=time.time() - 10, package_versions={"numpy": package},
            source_provenance=lesson_provenance(registry, "grid"), verifier_fn=verify,
        )
        assert added["accepted"]
        return added["lesson_id"]

    accepted = record("grid", "phase-development")
    record("grid", "expired", ttl=1)
    record("grid", "wrong-package", package="1")
    record("grid", "held-out")
    record("core", "other-expert")
    recovery.store.freeze_family_splits(eval_families={"held-out"})
    prefix = "def relay_peak(readings):\n"
    suffix = "    return peak\n"
    packed = Packed("<|fim_prefix|>" + prefix + "<|fim_suffix|>" + suffix + "<|fim_middle|>", prefix, suffix)
    checks = ["assert relay_peak([2j]) == 2"]

    def condition(expert="grid", family="fresh"):
        return recovery.condition(engine, expert, packed, error="TypeError: complex ordering",
                                  family_id=family, unit_tests=checks)

    enriched, selected, added_tokens = condition()
    assert selected == accepted and added_tokens > 0
    assert "# Lesson" in enriched.prompt_text
    assert enriched.prefix_text == prefix and enriched.suffix_text == suffix
    assert condition(expert="core") == (packed, None, 0)
    assert condition(family="phase-development") == (packed, None, 0)
    pool.vq_config.seq_len = 64
    assert condition() == (packed, None, 0)
    pool.vq_config.seq_len = 512
    specialist.adapter_digest = "new-grid-adapter"
    assert condition() == (packed, None, 0)
