"""Opt-in conditioning with a verified, compatible Grid repair lesson."""

from dataclasses import replace
from importlib.metadata import distributions

from .lessons_learned import LessonsLearnedStore, format_infill_lesson_hint


def lesson_provenance(registry, expert):
    specialist = registry.get_expert(expert)
    pool = registry.get_pool_for_expert(expert)
    if pool.backend != "hf_lora" or not pool.base_model_id or not specialist.adapter_digest:
        return None
    return {
        "scope": "local_development", "base_model_id": pool.base_model_id,
        "adapter_digest": specialist.adapter_digest,
    }


class GridLessonRecovery:
    def __init__(self, db_path):
        self.store = LessonsLearnedStore(db_path)
        self.packages = {dist.metadata["Name"]: dist.version for dist in distributions() if dist.metadata["Name"]}

    def condition(self, engine, expert, packed, *, error, family_id, unit_tests):
        if expert != "grid" or not unit_tests or not getattr(packed, "is_infill", False):
            return packed, None, 0
        provenance = lesson_provenance(engine.registry, expert)
        if provenance is None:
            return packed, None, 0
        pool = engine.registry.get_pool_for_expert(expert)
        prefix = packed.prefix_text
        hits = self.store.retrieve_lessons(
            error, prefix, packed.suffix_text, domain=expert, unit_tests=unit_tests,
            active_packages=self.packages, excluded_families={family_id},
            required_provenance=provenance, top_k=1,
        )
        if not hits:
            return packed, None, 0
        lesson = hits[0]
        hint = format_infill_lesson_hint(lesson, prefix, unit_tests)
        marker = "<|fim_prefix|>"
        if not packed.prompt_text.startswith(marker):
            return packed, None, 0
        prompt = marker + hint + packed.prompt_text[len(marker):]
        tokenizer = pool.hf_tokenizer
        count = len(tokenizer.encode(prompt, add_special_tokens=False))
        # Preserve the serving engine's existing room for a short or long infill.
        completion_reserve = 64 if len(packed.suffix_text.splitlines()) <= 3 else 128
        if count + completion_reserve > pool.vq_config.seq_len:
            return packed, None, 0
        added = count - len(tokenizer.encode(packed.prompt_text, add_special_tokens=False))
        return replace(packed, prompt_text=prompt), lesson["lesson_id"], added
