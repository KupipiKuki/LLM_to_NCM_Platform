# AGENTS.md — NCM Runtime Operational Rules

1. **Never Bypass Sandbox Verification:** Always pass `unit_tests` when calling `ncm_generate_function` for Python targets. Unverified NCM drafts must never be presented as tested solutions.
2. **Respect Token Window Ceilings:** Keep `header` under 80 tokens so at least 176 tokens remain for the NCM generator to resolve the function body across its 8 coarse-to-fine scales.
3. **Strict Godot 4.7 Typing:** When targeting `expert="godot_4_7"`, always include static parameter and return types in `header` (e.g., `func compute_steering(vel: Vector2, target: Vector2) -> Vector2:`).
4. **Dynamic Roster Discovery:** At the start of a multi-step coding session, call `ncm_list_experts` if unsure which specialists are currently loaded in VRAM.
