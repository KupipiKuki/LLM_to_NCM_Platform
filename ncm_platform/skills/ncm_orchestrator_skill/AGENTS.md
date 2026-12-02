# AGENTS.md — NCM Runtime Operational Rules (`v2.1`)

1. **Never Bypass Sandbox Verification:** Always supply `unit_tests` when calling `ncm_generate_function` or `ncm_infill_block` for Python/`web_js` targets, and supply `required_selectors` for `web_ui` components.
2. **Preserve Conditioning Budget:** Keep `header` focused on the exact signature, parameter/return types, and concise docstring/doc-comment within the `512`-token pool context (`<= 480` tokens max conditioning budget).
3. **Use Registry Temperature Defaults:** Omit `temperature` in standard delegation calls so `pool_coder_05b` applies each specialist's calibrated default (`0.35`–`0.40`) and two-stage speculative verification (`N=1` greedy first when `num_candidates > 1`).
4. **Strict Godot 4.7 Typing:** When targeting `expert="godot_4_7"`, include leading `#` doc-comment and static parameter/return types in `header` (e.g., `func clamp_velocity(vel: Vector2, max_speed: float) -> Vector2:`).
5. **Dynamic Roster Discovery:** Call `ncm_list_experts` at session start to inspect active pools, specialists, and live VRAM usage (`< 1.50 GB` ceiling).
