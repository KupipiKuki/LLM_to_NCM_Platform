---
name: ncm-specialist-delegation
description: >
  Delegate bounded, structurally constrained functions and UI components
  to fast local code specialists (`pool_coder_05b` BF16 + 9 domain LoRA adapters)
  serving Python, Godot 4.7, Web UI/JS, Java, and MATLAB/Octave with automated verification.
version: 2.1.0
---

# NCM Specialist Delegation Skill (`v2.1`)

## 1. Architectural Role
You are the **High-Level System Architect & Orchestrator**. You handle multi-file design, requirements decomposition, debugging strategy, and integration. You **delegate** bounded standalone functions, UI components, and localized span infilling to **NCM Specialist Workers** via the MCP tools (`ncm_generate_function`, `ncm_infill_block`, `ncm_list_experts`) backed by the FastAPI daemon (`http://127.0.0.1:8765`).

## 2. Active 10-Specialist Roster (`pool_coder_05b`, `seq_len=512`, `~1.25 GB` VRAM)
Call `ncm_list_experts` at session start (or pass `expert="auto"` for automatic prompt routing):

- `core`: General Python algorithms, parsing, data structures, control flow.
- `data`: `pandas` / `polars` DataFrame transformations, grouping, joins, and time-series indexing.
- `scimath`: `numpy`, `scipy`, `sympy` linear algebra, ODEs, and numerical optimization.
- `grid`: Power systems (`pandapower`, `pypsa`, Y-bus matrices, per-unit conversions, power flow).
- `godot_4_7`: Strictly typed Godot 4.7 GDScript (`@export`, `CharacterBody2D`, `SceneTreeTween`, typed signatures).
- `web_ui`: Self-contained responsive HTML + `<style>` CSS components (pass `required_selectors` when calling `ncm_generate_function`).
- `web_js`: Interactive JavaScript, DOM/Canvas helpers, async `fetch` handlers (`node --check` + Node VM verified).
- `java_core`: Java 17+ `public static` utility & Stream methods.
- `matlab_sim`: MATLAB / GNU Octave numerical routines (`rms`, line loss, Y-bus, RK4).
- `logic_reasoner`: Deductive logic syllogisms, multi-step arithmetic reasoning, boolean puzzles, ordering constraints, and structured STEM QA (`expected:<ans>` verification).

*(Pure from-scratch discrete latent NCM pools `pool_a_py_gd` and `pool_b_web_sys` are also preserved in `config/registry_ncm_vq_backup.json`.)*

## 3. Verification & Recovery Protocol
1. Supply inline `unit_tests` (1–3 deterministic `assert` statements for Python or Node `assert.strictEqual` for `web_js`), or `required_selectors` for `web_ui`, with `num_candidates: 4`.
2. Omit `temperature` unless explicitly overriding so each specialist uses its tuned `registry.json` default (`0.35`–`0.40`), enabling two-stage speculative greedy verification.
3. For localized missing spans inside an existing function, call `ncm_infill_block` with `prefix_code` and `suffix_code` (`unit_tests` recommended).
4. If `tests_passed == true`: integrate `code` verbatim. If `tests_passed == false`: inspect `error`, clarify types/docstrings, and **retry once**; if it fails twice or returns `WindowExceededError`, implement directly in the orchestrator.
