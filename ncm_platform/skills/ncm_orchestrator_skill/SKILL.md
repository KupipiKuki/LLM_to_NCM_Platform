---
name: ncm-specialist-delegation
description: >
  Delegate bounded, structurally constrained functions, SQL queries, and UI
  components to fast local code specialists (`pool_coder_05b` BF16 + 14 domain LoRA
  adapters in `1.3791 GB` VRAM) serving Python, SQL, Web UI/JS, Java, Godot 4.7,
  MATLAB/Octave, Math PoT, and STEM QA with automated host verification.
version: 2.5.0
---

# NCM Specialist Delegation Skill (`v2.5.0`)

## 1. Architectural Role (LLM-to-NCM Bridge)
You are the **High-Level System Architect & Orchestrator**. You handle multi-file design, requirements decomposition, debugging strategy, and integration. You **delegate** bounded standalone functions, SQL queries, UI components, and localized span infilling to **NCM Specialist Workers** via the MCP bridge (`ncm_generate_function`, `ncm_infill_block`, `ncm_ensemble_generate`, `ncm_list_experts`) backed by the FastAPI daemon (`http://127.0.0.1:8765`).

## 2. Active `14`-Specialist Roster (`pool_coder_05b`, `seq_len=512`, `1.3791 GB` VRAM)
Call `ncm_list_experts` at session start (or pass `expert="auto"` for automatic prompt routing):

- `core`: General Python algorithms, parsing, data structures, control flow.
- `algo_competitive`: Competitive Python algorithms, DP, graphs, edge-case hardening.
- `data`: `pandas` / `polars` DataFrame transformations, grouping, joins, and time-series indexing.
- `scimath`: `numpy`, `scipy`, `sympy` linear algebra, ODEs, and numerical optimization.
- `grid`: Power systems (`pandapower`, `pypsa`, Y-bus matrices, per-unit conversions, power flow).
- `godot_4_7`: Strictly typed Godot 4.7 GDScript (`@export`, `CharacterBody2D`, `SceneTreeTween`, typed signatures).
- `web_ui`: Self-contained responsive HTML + `<style>` CSS components (pass `required_selectors`).
- `web_js`: Interactive JavaScript, DOM/Canvas helpers, async `fetch` handlers (`node --check` + Node VM verified).
- `java_core`: Java 17+ `public static` utility & Stream methods.
- `matlab_sim`: MATLAB / GNU Octave numerical routines (`rms`, line loss, Y-bus, RK4).
- `logic_reasoner`: Deductive logic syllogisms, multi-step arithmetic reasoning, boolean puzzles, and structured STEM QA (`expected:<ans>`).
- `math_pot`: Program-of-Thought math synthesizing executable `def solve():` Python routines.
- `stem_mcq_cot`: STEM multiple-choice QA generating concise `Reasoning:` steps before `Answer: <A-D>`.
- `sql_analytics`: Read-only SQLite analytical queries (`WITH`, joins, `GROUP BY`/`HAVING`, window functions).

*(Pure from-scratch discrete latent NCM pools `pool_a_py_gd` and `pool_b_web_sys` remain preserved in `config/registry_ncm_vq_backup.json`.)*

## 3. Verification & Recovery Protocol
1. Supply inline `unit_tests` (1–3 deterministic `assert` statements for Python, Node `assert.strictEqual` for `web_js`, or JSON assertions for `sql_analytics`), or `required_selectors` for `web_ui`, with `num_candidates: 4`.
2. Omit `temperature` unless explicitly overriding so each specialist uses its tuned `registry.json` default (`0.20`–`0.40`).
3. For Python tasks without explicit unit tests, call `ncm_ensemble_generate` (`fast_path_primary: true`) to trigger Behavioral Boundary Consensus.
4. For localized missing spans inside an existing function, call `ncm_infill_block` with `prefix_code` and `suffix_code`.
5. If `tests_passed == true`: integrate `code` verbatim. If `tests_passed == false`: inspect `error`, clarify types/docstrings, and **retry once**; if it fails twice or returns `WindowExceededError`, implement directly in the orchestrator.
