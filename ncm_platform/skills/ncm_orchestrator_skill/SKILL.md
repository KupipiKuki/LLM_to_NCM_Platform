---
name: ncm-specialist-delegation
description: >
  Delegate bounded, structurally constrained functions, SQL queries, CLI/YAML configs,
  SAST-hardened routines, and UI components to fast local NCM specialists
  (`pool_coder_15b` 4-bit NF4 + 20 domain LoRA adapters in `~1.75 GB` VRAM, or
  `pool_coder_05b` BF16 + 14 adapters in `~1.38 GB`) via MCP with host verification.
version: 3.1.0
---

# NCM Specialist Delegation Skill (`v3.1`)

## 1. Architectural Role (LLM-to-NCM Bridge)
You are the **High-Level System Architect & Orchestrator**. You handle multi-file architecture, decomposition, debugging strategy, and integration. You **delegate** bounded standalone functions, SQL queries, shell/YAML snippets, UI components, and localized span infilling to **NCM Specialist Workers** via the MCP bridge (`ncm_generate_function`, `ncm_infill_block`, `ncm_ensemble_generate`, `ncm_list_experts`) backed by the FastAPI daemon (`http://127.0.0.1:8765`).

## 2. Active Specialist Roster
Call `ncm_list_experts` at session start (or pass `expert="auto"` for automatic routing):

### Core `14` Specialists (`v2.5.0` / `v3.0.0`)
- `core`: General Python algorithms, parsing, data structures, control flow.
- `algo_competitive`: Competitive Python algorithms, DP, graphs, edge-case hardening.
- `data`: `pandas` / `polars` DataFrame transformations, grouping, joins, and time-series indexing.
- `scimath`: `numpy`, `scipy`, `sympy` linear algebra, ODEs, and numerical optimization.
- `grid`: Power systems (`pandapower`, `pypsa`, Y-bus matrices, per-unit conversions, power flow).
- `godot_4_7`: Strictly typed Godot 4.7 GDScript (`@export`, `CharacterBody2D`, `SceneTreeTween`).
- `web_ui`: Self-contained responsive HTML + `<style>` CSS components (pass `required_selectors`).
- `web_js`: Interactive JavaScript, DOM/Canvas helpers, async `fetch` handlers (`node --check` + VM verified).
- `java_core`: Java 17+ `public static` utility & Stream methods.
- `matlab_sim`: MATLAB / GNU Octave numerical routines (`rms`, line loss, Y-bus, RK4).
- `logic_reasoner`: Deductive logic syllogisms, boolean constraints, and structured STEM QA (`expected:<ans>`).
- `math_pot`: Program-of-Thought math synthesizing executable `def solve():` Python routines.
- `stem_mcq_cot`: Science/STEM multiple-choice QA generating `Reasoning:` steps + `Answer: <A-D>`.
- `sql_analytics`: Read-only SQLite analytical queries (`WITH`, joins, `GROUP BY`/`HAVING`, window functions).

### Wave-1 `+6` Specialists (`v3.1.0`, `1.7525 GB` Total VRAM)
- `shell_cli_ops`: Windows PowerShell & POSIX Bash pipelines with syntax + destructive-command safety guards.
- `devops_config_yaml`: Docker Compose, GitHub Actions, Kubernetes YAML (`yaml.safe_load`), and Dockerfiles.
- `security_sast_hardening`: Security-hardened Python audited by static AST SAST checks (SQLi, traversal, HMAC, XSS).
- `structured_data_extract`: Deterministic CSV, XML, JSONL, KV log, and SemVer extraction kernels.
- `bugfix_diff_patch`: Targeted Python bug-fix repair (mutable defaults, bounds, safe division, edge cases).
- `api_schema_contracts`: Pydantic v2 API request/response schemas, `Field` constraints, `Literal`, and validators.

## 3. Verification & Recovery Protocol
1. Supply inline `unit_tests` (1–3 deterministic `assert` statements for Python, Node `assert.strictEqual` for `web_js`, or JSON/contract assertions for SQL/CLI/YAML), or `required_selectors` for `web_ui`, with `num_candidates: 4`.
2. Omit `temperature` unless explicitly overriding so each specialist uses its tuned registry default (`0.20`–`0.40`).
3. For Python problems without unit tests or higher-reliability synthesis, call `ncm_ensemble_generate` (`fast_path_primary: true`) to trigger Behavioral Boundary Consensus.
4. For localized missing spans inside an existing function, call `ncm_infill_block` with `prefix_code` and `suffix_code`.
5. If `tests_passed == true`: integrate `code` verbatim. If `tests_passed == false`: inspect `error`, clarify types/docstrings, and **retry once**; if it fails twice or returns `WindowExceededError`, implement directly in the orchestrator.
