---
name: ncm-specialist-delegation
description: >
  Delegate bounded, structurally constrained functions (<= 35 lines / 256 tokens)
  in Python, NumPy/SciPy, Pandas, Power Systems, or Godot 4.7 GDScript to fast,
  parallel Next-Concept Modeling (NCM) specialist workers with automated sandbox verification.
version: 1.0.0
---

# NCM Specialist Delegation Skill

## 1. Architectural Role
You are the **High-Level System Architect & Orchestrator**. You handle multi-file design,
requirements decomposition, debugging strategy, and high-level reasoning.
You **delegate** self-contained function implementations and localized code infilling
to **NCM Specialist Workers** via MCP/REST tool calls.

## 2. Routing Decision Matrix (When to Delegate vs. Write Directly)
**DELEGATE to NCM (`ncm_generate_function` or `ncm_infill_block`) when ALL apply:**
1. The target unit is a **single standalone function or method** (`<= 35` lines, `< 220` tokens).
2. You can specify an unambiguous **function signature, type annotations, and docstring**.
3. You can provide **1 to 3 self-contained `assert` statements** (for Python) to verify correctness in the sandbox.

**DO NOT DELEGATE (Write Directly in LLM) when ANY apply:**
1. The task spans multiple files, complex class hierarchies, or exceeds 40 lines.
2. Requirements are ambiguous or require open-ended architectural exploration.
3. An NCM worker has already failed twice on the same function signature.

## 3. Active Specialist Roster Selection
Inspect the required imports and domain context to select the `expert` parameter:
- `"core"` (`ncm-py-core`): Standard library algorithms, parsing, data structures, control flow.
- `"data"` (`ncm-py-data`): `pandas` / `polars` DataFrame transformations, joins, time-series indexing.
- `"scimath"` (`ncm-py-scimath`): `numpy`, `scipy` (linear algebra, ODEs, optimization), `sympy` symbolic math.
- `"grid"` (`ncm-py-grid`): Power system analysis (`pandapower`, `pypsa`, Y-bus matrices, power flow).
- `"godot_4_7"` (`ncm-godot-4_7`): Strictly typed Godot 4.7 GDScript (`@export`, `CharacterBody2D`, `NavigationAgent2D`, `Tween`).

*Note on Cross-Domain Functions:* If a function bridges two domains (e.g., DataFrame ingestion + SciPy matrix solve), invoke the primary domain expert; the NCM runtime automatically branches high-entropy spans to secondary specialists via `CrossDomainNCMRouter`.

## 4. Mandatory Tool Call Contract
### A. Function Synthesis (`ncm_generate_function`)
1. **Header Construction:** Write a clean signature with full type hints and a concise 1–3 line docstring explaining inputs, outputs, and edge cases. Do not include partial body code in `header`.
2. **Test Construction:** Provide deterministic `unit_tests` using inline mock data (no external file paths or network calls).
3. **Candidate Selection:** Pass `num_candidates: 4` and `temperature: 0.6` for non-trivial algorithms so the runtime selects the first candidate passing all sandbox assertions.

### B. Targeted Patching (`ncm_infill_block`)
1. Provide exact `prefix_code` (everything before the target block) and `suffix_code` (everything after, including the `return` statement).
2. Ensure `len(prefix_code) + len(suffix_code) + target_span <= 256` tokens.

## 5. Verification & Recovery Protocol
1. **If `tests_passed == true`:** Accept the returned `code` verbatim and integrate it into your response or project file.
2. **If `tests_passed == false`:** Inspect the returned `error` traceback:
   - If the error stems from an underspecified docstring or edge case, clarify the docstring/type hints and **retry once**.
   - If the second attempt fails or returns `WindowExceededError`, **do not retry**—implement the function directly yourself.
