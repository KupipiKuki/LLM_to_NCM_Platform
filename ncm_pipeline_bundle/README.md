# NCM Full Pipeline, Agent Skill & Runtime Package

## Contents
1. `IMPLEMENTATION_PLAN_AND_QAQC.md` — Phased execution roadmap (Phases 0–4), mandatory Stop Gates, and QA/QC verification checklists.
2. `ncm_orchestrator_skill/` — Drop-in Agent Skill (`SKILL.md`, `AGENTS.md`, `schemas/ncm_tools.json`) governing LLM-to-NCM tool delegation and fallback recovery.
3. `ncm_runtime/` — Production Python microservice & MCP bridge:
   - `registry.json`: Specialist roster configuration.
   - `engine/models.py`: `NCMConfig`, `EMACodebook`, `NCMTokenizerVQVAE`, and `NCMGenerator`.
   - `engine/loader.py`: SHA-256 hash-locked Stage 1 + Stage 2 VRAM loader.
   - `engine/inference.py`: Batched K-step parallel generator, header clamping, Best-of-N candidate selection, and entropy-based cross-domain branching.
   - `engine/verifiers.py`: Isolated subprocess Python AST/execution sandbox and Godot 4.7 static validator.
   - `server/api.py`: FastAPI REST server (`/v1/ncm/generate`, `/v1/ncm/infill`, `/v1/ncm/roster`).
   - `server/mcp_bridge.py`: Stdio JSON-RPC MCP server bridge.
   - `tests/test_runtime_qaqc.py`: Automated QA/QC Stop-Gate test suite.

## Quick Verification
```bash
python ncm_runtime/tests/test_runtime_qaqc.py
```
