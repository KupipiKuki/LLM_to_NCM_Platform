# LLM-to-NCM Platform & Specialist Runtime

A local, memory-constrained **Mixture of Verified Domain Specialists** powered by **Next-Concept Modeling (NCM)** and quantized **PEFT LoRA** adapters, paired with an **LLM-to-NCM Delegation Bridge** so frontier reasoning models (or local orchestrators) can offload bounded code, SQL, DevOps, shell, math, and STEM tasks with deterministic host verification.

---

## Architecture: NCM Platform vs. LLM-to-NCM Bridge

Everything active in this repository lives inside [`ncm_platform/`](ncm_platform/README.md) and separates cleanly into two layers:

1. **NCM Platform (`ncm_platform/`) — Core Model & Verification Engine**
   - **Multi-Pool Backbone & LoRA Loader (`runtime/engine/loader.py`):** Loads a single shared backbone (`Qwen2.5-Coder-0.5B-Instruct` BF16 on `main`, or `Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 on `2.5gb-model`) plus up to `27` hot-swappable domain LoRA adapters in `<= 1.99 GB` VRAM, including the self-standing `MixtureOfSpecialistsOrchestrator` (`/v1/ncm/orchestrate`).
   - **Zero-LLM Behavioral Consensus Ensemble (`runtime/engine/ensemble_judge.py`):** Evaluates candidate functions across primary/fallback specialists with AST/type-inferred edge probes and unanimous-consensus early exit.
   - **Deterministic Host Verifiers (`runtime/engine/verifiers.py`):** Persistent `python -I` execution sandbox, Node.js `node --check`/VM verifier, strict HTML5/`html5lib` CSS selector check, `javac`/`octave-cli`/`godot` checks (with static fallback), read-only SQLite execution (`sql_sqlite`), `yaml.safe_load` + Dockerfile lint (`devops_config_yaml`), PowerShell/Bash safety guards (`shell_cli_ops`), Pydantic v2 contract checks, and static AST SAST checks.
   - **Data Curation, QLoRA Training & QA/QC (`data_pipeline/`, `training/`, `qaqc/`, `benchmarks/`):** Leak-audited corpus builders, `--quantization 4bit` QLoRA trainers, Stop Gates 1–5, EvalPlus Windows runner, Tier 3 GSM8K/ARC evaluators, and Pareto frontier tracking.

2. **LLM-to-NCM Bridge (inside `ncm_platform/`) — How Orchestrator LLMs Call NCM**
   - **MCP Stdio JSON-RPC Server ([`mcp_bridge.py`](ncm_platform/runtime/server/mcp_bridge.py)):** Exposes `ncm_generate_function`, `ncm_infill_block`, `ncm_ensemble_generate`, and `ncm_list_experts` to Claude/Cursor/Antigravity/IDE clients via [`config/mcp_client_config.json`](ncm_platform/config/mcp_client_config.json).
   - **FastAPI & OpenAI-Compatible REST API ([`api.py`](ncm_platform/runtime/server/api.py)):** Serves `/v1/ncm/generate`, `/v1/ncm/infill`, `/v1/ncm/ensemble`, `/v1/ncm/orchestrate`, `/v1/ncm/reload`, plus drop-in OpenAI `/v1/models`, `/v1/completions` (with `echo` + `logprobs`), and `/v1/chat/completions` on `http://127.0.0.1:8765`.
   - **Drop-In Orchestrator Skill ([`skills/ncm_orchestrator_skill/`](ncm_platform/skills/ncm_orchestrator_skill/SKILL.md)):** Governs when a frontier LLM delegates vs. handles multi-file architecture directly, plus failure escalation.

*(Historical prototypes and early `ncm_vq` experiments are excluded from tracking under `archive/`.)*

---

## Verified Reference Benchmarks (Zero Test Leakage, Zero DB Pollution)

| Branch / Tier | Backbone & Adapters | Active VRAM | EvalPlus HE / HE+ | EvalPlus MBPP / MBPP+ | Tier 1 Multi-Domain (48 / 100 / New-60) | Tier 3 (ARC-E / ARC-C / GSM8K) |
|---|---|---:|---:|---:|---|---|
| **`main` (`v2.5.0`)** | `Qwen2.5-Coder-0.5B-Instruct` BF16 + **14** LoRA (`r=16`) | `1.3791 GB` | `59.76% / 54.27%` | `58.00% / 46.00%` | `100%` / `95.0%` / — | `57.0%` / `34.0%` / `32.0%` |
| **`2.5gb-model` (`v3.0.0`)** | `Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 + **14** LoRA (`r=16` BF16) | `1.5461 GB` | `64.02% / 59.76%` | `68.67% / 58.00%` | `100%` / `98.0%` / `56.7%` | `85.0%` / `71.0%` / `48.0%` |
| **`2.5gb-model` (`v3.1.0-ref`)** | `Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 + **20** LoRA (`r=16` BF16) | **`1.7525 GB`** (`0.0876 GB`/exp) | `62.80% / 59.76%` | `68.00% / 55.33%` | **`100%`** / `97.0%` / **`90.0%`** | **`85.0%`** / **`71.0%`** / `44.0%` |
| **`2.5gb-model` (`v3.2.1-ref`)** | `Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 + **27** LoRA (`r=16` BF16) | **`1.9933 GB`** (`0.0738 GB`/exp) | `60.37% / 56.10%` | `69.33% / 57.33%` | `100%` Existing-100 / `90.0%` New-60 / **`80.0%` Wave2-70** (`68.6%` blind) / **`8/8` Blinded DAG** | — (Gate #3 Matched) |

---

## Quick Start (`ncm_platform/`)

> Note: Large model checkpoints (`ncm_platform/checkpoints/`), corpora (`ncm_platform/data/`), and local SQLite DBs (`*.db`) are `.gitignore`d and generated/downloaded locally.

```powershell
cd ncm_platform
uv venv .venv --python 3.12
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation

# Run offline unit tests (68/68 passing on 2.5gb-model)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Serve the v3.2.1 27-specialist runtime locally
$env:NCM_REGISTRY_PATH = "config/registry_v32_15b_27experts.json"
.\.venv\Scripts\python.exe -m uvicorn runtime.server.api:app --host 127.0.0.1 --port 8765
```

- Detailed Docs: [ncm_platform README](ncm_platform/README.md) · [Operations Guide](ncm_platform/docs/NCM_OPERATIONS_AND_USER_GUIDE.md) · [Architecture & Classroom Guide](ncm_platform/docs/NCM_ARCHITECTURE_DECISIONS_AND_CLASSROOM_GUIDE.md) · [Status Tracker](ncm_platform/PROJECT_STATUS_AND_COMPLETION_TRACKER.md)
