# LLM-to-NCM Platform & Specialist Runtime (`main` — `v2.5.0` Compact Tier)

A local, memory-constrained **Mixture of Verified Domain Specialists** powered by **Next-Concept Modeling (NCM)** and **PEFT LoRA** adapters, paired with an **LLM-to-NCM Delegation Bridge** so frontier reasoning models (or local orchestrators) can offload bounded code, SQL, math, and STEM tasks with deterministic host verification.

*(For the `<= 2.50 GB` 4-bit NF4 `Qwen2.5-Coder-1.5B-Instruct` + `20`-specialist expansion, see the `2.5gb-model` branch.)*

---

## Architecture: NCM Platform vs. LLM-to-NCM Bridge

Everything active in this repository lives inside [`ncm_platform/`](ncm_platform/README.md) and separates cleanly into two layers:

1. **NCM Platform (`ncm_platform/`) — Core Model & Verification Engine**
   - **Multi-Pool Backbone & LoRA Loader (`runtime/engine/loader.py`):** Loads a single shared backbone (`Qwen2.5-Coder-0.5B-Instruct` BF16 on `main`, optional 4-bit/8-bit NF4 quantization supported) plus **14** hot-swappable domain LoRA adapters in **`1.3791 GB` total VRAM** (`0.0985 GB` amortized/expert, `<= 1.50 GB` ceiling).
   - **Zero-LLM Behavioral Consensus Ensemble (`runtime/engine/ensemble_judge.py`):** Evaluates candidate functions across primary/fallback specialists with AST/type-inferred edge probes and unanimous-consensus early exit.
   - **Deterministic Host Verifiers (`runtime/engine/verifiers.py`):** Persistent `python -I` execution sandbox, Node.js `node --check`/VM verifier, strict HTML5/`html5lib` CSS selector check, `javac`/`octave-cli`/`godot` checks (with static fallback), read-only SQLite execution (`sql_sqlite`), plus DevOps/YAML, PowerShell/Bash, Pydantic contract, and static AST SAST verifiers.
   - **Data Curation, LoRA Training & QA/QC (`data_pipeline/`, `training/`, `qaqc/`, `benchmarks/`):** Leak-audited corpus builders, SFT + FIM LoRA trainers, Stop Gates 1–5, EvalPlus Windows runner, and Pareto frontier tracking.

2. **LLM-to-NCM Bridge (inside `ncm_platform/`) — How Orchestrator LLMs Call NCM**
   - **MCP Stdio JSON-RPC Server ([`mcp_bridge.py`](ncm_platform/runtime/server/mcp_bridge.py)):** Exposes `ncm_generate_function`, `ncm_infill_block`, `ncm_ensemble_generate`, and `ncm_list_experts` to IDE/agent clients via [`config/mcp_client_config.json`](ncm_platform/config/mcp_client_config.json).
   - **FastAPI & OpenAI-Compatible REST API ([`api.py`](ncm_platform/runtime/server/api.py)):** Serves `/v1/ncm/generate`, `/v1/ncm/infill`, `/v1/ncm/ensemble`, `/v1/ncm/reload`, plus drop-in OpenAI `/v1/models`, `/v1/completions` (with `echo` + `logprobs`), and `/v1/chat/completions` on `http://127.0.0.1:8765`.
   - **Drop-In Orchestrator Skill ([`skills/ncm_orchestrator_skill/`](ncm_platform/skills/ncm_orchestrator_skill/SKILL.md)):** Governs when an orchestrator LLM delegates vs. implements directly, plus failure escalation.

*(Historical prototypes and early `ncm_vq` experiments are excluded from tracking under `archive/`.)*

---

## Verified `v2.5.0` Benchmarks (`main`, `<= 1.50 GB` Cap, Zero Test Leakage)

- **Active VRAM:** **`1.3791 GB`** (`91.9%` of `1.50 GB` ceiling across **14** specialists, **`0.0985 GB`** amortized/domain)
- **EvalPlus `HumanEval / HE+` (`164`, Ensemble):** **`59.76% / 54.27%`** (`98 / 89`)
- **EvalPlus `MBPP / MBPP+` (`150`, Ensemble):** **`58.00% / 46.00%`** (`87 / 69`)
- **Multi-Domain 48-Task (8 Domains):** **`100.0%`** (`48/48` router & verified pass)
- **Expanded 100-Task (10 Domains):** **`95.0%`** (`95/100` pass, `100%` AST)
- **SQL Analytics (`SQL-001..010`):** **`100.0%`** (`10/10` vs `4/10` base)
- **Zero Telemetry Pollution:** Verified via `NCM_BENCHMARK_MODE=1` and `X-NCM-No-Log: 1`

*(For larger `v3.1.0` `1.5B` 4-bit NF4 `20`-specialist numbers at `1.7525 GB`, switch to branch `2.5gb-model`.)*

---

## Quick Start (`ncm_platform/`)

> Note: Large model checkpoints (`ncm_platform/checkpoints/`), corpora (`ncm_platform/data/`), and local SQLite DBs (`*.db`) are `.gitignore`d and generated/downloaded locally.

```powershell
cd ncm_platform
uv venv .venv --python 3.12
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation

# Run offline unit tests (25/25 passing)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Serve the v2.5.0 14-specialist runtime locally
.\.venv\Scripts\python.exe -m uvicorn runtime.server.api:app --host 127.0.0.1 --port 8765
```

- Detailed Docs: [ncm_platform README](ncm_platform/README.md) · [Operations Guide](ncm_platform/docs/NCM_OPERATIONS_AND_USER_GUIDE.md) · [Architecture & Classroom Guide](ncm_platform/docs/NCM_ARCHITECTURE_DECISIONS_AND_CLASSROOM_GUIDE.md) · [Status Tracker](ncm_platform/PROJECT_STATUS_AND_COMPLETION_TRACKER.md)
