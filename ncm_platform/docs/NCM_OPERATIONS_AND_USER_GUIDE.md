# NCM Platform (`v2.4.0`) — Complete Operations, Task Execution & API/CLI Guide

**Package Root:** `O:\Data\Programming\Github\NCM_Workflow\ncm_platform\`  
**Active Runtime:** Persistent FastAPI daemon (`http://127.0.0.1:8765`) + Multi-Expert Ensemble Judge (`POST /v1/ncm/ensemble`) + OpenAI `/v1/*` APIs + MCP Stdio Bridge (`ncm-platform-mcp`) serving domain specialists on a shared `Qwen/Qwen2.5-Coder-0.5B-Instruct` BF16 backbone inside **`< 1.50 GB` VRAM** (`1.3135 GB` at 12 specialists).  
**Companion Docs:** [NCM_ARCHITECTURE_DECISIONS_AND_CLASSROOM_GUIDE.md](NCM_ARCHITECTURE_DECISIONS_AND_CLASSROOM_GUIDE.md) (Design Decisions & 6-Lab Build Guide) · [NCM_Platform_Presentation.html](NCM_Platform_Presentation.html) (16-Slide Interactive Deck)

---

## 1. System Overview & Dual-Backend Architecture

The NCM Platform provides fast, locally verified code synthesis, reasoning, and block infilling tailored for LLM orchestrators, interactive engineering, and standard external benchmark harnesses:

1. **Active Production Backend (`pool_coder_05b`, `backend: "hf_lora"` in `config/registry.json`):**
   - Loads one shared `Qwen/Qwen2.5-Coder-0.5B` BF16 base model (`0.9202 GB` GPU memory, SDPA attention) plus **10 lightweight PEFT LoRA adapters** (`33.6 MB` each on disk, `1.248 GB` total VRAM when all 10 are resident).
   - Includes **automatic prompt routing (`expert="auto"` / `model="ncm-auto"`)** across the 9 code specialists + `logic_reasoner`.
   - Uses **two-stage speculative verification**, **token-triggered structural boundary `StoppingCriteria`** (`_make_boundary_stopper`), and a **persistent isolated `python -I` worker pool** (`_PersistentPythonSandbox`, lazy-loading `pandas` once on first `data` request).
2. **Archived Pure Scratch NCM Backend (`pool_a_py_gd` & `pool_b_web_sys`, `backend: "ncm_vq"`):**
   - Saved in `config/registry_ncm_vq_backup.json` alongside trained Stage 1 Multiscale VQ-VAE checkpoints (`vq_shared_py_gd.pt`, `vq_shared_web_sys.pt`) and all 9 Stage 2 specialists (`checkpoints/pool_a/`, `checkpoints/pool_b/`).
   - Switchable via `NCM_REGISTRY_PATH=config/registry_ncm_vq_backup.json` when benchmarking discrete multi-scale latent NCM inference (`~183–856 ms`).

---

## 2. Environment Setup & Configuration

### 2.1 Virtual Environment Setup (Windows + CUDA GPU)
```powershell
Set-Location "O:\Data\Programming\Github\NCM_Workflow\ncm_platform"
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# Editable package install exposing ncm-serve, ncm-mcp, ncm-qaqc, ncm-signoff, ncm-replay, ncm-kb
uv pip install --python .\.venv\Scripts\python.exe --no-build-isolation --no-deps -e .
```

> [!IMPORTANT]
> On Windows with `uv` virtual environments, invoke modules via **`.\.venv\Scripts\python.exe -m <module>`** (or the console entry points installed by `pip install -e .`).

### 2.2 Runtime Environment Variables

| Variable | Default / Example | Purpose |
| :--- | :--- | :--- |
| `NCM_REGISTRY_PATH` | `config/registry.json` | Registry JSON loaded by `runtime.server.api` (`runtime/server/api.py`) on startup or `/v1/ncm/reload`. |
| `NCM_KNOWLEDGE_DB` | From `registry.json` (`ncm_knowledge.db`) | Overrides SQLite path for `NCMKnowledgeDB` telemetry, `verified_samples`, and `frontier_questions`. |
| `NCM_BENCHMARK_MODE` | `0` (`1` disables DB logging) | Set to `1` (or send HTTP header `X-NCM-No-Log: 1`) during large external benchmark trials to avoid bloating `ncm_knowledge.db`. |
| `NCM_DAEMON_URL` | `http://127.0.0.1:8765` | Target daemon URL used by `runtime.server.mcp_bridge` and `training.run_continual_replay`. |
| `LLM_API_KEY` | `local-no-key` | Bearer API key for `data_pipeline.audit_and_revise` and `data_pipeline.synthetic_expander` when targeting hosted OpenAI-compatible endpoints. |
| `TORCHINDUCTOR_CACHE_DIR` | `%TEMP%\torch_cache` | Recommended on Windows PowerShell before running `pytest` or PyTorch training to keep Inductor cache writes inside writable `%TEMP%`. |

```powershell
# Recommended session environment variables in PowerShell
$env:TORCHINDUCTOR_CACHE_DIR = "$env:TEMP\torch_cache"
```

### 2.3 Windows Localhost Proxy Bypass Rule
Both `runtime/server/mcp_bridge.py` (`httpx.Client(..., trust_env=False)` for local hosts), `training/run_continual_replay.py`, `data_pipeline/synthetic_expander.py`, and `qaqc/run_signoff_gate4_gate5.py` explicitly disable HTTP proxy inheritance for `127.0.0.1` / `localhost`. When scripting custom REST checks in Python on Windows, always construct your opener with `urllib.request.ProxyHandler({})` or `httpx.Client(trust_env=False)`.

---

## 3. Daemon Lifecycle & Hot-Reload Operations

### 3.1 Starting the Persistent Inference Daemon
```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "$env:TEMP\torch_cache"
Set-Location "O:\Data\Programming\Github\NCM_Workflow\ncm_platform"
.\.venv\Scripts\python.exe -m uvicorn runtime.server.api:app --host 127.0.0.1 --port 8765
```
At startup, the daemon:
1. Loads `NCM_REGISTRY_PATH` (`config/registry.json` by default).
2. Warms up CUDA kernels and the isolated `python -I` verifier subprocess once so the first user request does not hit a cold-start penalty.
3. Initializes `NCMKnowledgeDB` at `ncm_knowledge.db`.

### 3.2 Checking Health, Roster & Zero-Downtime Hot-Reload
```powershell
.\.venv\Scripts\python.exe -c "import urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); print(op.open('http://127.0.0.1:8765/health').read().decode())"
.\.venv\Scripts\python.exe -c "import urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); print(op.open('http://127.0.0.1:8765/v1/ncm/roster').read().decode())"
```
To reload updated LoRA adapters or a modified `registry.json` into the running process with zero client downtime and automatic `gc.collect()` + `torch.cuda.empty_cache()` cleanup:
```powershell
.\.venv\Scripts\python.exe -c "import urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); req=urllib.request.Request('http://127.0.0.1:8765/v1/ncm/reload', data=b'', method='POST'); print(op.open(req).read().decode())"
```

---

## 4. Complete REST API & MCP Bridge Reference

### 4.1 REST Endpoints (`runtime/server/api.py`)

| Method & Path | Purpose | Status Codes |
| :--- | :--- | :--- |
| `GET /health` | Returns `status`, `device`, `loaded_pools`, `loaded_experts`, and live `memory_gb`. | `200` |
| `GET /v1/ncm/roster` | Returns pool configs (`seq_len`, `vocab_size`, `scales`, `description`) and expert metadata (`pool`, `verifier`, `default_temperature`, `fallback_expert`, `description`). | `200` |
| `POST /v1/ncm/reload` | Reloads `registry.json` + adapters in-place with VRAM cleanup. | `200` |
| `POST /v1/ncm/generate` | Generates standalone function, logic answer, or UI component from `header` (supports `expert="auto"`). | `200`, `404` (unknown expert), `422` (`WindowExceededError` / validation) |
| `POST /v1/ncm/infill` | Infills missing span between `prefix_code` and `suffix_code` (native FIM on `hf_lora`). | `200`, `404` (unknown expert), `422` (`WindowExceededError` / validation) |
| `GET /v1/models` | OpenAI-compatible model listing (`ncm-auto`, `ncm-base`, `ncm-<expert>`). | `200` |
| `POST /v1/completions` | OpenAI completion API supporting `prompt` (`str`/`list[str]`), `stop`, `echo`, and `logprobs` (`max_tokens=0` supported for log-likelihood harnesses). | `200`, `404` |
| `POST /v1/chat/completions` | OpenAI chat completion API routing multi-turn `messages` across active experts (`model="ncm-auto"`). | `200`, `404` |

### 4.1.1 Standard Benchmark Harness Trial Commands (`lm-eval` / `EvalPlus`)
```powershell
# Disable telemetry logging during external benchmark sweeps
$env:NCM_BENCHMARK_MODE = "1"

# EleutherAI lm-evaluation-harness (multiple-choice MMLU / ARC / GSM8K against local :8765)
lm_eval --model local-completions `
  --model_args model=ncm-logic_reasoner,base_url=http://127.0.0.1:8765/v1/completions,tokenizer_backend=huggingface `
  --tasks gsm8k,arc_easy

# EvalPlus (HumanEval+ / MBPP+ against local OpenAI chat endpoint)
evalplus.evaluate --model ncm-core --dataset humaneval --backend openai --base-url http://127.0.0.1:8765/v1
```

#### `POST /v1/ncm/generate` Request Schema
```json
{
  "expert": "data",
  "header": "def zscore_series(values: list[float]) -> list[float]:\n    \"\"\"Return population z-scores (ddof=0) of values using pandas Series; return all 0.0 if std is 0.\"\"\"",
  "unit_tests": [
    "res = zscore_series([10.0, 20.0, 30.0]); assert abs(res[1]) < 1e-6",
    "assert zscore_series([4.0, 4.0]) == [0.0, 0.0]"
  ],
  "required_selectors": null,
  "num_candidates": 4,
  "temperature": null,
  "enable_branching": true
}
```
- **Conditioning budget:** `pack_header_condition` rejects headers exceeding `seq_len - 32` tokens (`480` tokens on `seq_len=512`), returning HTTP `422`.
- **`temperature`:** Omit or pass `null` to use the expert's calibrated default from `config/registry.json` (`0.35`–`0.40`). Pass `0.0` for fast single-pass greedy decoding (`num_candidates: 1`).
- **`max_new_tokens`:** `160` tokens for code domains (`320` for `web_ui` HTML+CSS components; `128` for `/v1/ncm/infill`).

#### `POST /v1/ncm/infill` Request Schema
```json
{
  "expert": "core",
  "prefix_code": "def sum_evens(nums):\n    total = 0\n    for x in nums:\n        ",
  "suffix_code": "\n    return total",
  "unit_tests": ["assert sum_evens([1, 2, 3, 4, 6]) == 12"],
  "num_candidates": 4,
  "temperature": null
}
```

#### Unified `CodeResponse` Payload
```json
{
  "code": "def sum_evens(nums):\n    total = 0\n    for x in nums:\n        if x % 2 == 0:\n            total += x\n    return total",
  "ast_valid": true,
  "tests_passed": true,
  "error": null,
  "entropy_score": 0.0,
  "branched_to": null,
  "latency_ms": 599.66,
  "candidate_index": 0,
  "pool_id": "pool_coder_05b"
}
```

### 4.2 MCP Stdio Bridge (`runtime/server/mcp_bridge.py`, `v2.1.0`)
Register [config/mcp_client_config.json](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/config/mcp_client_config.json) in your MCP host (Claude Desktop, Antigravity, Cursor, or custom agent runner):
```json
{
  "mcpServers": {
    "ncm-platform": {
      "command": "O:/Data/Programming/Github/NCM_Workflow/ncm_platform/.venv/Scripts/python.exe",
      "args": ["-m", "runtime.server.mcp_bridge"],
      "cwd": "O:/Data/Programming/Github/NCM_Workflow/ncm_platform",
      "env": {
        "NCM_DAEMON_URL": "http://127.0.0.1:8765"
      }
    }
  }
}
```
Exposed MCP tools (`skills/ncm_orchestrator_skill/schemas/ncm_tools.json`):
1. `ncm_list_experts()` -> `GET /v1/ncm/roster`
2. `ncm_generate_function(expert, header, unit_tests?, required_selectors?, num_candidates?, temperature?)` -> `POST /v1/ncm/generate`
3. `ncm_infill_block(expert, prefix_code, suffix_code, unit_tests?, num_candidates?, temperature?)` -> `POST /v1/ncm/infill`

---

## 5. 9-Specialist Roster & Domain Usage Rules

| Expert | Pool / Temp | Verifier Mode | Expected `header` Format | Sandbox & Notes |
| :--- | :---: | :--- | :--- | :--- |
| **`core`** | `0.40` | `python_ast_exec` | Typed Python `def ...:` + `"""docstring"""` | Isolated `python -I` batch subprocess (`2.0s`), forbids `os.system`/`subprocess`/`open`/`eval`. |
| **`data`** | `0.40` | `python_ast_exec` | Typed `def ...:` mentioning `pandas`/`pd` | Lazy-loads `import pandas as pd` (`>= 5.0s` timeout) only when `pd`/`pandas` appears in code or tests. |
| **`scimath`** | `0.35` | `python_ast_exec` | Typed `def ...:` with `numpy`/`scipy`/`sympy` contract | Pre-imports `numpy as np` + Python math stdlib inside `python -I`. |
| **`grid`** | `0.40` | `python_ast_exec` | Power engineering signature + units (`MW`, `kV`, `MVA`) | Evaluates per-unit, power factor, apparent power, and line loss formulas deterministically. |
| **`godot_4_7`** | `0.40` | `gdscript_static_headless` | `# doc-comment\nfunc name(a: Type) -> RetType:` | Enforces Godot 4.x rules (rejects `yield(`, legacy `export var`, `KinematicBody`, Tween3); runs `godot --headless` if on `PATH`. |
| **`web_ui`** | `0.40` | `web_ui` | `<!-- Component: ... -->\n<section class="name">` | `max_new=320`; balanced nested HTML tag check + `html5lib(strict=False)` + `required_selectors` CSS/attribute verification. |
| **`web_js`** | `0.40` | `web_js` | `/** JSDoc */\nfunction name(args) {` | String/comment-aware brace balancing + **`node --check`** + **Node `vm` unit-test execution** (`assert.strictEqual`, `assert.deepStrictEqual`). |
| **`java_core`** | `0.40` | `java_core` | `/** Javadoc */\npublic static Type method(...) {` | Balanced brace & static structural validation; auto-upgrades to `javac` + `java -ea` when JDK 17+ is on `PATH`. |
| **`matlab_sim`** | `0.35` | `matlab_sim` | `function [out] = fn(in)\n% Help comment.` | Quote-aware `%` stripping + `function`/`end` block depth validation; auto-upgrades to `octave-cli` when on `PATH`. |
| **`logic_reasoner`** | `0.20` | `logic_qa` | Syllogisms, word problems, boolean puzzles (`Reasoning:`) or `Question: ...\nA..D\nAnswer:` | Validates `#### <ans>` / `Answer: <ans>` against `expected:<val>` or Python PoT asserts; rejects follow-up `Question:` hallucinations. |

---

## 6. Data Curation, Freshness & Expansion Runbook (`data_pipeline`)

1. **Ingest Raw Corpora (`data_pipeline.ingest_corpora`):**
   - Local directory: `.\.venv\Scripts\python.exe -m data_pipeline.ingest_corpora local --source-dir <path> --out-dir data/raw --max-files 5000`
   - MBPP train + held-out benchmark split: `.\.venv\Scripts\python.exe -m data_pipeline.ingest_corpora mbpp --train-out data/raw/mbpp_train.jsonl --benchmark-out benchmarks/mbpp_test_holdout.jsonl`
   - HF streaming / instruct: subcommands `hf-stream --dataset <repo> --ext .py` and `hf-instruct --dataset <repo>`
2. **Build Release Spec Snapshots (`data_pipeline.release_spec_indexer`):**
   ```powershell
   .\.venv\Scripts\python.exe -m data_pipeline.release_spec_indexer --module pandas --submodules --out data/specs/release_spec_pandas.json
   ```
   *(Or `--skill-dir <path>` for Godot / non-Python JSON references.)*
3. **Freshness Audit & LLM Revision (`data_pipeline.audit_and_revise`):**
   - Audit only: `.\.venv\Scripts\python.exe -m data_pipeline.audit_and_revise --mode audit --domain python --input data/raw/src.jsonl --deprecated append,iteritems`
   - Revise stale records (requires `--output` and `--docs`, optional `--release-spec` & `--knowledge-db`):
     ```powershell
     .\.venv\Scripts\python.exe -m data_pipeline.audit_and_revise --mode revise --domain data --input data/raw/pandas_raw.jsonl --output data/clean/pandas_fresh.jsonl --quarantine data/quarantine/pandas_quar.jsonl --docs data/specs/pandas_migration.md --release-spec data/specs/release_spec_pandas.json --deprecated append,iteritems --base-url http://127.0.0.1:8080/v1 --knowledge-db ncm_knowledge.db
     ```
4. **Synthetic Expansion & Open Frontier Resolution (`data_pipeline.synthetic_expander`):**
   - Prompt-file expansion (`prompts/pool_a_expansion_prompts.json` or `prompts/pool_b_expansion_prompts.json`):
     ```powershell
     .\.venv\Scripts\python.exe -m data_pipeline.synthetic_expander --prompts prompts/pool_a_expansion_prompts.json --specialist ncm-py-core --out data/clean/core_synth.jsonl --batches 10 --base-url http://127.0.0.1:8080/v1
     ```
   - Telemetry frontier expansion (reads `frontier_questions` where `resolved = 0` and automatically marks resolved rows `resolved = 1` upon verifier pass):
     ```powershell
     .\.venv\Scripts\python.exe -m data_pipeline.synthetic_expander --from-frontier-db ncm_knowledge.db --domain core --limit 10 --out data/clean/frontier_resolved.jsonl --base-url http://127.0.0.1:8080/v1
     ```
5. **Deduplicate & Leakage Filter (`data_pipeline.dedup_and_validate`):**
   ```powershell
   .\.venv\Scripts\python.exe -m data_pipeline.dedup_and_validate --inputs data/clean/core_raw.jsonl data/clean/core_synth.jsonl --benchmarks benchmarks/mbpp_test_holdout.jsonl benchmarks/eval_domains_pool_a_b.jsonl --out data/train_v5/pool_a_core.jsonl
   ```

---

## 7. Specialist Training & Continual-Learning Runbook (`training` & `runtime.telemetry`)

1. **Train or Resume a LoRA Specialist (`training.train_lora_specialist`):**
   ```powershell
   # Fresh specialist LoRA
   .\.venv\Scripts\python.exe -m training.train_lora_specialist --expert core --inputs data/train_v5/pool_a_core.jsonl --base-model checkpoints/coder_05b/base --out-dir checkpoints/coder_05b/adapters/core --epochs 2 --batch-size 8 --lr 2e-4 --device cuda

   # Incremental fine-tune on existing adapter weights (no random reset)
   .\.venv\Scripts\python.exe -m training.train_lora_specialist --expert core --inputs data/clean/core_new.jsonl --base-model checkpoints/coder_05b/base --resume-adapter-dir checkpoints/coder_05b/adapters/core --out-dir checkpoints/coder_05b/adapters/core --epochs 1 --lr 5e-5 --device cuda
   ```
2. **Inspect & Manage Telemetry Store (`runtime.telemetry.knowledge_db`):**
   ```powershell
   .\.venv\Scripts\python.exe -m runtime.telemetry.knowledge_db --stats
   .\.venv\Scripts\python.exe -m runtime.telemetry.knowledge_db --list-frontier 15 --domain web_ui
   .\.venv\Scripts\python.exe -m runtime.telemetry.knowledge_db --export-verified data/clean/core_verified.jsonl --domain core
   .\.venv\Scripts\python.exe -m runtime.telemetry.knowledge_db --resolve-frontier 12
   ```
3. **Closed-Loop Continual Replay & Daemon Hot-Reload (`training.run_continual_replay`):**
   Exports passing `verified_samples` for `--expert`, deduplicates + leakage-checks against `benchmarks/`, resumes existing LoRA weights (`lr=5e-5`), saves the adapter, and calls `POST /v1/ncm/reload`:
   ```powershell
   $env:TORCHINDUCTOR_CACHE_DIR = "$env:TEMP\torch_cache"
   .\.venv\Scripts\python.exe -m training.run_continual_replay --expert core --base-train data/train_v5/pool_a_core.jsonl --adapter-dir checkpoints/coder_05b/adapters/core --epochs 1 --device cuda
   ```

---

## 8. QA/QC Verification & Production Sign-Off (`tests` & `qaqc`)

| Check | Exact Command | Current Verified Result |
| :--- | :--- | :--- |
| **Consolidated Regression Suite (`7` tests)** | `.\.venv\Scripts\python.exe -m pytest tests/test_ncm_platform.py -v` | **`7/7` PASS (`42.22s`)** |
| **Zero `RuntimeWarning` Check** | `.\.venv\Scripts\python.exe -W error::RuntimeWarning -m runtime.telemetry.knowledge_db --stats` | **Exit `0` (`0` warnings)** |
| **Gate 1 Data Hygiene (Pool A / Pool B)** | `.\.venv\Scripts\python.exe -m qaqc.run_qaqc_gates --gate 1 --data-dir data/train_v5 --pool-prefix pool_a_ --seq-len 256` | **`PASS`** (`33,117` Pool A / `8,555` Pool B + `1,200` `logic_reasoner`, `0` leak) |
| **Gate 3 Specialist Audit (`MBPP-252`)** | `.\.venv\Scripts\python.exe -m qaqc.run_qaqc_gates --gate 3 --expert core --benchmark benchmarks/mbpp_test_holdout.jsonl` | **`PASS`** (`100%` AST, `50.0%` Greedy / `60.71%` Bo4) |
| **Unified Gate 4 & Gate 5 Sign-Off (`v2.2` Round 10)** | `.\.venv\Scripts\python.exe -m qaqc.run_signoff_gate4_gate5` | **`PASS`** (`130` calls/`0` 5xx, `100%` AST, `95.83%` 48-task pass, `68%` `MBPP-25`, `86.67%` `logic_reasoner`, OpenAI chat/`logprobs` `4/4` OK, `1.248 GB` VRAM) |

---

## 9. Troubleshooting Reference

- **`pytest.exe` trampoline error on Windows:** Use `.\.venv\Scripts\python.exe -m pytest tests/test_ncm_platform.py -v`.
- **PyTorch Inductor / Unsloth cache `WinError 5` access denied:** Export `$env:TORCHINDUCTOR_CACHE_DIR = "$env:TEMP\torch_cache"` before starting Python/pytest.
- **HTTP `422` (`Header length exceeds max conditioning budget (480)`):** Trim large docstrings/comments or split into smaller standalone functions before calling `/v1/ncm/generate`.
- **Java/MATLAB/Godot `tests_passed: true` with `"not found in PATH"` or static-only check:** Expected when `javac`/`java`, `octave-cli`, or `godot` are absent from host `PATH`; install JDK 17+, GNU Octave, or Godot 4.x CLI and add to `PATH` to enable live binary execution.
- **Localhost timeout / proxy interference:** Bypass Windows system proxy (`ProxyHandler({})` or `trust_env=False`) for `http://127.0.0.1:8765`.
