# NCM Platform — Consolidated Dataset, Training & Multi-Pool Specialist Runtime (`v3.1.0`)

Consolidated engineering package for curating fresh datasets, training **Next-Concept Modeling (NCM)** and quantized **PEFT LoRA** specialists across up to **20 active domains** (`core`, `algo_competitive`, `data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`, `logic_reasoner`, `math_pot`, `stem_mcq_cot`, `sql_analytics`, `shell_cli_ops`, `devops_config_yaml`, `security_sast_hardening`, `structured_data_extract`, `bugfix_diff_patch`, `api_schema_contracts`), and serving them via FastAPI (`http://127.0.0.1:8765`), Zero-LLM Behavioral Consensus Ensemble Judging (`POST /v1/ncm/ensemble`), OpenAI `/v1/*` APIs, native FIM `/v1/ncm/infill`, and the **LLM-to-NCM MCP Bridge** ([`runtime/server/mcp_bridge.py`](runtime/server/mcp_bridge.py), [`config/mcp_client_config.json`](config/mcp_client_config.json)).

## Active Runtime Tiers

### 1. `v3.1.0` Reference Model (`config/registry_v31_15b_20experts.json`, `<= 2.50 GB` Branch)
- **Backbone & Adapters:** Shared **`Qwen/Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 Double-Quant** (`checkpoints/coder_15b_instruct/base/`) + **20 rank-16 BF16 PEFT LoRA specialists** (`checkpoints/coder_15b_instruct/adapters/<expert>/`) inside **`1.7525 GB` total VRAM** (`0.0876 GB` amortized/expert, leaving `~0.75 GB` headroom under `2.50 GB`). *(14-specialist `v3.0.0` baseline at `1.5461 GB` also preserved in `config/registry_v30_15b_25gb.json`.)*
- **Verified `v3.1.0` Reference Benchmark Snapshot (`v310_full_reference_validation.json`, `0` DB pollution):**
  - **Gate 1 & Gate 4/5 Production Sign-Off:** **`PASS`** (`130` stress calls, `0` 5xx, `0` leakage, `22` OpenAI models, `100%` AST, `48/48` multi-domain, `72.0%` MBPP-25, `12/15` FIM, `93.33%` logic-30, live MCP OK).
  - **Live Demos:** `demos/run_microgrid_work_demo.py` (**7/7**), `demos/run_mcp_polyglot_demo.py` (**5/5**).
  - **Wave-1 New Specialists (`benchmarks/eval_v26_new_specialists_60.jsonl`):** **`100%` router / `100%` AST / `90.0%` (`54/60`)** (`bugfix_diff_patch`, `devops_config_yaml`, `api_schema_contracts` `10/10`; `structured_data_extract` `9/10`; `shell_cli_ops` `8/10`; `security_sast_hardening` `7/10`).
  - **Tier 1 Holdouts:** `Multi-Domain 48` **`100.0%` (`48/48`)**; `Expanded 100` **`97.0%` (`97/100`)**; `Logic-30` **`96.67%` (`29/30`)** vs `0%` base; `MBPP-252` Ensemble **`67.06%` (`169/252`)** (`ncm-base` `25.0%` -> `core pass@1` `55.16%` -> `N=4` `65.87%`).
  - **Tier 2 EvalPlus (Zero Leakage):** `HumanEval / HE+` (`164`) **`62.80% / 59.76%`** (`103 / 98`, vs `15.24% / 14.02%` NF4 base); `MBPP / MBPP+` (`150`) **`68.00% / 55.33%`** (`102 / 83`, vs `31.33% / 28.00%` NF4 base).
  - **Tier 3 Reasoning (Zero Leakage):** `ARC-Easy` **`85.0%`**, `ARC-Challenge` **`71.0%`** (`stem_mcq_cot`, `100` tasks each); `GSM8K PoT@6` **`44.0%`** (`100%` AST, `40.0%` greedy, `58.0%` oracle@6).

### 2. `v2.5.0` Compact Tier (`config/registry.json`, `main` Branch, `<= 1.50 GB`)
- **Default Production Pool (`pool_coder_05b`, `backend: "hf_lora"` in `config/registry.json`):** Shared **`Qwen/Qwen2.5-Coder-0.5B-Instruct` BF16** backbone (`checkpoints/coder_05b_instruct/base/`) with **14 rank-16 PEFT LoRA specialists** (`checkpoints/coder_05b_instruct/adapters/<expert>/`), fitting inside **`1.3791 GB` total VRAM** (`91.9%` of `1.50 GB` ceiling, **`0.0985 GB` amortized/domain**).
- **OpenAI & Benchmark Compatibility:** Exposes `GET /v1/models` (`16` models), `POST /v1/completions` (`echo` + `logprobs`), `POST /v1/chat/completions`, `POST /v1/ncm/ensemble`, `NCM_BENCHMARK_MODE=1` / `X-NCM-No-Log: 1`, and editable `uv` package install (`ncm-platform==2.5.0`, **`21/21` `pytest` passing in `106.41s`**).
- **Verified `v2.5.0` Benchmark Snapshot (`0` telemetry pollution at `422` DB invocations):**
  - `MBPP-252` Holdout: `ncm-base` `3.57%` -> `core pass@1` `48.02%` -> `N=4` `57.14%` (`144/252`) -> **`Ensemble 57.94%` (`146/252`)**;
  - `8-Domain 48-Task`: **`100.0%` (`48/48`)** router & **`100.0%` (`48/48`)** verified pass (all 8 domains `6/6`, including refreshed `data`);
  - `100-Task 10-Domain` (`benchmarks/eval_specialists_v25.jsonl`): **`100.0%` (`100/100`)** router / **`95.0%` (`95/100`)** verified pass (`8/10` domains at `10/10` including `data` & `sql_analytics`, `web_js` `9/10`, `algo_competitive` `6/10`);
  - `SQL-001..010` `+1` Ablation: `ncm-base` `40.0%` (`4/10`) -> **`sql_analytics 100.0%` (`10/10`, `+60.0 pp`)**;
  - `Logic-30`: **`90.0%` (`27/30`)** vs `3.33%` (`1/30`) `ncm-base`;
  - EvalPlus `HumanEval / HE+` (`164`, zero-leak): `core` `50.61% / 46.95%` -> `N=4` `55.49% / 50.00%` (`91 / 82`) -> **`Ensemble 57.93% / 51.83%` (`95 / 85`, `+2.44 / +1.83 pp` over `N=4`, `+1.83 pp HE+` vs `v2.4.0`)**;
  - EvalPlus `MBPP / MBPP+` (`150`, zero-leak): `core` `42.00% / 35.33%` -> `N=4` `50.67% / 43.33%` (`76 / 65`) -> **`Ensemble 55.33% / 45.33%` (`83 / 68`, `+4.66 / +2.00 pp` over `N=4`, `+5.33 pp MBPP+` vs `v2.4.0`)**;
  - `GSM8K` `math_pot` 0-shot `PoT@6` **`32.0%`** (`100%` AST); `stem_mcq_cot` (`100` blind tasks) `ARC-Easy` **`57.0%`**, `ARC-Challenge` **`34.0%`**.
- **Rollback & Legacy NCM Pools:** Original `v2.2.1` Base model & 10 adapters remain untouched at `checkpoints/coder_05b/` (`config/registry_v22_base_backup.json`), and scratch `ncm_vq` pools (`pool_a` / `pool_b`) remain in `config/registry_ncm_vq_backup.json`.
- **Full Documentation & Feature Deck:** See [NCM_OPERATIONS_AND_USER_GUIDE.md](docs/NCM_OPERATIONS_AND_USER_GUIDE.md) for task execution & CLI/API reference, [NCM_ARCHITECTURE_DECISIONS_AND_CLASSROOM_GUIDE.md](docs/NCM_ARCHITECTURE_DECISIONS_AND_CLASSROOM_GUIDE.md) for all ADRs, architecture evolution, and the 6-lab classroom walkthrough, and open [NCM_Platform_Presentation.html](docs/NCM_Platform_Presentation.html) in any browser for the 16-slide feature, use-case, and roadmap showcase.

## Target Hardware & Environment Setup (AMD AI 365 32GB + RTX 5080 16GB)

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## Operational Workflow

### 1. Verify Automated Test Suite & Telemetry Store
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ncm_platform.py -v
.\.venv\Scripts\python.exe -m runtime.telemetry.knowledge_db --stats
```

### 2. Data Curation, Freshness Revision & Frontier Expansion
```powershell
# Index active Python library release specs
.\.venv\Scripts\python.exe -m data_pipeline.release_spec_indexer --module pandas --out data/specs/release_spec_pandas.json

# Audit & revise stale corpora via local OpenAI-compatible server (http://127.0.0.1:8080/v1)
.\.venv\Scripts\python.exe -m data_pipeline.audit_and_revise --mode revise --domain data --input data/raw/pandas_raw.jsonl --output data/clean/pandas_fresh.jsonl --quarantine data/quarantine/pandas_quar.jsonl --docs data/specs/pandas_migration.md --release-spec data/specs/release_spec_pandas.json --deprecated append,iteritems --knowledge-db ncm_knowledge.db

# Expand synthetic prompts OR resolve open frontier_questions from ncm_knowledge.db
.\.venv\Scripts\python.exe -m data_pipeline.synthetic_expander --prompts prompts/pool_a_expansion_prompts.json --specialist ncm-py-core --out data/clean/core_synth.jsonl --batches 20
.\.venv\Scripts\python.exe -m data_pipeline.synthetic_expander --from-frontier-db ncm_knowledge.db --domain core --limit 10 --out data/clean/core_frontier.jsonl

# Deduplicate & assert 0% benchmark leakage
.\.venv\Scripts\python.exe -m data_pipeline.dedup_and_validate --inputs data/clean/core_raw.jsonl data/clean/core_synth.jsonl --benchmarks benchmarks/mbpp_test_holdout.jsonl --out data/train_v5/pool_a_core.jsonl
```

### 3. Train / Continually Update LoRA Specialists (`pool_coder_05b`)
```powershell
# Train or resume a single domain LoRA specialist
.\.venv\Scripts\python.exe -m training.train_lora_specialist --expert core --inputs data/train_v5/pool_a_core.jsonl --base-model checkpoints/coder_05b/base --out-dir checkpoints/coder_05b/adapters/core

# Continual-learning replay from ncm_knowledge.db verified_samples + zero-downtime daemon reload
.\.venv\Scripts\python.exe -m training.run_continual_replay --expert core --base-train data/train_v5/pool_a_core.jsonl --adapter-dir checkpoints/coder_05b/adapters/core --epochs 1 --device cuda
```
*(Legacy scratch NCM training scripts `training.train_tokenizer`, `training.train_stage1_vqvae`, and `training.train_stage2_specialist` remain available for `pool_a` / `pool_b` experiments.)*

### 4. Serve FastAPI Daemon, Connect MCP & Run QA/QC Sign-Off Gates
```powershell
# Start persistent FastAPI daemon (serves all 9 specialists inside 1.2152 GB VRAM)
.\.venv\Scripts\python.exe -m uvicorn runtime.server.api:app --host 127.0.0.1 --port 8765

# Connect an MCP client using config/mcp_client_config.json (runs python -m runtime.server.mcp_bridge)
.\.venv\Scripts\python.exe -m runtime.server.mcp_bridge

# Run QA/QC Stop Gates 1-3 (offline) and Stop Gates 4-5 (live :8765 + MCP sign-off)
.\.venv\Scripts\python.exe -m qaqc.run_qaqc_gates --gate 1 --data-dir data/train_v5 --pool-prefix pool_a_ --seq-len 256
.\.venv\Scripts\python.exe -m qaqc.run_qaqc_gates --gate 3 --expert core --benchmark benchmarks/mbpp_test_holdout.jsonl
.\.venv\Scripts\python.exe -m qaqc.run_signoff_gate4_gate5
```
