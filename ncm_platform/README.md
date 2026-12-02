# NCM Platform — Consolidated Dataset, Training & Multi-Pool Specialist Runtime (`v2.5.0`)

Consolidated engineering package for curating fresh datasets, training **Next-Concept Modeling (NCM)** and **PEFT LoRA** specialists across all **14 active domains** (`core`, `algo_competitive`, `data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`, `logic_reasoner`, `math_pot`, `stem_mcq_cot`, `sql_analytics`), and serving them via FastAPI (`http://127.0.0.1:8765`), Zero-LLM Behavioral Consensus Ensemble Judging (`POST /v1/ncm/ensemble`), OpenAI `/v1/*` APIs, native FIM `/v1/ncm/infill`, and MCP stdio (`config/mcp_client_config.json`).

## Active Runtime Architecture (`v2.5.0`)

- **Default Production Pool (`pool_coder_05b`, `backend: "hf_lora"` in `config/registry.json`):** Shared **`Qwen/Qwen2.5-Coder-0.5B-Instruct` BF16** backbone (`checkpoints/coder_05b_instruct/base/`) with **14 rank-16 PEFT LoRA specialists** (`checkpoints/coder_05b_instruct/adapters/<expert>/`), fitting inside **`1.3791 GB` total VRAM** (`91.9%` of `1.50 GB` ceiling, **`0.0985 GB` amortized/domain**) with SDPA attention, persistent `python -I` worker sandbox (`eval_python_probes_batch`), AST/type-inferred Behavioral Boundary Consensus Ensemble pooling, read-only SQLite execution verifier (`sql_sqlite`), token-triggered structural `StoppingCriteria`, single-adapter hot-reload (`/v1/ncm/reload`), and `expert="auto"` routing (including `sql_analytics`, `def solve():` -> `math_pot`).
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
