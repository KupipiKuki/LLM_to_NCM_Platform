# NCM Platform — Session Handoff & QA/QC Readiness Summary (2026-11-25)

## 1. Platform Overview & Live State
- **Consolidated Package:** `O:\Data\Programming\Github\NCM_Workflow\ncm_platform\` (all 4 original archive directories remain untouched at repo root).
- **Hardware:** AMD Ryzen AI 9 365 (32 GB RAM) + **NVIDIA GeForce RTX 5080 Laptop GPU (16 GB, `bf16: True`)**.
- **Active Production Runtime:** Persistent FastAPI daemon live at `http://127.0.0.1:8765` serving **all 9 domain specialists** (`core`, `data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`) on a shared **`Qwen/Qwen2.5-Coder-0.5B` BF16 backbone (`0.9202 GB`) + 9 domain LoRA adapters (`1.2152 GB` total VRAM, `< 1.50 GB` budget)** with `POST /v1/ncm/reload`, native FIM `/v1/ncm/infill`, MCP stdio bridge (`config/mcp_client_config.json`), and `ncm_knowledge.db` continual-learning telemetry.
- **Dual-Backend Support:** `NCMModelRegistry` & `NCMInferenceEngine` support both `backend: "hf_lora"` (active in `config/registry.json`) and pure from-scratch `backend: "ncm_vq"` (preserved in `config/registry_ncm_vq_backup.json` with all 9 trained Pool A `L=256` & Pool B `L=512` VQ-VAE + Stage 2 checkpoints intact).

---

## 2. Verified Gate & Benchmark Scorecard

| Gate / Benchmark | Artifact / Command | Result | Status |
| :--- | :--- | :--- | :--- |
| **Unit & FastAPI Suite** | `.\.venv\Scripts\python.exe -m pytest tests/test_ncm_platform.py -v` | **`6/6` PASS (`46.27s`, MCP parity + frontier loop + offline `hf_lora` replay tests)** | **PASS** |
| **Gate 1: Pool A Data Hygiene** | `qaqc/reports/gate1_data_report.json` | **`31,012 core`, `797 data`, `806 scimath`, `349 godot_4_7`, `153 grid`** (`0` leak, `0%` unbound, `0%` Godot 3) | **PASS** |
| **Gate 1: Pool B Data Hygiene** | `qaqc/reports/gate1_pool_b_report.json` | **`3,990 java_core`, `3,979 web_js`, `341 web_ui`, `245 matlab_sim`** (`0` leak, `100%` prefix match) | **PASS** |
| **Gate 3: `core` Held-Out `MBPP` (`252` tasks)** | `qaqc/reports/gate3_core_report.json` | **AST: `100.0%` (`252/252`)** Greedy & Bo4 \| **Pass@1: `50.00%` Greedy / `60.71%` Bo4** (`10.9×` over scratch v8) | **PASS** |
| **Gate 4 Runtime & 100-Call Stress** | `qaqc/reports/gate4_gate5_signoff_report.json` | **`100` mixed calls (`0` 5xx errors), HTTP `404`/`422` & sandbox containment PASS, `0` leak** | **PASS** |
| **Gate 5 Multi-Domain (`48` tasks, `8` experts)** | `benchmarks/eval_domains_pool_a_b.jsonl` | **`97.92%` (`47/48`) AST \| `91.67%` (`44/48`) Pass** (`grid`, `java_core`, `matlab_sim`, `web_js`, `web_ui` `6/6`; `godot_4_7`, `scimath` `5/6`; `data` `4/6`) | **PASS** |
| **Native FIM `/v1/ncm/infill` (`15` calls)** | `qaqc/reports/gate4_gate5_signoff_report.json` | **`15/15` (`100%`) AST \| `14/15` (`93.3%`) Pass \| `599.66 ms` median** | **PASS** |
| **`core` Speculative Bo4 (`MBPP-25`)** | `qaqc/reports/gate4_gate5_signoff_report.json` | **`25/25` (`100%`) AST \| `15/25` (`60.0%`) Pass \| `1,876.45 ms` median** | **PASS** |
| **Live MCP Stdio Bridge (`v2.1.0`)** | `runtime/server/mcp_bridge.py` | **`ncm_list_experts`, `ncm_generate_function` (`required_selectors`), `ncm_infill_block` all PASS** | **PASS** |
| **Live Continual-Learning Replay (`core`)** | `training/run_continual_replay.py` | **`32` verified exported \| `31,015` deduped (`29` leakage dropped) \| Epoch 1 loss `0.3418` (`PeftModel` resume, `lr=5e-5`) \| `daemon_reloaded=true`** | **PASS** |
| **Combined 9-Specialist VRAM (Post-Stress)** | `GET /health` | **`1.2152 GB`** (`81.0%` of `1.50 GB` budget, unchanged before/after `100` stress calls) | **PASS** |

---

## 3. Key New Assets & Commands

### Runtime, MCP & Continual Learning
- **FastAPI Daemon:** `.\.venv\Scripts\python.exe -m uvicorn runtime.server.api:app --host 127.0.0.1 --port 8765`
- **Live Hot-Reload:** `POST http://127.0.0.1:8765/v1/ncm/reload`
- **MCP Client Config:** `config/mcp_client_config.json` (forwards `ncm_generate_function`, `ncm_infill_block`, `ncm_list_experts` to `:8765` with `30s` timeout and localhost proxy bypass).
- **Continual-Learning Replay:**
  ```powershell
  .\.venv\Scripts\python.exe -m runtime.telemetry.knowledge_db --stats
  .\.venv\Scripts\python.exe -m training.run_continual_replay --expert core --base-train data/train_v5/pool_a_core.jsonl --adapter-dir checkpoints/coder_05b/adapters/core
  ```

### Checkpoints on Disk
- **Pretrained LoRA Pool (`checkpoints/coder_05b/`):** `base/` (`Qwen2.5-Coder-0.5B` BF16, `0.9202 GB`) + 9 adapters (`adapters/{core,data,scimath,grid,godot_4_7,web_ui,web_js,java_core,matlab_sim}/`).
- **Pure Scratch NCM Pools (Archived/Switchable):** `checkpoints/pool_a/` (`L=256`, `vq_shared_py_gd.pt` `97.94%` recon + 5 Stage 2 v8 specialists) and `checkpoints/pool_b/` (`L=512`, `dim=320`, `vq_shared_web_sys.pt` `90.41%` recon + 4 Stage 2 specialists).

---

## 4. Round 8 QA/QC Remediations Applied & Remaining Optional Items
1. **Completed Round 8 Remediations (`R8-01`–`R8-04`):**
   - `runtime/engine/inference.py`: Added structural boundary `StoppingCriteria` (`_make_boundary_stopper` backed by unified `_scan_code_boundary`), two-stage speculative verification (`N=1` greedy check before generating `B-1` sampled candidates), `web_ui` `max_new=320`, and comment/string/triple-quote/nested-HTML-aware trimming.
   - `runtime/engine/verifiers.py`: Added lazy on-demand `pandas as pd` prelude injection (`_sandbox_prelude_for`) so `data` tasks have `pd` available without adding cold-start import latency to pure stdlib checks.
   - `runtime/engine/loader.py`: Added `gc.collect()` and `torch.cuda.empty_cache()` in `NCMModelRegistry.load_all()` to prevent VRAM growth on `/v1/ncm/reload`.
   - `training/train_lora_specialist.py` & `training/run_continual_replay.py`: Added `PeftModel.from_pretrained(..., is_trainable=True)` adapter resume (`lr=5e-5` on replay) and `PACKAGE_ROOT`-anchored paths.
   - `tests/test_ncm_platform.py`: Added `test_hf_lora_backend_trimming_and_continual_replay` covering trimmers, lazy pandas prelude, and offline CPU LoRA resume.
2. **Optional Host Compilers:** Installing `javac`/`java` (JDK 17+) and `octave-cli` on `PATH` will upgrade `java_core` and `matlab_sim` from static verification to full unit-test execution.
