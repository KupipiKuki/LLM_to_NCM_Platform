# NCM Platform — Project Implementation, Scope Evolution & Completion Tracker (`2026-12-08`, `v3.2.1`)

## 1. Current Promoted Reference Checkpoint (`v3.2.1-ref`: `Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 + `27` LoRA Specialists @ `1.9933 GB`)
- **Active Branch / Tag:** `2.5gb-model` (tagged `v3.2.1-ref`), `68/68` `pytest` passing offline, `zero_pollution: true`, strict SHA-256 artifact manifest verified (`58` artifacts in [v321_artifact_manifest.json](qaqc/reports/v321_artifact_manifest.json)), offline CPU CI workflow (`.github/workflows/ci-cpu.yml`).
- **Quantized Multi-Adapter Pool (`config/registry_v32_15b_27experts.json`):** `Qwen2.5-Coder-1.5B-Instruct` in `bitsandbytes` 4-bit NF4 double-quant + **27 rank-16 BF16 PEFT LoRA adapters** occupying **`1.9933 GB` total VRAM** (`0.0738 GB` amortized/specialist, leaving `~0.51 GB` headroom under the `2.50 GB` ceiling), paired with the self-standing `MixtureOfSpecialistsOrchestrator` (`/v1/ncm/orchestrate`).
- **Gate #2 Concurrent Stress (`benchmarks/results/v321_concurrent_stress_report.json`, `git_commit=b937bab`):** **`PASS`** (`1,000/1,000` mixed requests at concurrency `1/2/4`, `0` 4xx, `0` 5xx, `0` wrong-adapter including per-step `executed_expert` parity, `0` outcome failures, peak CUDA reserved `2.1719 GiB <= 2.50 GiB`, `zero_pollution: true`).
- **Gate #4 & #5 Production Sign-Off (`qaqc/reports/gate4_gate5_signoff_report.json`):** **`PASS`** (`memory_gb = 1.9933 <= 2.50`, `130` stress calls, `0` 5xx, `leakage_count = 0`, `48/48` multi-domain `100%`, `core_mbpp25 = 68.0%`, `fim_infill = 12/15`, `logic_reasoner_30 = 93.33%`, `29` OpenAI models, live MCP bridge OK, `overall_benchmark_ast_rate = 1.0`).
- **Gate #3 Matched Suite (`benchmarks/results/v321_gate3_matched_comparison.md`, `seed=3200`, `git_commit=b64aef5`, `26,702.81s`):** **`PASS (9/9 checks)`** across `Compact-14` (`1.3791 GB`), `Expanded-20` (`1.7525 GB`), and `Preview-27` (`1.9933 GB`):
  - `Existing-100` (`eval_specialists_v25.jsonl`): **`100.0%` (`100/100`)**
  - `Wave-1 New-Specialists 60` (`eval_v26_new_specialists_60.jsonl`): **`90.0%` (`54/60`)** (`api_schema_contracts`, `bugfix_diff_patch`, `devops_config_yaml` = `10/10`; `structured_data_extract` = `9/10`; `shell_cli_ops` = `8/10`; `security_sast_hardening` = `7/10`)
  - `Wave-2 70` (`eval_v32_wave2_70.jsonl`): **`80.0%` (`56/70`)** assisted (`+37` vs 20-exp `19/70`, paired `38` wins / `1` loss) and **`68.6%` (`48/70`)** blind (`+32` vs 20-exp `16/70`, paired `40` wins / `8` losses)
  - `EvalPlus HumanEval / HE+` (`164`, zero-leak): **`60.37% / 56.10%`** (`-0.61 pp` vs 20-exp `56.71%`)
  - `EvalPlus MBPP / MBPP+` (`150`, zero-leak): **`69.33% / 57.33%`** (`0.0 pp` vs 20-exp `57.33%`)
  - `Blinded DAG Integration Suite` (`eval_v33_blinded_dag_suite.jsonl`): **`8/8` (`100.0%`, `e2e=5/5`, `blocking=3/3`)**
  - **Live Real-World Demos:** `demos/run_microgrid_work_demo.py` (**7/7**, `88.1%` frontier offload) & `demos/run_mcp_polyglot_demo.py` (**5/5**, `ncm-platform-mcp v3.2.0`) verified on all 3 variants.

### Historical `v3.1.0` Reference Checkpoint (`Qwen2.5-Coder-1.5B-Instruct` 4-bit NF4 + `20` LoRA Specialists @ `1.7525 GB`)
- **Active Branch / Tag:** `2.5gb-model` (tagged `v3.1.0-ref`), `35/35` `pytest` passing offline, `zero_pollution: true` across full `32,066.5s` validation ([v310_full_reference_validation.json](benchmarks/results/v310_full_reference_validation.json)).
- **Quantized Multi-Adapter Pool (`config/registry_v31_15b_20experts.json`):** `Qwen2.5-Coder-1.5B-Instruct` in `bitsandbytes` 4-bit NF4 double-quant + **20 rank-16 BF16 PEFT LoRA adapters** occupying **`1.7525 GB` total VRAM** (`0.0876 GB` amortized/specialist, leaving `~0.75 GB` headroom under the `2.50 GB` ceiling).
- **Gate 1 + Gate 4/5 Production Sign-Off:** **`VERDICT: PASS`** (`memory_gb = 1.7525 <= 2.50`, `130` stress calls, `0` 5xx, `leakage_count = 0`, `48/48` multi-domain `100%`, `core_mbpp25 = 72.0%`, `fim_infill = 12/15`, `logic_reasoner_30 = 93.33%`, `22` OpenAI models, live MCP bridge OK).
- **Verified Benchmarks (`v3.1.0`, `20` Experts):**
  - `Wave-1 New-Specialists 60` (`eval_v26_new_specialists_60.jsonl`): **`100.0%` router / `100.0%` AST / `90.0%` (`54/60`)** (`bugfix_diff_patch`, `devops_config_yaml`, `api_schema_contracts` = `10/10`; `structured_data_extract` = `9/10`; `shell_cli_ops` = `8/10`; `security_sast_hardening` = `7/10`).
  - `MBPP-252` Holdout: `ncm-base` `25.0%` -> `core pass@1` `55.16%` -> `core N=4` `65.87%` -> **`Ensemble 67.06%` (`169/252`)**.
  - `8-Domain 48-Task`: **`100.0%` (`48/48`)** router & **`100.0%` (`48/48`)** verified pass.
  - `Expanded 100-Task 10-Domain`: **`100.0%` (`100/100`)** AST / **`97.0%` (`97/100`)** pass.
  - `Logic-30`: **`96.67%` (`29/30`)** vs `0.0%` (`0/30`) `ncm-base`.
  - `EvalPlus HumanEval / HE+` (`164`, zero-leak): **`62.80% / 59.76%`** (`103 / 98`, vs `15.24% / 14.02%` NF4 base).
  - `EvalPlus MBPP / MBPP+` (`150`, zero-leak): **`68.00% / 55.33%`** (`102 / 83`, vs `31.33% / 28.00%` NF4 base).
  - `Tier 3` (`0`-shot, zero-leak): `ARC-Easy` **`85.0%`**, `ARC-Challenge` **`71.0%`** (`stem_mcq_cot`, `100` each); `GSM8K math_pot PoT@6` **`44.0%`** (`100%` AST, `40.0%` greedy, `58.0%` oracle@6).

### `v3.0.0` Base 1.5B Checkpoint (`config/registry_v30_15b_25gb.json`, `14` Specialists @ `1.5461 GB`)
- **Verified Benchmarks:** `HumanEval / HE+` **`64.02% / 59.76%`**, `EvalPlus MBPP / MBPP+` **`68.67% / 58.00%`**, `MBPP-252` **`68.25%`**, `Expanded-100` **`98.0%`**, `Logic-30` **`96.67%`**, `GSM8K PoT@6` **`48.0%`** (`64.0%` oracle@6), `ARC-E / ARC-C` **`85.0% / 71.0%`**, `0.1104 GB` amortized/specialist.

---

## 2. Historical `v2.5.0` Milestone Baseline (`main` Branch, `<= 1.50 GB` Cap)
- **Overall Completion:** **100% of `v2.1` + `v2.2` + `v2.3.0` + `v2.4.0` + `v2.5.0` Roadmap Scope Complete (Production Sign-Off PASS)**
- **Consolidated Package (`ncm-platform==2.5.0`):** Editable `uv` install (`21/21` `pytest` passing in `106.41s`, `0` skipped).
- **Live Daemon (`http://127.0.0.1:8765`):** Active on `cuda` (RTX 5080 Laptop BF16, SDPA enabled) serving **`Qwen/Qwen2.5-Coder-0.5B-Instruct`** + **14 rank-16 PEFT LoRA specialists** (`core`, `algo_competitive`, `data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`, `logic_reasoner`, `math_pot`, `stem_mcq_cot`, `sql_analytics`) inside **`1.3791 GB` VRAM** (`91.9%` of `1.50 GB` ceiling, **`0.0985 GB` amortized/domain**), with zero-LLM AST/type-inferred Behavioral Boundary Consensus & candidate pooling (`eval_python_probes_batch`), read-only SQLite execution verifier (`sql_sqlite`), `;` boundary stopping, MATLAB/JS router disambiguation, and `ddof=0` standardization polish for `data`.
- **Gate 1 Data Hygiene:** **VERDICT: PASS** (`0` holdout/benchmark leakage across all pools including `2,208` live-verified `sql_analytics` rows and `1,239` refreshed `data` rows).
- **Gate 4 & Gate 5 Production Sign-Off (`v2.5.0`):** **`VERDICT: PASS`** (`memory_gb = 1.3791`, `0` 5xx across `130` calls, `multi_domain = 100.0% (48/48)` with all 8 domains `6/6`, `core_mbpp25 = 68.0%`, `fim_infill = 10/15`, `logic_reasoner_30 = 90.0%`, `16` OpenAI models).
- **Live Real-World Demos:** `demos/run_microgrid_work_demo.py` (**7/7**, `16.19s`, `88.1%` frontier offload) & `demos/run_mcp_polyglot_demo.py` (**5/5**, `10.22s`, `ncm-platform-mcp v2.5.0` including `sql_analytics`).
- **Standard Benchmark Suite (`v2.5.0`, `zero_pollution: true` at `422` DB invocations):**
  - `MBPP-252` Holdout: `ncm-base` `3.57%` -> `core pass@1` `48.02%` -> `core N=4` `57.14%` (`144/252`) -> **`Ensemble 57.94%` (`146/252`)**.
  - `8-Domain 48-Task`: **`100.0%` (`48/48`)** router accuracy / **`100.0%` (`48/48`)** verified pass (`data` lifted `5/6 -> 6/6`).
  - `Expanded 100-Task 10-Domain` (`benchmarks/eval_specialists_v25.jsonl`): **`100.0%` (`100/100`)** router / **`100.0%` (`100/100`)** AST / **`95.0%` (`95/100`)** pass (`data`/`scimath`/`grid`/`godot_4_7`/`web_ui`/`java_core`/`matlab_sim`/`sql_analytics` = `10/10`, `web_js` = `9/10`, `algo_competitive` = `6/10`).
  - `SQL-001..010` `+1` Ablation: `ncm-base` `40.0%` (`4/10`) -> **`ncm-sql_analytics 100.0%` (`10/10`, `+60.0 pp`)**.
  - `EvalPlus HumanEval / HE+` (164 tasks, zero test leakage): `core` `50.61% / 46.95%` -> `N=4` `55.49% / 50.00%` (`91 / 82`) -> **`Ensemble 57.93% / 51.83%` (`95 / 85`, `+2.44 / +1.83 pp` over `N=4`, `+1.83 pp HE+` vs `v2.4.0`)**.
  - `EvalPlus MBPP / MBPP+` (150 tasks, zero test leakage): `core` `42.00% / 35.33%` -> `N=4` `50.67% / 43.33%` (`76 / 65`) -> **`Ensemble 55.33% / 45.33%` (`83 / 68`, `+4.66 / +2.00 pp` over `N=4`, `+5.33 pp MBPP+` vs `v2.4.0`)**.
  - `Tier 3` (`v2.4.0` carried baselines): `GSM8K math_pot PoT@6` **`32.0%`** (`100%` AST, `44.0%` oracle@6); `stem_mcq_cot` (`100` blind tasks) `ARC-Easy` **`57.0%`**, `ARC-Challenge` **`34.0%`**.

### Historical `v2.4.0` Milestone Baseline (13 Specialists, `1.3463 GB` VRAM, `405` DB invocations)
- **Overall Completion:** **100% of `v2.1` + `v2.2` + `v2.3.0` + `v2.4.0` Roadmap Scope Complete (Production Sign-Off PASS)**
- **Consolidated Package (`ncm-platform==2.4.0`):** Editable `uv` install (`19/19` `pytest` passing in `54.25s`, `0` skipped).
- **Live Daemon (`http://127.0.0.1:8765`):** Active on `cuda` (RTX 5080 Laptop BF16, SDPA enabled) serving **`Qwen/Qwen2.5-Coder-0.5B-Instruct`** + **13 promoted rank-16 PEFT LoRA specialists** (`core`, `algo_competitive`, `data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`, `logic_reasoner`, `math_pot`, `stem_mcq_cot`) inside **`1.3463 GB` VRAM** (`89.8%` of `1.50 GB` ceiling), with AST-safe explicit `assert` extraction, unified ChatML MCQ logprob scoring, FIM `<|file_sep|>` / suffix-overlap trimming, single-adapter `/v1/ncm/reload`, and dynamic `experts=["auto"]` ensemble routing.
- **Controlled 1-by-1 Candidate Specialist Ablation (`v2.4.0` Phase 3, `0_baseline_12` -> Stage 4):**
  - Candidate #13 (`edge_test_synthesizer`): **REJECTED** (`HE/HE+` `72.0%/64.0%`, `MBPP/MBPP+` `60.0%/50.0%`, ~2.6–2.8x latency overhead; cleanly hot-unloaded).
  - Candidate #14 (`string_regex_parser`): **REJECTED** (`0/50` unique wins on `MBPP-50`, EvalPlus ensemble `72.0%/62.0%` HE & `56.0%/46.0%` MBPP+; cleanly hot-unloaded).
  - Candidate #15 (`number_combinatorics`): **REJECTED** (`0/50` unique wins on `MBPP-50`, EvalPlus ensemble `72.0%/62.0%` HE & `56.0%/48.0%` MBPP+; cleanly hot-unloaded).
  - Candidate #16 (`stem_mcq_cot`): **PROMOTED (#13)** (`+6.0 pp` on 50-task blind `ARC-Challenge` `32.0%` vs `26.0%`, `0` regression on `Logic-30` `90.0%` & `48-Domain` `100%/97.92%`, `1.3463 GB` VRAM).
- **Gate 1 Data Hygiene:** **VERDICT: PASS** (`0` holdout/benchmark leakage, `0` over-window rows).
- **Gate 4 & Gate 5 Production Sign-Off (`v2.4.0`, `qaqc/reports/gate4_gate5_signoff_report.json`):** **`VERDICT: PASS`** (`memory_gb = 1.3463`, `0` 5xx across `130` calls, `multi_domain = 97.92% (47/48)` with `7/8` domains at `100%` and `data=5/6`, `core_mbpp25 = 68.0%`, `fim_infill = 10/15` in `585.78 ms`, `logic_reasoner_30 = 90.0%`).
- **Live Real-World Demos:** `demos/run_microgrid_work_demo.py` (**7/7**, `15480.38 ms`, `88.1%` frontier offload) & `demos/run_mcp_polyglot_demo.py` (**4/4**, `ncm-platform-mcp v2.4.0`).
- **Standard Benchmark Suite (`v2.4.0`, `zero_pollution: true` at `405` DB invocations):**
  - `MBPP-252` Holdout: `ncm-base` `3.57%` -> `core pass@1` **`48.02%`** -> `core N=4` `56.75%` -> `Ensemble` **`60.71%` (`153/252`)** (`+0.79 pp` over `v2.3.0`).
  - `8-Domain 48-Task`: **`100.0%` (`48/48`)** router accuracy / **`97.92%` (`47/48`)** verified pass.
  - `EvalPlus HumanEval / HE+` (164 tasks, zero test leakage): `core` **`50.61% / 46.95%`** -> `N=4` **`54.27% / 50.61%`** -> `Ensemble` **`57.32% / 50.00%`** (`+1.83 / +1.22 pp` over `v2.3.0`).
  - `EvalPlus MBPP / MBPP+` (150 tasks, zero test leakage): `core` `42.00% / 35.33%` -> `N=4` **`51.33% / 41.33%`** -> `Ensemble` **`53.33% / 40.00%`** (`+8.00 / +4.00 pp` over `v2.3.0`).
  - `GSM8K math_pot` (50 tasks, 0-shot `PoT@6`): **`100.0%` AST**, `28.0%` `PoT@1` -> **`32.0%` (`16/50`)** majority (`+6.0 pp` over `v2.3.0`, `44.0%` oracle@6).
  - `AI2 ARC` (100 tasks): `lm_eval` `ncm-logic_reasoner` `arc_easy` **`50.0%`** / `arc_challenge` `26.0% acc` (`27.0% acc_norm`); promoted `stem_mcq_cot` blind zero-leak `arc_easy` **`57.0%`** / `arc_challenge` **`34.0%`**.

### Historical `v2.3.0` Milestone Baseline (12 Specialists, `1.3135 GB` VRAM, `395` DB invocations)
- **Standard Benchmark Suite (`v2.3.0`):** `MBPP-252` `59.92%` (`151/252` Ensemble), `48-Domain` `97.92%` router / `95.83%` (`46/48`) pass, `Logic-30` `90.0%` (`27/30`), EvalPlus `HumanEval / HE+` `55.49% / 48.78%` Ensemble, EvalPlus `MBPP / MBPP+` (`150`) `45.33% / 36.00%` Ensemble, `GSM8K math_pot` 0-shot `26.0%` (`94%` AST), `ARC-E / ARC-C` `46.0% / 28.0%`.

### Historical `v2.2.0` Milestone Baseline (Archived at `checkpoints/coder_05b/` + `config/registry_v22_base_backup.json`)
- **Overall Completion:** **100% of `v2.1` + `v2.2` Release Scope Complete (Production Sign-Off PASS)**
- **Consolidated Workspace:** `O:\Data\Programming\Github\NCM_Workflow\ncm_platform\` (installed editable via `uv pip install --python .\.venv\Scripts\python.exe --no-build-isolation --no-deps -e .` with 6 console scripts; **`7/7` `pytest` passing in `42.22s`**).
- **Live Daemon (`http://127.0.0.1:8765`):** Active via `ncm-serve.exe` on `cuda` (RTX 5080 Laptop BF16, SDPA enabled) serving all **10 specialists** (`core`, `data`, `scimath`, `grid`, `godot_4_7`, `web_ui`, `web_js`, `java_core`, `matlab_sim`, `logic_reasoner`) + `expert="auto"` routing and OpenAI `/v1/models`, `/v1/completions` (with `logprobs`), `/v1/chat/completions` at **`1.248 GB` VRAM** (`83.2%` of `1.50 GB` ceiling).
- **Datasets & Gate 1:** **PASS** across Pool A (`33,117` windows) and Pool B (`8,555` windows) + `1,200` balanced leak-free `logic_reasoner` rows (`105` `data` `list -> DataFrame/Series` rows; `0` benchmark leakage across `eval_domains_pool_a_b.jsonl`, `mbpp_test_holdout.jsonl`, and `eval_logic_reasoner.jsonl`).
- **Unified Gate 4 & Gate 5 Production Sign-Off (`v2.2` Round 10, `qaqc/reports/gate4_gate5_signoff_report.json`):** **`VERDICT: PASS`**
  - **Gate 4 Runtime Hardening:** `130` consecutive mixed-expert calls (`0` 5xx errors), HTTP `404`/`422` guards verified, `_PersistentPythonSandbox` containment (`TimeoutError` + `SecurityViolation`) verified, `memory_gb_before/after = 1.248 GB`.
  - **Gate 5 Multi-Domain Benchmark (`48` tasks across 8 code specialists, Bo4):** **`100.0%` (`48/48`) AST**, **`95.83%` (`46/48`) Pass** (`godot_4_7`, `grid`, `java_core`, `matlab_sim`, `web_js`, `web_ui` all `6/6 = 100%`; `data` **`5/6 = 83.33%`** at `2,736 ms`; `scimath` `5/6 = 83.33%` at `1,432 ms`).
  - **`core` `MBPP-25` & `MBPP-252`:** `MBPP-252` **`100%` AST / `50.0%` Greedy / `60.71%` Bo4**; `MBPP-25` **`100%` AST / `68.0%` Pass (`17/25`)** (`1,691.03 ms` median).
  - **FIM `/v1/ncm/infill` (`15` calls):** **`15/15` (`100%`) AST**, **`12/15` (`80.0%`) Pass**, **`395.01 ms` median**.
  - **Live MCP Stdio Bridge (`v2.2.0`):** `ncm_list_experts`, `ncm_generate_function`, and `ncm_infill_block` all passed live against `:8765`.
  - **`logic_reasoner` Held-Out Suite (`30` tasks via `expert="auto"`):** **`30/30` (`100%`) AST**, **`26/30` (`86.67%`) Pass**, **`1,611.93 ms` median**.
  - **OpenAI Benchmark Layer (`12` models exposed):** `POST /v1/completions` `logprobs` multiple-choice scored **`4/4` (`100%`)**; `POST /v1/chat/completions` natural-language Python (`"Write a Python function add_two..."`) passed sandbox `assert add_two(2, 3) == 5` with `X-NCM-No-Log: 1`.

---

## 2. Documented Scope Changes (`v2.0` -> `v2.2`)
1. **`SC-01` Backbone Pivot:** `pool_coder_05b` (`Qwen2.5-Coder-0.5B` BF16 SDPA + rank-16 PEFT LoRAs) active default; archived `ncm_vq` pools preserved in `config/registry_ncm_vq_backup.json`.
2. **`SC-02` FIM Conditioning:** Native Qwen FIM on `hf_lora`; `<MASK>=0` diffusion retained for `ncm_vq`.
3. **`SC-03` Pragmatic Domain Floor:** Niche verified splits (`153–349` rows) reached `83.3%–100%` pass rates under `pool_coder_05b`.
4. **`SC-04` Hot-Reload & Replay:** `POST /v1/ncm/reload`, `PeftModel` resume (`lr=5e-5`), and `--from-frontier-db` resolution.
5. **`SC-05` Graceful Static Fallback:** Active Python/Node sandboxes with strict static validation when `javac`, `octave-cli`, or `godot` are absent.
6. **`SC-06` (`v2.2`) General Logic Specialist & OpenAI Benchmark Layer:** Added 10th specialist `logic_reasoner` (`logic_qa` verifier) + `expert="auto"` router + `/v1/models`, `/v1/completions` (`logprobs`), `/v1/chat/completions`, and `X-NCM-No-Log: 1` / `NCM_BENCHMARK_MODE=1` for `lm-evaluation-harness` & `EvalPlus`.

---

## 3. Completion Checklist

### Tier 1 (`v2.1`) & `v2.2` Release Close-Out Items (100% Complete)
- [x] **`T1-1`..`T1-4` (`v2.1` Close-Out):** MCP parity, docs/skills consolidation, `--from-frontier-db` resolution, and Gate 4/5 sign-off.
- [x] **`T2-2` Workspace Cleanup:** Legacy starters archived to `archive/legacy_starters/`, superseded data/ckpt iterations moved to `archive/ncm_platform_iterations/`, duplicate `registry_coder_05b.json` removed, `__pycache__`/`.pytest_cache` cleaned.
- [x] **`V22-1` Packaging & Entry Points (`REL-01`):** Fixed `pyproject.toml` (`packages.find`, `version = "2.2.0"`, 6 console scripts).
- [x] **`V22-2` Performance & Sandbox (`OPT-01`, `OPT-02`):** Enabled SDPA attention, token-triggered `_BoundaryStopper`, and `_PersistentPythonSandbox`.
- [x] **`V22-3` 10th Specialist & Auto-Router (`logic_reasoner`):** Generated leak-free dataset, trained LoRA (`loss=0.0458`), built `logic_qa` verifier, added `route_expert`, verified **`86.67%`** on `30` held-out tasks.
- [x] **`V22-4` OpenAI Benchmark Harness Layer (`REL-02`, `REL-03`):** Added `/v1/models`, `/v1/completions` (exact `logprobs`), `/v1/chat/completions`, doctest smoke synthesis, and telemetry opt-out.

- [x] **`V22-5` (`R10-01`–`R10-05`) Round 10 Audit Remediations:** Added natural-language chat framing + boundary stopping (`_frame_chat_prompt`), balanced 50/50 Yes/No & explicit sub-expression decomposition in `build_logic_reasoner_corpus.py` (`1,200` rows) + base-logit MCQ ranking, generated `105` verified `data` `list -> Series/DataFrame` rows (`augment_data_list_conversions.py`, lifting `data` to `83.33%` at `2.74s`), materialized all 6 console scripts via `uv pip install -e . --no-deps --no-build-isolation`, and unified all 10 specialists + OpenAI checks into `qaqc/run_signoff_gate4_gate5.py` (`VERDICT: PASS`).

### Tier 2 — Optional Host Provisioning
- [ ] **`T2-1` Optional Host Binaries:** Install JDK 17+ (`javac`/`java`), GNU Octave (`octave-cli`), and Godot 4.7 CLI on `PATH` for compiled execution in those 3 domains.
